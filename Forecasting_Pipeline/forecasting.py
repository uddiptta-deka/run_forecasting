import pandas as pd
import os
from modules.forecasting.feature_engineer import forecasting_fe_obj
from modules.forecasting.forecast_inference import ForecastingInference
from modules.database import database_obj
from modules.util import util
from datetime import date, timedelta
from dateutil.relativedelta import relativedelta
from modules.azure_blob import AzureBlob
from modules.util import util
# import azure.functions as func
#from config.configloader import SegmentationModelBuildingConfig
from config.configloader import AzureBlobConfig, ForecastingInferenceConfig, ForecastingPipelineConfig
import logging
import argparse
logger = logging.getLogger(__name__)

blob_cfg = AzureBlobConfig()
azure_blob_obj = AzureBlob(conn_str=blob_cfg.conn_str, container_name=blob_cfg.container_name)

def feature_engineer(df):
    forward_filled_df = util.fill_missing_process_dates_with_flag(df, ignore_date_closed=True)
    logger.info("Dates forward filled")
    return forecasting_fe_obj.feature_engineer(forward_filled_df)

def get_predictions(df, business_consumer_type, horizon=31):
    inf_cfg = ForecastingInferenceConfig()
    
    if business_consumer_type == 'business':
        model_path = inf_cfg.business_model_path
    
    elif business_consumer_type == 'consumer':
        model_path = inf_cfg.consumer_model_path

    else:
        logger.error("Invalid Business/Consumer type: %s", business_consumer_type)
        raise 
    
    # MODEL_PATH = inf_cfg.get_model_path(business_consumer_type)

    forecasting_obj = ForecastingInference(model_path=model_path)
    forecasting_obj.load_model()

    logger.info("Forecasting Model Loaded for %s from Path: %s", business_consumer_type, model_path)

    new_data = df[["AccountKey", "ProcessDate", "CurrentBalance", "is_holiday", "EFFR", "StabilityTier"]].rename(
    columns={
        "AccountKey": "unique_id",
        "ProcessDate": "ds",
        "CurrentBalance": "y",
    }
)

    logger.info("forecasting started for %s", business_consumer_type)
    df_out = forecasting_obj.forecast(horizon, new_data=new_data)


    final_df = df_out.rename(columns={
        "LinearSVR": "prediction",
        "unique_id": "AccountKey",
        "ds": "ProcessDate"
        })

    return final_df

def prepare_combined_df(base_df, new_df, pred_df):
    for df in [base_df, new_df, pred_df]:
        df["ProcessDate"] = pd.to_datetime(df["ProcessDate"])
    
    actuals_df = (
    pd.concat([base_df, new_df], ignore_index=True)
    .sort_values("ProcessDate")
    .drop_duplicates(
        subset=["AccountKey", "ProcessDate"],
        keep="last"   # new_df wins
    )
    )

    combined_df = actuals_df.merge(
    pred_df,
    on=["AccountKey", "ProcessDate"],
    how="outer"
    )

    combined_df = combined_df.sort_values(
    ["AccountKey", "ProcessDate"]
).reset_index(drop=True)

    if {"prediction_x", "prediction_y"}.issubset(combined_df.columns):
        combined_df["prediction"] = combined_df["prediction_y"].combine_first(combined_df["prediction_x"])
        combined_df = combined_df.drop(columns=["prediction_x", "prediction_y"])

    logger.info("prepared the combined df")
    return combined_df


def main(run_date: str = None) -> None:

    logger.info("Forecasting Process Started")

    try:

        pipe_cfg = ForecastingPipelineConfig()

        # SEGMENTATION_PATH = "data/forecasting/training/static.csv"
        SEGMENTATION_PATH = pipe_cfg.segmentation_output_path

        logger.info("Loading segmentation data from blob | path=%s", SEGMENTATION_PATH)

        segments_df = azure_blob_obj.get_data_from_blob(SEGMENTATION_PATH)
        valid_accounts = list(segments_df["AccountKey"].unique())

        if not valid_accounts:
            logger.warning("No valid accounts found in segmentation data")
            return
        else:
            logger.info("Valid accounts loaded | count=%d",len(valid_accounts))

        
        today = date.today()
        # today = "2025-12-31"

        # latest_forecasts = "data/forecasting/predictions/forecasts_test.csv"
        latest_forecasts = pipe_cfg.output_forecasts_path 
        logger.info("Loading last forecast data from blob | path=%s", SEGMENTATION_PATH)
        base_df = azure_blob_obj.get_data_from_blob(latest_forecasts)

        # Check first unknown balance date. If all balances are known then get last known predicted date.
        #TODO: Add some sort of forward fill here
        _,earliest_unknown_balance = util.get_first_last_known_balance_dates(base_df)
        if not earliest_unknown_balance:
            earliest_unknown_balance = util.get_last_predicted_date(base_df)
        logger.info( "earliest unknown balance date =%s",earliest_unknown_balance)
        # Since we need at least 31 days for lags and all
        # earliest_unknown_balance = pd.to_datetime(earliest_unknown_balance) - pd.Timedelta(days=45)
        earliest_unknown_balance = pd.to_datetime(earliest_unknown_balance) - pd.Timedelta(days=pipe_cfg.minimum_forecasting_records)
        logger.info("minimum_forecasting_records: %s", pipe_cfg.minimum_forecasting_records)
        logger.info( "Fetching data range: start=%s | end=%s", earliest_unknown_balance,today)

        latest_data_df = database_obj.get_time_period_data(earliest_unknown_balance, today)

        if latest_data_df.empty:
                logger.warning("No data returned from database")
                return
        else:
            logger.info( "Database data retrieved | rows=%d",latest_data_df.shape[0])

        # removing closed accounts
        mask = latest_data_df.groupby("AccountKey")["DateClosed"].transform(lambda s: s.isna().all())
        latest_data_df = latest_data_df[mask]
        logger.info("Rows Retrieved After dropping closed accounts: %d", latest_data_df.shape[0])
        # Only keep valid accounts
        valid_df = latest_data_df[latest_data_df["AccountKey"].isin(valid_accounts)]

        valid_df["StabilityTier"] = valid_df["AccountKey"].map(
        segments_df.set_index("AccountKey")["StabilityTier"]
        )

        # Drop accounts without a tier
        valid_df = valid_df[valid_df["StabilityTier"].notna()]

        valid_df_fe = feature_engineer(valid_df)

        logger.info("Feature engineering completed, rows=%d", valid_df_fe.shape[0])

        # Split into business and consumer
        df_business = valid_df_fe[valid_df_fe["BusinessConsumerAccountType"].str.lower() == "business"]
        logger.info("Business unique accounts: %d", df_business["AccountKey"].nunique())

        df_consumer = valid_df_fe[valid_df_fe["BusinessConsumerAccountType"].str.lower() == "consumer"]
        logger.info("Consumer unique accounts: %d", df_consumer["AccountKey"].nunique())        
        # Get segments for each
      
        logger.info("Generating Predictions for Business")  
        business_output = get_predictions(df_business, 'business', horizon=pipe_cfg.horizon)

        logger.info("Generating Predictions for Consumer")
        consumer_output = get_predictions(df_consumer, 'consumer', horizon=pipe_cfg.horizon)

        predictions = pd.concat([consumer_output, business_output], ignore_index=True)

        if predictions.empty:
                logger.warning("Prediction output is empty")
                return
        else:
            logger.info( "Predictions generated | total_accounts=%d", predictions["AccountKey"].nunique())

        combined_df = prepare_combined_df(base_df, valid_df_fe, predictions)
        # SAVE_PATH = "data/forecasting/predictions/forecasts_2.csv"
        save_path = pipe_cfg.output_forecasts_path
        # combined_df.to_csv(save_path, index=False)
        azure_blob_obj.move_files_to_blob(combined_df, save_path)

        logger.info("Outputs saved at path: %s", save_path)

        # DYNAMIC_SAVE_PATH = "data/forecasting/predictions/dynamic.csv"
        # STATIC_SAVE_PATH = "data/forecasting/predictions/static.csv"
        dynamic_save_path = pipe_cfg.dynamic_save_path
        static_save_path = pipe_cfg.static_save_path

        logger.info("spliting the data into static and dynamic CSV")
        static_df, dynamic_df = azure_blob_obj.split_into_static_dynamic(combined_df)
        # logger.info(static_df.isnull().sum())
        # logger.info(dynamic_df.isnull().sum())

        logger.info("static_df columns: %s", list(static_df.columns))
        
        # static_df.to_csv(static_save_path, index=False)
        # dynamic_df.to_csv(dynamic_save_path, index=False)

        azure_blob_obj.move_files_to_blob(static_df, static_save_path)
        azure_blob_obj.move_files_to_blob(dynamic_df, dynamic_save_path)
        # azure_blob_obj.move_files_to_blob([static_save_path, dynamic_save_path])
        logger.info("Static & dynamic forecasts uploaded to blob storage")

        logger.info("Forecasting process completed successfully")
        # final_output = pd.concat([consumer_output, business_output], ignore_index=True)

        # logger.info("Unique accounts in final_output: ", final_output["AccountKey"].nunique())
        # logger.info("StabilityTier distribution: ", final_output["StabilityTier"].value_counts())

        # SAVE_PATH = "data/segmentation/predictions/segments.csv"
        # dir_path = os.path.dirname(SAVE_PATH)
        # os.makedirs(dir_path, exist_ok=True)
        # final_output.to_csv(SAVE_PATH, index=False)

        # Concatnate and save

    except Exception as e:
        logger.exception("Forecasting job failed: %s", str(e))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_date", required=False)
    args = parser.parse_args()

    main(args.run_date)