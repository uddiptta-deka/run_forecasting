import os
from dotenv import load_dotenv

load_dotenv()

class DatabaseConfig:
    def __init__(self):
        self.server = os.environ["SQL_SERVER"]
        self.database = os.environ["SQL_DATABASE"]
        self.username = os.environ["SQL_USERNAME"]
        self.password = os.environ["SQL_PASSWORD"]


# class SegmentationFeatureEngineeringConfig:
#     def __init__(self):
#         self.minimum_records = int(os.environ["SEGMENTATION_FE_MINIMUM_RECORDS"])
#         # self.output_path = os.environ["SEGMENTATION_FE_OUTPUT_PATH"]
#         self.model_features = self._parse_features(os.environ["SEGMENTATION_MODEL_FEATURES"])

#     def _parse_features(self, s: str):
#         return [f.strip() for f in s.split(",") if f.strip()]

#     def get_model_features(self):
#         return self.model_features


# class SegmentationInferenceConfig:
#     """
#     Paths needed for inference (model/scaler/mapping) per segment type.
#     """
#     def __init__(self):
#         self.business_model_path = os.environ["SEGMENTATION_INF_BUSINESS_MODEL_PATH"]
#         self.business_scaler_path = os.environ["SEGMENTATION_INF_BUSINESS_SCALER_PATH"]
#         self.business_mappings_path = os.environ["SEGMENTATION_INF_BUSINESS_MAPPINGS_PATH"]

#         self.consumer_model_path = os.environ["SEGMENTATION_INF_CONSUMER_MODEL_PATH"]
#         self.consumer_scaler_path = os.environ["SEGMENTATION_INF_CONSUMER_SCALER_PATH"]
#         self.consumer_mappings_path = os.environ["SEGMENTATION_INF_CONSUMER_MAPPINGS_PATH"]

#     # def get_paths(self, business_consumer_type: str):
#     #     t = business_consumer_type.lower().strip()
#     #     if t == "business":
#     #         return self.business_model_path, self.business_scaler_path, self.business_mappings_path
#     #     if t == "consumer":
#     #         return self.consumer_model_path, self.consumer_scaler_path, self.consumer_mappings_path
#     #     raise ValueError("Invalid Business/Consumer type")


# class SegmentationPipelineConfig:
#     """
#     Pipeline-level config for inference job.
#     """
#     def __init__(self):
#         self.valid_accounts_path = os.environ["SEGMENTATION_VALID_ACCOUNTS_PATH"]
#         self.output_segments_path = os.environ["SEGMENTATION_OUTPUT_SEGMENTS_PATH"]
#         self.lookback_years = int(os.environ.get("SEGMENTATION_LOOKBACK_YEARS", "1"))


# class SegmentationModelBuildingConfig:
#     def __init__(self):
#         self.random_state = int(os.environ["SEGMENTATION_MB_RANDOM_STATE"])
#         self.n_clusters = int(os.environ["SEGMENTATION_MB_N_CLUSTERS"])
#         self.model_save_directory = os.environ["SEGMENTATION_MB_SAVE_DIRECTORY"]
#         self.output_save_path = os.environ["SEGMENTATION_OUTPUT_SAVE_PATH"]


class AzureBlobConfig:
    def __init__(self):
        self.conn_str = os.environ["AZURE_BLOB_CONN_STR"]
        self.container_name = os.environ["AZURE_BLOB_CONTAINER_NAME"]



class ForecastingInferenceConfig:
    def __init__(self):
        self.business_model_path = os.environ["FORECASTING_INF_BUSINESS_MODEL_PATH"]
        self.consumer_model_path = os.environ["FORECASTING_INF_CONSUMER_MODEL_PATH"]

    # def get_model_path(self, business_consumer_type: str):
    #     t = business_consumer_type.lower().strip()
    #     if t == "business":
    #         return self.business_model_path
    #     if t == "consumer":
    #         return self.consumer_model_path
    #     raise ValueError("Invalid Business/Consumer type")





# class ForecastingConfig:  
#     def __init__(self):
#         self.random_state = int(os.environ["FORECASTING_RANDOM_STATE"])
#         self.n_trials = int(os.environ["FORECASTING_N_TRIALS"])
#         self.model_save_directory = os.environ["FORECASTING_SAVE_DIRECTORY"]
#         self.output_static_save_path = os.environ["FORECASTING_OUPTUT_STATIC_SAVE_PATH"]
#         self.output_dynamic_save_path = os.environ["FORECASTING_OUPTUT_DYNAMIC_SAVE_PATH"]





class ForecastingPipelineConfig:
    def __init__(self):
        self.segmentation_output_path = os.environ["FORECASTING_SEGMENTATION_PATH"]
        # self.latest_forecasts_path = os.environ["FORECASTING_LATEST_FORECASTS_PATH"]
        self.output_forecasts_path = os.environ["FORECASTING_OUTPUT_FORECASTS_PATH"]

        self.static_save_path = os.environ["FORECASTING_STATIC_SAVE_PATH"]
        self.dynamic_save_path = os.environ["FORECASTING_DYNAMIC_SAVE_PATH"]

        self.horizon = int(os.environ.get("FORECASTING_HORIZON", "31"))
        self.minimum_forecasting_records = int(os.environ.get("FORECASTING_LAG_DAYS", "45"))
