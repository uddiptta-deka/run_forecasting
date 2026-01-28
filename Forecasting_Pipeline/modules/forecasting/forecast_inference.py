"""
Users.siriusconsultant05.Pipeline.modules.forecasting.forecast
Forecasting inference wrapper around a saved MLForecast model.

Key features:
- Loads MLForecast model from disk
- Optionally updates model with new_data
- Builds future exogenous X_df for horizon:
    ['unique_id', 'ds', 'is_holiday', 'EFFR']
  where:
    - is_holiday is Georgia weekend/official holiday
    - EFFR is fetched from FRED up to latest available date and forward-filled into future
"""

from __future__ import annotations

import os
import pandas as pd
import pandas_datareader.data as web
import holidays
from mlforecast import MLForecast
import numpy as np
import logging

logger = logging.getLogger(__name__)

class ForecastingInference:
    def __init__(self, model_path):
        self.model: MLForecast | None = None
        self.model_path: str | None = model_path

    def load_model(self) -> None:
        """
        Load the MLForecast model at the model_path.
        """
        self.model = MLForecast.load(self.model_path)

    def build_future_exog_df(
    self,
    horizon: int,
    max_date: pd.Timestamp,
) -> pd.DataFrame:
        """
        Build future exogenous features (date-level only).

        Output columns:
            ['ds', 'is_holiday', 'EFFR']
        """

        if horizon <= 0:
            raise ValueError("horizon must be > 0")

        max_date = pd.to_datetime(max_date).normalize()

        # ---------------------------
        # 1) Future calendar (DATE ONLY)
        # ---------------------------
        future_cal = pd.DataFrame({
            "ds": pd.date_range(
                start=max_date + pd.Timedelta(days=1),
                periods=horizon,
                freq="D",   # safe here; MLForecast grid already fixed
            )
        })

        future_cal["ds"] = future_cal["ds"].dt.normalize()

        # ---------------------------
        # 2) Georgia holiday flag
        # ---------------------------
        years = future_cal["ds"].dt.year.unique().tolist()
        ga_holidays = holidays.Georgia(years=years)
        holiday_dates = pd.to_datetime(list(ga_holidays.keys()))

        future_cal["is_holiday"] = (
            (future_cal["ds"].dt.weekday >= 5) |
            (future_cal["ds"].isin(holiday_dates))
        ).astype(int)

        # ---------------------------
        # 3) Fetch EFFR (past year)
        # ---------------------------
        obs_start = max_date - pd.Timedelta(days=365)
        obs_end   = max_date

        fred_raw = web.DataReader("EFFR", "fred", obs_start, obs_end)

        fred_raw = (
            fred_raw
            .reset_index()
            .rename(columns={"DATE": "ds"})
        )

        fred_raw["ds"] = pd.to_datetime(fred_raw["ds"]).dt.normalize()
        fred_raw = fred_raw.sort_values("ds")

        # ---------------------------
        # 4) Merge + forward fill
        # ---------------------------
        future_cal = future_cal.merge(
            fred_raw[["ds", "EFFR"]],
            on="ds",
            how="left"
        )

        future_cal["EFFR"] = future_cal["EFFR"].ffill()

        # ---------------------------
        # 5) Fallback: seed last known rate
        # ---------------------------
        if future_cal["EFFR"].isna().all():
            if fred_raw["EFFR"].notna().any():
                future_cal["EFFR"] = fred_raw["EFFR"].iloc[-1]
            else:
                raise ValueError("EFFR unavailable; cannot seed future values.")

        return future_cal[["ds", "is_holiday", "EFFR"]]



    def forecast(self, horizon: int, new_data: pd.DataFrame | None = None) -> pd.DataFrame:  
  
        if self.model is None:  
            raise ValueError("Model is not loaded.")  
        if horizon <= 0:  
            raise ValueError("horizon must be > 0")  
        if new_data is None or new_data.empty:  
            raise ValueError("new_data must be provided")  
  
        # ---------------------------  
        # 0) Normalize new_data  
        # ---------------------------  
        new_data = new_data.copy()  
        new_data["ds"] = pd.to_datetime(new_data["ds"])  
        new_data["unique_id"] = new_data["unique_id"].astype(str)

        
          
  
        model_ids = set(self.model.ts.uids)  
        # new_data = new_data[new_data["unique_id"].isin(model_ids)]  
  
        last_context_date = new_data["ds"].max()  
        active_ids = new_data["unique_id"].unique()  


        # Prints to check unseen data  
        # print(f"Training IDs (count: {len(model_ids)}): {sorted(list(model_ids))[:10]}")  
        # print(f"Active IDs in new_data (count: {len(active_ids)}): {sorted(list(active_ids))[:10]}")  
        
        # Identify unseen/new series  
        unseen_ids = set(active_ids) - model_ids  
        if unseen_ids:
            logger.warning( "UNSEEN/NEW SERIES detected. Sample (first 10): %s", sorted(unseen_ids)[:10] )
        else:
            logger.info("No new series detected – all IDs were seen during training")
  
        # ---------------------------  
        # 1) Build future grid from NEW context (not training data)  
        # ---------------------------  
        future_dates = pd.date_range(  
            start=last_context_date + pd.Timedelta(days=1),  
            periods=horizon,  
            freq="D"  
        )  
          
        future_df = pd.DataFrame({  
            'unique_id': np.repeat(active_ids, horizon),  
            'ds': np.tile(future_dates, len(active_ids))  
        })  
  
        # ---------------------------  
        # 2) Build exogenous features ONLY for future dates  
        # ---------------------------  
        exog_df = self.build_future_exog_df(  
            horizon=horizon,  
            max_date=last_context_date  
        )  
  
        # ---------------------------  
        # 3) Merge exogenous features  
        # ---------------------------  
        X_df = future_df.merge(exog_df, on="ds", how="left")  
  
        # ---------------------------  
        # 4) Attach StabilityTier (dynamic)  
        # ---------------------------  
        # print(new_data)
        tier_map = (  
            new_data[["unique_id", "StabilityTier"]]  
            # .sort_values("ds")  
            .drop_duplicates("unique_id", keep="last")  
        )  
  
        X_df = X_df.merge(tier_map, on="unique_id", how="inner")  
  
        # ---------------------------  
        # 5) Final validations (MANDATORY)  
        # ---------------------------  
        assert set(X_df["unique_id"]) == set(active_ids)  
        assert not X_df.duplicated(["unique_id", "ds"]).any()  
        assert X_df.groupby("unique_id")["ds"].nunique().min() == horizon  
        assert X_df["ds"].min() > last_context_date  
        assert X_df[["is_holiday", "EFFR", "StabilityTier"]].notna().all().all()  
  
        # ---------------------------  
        # 6) Predict with active series restriction  
        # --------------------------- 
        # print("new_data columns: ", new_data.columns)
        # print("X_df columns: ", X_df.columns)
        # print("Training features:", self.model.ts.features_order_)  
        new_order = ["unique_id", "ds", "y", 'StabilityTier', 'EFFR', 'is_holiday']
        X_df = X_df[["unique_id", "ds", 'StabilityTier', 'EFFR', 'is_holiday']]
        new_data = new_data[new_order]

        # print(X_df.isnull().sum())
        # print(new_data.isnull().sum())
        # print(self.model.ts.check_nan_features(new_df=new_data, X_df=X_df))

        MIN_HISTORY = 45
        history_counts = (
    new_data
    .groupby("unique_id")["ds"]
    .nunique()
    )

        short_ids = history_counts[history_counts < MIN_HISTORY].index
        # print(f"Series with insufficient history: {len(short_ids)}")
        # print(X_df.isnull().sum())
        # print(new_data[new_data["unique_id"]==short_ids[0]])

        logger.info(
            "Predicting for %d accounts (%d new, %d existing)",
            len(active_ids),
            len(unseen_ids),
            len(active_ids) - len(unseen_ids)
        )

        forecasts = self.model.predict(  
            h=horizon,  
            new_df=new_data,  
            X_df=X_df,  
            # ids=list(active_ids)  # Restrict to active series only  
        )  
  
        return forecasts