from __future__ import annotations

import pandas as pd
import pandas_datareader.data as web
import holidays


class ForecastingFeatureEngineering:
    """
    Feature engineering for Forecasting.
    - Exposes small utility methods + one orchestration method (feature_engineer)
    """

    def __init__(self):
        pass

    # ---------------------------
    # Utilities 
    # ---------------------------
    def _ensure_datetime(self, df: pd.DataFrame, date_col: str) -> pd.DataFrame:
        out = df.copy()
        out[date_col] = pd.to_datetime(out[date_col], errors="coerce").dt.normalize()
        return out.dropna(subset=[date_col]).copy()

    def _get_years(self, df: pd.DataFrame, date_col: str) -> list[int]:
        return df[date_col].dt.year.unique().tolist()

    # ---------------------------
    # Feature 1: Georgia Holiday
    # ---------------------------
    def add_is_holiday_georgia(self, df: pd.DataFrame, date_col: str = "ProcessDate") -> pd.DataFrame:
        """
        Adds is_holiday flag (Georgia country): weekend OR official holiday.
        """
        out = self._ensure_datetime(df, date_col)
        years = self._get_years(out, date_col)

        georgia_holidays = holidays.Georgia(years=years)
        holiday_dates = pd.to_datetime(list(georgia_holidays.keys()))

        is_weekend = out[date_col].dt.weekday >= 5
        is_official_holiday = out[date_col].isin(holiday_dates)

        out["is_holiday"] = (is_weekend | is_official_holiday).astype(int)
        return out

    # ---------------------------
    # Feature 2: FRED Series
    # ---------------------------
    def add_fred_rate_column_no_api(
        self,
        df: pd.DataFrame,
        series_id: str,
        date_col: str = "ProcessDate",
        start: str | None = None,
        end: str | None = None,
        how: str = "left",
    ) -> pd.DataFrame:
        """
        Fetches FRED series without API key, aligns to daily calendar, ffill, merges into df.
        """
        out = self._ensure_datetime(df, date_col)

        min_dt, max_dt = out[date_col].min(), out[date_col].max()
        obs_start = pd.to_datetime(start) if start else min_dt
        obs_end = pd.to_datetime(end) if end else max_dt

        raw = web.DataReader(series_id, "fred", obs_start, obs_end)
        fred_df = raw.reset_index()

        # Standardize date column name
        if "DATE" in fred_df.columns:
            fred_df = fred_df.rename(columns={"DATE": date_col})
        elif date_col not in fred_df.columns:
            fred_df = fred_df.rename(columns={fred_df.columns[0]: date_col})

        # Identify value column
        value_cols = [c for c in fred_df.columns if c != date_col]
        if len(value_cols) != 1:
            raise ValueError(f"Unexpected FRED columns for {series_id}: {fred_df.columns.tolist()}")

        fred_df = fred_df.rename(columns={value_cols[0]: series_id})
        fred_df[date_col] = pd.to_datetime(fred_df[date_col], errors="coerce").dt.normalize()
        fred_df = fred_df.dropna(subset=[date_col]).copy()

        # Daily calendar + forward fill
        cal = pd.date_range(min_dt, max_dt, freq="D")
        fred_df = (
            fred_df.set_index(date_col)
            .reindex(cal)
            .ffill()
            .reset_index()
            .rename(columns={"index": date_col})
        )

        out = out.merge(fred_df, on=date_col, how=how)

        if series_id in out.columns:
            out[series_id] = out[series_id].ffill()

        return out

    # ---------------------------
    # Orchestrator 
    # ---------------------------
    def feature_engineer(
    self,
    df: pd.DataFrame,
    date_col: str = "ProcessDate",
    add_holiday: bool = True,
    how: str = "left",
    ) -> pd.DataFrame:
        """
            - Adds Georgia is_holiday (optional)
            - Always adds FRED series EFFR using df[date_col].min() .. df[date_col].max()
        """
        out = df.copy()
        out[date_col] = pd.to_datetime(out[date_col], errors="coerce")

        # Optional holiday flag
        if add_holiday:
            out = self.add_is_holiday_georgia(out, date_col=date_col)

        # Always add EFFR for full df date range
        start = out[date_col].min()
        end = out[date_col].max()

        out = self.add_fred_rate_column_no_api(
            out,
            series_id="EFFR",
            date_col=date_col,
            start=start,
            end=end,
            how=how,
        )

        return out
    

forecasting_fe_obj = ForecastingFeatureEngineering()
