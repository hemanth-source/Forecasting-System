import pandas as pd
import numpy as np
import holidays
import logging
from typing import Tuple, List
from src import config

logger = logging.getLogger(__name__)

class FeatureEngineer:
    """
    Handles feature engineering (lags, rolling stats, temporal, holidays)
    grouping by State to prevent cross-state and cross-time data leakage.
    Also handles time-series train/validation splitting.
    """

    def __init__(self, country: str = config.HOLIDAY_COUNTRY):
        self.country = country
        # Load holidays calendar
        try:
            self.holiday_calendar = holidays.country_holidays(self.country)
        except Exception as e:
            logger.warning(f"Could not load holidays for country '{self.country}': {e}. Using empty holiday set.")
            self.holiday_calendar = {}

    def add_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Adds calendar-based and weekend features."""
        df = df.copy()
        
        # Calendar features
        df["day_of_week"] = df[config.DATE_COL].dt.dayofweek
        df["month"] = df[config.DATE_COL].dt.month
        df["year"] = df[config.DATE_COL].dt.year
        df["day_of_month"] = df[config.DATE_COL].dt.day
        df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
        
        # Holiday flag
        df["is_holiday"] = df[config.DATE_COL].apply(
            lambda x: 1 if x in self.holiday_calendar else 0
        )
        
        return df

    def add_lag_and_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculates lags and rolling window statistics grouped by State to prevent leakage.
        Note: Shift of 1 is applied to rolling calculations to ensure that we only use 
        historical sales data for forecasting the current step.
        """
        df = df.copy()
        
        # Sort values properly to ensure shift & rolling are correct
        df = df.sort_values([config.STATE_COL, config.DATE_COL]).reset_index(drop=True)
        
        # 1. Lag Features (t-1, t-7, t-30)
        df["lag_1"] = df.groupby(config.STATE_COL)[config.SALES_COL].shift(1)
        df["lag_7"] = df.groupby(config.STATE_COL)[config.SALES_COL].shift(7)
        df["lag_30"] = df.groupby(config.STATE_COL)[config.SALES_COL].shift(30)
        
        # 2. Rolling Mean Features (shifted by 1 to avoid leakage of today's sales into today's feature)
        df["rolling_mean_7"] = (
            df.groupby(config.STATE_COL)[config.SALES_COL]
            .transform(lambda x: x.shift(1).rolling(window=7, min_periods=1).mean())
        )
        df["rolling_mean_30"] = (
            df.groupby(config.STATE_COL)[config.SALES_COL]
            .transform(lambda x: x.shift(1).rolling(window=30, min_periods=1).mean())
        )
        
        # 3. Rolling Std Features (shifted by 1)
        df["rolling_std_7"] = (
            df.groupby(config.STATE_COL)[config.SALES_COL]
            .transform(lambda x: x.shift(1).rolling(window=7, min_periods=1).std())
        )
        df["rolling_std_30"] = (
            df.groupby(config.STATE_COL)[config.SALES_COL]
            .transform(lambda x: x.shift(1).rolling(window=30, min_periods=1).std())
        )
        
        # Fill any remaining NaNs in rolling/lags with backfill or 0 to keep models stable
        fill_cols = [
            "lag_1", "lag_7", "lag_30", 
            "rolling_mean_7", "rolling_mean_30", 
            "rolling_std_7", "rolling_std_30"
        ]
        for col in fill_cols:
            df[col] = df.groupby(config.STATE_COL)[col].bfill().fillna(0.0)
            
        return df

    def build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Runs the entire feature engineering pipeline."""
        logger.info("Starting feature engineering...")
        df = self.add_temporal_features(df)
        df = self.add_lag_and_rolling_features(df)
        logger.info(f"Feature engineering complete. Columns: {list(df.columns)}")
        return df

    @staticmethod
    def train_test_split(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Splits data using chronological time-series split logic.
        The final `config.VALIDATION_HORIZON` (56 days) for each state is reserved as the validation set.
        """
        train_dfs = []
        val_dfs = []
        
        states = df[config.STATE_COL].unique()
        for state in states:
            state_df = df[df[config.STATE_COL] == state].sort_values(config.DATE_COL)
            
            if len(state_df) <= config.VALIDATION_HORIZON:
                raise ValueError(
                    f"State '{state}' has only {len(state_df)} rows, "
                    f"which is less than or equal to the validation horizon of {config.VALIDATION_HORIZON} days."
                )
                
            train_cutoff = len(state_df) - config.VALIDATION_HORIZON
            
            state_train = state_df.iloc[:train_cutoff]
            state_val = state_df.iloc[train_cutoff:]
            
            train_dfs.append(state_train)
            val_dfs.append(state_val)
            
        train_df = pd.concat(train_dfs, ignore_index=True)
        val_df = pd.concat(val_dfs, ignore_index=True)
        
        logger.info(
            f"Time series split: Train shape = {train_df.shape}, Val shape = {val_df.shape} "
            f"({config.VALIDATION_HORIZON} days per state allocated to Validation)"
        )
        return train_df, val_df

    @staticmethod
    def get_feature_cols() -> List[str]:
        """Returns the list of engineered features used for XGBoost/Deep Learning models."""
        return [
            "day_of_week", "month", "year", "day_of_month", "is_weekend", "is_holiday",
            "lag_1", "lag_7", "lag_30",
            "rolling_mean_7", "rolling_mean_30",
            "rolling_std_7", "rolling_std_30"
        ]
