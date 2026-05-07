import pandas as pd
import numpy as np
import logging
import os
import sys

# Silence Prophet log spam to keep output clean and professional
logging.getLogger("prophet").setLevel(logging.WARNING)
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)

from prophet import Prophet
from src.models.base_model import BaseModel
from src import config

logger = logging.getLogger(__name__)

class ProphetModel(BaseModel):
    """
    Facebook Prophet Model Wrapper.
    Extremely robust to seasonality, holidays, and trend shifts.
    """

    def __init__(self, state_name: str):
        super().__init__(state_name)
        self.model = None

    def fit(self, df: pd.DataFrame) -> "ProphetModel":
        # Prophet expects 'ds' (datetimes) and 'y' (target) columns
        prophet_df = pd.DataFrame({
            "ds": df[config.DATE_COL],
            "y": df[config.SALES_COL]
        })

        logger.info(f"[{self.state_name}] Fitting Facebook Prophet model...")
        
        # Suppress standard output/error redirection for Stan during fit
        # to ensure terminal remains clean
        try:
            self.model = Prophet(
                weekly_seasonality=config.PROPHET_WEEKLY_SEASONALITY,
                yearly_seasonality=config.PROPHET_YEARLY_SEASONALITY,
                daily_seasonality=False
            )
            
            # Add country holidays to Prophet directly
            if config.HOLIDAY_COUNTRY:
                self.model.add_country_holidays(country_name=config.HOLIDAY_COUNTRY)
                
            self.model.fit(prophet_df)
            logger.info(f"[{self.state_name}] Prophet model fitted successfully.")
        except Exception as e:
            logger.error(f"[{self.state_name}] Prophet fitting failed: {e}. Falling back to historical mean.")
            self.model = prophet_df["y"].mean()

        return self

    def predict(self, steps: int, history_df: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise ValueError("Model must be fitted before generating predictions.")

        if isinstance(self.model, float) or isinstance(self.model, np.float64):
            return np.full(steps, self.model)

        try:
            future = self.model.make_future_dataframe(periods=steps, freq="D", include_history=False)
            forecast = self.model.predict(future)
            # Clip negative sales values to 0
            return np.clip(forecast["yhat"].values, a_min=0, a_max=None)
        except Exception as e:
            logger.error(f"[{self.state_name}] Prophet prediction failed: {e}. Falling back to historical mean.")
            state_df = history_df[history_df[config.STATE_COL] == self.state_name]
            mean_val = state_df[config.SALES_COL].mean()
            return np.full(steps, mean_val if not pd.isna(mean_val) else 0.0)
