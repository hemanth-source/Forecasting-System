import pandas as pd
import numpy as np
import logging
from statsmodels.tsa.statespace.sarimax import SARIMAX
from src.models.base_model import BaseModel
from src import config

logger = logging.getLogger(__name__)

class ArimaModel(BaseModel):
    """
    SARIMA Model Wrapper using statsmodels.
    Handles weekly seasonality (period=7) and trend.
    """

    def __init__(self, state_name: str):
        super().__init__(state_name)
        self.model_result = None

    def fit(self, df: pd.DataFrame) -> "ArimaModel":
        # Sort by date and set index
        state_df = df.sort_values(config.DATE_COL).set_index(config.DATE_COL)
        sales_series = state_df[config.SALES_COL].astype(float)

        # Standard ARIMA (1,1,1) with Weekly Seasonal component (1,1,1)_7
        # We use a simple configuration to ensure fast fitting and high stability
        order = (1, 1, 1)
        seasonal_order = (1, 1, 1, config.ARIMA_SEASONAL_PERIOD)

        try:
            logger.info(f"[{self.state_name}] Fitting SARIMA{order}x{seasonal_order}...")
            model = SARIMAX(
                sales_series,
                order=order,
                seasonal_order=seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False
            )
            self.model_result = model.fit(disp=False, maxiter=50)
            logger.info(f"[{self.state_name}] SARIMA model fitted successfully.")
        except Exception as e:
            logger.warning(
                f"[{self.state_name}] SARIMAX fit failed: {e}. "
                f"Retrying with basic ARIMA(1,1,1) without seasonal component..."
            )
            try:
                model = SARIMAX(
                    sales_series,
                    order=(1, 1, 1),
                    enforce_stationarity=False,
                    enforce_invertibility=False
                )
                self.model_result = model.fit(disp=False, maxiter=30)
                logger.info(f"[{self.state_name}] Fallback ARIMA fitted successfully.")
            except Exception as ex:
                logger.error(f"[{self.state_name}] Fallback ARIMA also failed: {ex}. Using mean-forecast fallback.")
                self.model_result = sales_series.mean()  # Save mean as fallback

        return self

    def predict(self, steps: int, history_df: pd.DataFrame) -> np.ndarray:
        if self.model_result is None:
            raise ValueError("Model must be fitted before generating predictions.")

        # If model fitting failed completely and we have a numeric fallback (mean)
        if isinstance(self.model_result, float) or isinstance(self.model_result, np.float64):
            return np.full(steps, self.model_result)

        try:
            forecast_series = self.model_result.forecast(steps=steps)
            # Clip negative sales values to 0
            return np.clip(forecast_series.values, a_min=0, a_max=None)
        except Exception as e:
            logger.error(f"[{self.state_name}] SARIMA prediction failed: {e}. Falling back to historical mean.")
            state_df = history_df[history_df[config.STATE_COL] == self.state_name]
            mean_val = state_df[config.SALES_COL].mean()
            return np.full(steps, mean_val if not pd.isna(mean_val) else 0.0)
