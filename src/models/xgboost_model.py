import pandas as pd
import numpy as np
import xgboost as xgb
import logging
from src.models.base_model import BaseModel
from src.feature_engineer import FeatureEngineer
from src import config

logger = logging.getLogger(__name__)

class XGBoostModel(BaseModel):
    """
    XGBoost Regression Model using recursive forecasting.
    Predicts the next step, updates lags and rolling features, 
    and recursively forecasts the entire horizon.
    """

    def __init__(self, state_name: str):
        super().__init__(state_name)
        self.model = None
        self.feature_cols = FeatureEngineer.get_feature_cols()

    def fit(self, df: pd.DataFrame) -> "XGBoostModel":
        # Sort by date
        state_df = df.sort_values(config.DATE_COL)
        
        # Extract features and targets
        X = state_df[self.feature_cols]
        y = state_df[config.SALES_COL]

        logger.info(f"[{self.state_name}] Training XGBoost Regressor with {len(self.feature_cols)} features...")
        
        self.model = xgb.XGBRegressor(**config.XGBOOST_PARAMS)
        self.model.fit(X, y)
        
        logger.info(f"[{self.state_name}] XGBoost trained successfully.")
        return self

    def predict(self, steps: int, history_df: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise ValueError("Model must be fitted before generating predictions.")

        # Get latest available history for this state to seed recursive forecasting
        state_history = (
            history_df[history_df[config.STATE_COL] == self.state_name]
            .sort_values(config.DATE_COL)
            .copy()
        )
        
        if state_history.empty:
            raise ValueError(f"No history found for state '{self.state_name}' to seed predictions.")

        predictions = []
        fe = FeatureEngineer()

        # We will make predictions day-by-day recursively
        for step in range(steps):
            # 1. Determine the next forecast date
            last_date = state_history[config.DATE_COL].max()
            next_date = last_date + pd.Timedelta(days=1)
            
            # 2. Append a new row with NaN sales to compute features
            next_row = pd.DataFrame({
                config.DATE_COL: [next_date],
                config.STATE_COL: [self.state_name],
                config.SALES_COL: [np.nan]  # This is the target we want to predict
            })
            
            extended_history = pd.concat([state_history, next_row], ignore_index=True)
            
            # 3. Recalculate features on extended history (lags, rolling stats, dates, holidays)
            extended_history = fe.build_features(extended_history)
            
            # 4. Extract the features for our newly added row (the last row)
            features_to_predict = extended_history.iloc[[-1]][self.feature_cols]
            
            # 5. Predict sales using XGBoost
            pred_sales = self.model.predict(features_to_predict)[0]
            pred_sales = max(0.0, float(pred_sales))  # Clip negative predictions
            
            # 6. Update the Sales column in the last row with our prediction
            state_history = extended_history.copy()
            state_history.iloc[-1, state_history.columns.get_loc(config.SALES_COL)] = pred_sales
            
            predictions.append(pred_sales)

        return np.array(predictions)
