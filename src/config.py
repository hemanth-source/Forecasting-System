import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

# Ensure directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Dataset Column Configuration (easily adjustable based on actual Excel structure)
DATE_COL = "Date"
STATE_COL = "State"
SALES_COL = "Total"

# Forecasting Target Horizon (8 weeks = 56 days)
FORECAST_HORIZON = 56
VALIDATION_HORIZON = 56

# Holiday Settings
HOLIDAY_COUNTRY = "US"  # Can be 'US', 'IN' (India), 'CA', etc.

# Model Parameters
ARIMA_SEASONAL_PERIOD = 7  # Weekly seasonality

PROPHET_WEEKLY_SEASONALITY = True
PROPHET_YEARLY_SEASONALITY = True

XGBOOST_PARAMS = {
    "n_estimators": 200,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
}

LSTM_PARAMS = {
    "sequence_length": 30,  # Look back 30 days
    "hidden_size": 64,
    "num_layers": 2,
    "epochs": 15,
    "batch_size": 32,
    "learning_rate": 0.001,
    "device": "cpu",  # or 'cuda' if GPU is available
}
