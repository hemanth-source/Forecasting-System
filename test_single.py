import logging
import sys
import numpy as np
import pandas as pd
from src import config
from src.data_processor import DataProcessor
from src.feature_engineer import FeatureEngineer
from src.models.arima_model import ArimaModel
from src.models.prophet_model import ProphetModel
from src.models.xgboost_model import XGBoostModel
from src.models.lstm_model import LSTMModel
from src.pipeline import calculate_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("TestSingleState")

def main():
    logger.info("Starting single state training test...")
    
    # 1. Load and preprocess
    processor = DataProcessor()
    raw_df = processor.load_raw_data()
    cleaned_df = processor.preprocess(raw_df)
    
    # 2. Feature engineering
    fe = FeatureEngineer()
    engineered_df = fe.build_features(cleaned_df)
    
    # Slice only Alabama
    state = "Alabama"
    logger.info(f"Slicing data for state: {state}")
    state_df = engineered_df[engineered_df[config.STATE_COL] == state].copy()
    
    # Time series split (last 56 days for validation)
    train_cutoff = len(state_df) - config.VALIDATION_HORIZON
    state_train = state_df.iloc[:train_cutoff]
    state_val = state_df.iloc[train_cutoff:]
    actual_sales = state_val[config.SALES_COL].values
    
    models = {
        "SARIMA": ArimaModel(state),
        "Prophet": ProphetModel(state),
        "XGBoost": XGBoostModel(state),
        "LSTM": LSTMModel(state)
    }
    
    # Let's adjust epochs for LSTM to make it super fast for test
    config.LSTM_PARAMS["epochs"] = 1
    
    for name, model in models.items():
        logger.info(f"\n--- Testing {name} ---")
        try:
            model.fit(state_train)
            preds = model.predict(steps=config.VALIDATION_HORIZON, history_df=state_train)
            metrics = calculate_metrics(actual_sales, preds)
            logger.info(f"{name} validation metrics: {metrics}")
            logger.info(f"First 5 predictions: {preds[:5]}")
        except Exception as e:
            logger.error(f"{name} failed: {e}", exc_info=True)
            
    logger.info("\nSingle state training test complete!")

if __name__ == "__main__":
    main()
