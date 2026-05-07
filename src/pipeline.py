import os
import pickle
import json
import logging
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple
from src import config
from src.data_processor import DataProcessor
from src.feature_engineer import FeatureEngineer
from src.models.arima_model import ArimaModel
from src.models.prophet_model import ProphetModel
from src.models.xgboost_model import XGBoostModel
from src.models.lstm_model import LSTMModel

logger = logging.getLogger(__name__)

def calculate_metrics(actual: np.ndarray, predicted: np.ndarray) -> Dict[str, float]:
    """Calculates RMSE, MAE, and MAPE between actual and predicted arrays."""
    # Ensure no NaN values
    mask = ~np.isnan(actual) & ~np.isnan(predicted)
    act = actual[mask]
    pred = predicted[mask]

    if len(act) == 0:
        return {"rmse": 0.0, "mae": 0.0, "mape": 0.0}

    rmse = float(np.sqrt(np.mean((act - pred) ** 2)))
    mae = float(np.mean(np.abs(act - pred)))
    
    # Safe MAPE calculation to avoid division by zero
    epsilon = 1.0  # to prevent division by absolute zero sales
    mape = float(np.mean(np.abs((act - pred) / (act + epsilon))) * 100)

    return {"rmse": round(rmse, 4), "mae": round(mae, 4), "mape": round(mape, 4)}

class TrainingPipeline:
    """
    Orchestrates the entire forecasting pipeline: data ingestion, preprocessing,
    feature engineering, model training, evaluation, selection of the best model, 
    retraining on full history, and registering the model.
    """

    def __init__(self, data_path: Optional[str] = None):
        self.data_processor = DataProcessor(data_path)
        self.feature_engineer = FeatureEngineer()
        self.registry_path = config.MODELS_DIR / "model_registry.json"

    def run(self) -> Dict[str, Any]:
        logger.info("Initializing end-to-end model training pipeline...")
        
        # 1. Load raw data and preprocess
        raw_df = self.data_processor.load_raw_data()
        cleaned_df = self.data_processor.preprocess(raw_df)

        # 2. Build features
        engineered_df = self.feature_engineer.build_features(cleaned_df)

        # 3. Chronological Train / Validation Split
        train_df, val_df = self.feature_engineer.train_test_split(engineered_df)

        # Registry to save best model metadata
        registry = {}
        if self.registry_path.exists():
            try:
                with open(self.registry_path, "r") as f:
                    registry = json.load(f)
            except Exception as e:
                logger.warning(f"Failed to load existing registry: {e}. Starting fresh.")

        states = engineered_df[config.STATE_COL].unique()
        logger.info(f"States to model: {list(states)}")

        for state in states:
            logger.info(f"\n==================== PROCESSING STATE: {state} ====================")
            
            # Slice state data
            state_train = train_df[train_df[config.STATE_COL] == state].copy()
            state_val = val_df[val_df[config.STATE_COL] == state].copy()
            
            actual_sales = state_val[config.SALES_COL].values
            
            # Initialize models
            models_to_test = {
                "SARIMA": ArimaModel(state),
                "Prophet": ProphetModel(state),
                "XGBoost": XGBoostModel(state),
                "LSTM": LSTMModel(state)
            }
            
            state_metrics = {}
            predictions = {}
            
            # Train and evaluate each model on train/val sets
            for name, model in models_to_test.items():
                try:
                    logger.info(f"--- Training {name} for {state} ---")
                    model.fit(state_train)
                    
                    logger.info(f"--- Forecasting with {name} for validation ---")
                    preds = model.predict(steps=config.VALIDATION_HORIZON, history_df=state_train)
                    predictions[name] = preds
                    
                    metrics = calculate_metrics(actual_sales, preds)
                    state_metrics[name] = metrics
                    logger.info(f"[{state}] {name} Validation Metrics: {metrics}")
                except Exception as e:
                    logger.error(f"Failed to run model '{name}' for state '{state}': {e}", exc_info=True)
                    state_metrics[name] = {"rmse": float("inf"), "mae": float("inf"), "mape": float("inf")}

            if not state_metrics:
                logger.error(f"All models failed for state '{state}'. Skipping state.")
                continue

            # Select the best model based on RMSE
            best_model_name = min(state_metrics, key=lambda k: state_metrics[k]["rmse"])
            best_metrics = state_metrics[best_model_name]
            
            logger.info(f"\n[{state}] >>> WINNING MODEL: {best_model_name} (RMSE: {best_metrics['rmse']}) <<<")
            
            # 4. Retrain the winning model on the FULL state history (Train + Val)
            logger.info(f"[{state}] Retraining {best_model_name} on complete historical dataset...")
            full_state_data = engineered_df[engineered_df[config.STATE_COL] == state].copy()
            
            winning_model = models_to_test[best_model_name]
            winning_model.fit(full_state_data)
            
            # 5. Serialize winning model to disk
            model_filename = f"model_{state.lower().replace(' ', '_')}.pkl"
            model_save_path = config.MODELS_DIR / model_filename
            
            logger.info(f"[{state}] Saving model to {model_save_path}...")
            with open(model_save_path, "wb") as f:
                pickle.dump(winning_model, f)

            # 6. Save historical state sales data so that recursive predictors can fetch it at inference time
            history_filename = f"history_{state.lower().replace(' ', '_')}.csv"
            history_save_path = config.MODELS_DIR / history_filename
            full_state_data.to_csv(history_save_path, index=False)
            
            # Update registry
            registry[state] = {
                "best_model": best_model_name,
                "model_file": str(model_save_path.resolve()),
                "history_file": str(history_save_path.resolve()),
                "metrics": best_metrics,
                "all_models_metrics": state_metrics
            }

        # Write final registry to disk
        with open(self.registry_path, "w") as f:
            json.dump(registry, f, indent=4)
            
        logger.info(f"\nPipeline execution finished. Model registry written to {self.registry_path}")
        return registry

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    
    pipeline = TrainingPipeline()
    try:
        pipeline.run()
    except Exception as err:
        logger.critical(f"Pipeline run failed: {err}", exc_info=True)
        sys.exit(1)
