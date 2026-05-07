import json
import logging
import pickle
import pandas as pd
from typing import Dict, Any, List, Optional
from fastapi import FastAPI, HTTPException, Query, BackgroundTasks
from pydantic import BaseModel as PydanticBaseModel
from src import config
from src.pipeline import TrainingPipeline

# Set up logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Time Series Sales Forecasting API",
    description="Production-ready REST API for state-wise sales forecasting using SARIMA, Prophet, XGBoost, and PyTorch LSTM.",
    version="1.0.0"
)

# Pydantic schemas for structured JSON responses
class PredictionItem(PydanticBaseModel):
    date: str
    predicted_sales: float

class PredictionResponse(PydanticBaseModel):
    state: str
    model_used: str
    forecast_horizon_days: int
    predictions: List[PredictionItem]

class TrainResponse(PydanticBaseModel):
    status: str
    message: str

def run_training_in_background():
    """Background task to run the training pipeline."""
    try:
        logger.info("Starting background training pipeline...")
        pipeline = TrainingPipeline()
        pipeline.run()
        logger.info("Background training pipeline completed successfully.")
    except Exception as e:
        logger.critical(f"Background training pipeline failed: {e}", exc_info=True)

def load_registry() -> Dict[str, Any]:
    """Loads the model registry from disk."""
    registry_path = config.MODELS_DIR / "model_registry.json"
    if not registry_path.exists():
        return {}
    try:
        with open(registry_path, "r") as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Error loading model registry: {e}")
        return {}

@app.get("/health", tags=["General"])
def health_check():
    """Returns the API health status and loaded model info."""
    registry = load_registry()
    trained_states = list(registry.keys())
    
    return {
        "status": "healthy",
        "service": "Time Series Forecasting API",
        "model_registry_initialized": len(trained_states) > 0,
        "available_states": trained_states
    }

@app.get("/metrics", tags=["Diagnostics"])
def get_metrics():
    """Returns the model comparison and selection metrics for all states."""
    registry = load_registry()
    if not registry:
        raise HTTPException(
            status_code=404,
            detail="No trained models found. Please trigger model training using POST /train first."
        )
    return registry

@app.post("/train", response_model=TrainResponse, tags=["Training"])
def train_models(background_tasks: BackgroundTasks):
    """
    Triggers the end-to-end data ingestion, feature engineering, cross-model comparison,
    model selection, and retraining pipeline asynchronously.
    """
    background_tasks.add_task(run_training_in_background)
    return {
        "status": "accepted",
        "message": "Model training pipeline triggered. This will run in the background. Please check /health or logs for updates."
    }

@app.get("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict_sales(
    state: str = Query(..., description="The state to forecast sales for (e.g., 'Texas', 'California')"),
    steps: int = Query(56, description="Forecast horizon in days (default: 56, i.e., 8 weeks)", ge=1, le=120)
):
    """
    Retrieves the best-performing model for the requested state, performs 
    recursive feature engineering/forecasting, and returns day-by-day sales predictions.
    """
    registry = load_registry()
    
    # Check if the state exists in the registry
    matched_state = None
    for reg_state in registry.keys():
        if reg_state.lower().strip() == state.lower().strip():
            matched_state = reg_state
            break
            
    if not matched_state:
        available_states = list(registry.keys())
        raise HTTPException(
            status_code=404,
            detail=f"State '{state}' is not found in the model registry. "
                   f"Available states are: {available_states}. Please ensure training has run."
        )
        
    state_meta = registry[matched_state]
    model_file_path = state_meta["model_file"]
    history_file_path = state_meta["history_file"]
    best_model_name = state_meta["best_model"]

    # 1. Load the serialized model wrapper
    try:
        with open(model_file_path, "rb") as f:
            model = pickle.load(f)
    except Exception as e:
        logger.error(f"Failed to load model file {model_file_path}: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to load model file for state '{matched_state}'."
        )

    # 2. Load the state history
    try:
        history_df = pd.read_csv(history_file_path)
        history_df[config.DATE_COL] = pd.to_datetime(history_df[config.DATE_COL])
    except Exception as e:
        logger.error(f"Failed to load history file {history_file_path}: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to load historical data for state '{matched_state}'."
        )

    # 3. Generate predictions
    try:
        forecast_array = model.predict(steps=steps, history_df=history_df)
    except Exception as e:
        logger.error(f"Prediction failed for state '{matched_state}' using {best_model_name}: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Error generating predictions: {e}"
        )

    # 4. Construct prediction dates
    last_historical_date = history_df[config.DATE_COL].max()
    forecast_dates = pd.date_range(
        start=last_historical_date + pd.Timedelta(days=1),
        periods=steps,
        freq="D"
    )

    # 5. Format response items
    prediction_items = []
    for date, val in zip(forecast_dates, forecast_array):
        prediction_items.append(
            PredictionItem(
                date=date.strftime("%Y-%m-%d"),
                predicted_sales=round(float(val), 2)
            )
        )

    return PredictionResponse(
        state=matched_state,
        model_used=best_model_name,
        forecast_horizon_days=steps,
        predictions=prediction_items
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api:app", host="127.0.0.1", port=8000, reload=True)
