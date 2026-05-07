# End-to-End Sales Forecasting System with REST API

A production-ready, modular, and enterprise-grade machine learning forecasting service built to predict the next **8 weeks (56 days) of sales per state** using historical sales data. 

The system implements rigorous feature engineering, time-series split logic (to avoid look-ahead bias), trains and evaluates four powerful models (**SARIMA**, **Facebook Prophet**, **XGBoost**, and **PyTorch LSTM**), selects the best-performing model individually for each state, and exposes forecasts via a high-performance **FastAPI** REST interface.

---

##  System Architecture

```mermaid
graph TD
    A[Excel/CSV Dataset] --> B[Data Processor]
    B -->|Impute & Reindex| C[Feature Engineer]
    C -->|Lags, Rolling, Dates, Holidays| D[Train / Validation Split]
    
    subgraph "Model Training & Selection Pipeline"
        D -->|State Train Data| E1[SARIMA Model]
        D -->|State Train Data| E2[Prophet Model]
        D -->|State Train Data| E3[XGBoost Model]
        D -->|State Train Data| E4[LSTM Deep Learning]
        E1 --> F[Model Evaluator]
        E2 --> F
        E3 --> F
        E4 --> F
        F -->|Select Best per State| G[Model Registry / Saved Artifacts]
    end
    
    subgraph "FastAPI REST Service"
        H[/predict Endpoint] -->|Fetch Best Model| G
        I[/metrics Endpoint] -->|Fetch Evaluation Results| G
        J[/train Endpoint] -->|Trigger Background Retraining| B
    end
```

---

##  Directory Structure

```text
forecasting-system/
│
├── data/                           # Put your historical Excel sheet here (.xlsx or .xls)
│
├── models/                         # Trained models, historical seeds, and comparison registry
│   ├── model_registry.json         # Stores accuracy metrics and models mapping per state
│   └── *.pkl, *.csv                # Serialized best models and inference seeds
│
├── src/                            # Core Forecasting Package
│   ├── __init__.py
│   ├── config.py                   # Global configurations, column definitions, and hyperparameters
│   ├── data_processor.py           # Reindexing, date sequence alignment, linear interpolation
│   ├── feature_engineer.py         # State-grouped lags, rolling averages, holiday flags
│   ├── pipeline.py                 # Cross-model training, evaluation (RMSE/MAE/MAPE), model selection
│   ├── api.py                      # FastAPI routes and async training triggers
│   │
│   └── models/                     # Custom wrapper modules implementing BaseModel
│       ├── __init__.py
│       ├── base_model.py           # Unified model abstraction interface
│       ├── arima_model.py          # SARIMA (weekly seasonality, trend)
│       ├── prophet_model.py        # Facebook Prophet (robust to holiday/seasonality shifts)
│       ├── xgboost_model.py        # XGBoost (recursive multi-step forecasting)
│       └── lstm_model.py           # PyTorch LSTM (deep sequence prediction)
│
├── requirements.txt                # System dependencies
├── run.py                          # Unified CLI entrypoint
└── README.md                       # Comprehensive system guide
```

---

##  Feature Engineering & Validation Details

### 1. State-Aware Feature Extraction
To prevent **data leakage**, all lag and rolling calculations are computed **grouped by state**:
* **Lags**: `t-1`, `t-7`, `t-30` days.
* **Rolling Statistics**: Rolling mean and rolling standard deviation over `7-day` and `30-day` windows, shifted by `1` day to ensure the target variable is never leaked into the input features.
* **Temporal Attributes**: Extracts `day_of_week`, `month`, `year`, `day_of_month`, and `is_weekend`.
* **Holiday Flag**: Maps local country holidays using the `holidays` python package.

### 2. Leakage-Free Time Series Split
The dataset is split chronologically per state:
* **Validation Set**: The final **56 days (8 weeks)** of history.
* **Training Set**: All prior history.
No look-ahead bias is introduced. Models are evaluated strictly out-of-sample.

---

##  Step-by-Step Setup and Execution

### 1. Install Dependencies
Ensure you have Python 3.8+ installed, then run:
```bash
pip install -r requirements.txt
```

### 2. Ingest Your Dataset
Place your Excel file inside the `data/` folder.
* The system automatically scans the folder and picks up `.xlsx` or `.xls` files.
* Ensure your file has columns matching (case-insensitive): **`Date`**, **`State`**, and **`Total`**. (If your columns are named differently, you can easily adjust them in [src/config.py](file:///c:/Users/Hemanth/Documents/forecasting-system/src/config.py)).

### 3. Run the Training Pipeline
To run the end-to-end preprocessing, feature engineering, cross-model training, and selection:
```bash
python run.py train
```
* The pipeline will print live updates for each model (SARIMA, Prophet, XGBoost, LSTM) on every state.
* The winning model (lowest RMSE) is automatically retrained on the full dataset and saved inside `models/`.
* A comparative breakdown is written to `models/model_registry.json`.

### 4. Launch the REST API
Start the FastAPI server:
```bash
python run.py api
```
The server will start locally at `http://127.0.0.1:8000`.

---

##  REST API Reference

Once the API is running, visit `http://127.0.0.1:8000/docs` to access the interactive **Swagger UI**.

### 1. Health Status (`GET /health`)
Verifies service status, loaded models, and supported states.
* **Endpoint**: `/health`
* **Response**:
  ```json
  {
    "status": "healthy",
    "service": "Time Series Forecasting API",
    "model_registry_initialized": true,
    "available_states": ["Texas", "California", "New York"]
  }
  ```

### 2. Get Forecasting Metrics (`GET /metrics`)
Returns validation accuracies (RMSE, MAE, MAPE) for all trained algorithms.
* **Endpoint**: `/metrics`

### 3. Trigger Retraining (`POST /train`)
Asynchronously triggers the end-to-end training pipeline in the background so the HTTP response is instantaneous and never times out.
* **Endpoint**: `/train`

### 4. Fetch Sales Forecast (`GET /predict`)
Generates 8-week predictions for a state using its best model.
* **Endpoint**: `/predict?state=Texas&steps=56`
* **Response**:
  ```json
  {
    "state": "Texas",
    "model_used": "XGBoost",
    "forecast_horizon_days": 56,
    "predictions": [
      { "date": "2026-05-07", "predicted_sales": 1240.50 },
      { "date": "2026-05-08", "predicted_sales": 1310.20 }
    ]
  }
  ```
