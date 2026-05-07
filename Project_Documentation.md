# Project Documentation: Time Series Forecasting System

## 1. Project Overview
The goal of this assignment was to build an end-to-end forecasting system to predict the next 8 weeks (56 days) of sales for different states using historical data. The solution needed to handle missing data, account for seasonality and trends, automatically test and select the best model, and serve the final predictions through a backend API.

## 2. Data Cleaning and Preprocessing
While analyzing the dataset, I noticed that the dates were not consistently spaced and had missing days. To fix this:
- **Daily Reindexing:** I grouped the data by state and expanded the timeline to a continuous daily frequency. This ensured there were no missing dates in the sequence.
- **Handling Missing Values:** For the newly created blank dates, I used linear interpolation to estimate the missing sales figures. This created a clean, continuous time series for every state.

## 3. Feature Engineering
Feature engineering is critical for time-series forecasting, especially for machine learning models like XGBoost and LSTM. To prevent data leakage (where future data accidentally trains the model), I calculated all features strictly on a state-by-state basis.
- **Lag Features:** I created historical lag variables (previous 1 day, 7 days, and 30 days) to capture recent sales behavior.
- **Rolling Statistics:** I calculated rolling averages and standard deviations over 7-day and 30-day windows. Importantly, I shifted these windows by 1 day so that the current day's actual sales were not accidentally included in the feature set.
- **Calendar Features:** I extracted the day of the week, month, year, and a weekend indicator.
- **Holidays:** I mapped national holidays to the timeline, creating a binary flag for whether a specific date was a holiday.

## 4. Modeling Strategy
Instead of forcing a single model on all states, I designed the system to test multiple algorithms and pick the best one for each specific state. I evaluated four distinct approaches:
1. **SARIMA:** A traditional statistical model well-suited for capturing weekly seasonality and linear trends.
2. **Facebook Prophet:** Good at handling structural shifts and holiday impacts.
3. **XGBoost:** A machine learning model. To forecast 56 days out, I wrote a recursive forecasting loop: the model predicts day 1, feeds that prediction back into the dataset to recalculate the lags and rolling averages, and then predicts day 2, repeating this 56 times.
4. **LSTM (PyTorch):** A deep learning sequence model. I scaled the inputs and built 30-day look-back sequences to train a neural network, also using the recursive forecasting method for the output.

## 5. Model Evaluation and Selection
To evaluate the models accurately, I used chronological splitting. For every state, I held out the final 56 days of the historical data as a validation set. 
- The models were trained on the older data and asked to predict those 56 days.
- I calculated the Root Mean Squared Error (RMSE), Mean Absolute Error (MAE), and Mean Absolute Percentage Error (MAPE) for each model.
- The system automatically selects the model with the lowest RMSE for that specific state.
- Finally, the winning model is retrained on the entire dataset (including the validation period) to capture the most recent trends before saving it.

## 6. REST API Setup
I used FastAPI to wrap the forecasting pipeline into a backend service. 
- **`/train`:** Triggers the data pipeline, model training, and selection process in the background.
- **`/predict`:** Accepts a state name as an input, loads the saved winning model for that state, calculates the recursive features based on the most recent history, and returns the 8-week forecast in a JSON format.
- **`/metrics`:** Returns the performance comparison of all models across all states.
