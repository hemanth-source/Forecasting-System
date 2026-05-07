import pandas as pd
import numpy as np
import logging
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
from src.models.base_model import BaseModel
from src.feature_engineer import FeatureEngineer
from src import config

logger = logging.getLogger(__name__)

# Define PyTorch LSTM Network Architecture
class PyTorchLSTM(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int):
        super(PyTorchLSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        # Get predictions from the last time step
        out = self.fc(out[:, -1, :])
        return out

class LSTMModel(BaseModel):
    """
    LSTM Deep Learning Model wrapper using PyTorch.
    Standardizes inputs, creates time-series sequence datasets, 
    and recursively forecasts the 8-week horizon.
    """

    def __init__(self, state_name: str):
        super().__init__(state_name)
        self.feature_cols = FeatureEngineer.get_feature_cols()
        self.model = None
        self.feature_scaler = StandardScaler()
        self.target_scaler = StandardScaler()
        self.seq_len = config.LSTM_PARAMS["sequence_length"]
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() and config.LSTM_PARAMS["device"] == "cuda" else "cpu"
        )

    def _create_sequences(self, X_scaled: np.ndarray, y_scaled: np.ndarray):
        """Creates sequences of length `seq_len` for training the LSTM."""
        X_seq, y_seq = [], []
        for i in range(len(X_scaled) - self.seq_len):
            X_seq.append(X_scaled[i : i + self.seq_len])
            y_seq.append(y_scaled[i + self.seq_len])
        return np.array(X_seq), np.array(y_seq)

    def fit(self, df: pd.DataFrame) -> "LSTMModel":
        state_df = df.sort_values(config.DATE_COL).reset_index(drop=True)
        
        X = state_df[self.feature_cols].values
        y = state_df[config.SALES_COL].values.reshape(-1, 1)

        # Scale features and targets
        X_scaled = self.feature_scaler.fit_transform(X)
        y_scaled = self.target_scaler.fit_transform(y)

        # Check if we have enough data to create at least one sequence
        if len(state_df) <= self.seq_len:
            logger.warning(
                f"[{self.state_name}] Not enough data ({len(state_df)} rows) "
                f"for LSTM sequence length ({self.seq_len}). Falling back to simple linear scale."
            )
            # Use mean fallback model instead of LSTM
            self.model = y.mean()
            return self

        X_seq, y_seq = self._create_sequences(X_scaled, y_scaled)
        
        # Convert to PyTorch Tensors
        X_tensor = torch.tensor(X_seq, dtype=torch.float32).to(self.device)
        y_tensor = torch.tensor(y_seq, dtype=torch.float32).to(self.device)

        # Initialize network
        self.model = PyTorchLSTM(
            input_dim=len(self.feature_cols),
            hidden_dim=config.LSTM_PARAMS["hidden_size"],
            num_layers=config.LSTM_PARAMS["num_layers"]
        ).to(self.device)

        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=config.LSTM_PARAMS["learning_rate"])

        # Train model
        logger.info(f"[{self.state_name}] Training LSTM Network on {self.device}...")
        self.model.train()
        
        epochs = config.LSTM_PARAMS["epochs"]
        batch_size = config.LSTM_PARAMS["batch_size"]
        
        for epoch in range(epochs):
            permutation = torch.randperm(X_tensor.size(0))
            epoch_loss = 0.0
            
            for i in range(0, X_tensor.size(0), batch_size):
                indices = permutation[i : i + batch_size]
                batch_x, batch_y = X_tensor[indices], y_tensor[indices]

                optimizer.zero_grad()
                outputs = self.model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item() * len(indices)
                
            avg_loss = epoch_loss / len(X_tensor)
            if (epoch + 1) % 5 == 0 or epoch == 0:
                logger.info(f"[{self.state_name}] Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}")

        logger.info(f"[{self.state_name}] LSTM model training complete.")
        return self

    def predict(self, steps: int, history_df: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise ValueError("Model must be fitted before generating predictions.")

        # Fallback if training was short-circuited due to data size
        if isinstance(self.model, float) or isinstance(self.model, np.float64):
            return np.full(steps, self.model)

        self.model.eval()
        
        # Prepare historical data for scaling
        state_history = (
            history_df[history_df[config.STATE_COL] == self.state_name]
            .sort_values(config.DATE_COL)
            .copy()
        )
        
        predictions = []
        fe = FeatureEngineer()

        # Recursive daily forecasting loop
        for step in range(steps):
            # 1. Add next date
            last_date = state_history[config.DATE_COL].max()
            next_date = last_date + pd.Timedelta(days=1)
            
            next_row = pd.DataFrame({
                config.DATE_COL: [next_date],
                config.STATE_COL: [self.state_name],
                config.SALES_COL: [np.nan]
            })
            
            extended_history = pd.concat([state_history, next_row], ignore_index=True)
            extended_history = fe.build_features(extended_history)

            # 2. Extract and scale the final `seq_len` steps of features
            recent_rows = extended_history.tail(self.seq_len)
            X_recent = recent_rows[self.feature_cols].values
            
            X_recent_scaled = self.feature_scaler.transform(X_recent)
            
            # 3. Predict the next day's scaled sales using LSTM
            X_tensor = torch.tensor([X_recent_scaled], dtype=torch.float32).to(self.device)
            with torch.no_grad():
                pred_scaled = self.model(X_tensor).cpu().numpy()[0]
                
            # 4. Inverse scale target back to actual sales
            pred_actual = self.target_scaler.inverse_transform([pred_scaled])[0][0]
            pred_actual = max(0.0, float(pred_actual))  # Clip negative predictions
            
            # 5. Append prediction back into state history for the next iteration
            state_history = extended_history.copy()
            state_history.iloc[-1, state_history.columns.get_loc(config.SALES_COL)] = pred_actual
            
            predictions.append(pred_actual)

        return np.array(predictions)
