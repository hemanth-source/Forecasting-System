import pandas as pd
import numpy as np
from abc import ABC, abstractmethod

class BaseModel(ABC):
    """
    Abstract Base Class defining the standard interface for all forecasting models 
    in the production forecasting system.
    """

    def __init__(self, state_name: str):
        self.state_name = state_name

    @abstractmethod
    def fit(self, df: pd.DataFrame) -> "BaseModel":
        """
        Trains the model on historical data.
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame containing history for this specific state.
        """
        pass

    @abstractmethod
    def predict(self, steps: int, history_df: pd.DataFrame) -> np.ndarray:
        """
        Generates out-of-sample forecasts.
        
        Parameters:
        -----------
        steps : int
            Number of steps (days) to forecast into the future.
        history_df : pd.DataFrame
            Complete historical dataframe (used to extract final features for 
            lag/recursive models like XGBoost and LSTM).
            
        Returns:
        --------
        np.ndarray
            Array of forecasted sales values of length `steps`.
        """
        pass
