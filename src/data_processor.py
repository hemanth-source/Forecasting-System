import pandas as pd
# pyrefly: ignore [missing-import]
import numpy as np
import logging
from pathlib import Path
from typing import Optional, Tuple
from src import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

class DataProcessor:
    """
    Handles data ingestion, date reindexing to daily frequency per state, 
    and missing value imputation for the forecasting system.
    """

    def __init__(self, data_path: Optional[str] = None):
        self.data_path = data_path or self._find_dataset()

    def _find_dataset(self) -> str:
        """Looks for an Excel or CSV file inside the data directory."""
        if not config.DATA_DIR.exists():
            config.DATA_DIR.mkdir(parents=True, exist_ok=True)
            
        files = list(config.DATA_DIR.glob("*.xlsx")) + list(config.DATA_DIR.glob("*.xls")) + list(config.DATA_DIR.glob("*.csv"))
        if not files:
            logger.warning(f"No files found in {config.DATA_DIR}. Please place your dataset there.")
            return ""
        
        # Return the first found file
        logger.info(f"Automatically selected dataset: {files[0]}")
        return str(files[0])

    def load_raw_data(self) -> pd.DataFrame:
        """Loads dataset from the specified file path."""
        if not self.data_path or not Path(self.data_path).exists():
            raise FileNotFoundError(
                f"No dataset file available. Please upload your Excel or CSV file to: {config.DATA_DIR}"
            )

        logger.info(f"Loading data from {self.data_path}")
        ext = Path(self.data_path).suffix.lower()
        
        if ext in [".xlsx", ".xls"]:
            df = pd.read_excel(self.data_path)
        elif ext == ".csv":
            df = pd.read_csv(self.data_path)
        else:
            raise ValueError(f"Unsupported file format: {ext}. Please use Excel (.xlsx, .xls) or CSV.")

        # Clean column names
        df.columns = [col.strip() for col in df.columns]
        
        # Validate required columns (case-insensitive search if exact matches aren't found)
        col_mapping = {}
        for config_col, config_val in [
            ("Date", config.DATE_COL),
            ("State", config.STATE_COL),
            ("Total", config.SALES_COL),
        ]:
            found_col = None
            for col in df.columns:
                if col.lower() == config_val.lower():
                    found_col = col
                    break
            if not found_col:
                raise ValueError(
                    f"Required column '{config_val}' (case-insensitive) not found. "
                    f"Available columns are: {list(df.columns)}"
                )
            col_mapping[found_col] = config_val

        # Rename columns to standard ones defined in config
        df = df.rename(columns=col_mapping)
        
        # Parse Dates
        df[config.DATE_COL] = pd.to_datetime(df[config.DATE_COL])
        
        # Ensure Sales is numeric
        df[config.SALES_COL] = pd.to_numeric(df[config.SALES_COL], errors="coerce")
        
        logger.info(f"Raw data loaded successfully. Shape: {df.shape}")
        return df

    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handles missing dates and missing values by reindexing to a daily frequency 
        and performing linear interpolation per state.
        """
        processed_dfs = []
        states = df[config.STATE_COL].dropna().unique()
        
        logger.info(f"Preprocessing data for {len(states)} states: {list(states)}")

        for state in states:
            state_df = df[df[config.STATE_COL] == state].copy()
            
            # Drop duplicates by date
            state_df = state_df.drop_duplicates(subset=[config.DATE_COL])
            
            # Set Date as index
            state_df = state_df.set_index(config.DATE_COL).sort_index()
            
            # Create a complete daily date range for this state to handle missing dates
            min_date = state_df.index.min()
            max_date = state_df.index.max()
            complete_date_range = pd.date_range(start=min_date, end=max_date, freq="D")
            
            # Reindex to insert missing dates as NaNs
            state_df = state_df.reindex(complete_date_range)
            state_df.index.name = config.DATE_COL
            
            # Set State column for newly added rows
            state_df[config.STATE_COL] = state
            
            # Handle missing values in Sales via linear interpolation
            num_nans_before = state_df[config.SALES_COL].isna().sum()
            if num_nans_before > 0:
                # Interpolate and fill remaining NaNs with forward-fill or 0
                state_df[config.SALES_COL] = state_df[config.SALES_COL].interpolate(method="linear")
                state_df[config.SALES_COL] = state_df[config.SALES_COL].ffill().bfill().fillna(0.0)
                logger.info(f"State '{state}': Imputed {num_nans_before} missing sales values.")
                
            processed_dfs.append(state_df.reset_index())

        # Concatenate back into a single dataframe
        final_df = pd.concat(processed_dfs, ignore_index=True)
        logger.info(f"Preprocessing complete. Total shape: {final_df.shape}")
        return final_df

if __name__ == "__main__":
    # Test script locally
    try:
        processor = DataProcessor()
        raw_df = processor.load_raw_data()
        processed_df = processor.preprocess(raw_df)
        print(processed_df.head())
    except Exception as e:
        logger.error(f"Error during preprocessing run: {e}")
