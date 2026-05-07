import argparse
import sys
import logging
import uvicorn
from src import config
from src.pipeline import TrainingPipeline

# Configure global logger
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(config.BASE_DIR / "forecasting_system.log", mode="a")
    ]
)
logger = logging.getLogger("ForecastingCLI")

def run_train():
    """Runs the model training pipeline."""
    logger.info("Initializing Training Pipeline from CLI...")
    pipeline = TrainingPipeline()
    try:
        registry = pipeline.run()
        logger.info(f"Model training successfully completed. Registered {len(registry)} states.")
    except Exception as e:
        logger.critical(f"CLI Training run failed: {e}", exc_info=True)
        sys.exit(1)

def run_api():
    """Starts the FastAPI web server."""
    logger.info("Starting FastAPI Uvicorn Server from CLI...")
    try:
        uvicorn.run("src.api:app", host="127.0.0.1", port=8000, reload=True)
    except Exception as e:
        logger.critical(f"Failed to start API server: {e}", exc_info=True)
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(
        description="End-to-End Time Series Sales Forecasting System Command Line Interface."
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to execute")

    # Train subparser
    subparsers.add_parser("train", help="Run the data preprocessing, feature engineering, and model training pipeline.")

    # API subparser
    subparsers.add_parser("api", help="Start the FastAPI REST service for serving sales predictions.")

    args = parser.parse_args()

    if args.command == "train":
        run_train()
    elif args.command == "api":
        run_api()
    else:
        parser.print_help()
        sys.exit(1)

if __name__ == "__main__":
    main()
