from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

STOCK_SYMBOL = "TCS.NS"
RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "TCS_NSE_2004-2025.csv"
PROCESSED_DATA_PATH = ROOT_DIR / "data" / "processed" / "TCS_features.csv"
FEATURE_DATA_PATH = ROOT_DIR / "data" / "processed" / "TCS_model_data.csv"

ARTIFACT_DIR = ROOT_DIR / "models_artifacts"
REGRESSION_ARTIFACT_DIR = ARTIFACT_DIR / "regression"
CLASSIFICATION_ARTIFACT_DIR = ARTIFACT_DIR / "classification"

DATE_COLUMN = "Date"
TARGET_REGRESSION = "Target_Close"
TARGET_CLASSIFICATION = "Target_Direction"

RANDOM_STATE = 42
