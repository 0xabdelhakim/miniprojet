from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

DEFAULT_RAW_FILENAME = "loan_approval_dataset.csv"
RAW_DATA_PATH = RAW_DIR / DEFAULT_RAW_FILENAME
MODEL_PATH = MODELS_DIR / "model_pipeline.joblib"
FEATURE_SCHEMA_PATH = MODELS_DIR / "feature_schema.json"
METRICS_REPORT_PATH = OUTPUTS_DIR / "reports" / "metrics_summary.json"
PREDICTIONS_OUTPUT_PATH = OUTPUTS_DIR / "predictions" / "sample_predictions.csv"

TARGET_COLUMN = "loan_status"

NUMERIC_FEATURES = [
    "cibil_score",
    "income_annum",
    "loan_amount",
    "loan_term",
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
]

CATEGORICAL_FEATURES = [
    "education",
    "self_employed",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

RANDOM_STATE = 42
TEST_SIZE = 0.2
