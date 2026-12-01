"""Central place for paths and column names. Change a path here, nowhere else."""

DATA_RAW_PATH = "data/raw/grocery_sales.csv"
DATA_CLEAN_PATH = "data/processed/clean_data.csv"
DATA_FEATURE_PATH = "data/processed/features.csv"

MODEL_PATH = "models/extra_trees.pkl"

INFERENCE_INPUT_PATH = "data/inference/future_data.csv"
INFERENCE_OUTPUT_PATH = "outputs/predictions.csv"

TARGET_COL = "units_sold"
PRED_COL = "units_sold_pred"

FEATURE_COLS = ["store_id", "product_id", "day_of_week", "is_weekend", "month", "shelf_life_days", "temperature_c", "is_hot_day"]
CATEGORICAL_COLS = ["store_id", "product_id"]
