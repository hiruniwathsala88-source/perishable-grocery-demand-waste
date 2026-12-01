import pandas as pd
from src.config.config import DATA_RAW_PATH


def preprocess_run() -> pd.DataFrame:
    """Step 1: read the raw file, parse dates, drop empty and invalid rows."""
    df = pd.read_csv(DATA_RAW_PATH)
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna()
    df = df[df["units_sold"] >= 0]
    df = df[df["shelf_life_days"] > 0]                        # a product must stay sellable for at least a day
    return df.reset_index(drop=True)
