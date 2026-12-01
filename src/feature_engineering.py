import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from src.config.config import TARGET_COL, FEATURE_COLS, CATEGORICAL_COLS


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Step 2a: calendar features plus shelf life and temperature."""
    df = df.copy()
    df["day_of_week"] = df["date"].dt.day_of_week
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    df["month"] = df["date"].dt.month
        # heat spoils stock faster and changes what shoppers pick up
    df["is_hot_day"] = (df["temperature_c"] > 28).astype(int)
    return df


def prepare_features(df: pd.DataFrame, target=TARGET_COL, test_size=0.2, random_state=42):
    """Step 2b: encode category columns and split into train and test."""
    y = df[target]
    X = df[FEATURE_COLS].copy()

    os.makedirs("models", exist_ok=True)
    for col in CATEGORICAL_COLS:
        encoder = LabelEncoder()
        X[col] = encoder.fit_transform(X[col].astype(str))
        joblib.dump(encoder, f"models/{col}_le.pkl")      # the inference step loads these back

    return train_test_split(X, y, test_size=test_size, random_state=random_state)
