import os
import joblib
import pandas as pd
from src.feature_engineering import add_features
from src.config.config import (
    FEATURE_COLS, CATEGORICAL_COLS, TARGET_COL, PRED_COL, INFERENCE_OUTPUT_PATH,
)


def run_inference_future_predict(model_path: str, input_path: str, output_path: str = INFERENCE_OUTPUT_PATH):
    """Step 5: predict a future file using the SAME features and encoders as training.

    1. load the future file   2. add the same features   3. encode categories with the saved encoders
    4. load the model         5. predict                 6. save
    """
    df = pd.read_csv(input_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna()
    df = add_features(df)

    for col in CATEGORICAL_COLS:                      # reuse the encoders fitted during training
        encoder_path = f"models/{col}_le.pkl"
        if not os.path.exists(encoder_path):
            raise FileNotFoundError(f"Encoder not found at {encoder_path}. Train first.")
        df[col] = joblib.load(encoder_path).transform(df[col].astype(str))

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")
    model = joblib.load(model_path)

    X = df[FEATURE_COLS]
    df[PRED_COL] = model.predict(X)

    # A short shelf life means less room to over-order, so the safety buffer shrinks with it.
    safety = 1 + (df["shelf_life_days"].clip(upper=14) / 14) * 0.15
    df["suggested_order_qty"] = (df[PRED_COL] * safety).round().astype(int)
    df["expected_waste_qty"] = (df["suggested_order_qty"] - df[PRED_COL]).round(2)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    return df
