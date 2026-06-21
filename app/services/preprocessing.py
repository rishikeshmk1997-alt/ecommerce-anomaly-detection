import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
import os

from app.config import (
    DATASET_PATH,
    ALL_FEATURES,
    FEATURES_TO_SCALE,
    LABEL_COLUMN,
    MODEL_DIR,
    IF_SCALER_FILE,
)


def load_dataset() -> pd.DataFrame:
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            f"Dataset not found at {DATASET_PATH}. "
            "Please place creditcard.csv in the data/ folder."
        )

    df = pd.read_csv(DATASET_PATH)
    print(f"[Preprocessing] Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def fit_scaler(df: pd.DataFrame) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(df[FEATURES_TO_SCALE])
    return scaler


def save_scaler(scaler: StandardScaler) -> str:
    path = os.path.join(MODEL_DIR, IF_SCALER_FILE)
    joblib.dump(scaler, path)
    print(f"[Preprocessing] Scaler saved to {path}")
    return path


def load_scaler() -> StandardScaler:
    path = os.path.join(MODEL_DIR, IF_SCALER_FILE)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Scaler not found at {path}. Run /train first."
        )
    return joblib.load(path)


def preprocess_dataframe(df: pd.DataFrame, scaler: StandardScaler = None, fit: bool = False):
    y = df[LABEL_COLUMN].values if LABEL_COLUMN in df.columns else None

    if fit:
        scaler = fit_scaler(df)

    df_processed = df.copy()
    df_processed[FEATURES_TO_SCALE] = scaler.transform(df[FEATURES_TO_SCALE])

    X = df_processed[ALL_FEATURES].values

    print(f"[Preprocessing] Feature matrix shape: {X.shape}")
    return X, y, scaler


def preprocess_single_transaction(data: dict, scaler: StandardScaler) -> np.ndarray:
    row = pd.DataFrame([data], columns=ALL_FEATURES)
    row[FEATURES_TO_SCALE] = scaler.transform(row[FEATURES_TO_SCALE])
    return row[ALL_FEATURES].values
