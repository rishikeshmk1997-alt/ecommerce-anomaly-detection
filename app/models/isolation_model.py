import numpy as np
import joblib
import os
from sklearn.ensemble import IsolationForest

from app.config import (
    IF_N_ESTIMATORS,
    IF_CONTAMINATION,
    IF_RANDOM_STATE,
    IF_MAX_SAMPLES,
    MODEL_DIR,
    IF_MODEL_FILE,
)


class IsolationForestModel:

    def __init__(self):
        self.model = None

    def train(self, X: np.ndarray) -> dict:
        self.model = IsolationForest(
            n_estimators=IF_N_ESTIMATORS,
            contamination=IF_CONTAMINATION,
            max_samples=IF_MAX_SAMPLES,
            random_state=IF_RANDOM_STATE,
            n_jobs=-1,
        )

        print(f"[IsolationForest] Training on {X.shape[0]} samples...")
        self.model.fit(X)
        print("[IsolationForest] Training complete.")

        return {
            "n_estimators": IF_N_ESTIMATORS,
            "contamination": IF_CONTAMINATION,
            "n_samples": X.shape[0],
            "n_features": X.shape[1],
        }

    def predict(self, X: np.ndarray) -> tuple:
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load() or train() first.")

        raw_predictions = self.model.predict(X)
        raw_scores = self.model.decision_function(X)
        anomaly_scores = self._normalize_scores(raw_scores)
        predictions = (raw_predictions == -1).astype(int)

        return anomaly_scores, predictions

    def _normalize_scores(self, raw_scores: np.ndarray) -> np.ndarray:
        inverted = -raw_scores
        k = 5.0
        normalized = 1.0 / (1.0 + np.exp(-k * inverted))
        return np.clip(normalized, 0.0, 1.0)

    def save(self, path: str = None) -> str:
        if self.model is None:
            raise RuntimeError("No model to save. Train first.")

        save_path = path or os.path.join(MODEL_DIR, IF_MODEL_FILE)
        joblib.dump(self.model, save_path)
        print(f"[IsolationForest] Model saved to {save_path}")
        return save_path

    def load(self, path: str = None) -> None:
        load_path = path or os.path.join(MODEL_DIR, IF_MODEL_FILE)

        if not os.path.exists(load_path):
            raise FileNotFoundError(
                f"Model file not found at {load_path}. Run /train first."
            )

        self.model = joblib.load(load_path)
        print(f"[IsolationForest] Model loaded from {load_path}")

    def is_trained(self) -> bool:
        return self.model is not None
