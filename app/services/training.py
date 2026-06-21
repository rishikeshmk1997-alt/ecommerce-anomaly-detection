import time
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score

from app.config import LABEL_COLUMN
from app.services.preprocessing import (
    load_dataset,
    preprocess_dataframe,
    save_scaler,
)
from app.models.isolation_model import IsolationForestModel
from app.models.lstm_model import LSTMAutoencoder
from app.utils.model_loader import reload_models


def train_isolation_forest() -> dict:
    start_time = time.time()
    print("[Training] Starting Isolation Forest training pipeline...")

    df = load_dataset()
    total_samples = len(df)
    fraud_count = int(df[LABEL_COLUMN].sum())
    print(f"[Training] Dataset: {total_samples} transactions, {fraud_count} frauds")

    X, y, scaler = preprocess_dataframe(df, fit=True)

    save_scaler(scaler)

    model = IsolationForestModel()
    train_info = model.train(X)

    model.save()

    scores, predictions = model.predict(X)
    metrics = _evaluate_predictions(y, predictions)

    reload_models()

    elapsed = round(time.time() - start_time, 2)
    print(f"[Training] Pipeline complete in {elapsed}s")

    return {
        "status": "success",
        "model_trained": "isolation_forest",
        "samples_used": total_samples,
        "message": f"Trained on {total_samples} samples ({fraud_count} frauds) in {elapsed}s",
        "metrics": metrics,
    }


def train_lstm() -> dict:
    start_time = time.time()
    print("[Training] Starting LSTM autoencoder training pipeline...")

    df = load_dataset()
    total_samples = len(df)
    fraud_count = int(df[LABEL_COLUMN].sum())

    X, y, scaler = preprocess_dataframe(df, fit=True)
    save_scaler(scaler)

    normal_mask = y == 0
    X_normal = X[normal_mask]
    print(f"[Training] Using {X_normal.shape[0]} normal transactions for LSTM training")

    lstm = LSTMAutoencoder()
    train_info = lstm.train(X_normal)

    lstm.save()

    scores, predictions = lstm.predict(X)
    metrics = _evaluate_predictions(y, predictions)
    metrics["lstm_threshold"] = train_info["threshold"]
    metrics["lstm_final_loss"] = train_info["final_loss"]

    reload_models()

    elapsed = round(time.time() - start_time, 2)
    print(f"[Training] LSTM pipeline complete in {elapsed}s")

    return {
        "status": "success",
        "model_trained": "lstm",
        "samples_used": int(X_normal.shape[0]),
        "message": f"Trained LSTM on {X_normal.shape[0]} normal samples in {elapsed}s",
        "metrics": metrics,
    }


def _evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))

    metrics = {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "total_anomalies_detected": int(np.sum(y_pred == 1)),
        "total_actual_frauds": int(np.sum(y_true == 1)),
    }

    print(f"[Training] Evaluation — Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
    print(f"[Training] TP: {tp}, FP: {fp}, FN: {fn}, TN: {tn}")

    return metrics
