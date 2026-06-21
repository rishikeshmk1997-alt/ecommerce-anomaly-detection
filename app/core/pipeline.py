"""
Core prediction pipeline.
Orchestrates the flow: raw input → preprocessing → model prediction → formatted output.
This is the single entry point for all prediction logic.
"""

import numpy as np
from app.services.preprocessing import preprocess_single_transaction
from app.utils.model_loader import get_isolation_forest, get_lstm_model, get_scaler
from app.config import IF_ANOMALY_THRESHOLD


def run_prediction_pipeline(transaction_data: dict, model_type: str = "isolation_forest") -> dict:
    """
    Full prediction pipeline for a single transaction.

    Args:
        transaction_data: Dict with all 30 feature values
        model_type: Which model to use ("isolation_forest" or "lstm")

    Returns:
        Dict with anomaly_score, is_fraud, model_used, confidence
    """
    if model_type == "isolation_forest":
        return _predict_isolation_forest(transaction_data)
    elif model_type == "lstm":
        return _predict_lstm(transaction_data)
    else:
        raise ValueError(f"Unknown model type: {model_type}. Use 'isolation_forest' or 'lstm'.")


def _predict_isolation_forest(transaction_data: dict) -> dict:
    """Run prediction through Isolation Forest pipeline."""

    # Load model and scaler
    model = get_isolation_forest()
    scaler = get_scaler()

    if model is None or scaler is None:
        raise RuntimeError(
            "Isolation Forest model or scaler not found. "
            "Please train the model first by calling POST /train."
        )

    # Preprocess the single transaction
    X = preprocess_single_transaction(transaction_data, scaler)

    # Get anomaly score and prediction
    scores, predictions = model.predict(X)

    anomaly_score = float(scores[0])
    is_fraud = bool(predictions[0] == 1)

    # Confidence: sigmoid-based distance from the decision boundary
    # Maps even small deviations from threshold into meaningful confidence
    import math
    distance = abs(anomaly_score - IF_ANOMALY_THRESHOLD)
    confidence = 2.0 / (1.0 + math.exp(-10.0 * distance)) - 1.0
    confidence = min(max(confidence, 0.0), 1.0)

    return {
        "anomaly_score": round(anomaly_score, 6),
        "is_fraud": is_fraud,
        "model_used": "isolation_forest",
        "confidence": round(confidence, 4),
    }


def _predict_lstm(transaction_data: dict) -> dict:
    """Run prediction through LSTM autoencoder pipeline."""

    model = get_lstm_model()
    scaler = get_scaler()

    if model is None or scaler is None:
        raise RuntimeError(
            "LSTM model or scaler not found. "
            "Please train the model first by calling POST /train?model_type=lstm."
        )

    # Preprocess
    X = preprocess_single_transaction(transaction_data, scaler)

    # Get anomaly score and prediction
    scores, predictions = model.predict(X)

    anomaly_score = float(scores[0])
    is_fraud = bool(predictions[0] == 1)

    # Confidence based on how far score is from 0.5
    confidence = abs(anomaly_score - 0.5) * 2
    confidence = min(confidence, 1.0)

    return {
        "anomaly_score": round(anomaly_score, 6),
        "is_fraud": is_fraud,
        "model_used": "lstm",
        "confidence": round(confidence, 4),
    }
