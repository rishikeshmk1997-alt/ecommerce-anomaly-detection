from app.core.pipeline import run_prediction_pipeline


def predict_transaction(transaction_data: dict, model_type: str = "isolation_forest") -> dict:
    print(f"[PredictionService] Predicting with {model_type}...")

    result = run_prediction_pipeline(transaction_data, model_type)

    fraud_label = "FRAUD" if result["is_fraud"] else "NORMAL"
    print(
        f"[PredictionService] Result: {fraud_label} "
        f"(score={result['anomaly_score']:.4f}, confidence={result['confidence']:.4f})"
    )

    return result
