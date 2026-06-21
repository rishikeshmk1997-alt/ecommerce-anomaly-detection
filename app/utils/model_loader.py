import os
from app.config import MODEL_DIR, IF_MODEL_FILE, IF_SCALER_FILE, LSTM_MODEL_FILE, LSTM_THRESHOLD_FILE
from app.models.isolation_model import IsolationForestModel
from app.services.preprocessing import load_scaler

_isolation_forest: IsolationForestModel = None
_lstm_model = None
_scaler = None


def get_isolation_forest() -> IsolationForestModel:
    global _isolation_forest

    if _isolation_forest is None or not _isolation_forest.is_trained():
        model_path = os.path.join(MODEL_DIR, IF_MODEL_FILE)
        if not os.path.exists(model_path):
            return None

        _isolation_forest = IsolationForestModel()
        _isolation_forest.load(model_path)

    return _isolation_forest


def get_lstm_model():
    global _lstm_model

    if _lstm_model is None:
        model_path = os.path.join(MODEL_DIR, LSTM_MODEL_FILE)
        if not os.path.exists(model_path):
            return None

        from app.models.lstm_model import LSTMAutoencoder
        _lstm_model = LSTMAutoencoder()
        _lstm_model.load(model_path)

    return _lstm_model


def get_scaler():
    global _scaler

    if _scaler is None:
        scaler_path = os.path.join(MODEL_DIR, IF_SCALER_FILE)
        if not os.path.exists(scaler_path):
            return None

        _scaler = load_scaler()

    return _scaler


def reload_models():
    global _isolation_forest, _lstm_model, _scaler
    _isolation_forest = None
    _lstm_model = None
    _scaler = None
    print("[ModelLoader] Model cache cleared — will reload on next request.")


def get_model_status() -> dict:
    if_path = os.path.join(MODEL_DIR, IF_MODEL_FILE)
    scaler_path = os.path.join(MODEL_DIR, IF_SCALER_FILE)
    lstm_path = os.path.join(MODEL_DIR, LSTM_MODEL_FILE)

    return {
        "isolation_forest": "loaded" if os.path.exists(if_path) else "not_trained",
        "scaler": "loaded" if os.path.exists(scaler_path) else "not_trained",
        "lstm": "loaded" if os.path.exists(lstm_path) else "not_trained",
    }
