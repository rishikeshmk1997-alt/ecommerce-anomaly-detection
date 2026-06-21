import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "saved_models")
DATASET_PATH = os.path.join(DATA_DIR, "creditcard.csv")

os.makedirs(MODEL_DIR, exist_ok=True)

PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
RAW_FEATURES = ["Time", "Amount"]
ALL_FEATURES = RAW_FEATURES + PCA_FEATURES
LABEL_COLUMN = "Class"

FEATURES_TO_SCALE = ["Time", "Amount"]

IF_N_ESTIMATORS = 100
IF_CONTAMINATION = 0.01
IF_RANDOM_STATE = 42
IF_MAX_SAMPLES = "auto"

LSTM_EPOCHS = 10
LSTM_BATCH_SIZE = 256
LSTM_ENCODING_DIM = 16
LSTM_LEARNING_RATE = 0.001
LSTM_VALIDATION_SPLIT = 0.1
LSTM_THRESHOLD_PERCENTILE = 95

IF_MODEL_FILE = "isolation_forest.joblib"
IF_SCALER_FILE = "scaler.joblib"
LSTM_MODEL_FILE = "lstm_autoencoder.pt"
LSTM_THRESHOLD_FILE = "lstm_threshold.joblib"

API_TITLE = "Anomaly Detection System"
API_VERSION = "1.0.0"
API_DESCRIPTION = "E-commerce transaction anomaly detection using Isolation Forest and LSTM"

IF_ANOMALY_THRESHOLD = 0.5
