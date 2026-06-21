from pydantic import BaseModel, Field
from typing import Optional


class TransactionInput(BaseModel):

    Time: float = Field(..., description="Seconds elapsed since first transaction")
    Amount: float = Field(..., description="Transaction amount")

    V1: float = 0.0
    V2: float = 0.0
    V3: float = 0.0
    V4: float = 0.0
    V5: float = 0.0
    V6: float = 0.0
    V7: float = 0.0
    V8: float = 0.0
    V9: float = 0.0
    V10: float = 0.0
    V11: float = 0.0
    V12: float = 0.0
    V13: float = 0.0
    V14: float = 0.0
    V15: float = 0.0
    V16: float = 0.0
    V17: float = 0.0
    V18: float = 0.0
    V19: float = 0.0
    V20: float = 0.0
    V21: float = 0.0
    V22: float = 0.0
    V23: float = 0.0
    V24: float = 0.0
    V25: float = 0.0
    V26: float = 0.0
    V27: float = 0.0
    V28: float = 0.0

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "Time": 406.0,
                    "Amount": 239.93,
                    "V1": -2.3122,
                    "V2": 1.9519,
                    "V3": -1.6099,
                    "V4": 3.9979,
                    "V5": -0.5229,
                    "V6": -1.4265,
                    "V7": -2.5372,
                    "V8": 1.3916,
                    "V9": -2.7709,
                    "V10": -2.7723,
                    "V11": 3.2020,
                    "V12": -2.8990,
                    "V13": -0.5952,
                    "V14": -4.2894,
                    "V15": 0.3896,
                    "V16": -1.1408,
                    "V17": -2.8300,
                    "V18": -0.0168,
                    "V19": 0.4163,
                    "V20": 0.1264,
                    "V21": 0.5170,
                    "V22": -0.0353,
                    "V23": -0.4652,
                    "V24": 0.3200,
                    "V25": 0.0445,
                    "V26": 0.1779,
                    "V27": 0.2610,
                    "V28": -0.1435,
                }
            ]
        }
    }


class PredictionResponse(BaseModel):

    anomaly_score: float = Field(..., description="Anomaly score (0-1, higher = more anomalous)")
    is_fraud: bool = Field(..., description="Whether the transaction is flagged as fraud")
    model_used: str = Field(..., description="Model that produced this prediction")
    confidence: float = Field(..., description="Confidence level of the prediction (0-1)")


class TrainResponse(BaseModel):

    status: str = Field(..., description="Training status")
    model_trained: str = Field(..., description="Name of the model trained")
    samples_used: int = Field(..., description="Number of training samples")
    message: str = Field(..., description="Details about the training")
    metrics: Optional[dict] = Field(None, description="Evaluation metrics if available")


class HealthResponse(BaseModel):

    status: str = "ok"
    api_version: str = "1.0.0"
    models_loaded: dict = Field(default_factory=dict, description="Status of loaded models")
