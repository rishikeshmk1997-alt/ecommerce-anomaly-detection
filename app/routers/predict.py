from fastapi import APIRouter, HTTPException, Query
from app.schemas.transaction import TransactionInput, PredictionResponse
from app.services.prediction import predict_transaction

router = APIRouter(tags=["Prediction"])


@router.post("/predict", response_model=PredictionResponse)
async def predict(
    transaction: TransactionInput,
    model_type: str = Query(
        default="isolation_forest",
        description="Model to use: 'isolation_forest' or 'lstm'",
    ),
):
    try:
        transaction_data = transaction.model_dump()
        result = predict_transaction(transaction_data, model_type)
        return PredictionResponse(**result)

    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except NotImplementedError as e:
        raise HTTPException(status_code=501, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
