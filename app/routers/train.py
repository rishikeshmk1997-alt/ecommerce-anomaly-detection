from fastapi import APIRouter, HTTPException, Query, BackgroundTasks
from app.schemas.transaction import TrainResponse
from app.services.training import train_isolation_forest, train_lstm

router = APIRouter(tags=["Training"])


@router.post("/train", response_model=TrainResponse)
async def train_model(
    model_type: str = Query(
        default="isolation_forest",
        description="Model to train: 'isolation_forest' or 'lstm'",
    ),
):
    try:
        if model_type == "isolation_forest":
            result = train_isolation_forest()
        elif model_type == "lstm":
            result = train_lstm()
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown model type: {model_type}. Use 'isolation_forest' or 'lstm'.",
            )

        return TrainResponse(**result)

    except NotImplementedError as e:
        raise HTTPException(status_code=501, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Training failed: {str(e)}")
