from fastapi import APIRouter
from app.utils.model_loader import get_model_status
from app.config import API_VERSION

router = APIRouter(tags=["Health"])


@router.get("/health")
async def health_check():
    return {
        "status": "ok",
        "api_version": API_VERSION,
        "models_loaded": get_model_status(),
    }
