"""
Models router — manage Ollama models.
"""

from fastapi import APIRouter, Depends, HTTPException

from app.dependencies import get_model_service
from app.models.common import ModelListResponse, PullModelRequest
from app.services.model_service import ModelService

router = APIRouter(prefix="/api/models", tags=["models"])


@router.get("", response_model=ModelListResponse)
async def list_models(
    model_service: ModelService = Depends(get_model_service),
) -> ModelListResponse:
    """List all available Ollama models."""
    return await model_service.list_models()


@router.post("/pull")
async def pull_model(
    request: PullModelRequest,
    model_service: ModelService = Depends(get_model_service),
) -> dict:
    """Pull a new model from Ollama registry."""
    try:
        updates = await model_service.pull_model(request.name)
        return {"model": request.name, "status": "pulled", "updates": updates}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/{name}")
async def model_info(
    name: str,
    model_service: ModelService = Depends(get_model_service),
) -> dict:
    """Get detailed information about a model."""
    try:
        return await model_service.model_info(name)
    except Exception as e:
        raise HTTPException(status_code=404, detail=f"Model '{name}' not found: {e}") from e
