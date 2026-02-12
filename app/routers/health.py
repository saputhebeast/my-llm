"""
Health router — service + dependency health checks.
"""

from datetime import UTC, datetime

from fastapi import APIRouter, Depends

from app.dependencies import get_ollama_provider, get_redis_client
from app.models.common import HealthResponse
from app.providers.ollama_provider import OllamaProvider

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health_check(
    provider: OllamaProvider = Depends(get_ollama_provider),
) -> HealthResponse:
    """
    Check service health including Ollama and Redis status.
    Returns 'ok' if all dependencies are healthy, 'degraded' otherwise.
    """
    # Check Ollama
    ollama_healthy = await provider.health_check()
    ollama_models: list[str] = []
    if ollama_healthy:
        try:
            raw_models = await provider.list_models()
            ollama_models = [m.get("name", "") for m in raw_models]
        except Exception:
            pass

    # Check Redis
    redis_healthy = False
    try:
        redis_client = get_redis_client()
        await redis_client.ping()
        redis_healthy = True
    except Exception:
        pass

    all_healthy = ollama_healthy and redis_healthy

    return HealthResponse(
        status="ok" if all_healthy else "degraded",
        ollama=ollama_healthy,
        redis=redis_healthy,
        ollama_models=ollama_models,
        timestamp=datetime.now(UTC).isoformat(),
    )
