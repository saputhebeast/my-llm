"""
Model service — manage Ollama models (list, pull, info).
"""

import structlog

from app.models.common import ModelInfo, ModelListResponse
from app.providers.ollama_provider import OllamaProvider

logger = structlog.get_logger()


class ModelService:
    """Manages Ollama model operations."""

    def __init__(self, provider: OllamaProvider) -> None:
        self._provider = provider

    async def list_models(self) -> ModelListResponse:
        """List all available models."""
        raw_models = await self._provider.list_models()
        models = [
            ModelInfo(
                name=m.get("name", ""),
                size=m.get("size"),
                modified_at=m.get("modified_at"),
                digest=m.get("digest"),
            )
            for m in raw_models
        ]
        return ModelListResponse(models=models)

    async def pull_model(self, name: str) -> list[str]:
        """Pull a model and return progress updates."""
        updates: list[str] = []
        async for status in self._provider.pull_model(name):
            updates.append(status)
        logger.info("model_pulled", model=name)
        return updates

    async def model_info(self, name: str) -> dict:
        """Get detailed info about a model."""
        return await self._provider.model_info(name)
