"""
Common response schemas.
"""

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Health check response."""

    status: str  # "ok" | "degraded"
    service: str = "llm-service"
    ollama: bool = False
    redis: bool = False
    ollama_models: list[str] = []
    timestamp: str


class ErrorResponse(BaseModel):
    """Standard error response."""

    error: str
    detail: str | None = None


class ModelInfo(BaseModel):
    """Ollama model information."""

    name: str
    size: int | None = None  # bytes
    modified_at: str | None = None
    digest: str | None = None


class ModelListResponse(BaseModel):
    """Response for listing models."""

    models: list[ModelInfo]


class PullModelRequest(BaseModel):
    """Request to pull a model."""

    name: str
