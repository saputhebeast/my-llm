"""
LLM Provider protocol — defines the contract for any LLM backend.

Uses Python's Protocol for structural subtyping (duck typing with type safety).
"""

from collections.abc import AsyncIterator
from typing import Protocol

from app.models.chat import ChatMessage, TokenUsage


class LLMProvider(Protocol):
    """Contract that any LLM provider must satisfy."""

    @property
    def name(self) -> str:
        """Provider name (e.g., 'ollama')."""
        ...

    async def chat(
        self,
        messages: list[ChatMessage],
        model: str | None = None,
        temperature: float | None = None,
        response_format: str | None = None,
    ) -> tuple[str, TokenUsage]:
        """
        Send a chat request.

        Returns:
            Tuple of (reply text, token usage)
        """
        ...

    async def chat_stream(
        self,
        messages: list[ChatMessage],
        model: str | None = None,
        temperature: float | None = None,
    ) -> AsyncIterator[str]:
        """
        Stream a chat response.

        Yields:
            Content chunks as they arrive.
        """
        ...

    async def list_models(self) -> list[dict]:
        """List available models."""
        ...

    async def pull_model(self, name: str) -> AsyncIterator[str]:
        """Pull a model. Yields progress updates."""
        ...

    async def model_info(self, name: str) -> dict:
        """Get model details."""
        ...

    async def health_check(self) -> bool:
        """Check if the provider is healthy."""
        ...
