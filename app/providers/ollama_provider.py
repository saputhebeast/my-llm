"""
Ollama provider — wraps the Ollama Python SDK.

Production features:
- Retry with exponential backoff
- Request timeout
"""

import asyncio
from collections.abc import AsyncIterator

import structlog
from ollama import AsyncClient

from app.config import settings
from app.models.chat import ChatMessage, TokenUsage

logger = structlog.get_logger()


class OllamaProvider:
    """Ollama LLM provider using the official Python SDK."""

    def __init__(self) -> None:
        self._client = AsyncClient(host=settings.ollama_url)
        self._default_model = settings.ollama_default_model
        self._timeout = settings.ollama_timeout
        self._max_retries = settings.ollama_max_retries

    @property
    def name(self) -> str:
        return "ollama"

    async def chat(
        self,
        messages: list[ChatMessage],
        model: str | None = None,
        temperature: float | None = None,
        response_format: str | None = None,
    ) -> tuple[str, TokenUsage]:
        """Send a chat request to Ollama with retry and timeout."""
        model = model or self._default_model
        ollama_messages = [{"role": m.role, "content": m.content} for m in messages]

        options: dict = {}
        if temperature is not None:
            options["temperature"] = temperature

        kwargs: dict = {
            "model": model,
            "messages": ollama_messages,
        }
        if options:
            kwargs["options"] = options
        if response_format == "json":
            kwargs["format"] = "json"

        logger.debug("ollama_chat_request", model=model, message_count=len(messages))

        response = await self._retry_with_timeout(self._client.chat, **kwargs)

        reply = response.get("message", {}).get("content", "")
        usage = TokenUsage(
            prompt_tokens=response.get("prompt_eval_count", 0),
            completion_tokens=response.get("eval_count", 0),
            total_tokens=(response.get("prompt_eval_count", 0) + response.get("eval_count", 0)),
        )

        logger.debug("ollama_chat_response", model=model, usage=usage.model_dump())
        return reply, usage

    async def chat_stream(
        self,
        messages: list[ChatMessage],
        model: str | None = None,
        temperature: float | None = None,
    ) -> AsyncIterator[str]:
        """Stream a chat response from Ollama."""
        model = model or self._default_model
        ollama_messages = [{"role": m.role, "content": m.content} for m in messages]

        options: dict = {}
        if temperature is not None:
            options["temperature"] = temperature

        kwargs: dict = {
            "model": model,
            "messages": ollama_messages,
            "stream": True,
        }
        if options:
            kwargs["options"] = options

        logger.debug("ollama_stream_request", model=model)

        stream = await self._client.chat(**kwargs)
        async for chunk in stream:
            content = chunk.get("message", {}).get("content", "")
            if content:
                yield content

    async def list_models(self) -> list[dict]:
        """List available Ollama models."""
        response = await self._client.list()
        models = response.get("models", [])
        return [
            {
                "name": m.get("name", ""),
                "size": m.get("size"),
                "modified_at": str(m.get("modified_at", "")),
                "digest": m.get("digest", ""),
            }
            for m in models
        ]

    async def pull_model(self, name: str) -> AsyncIterator[str]:
        """Pull a model from Ollama. Yields progress updates."""
        logger.info("ollama_pull_model", model=name)
        stream = await self._client.pull(name, stream=True)
        async for progress in stream:
            status = progress.get("status", "")
            yield status

    async def model_info(self, name: str) -> dict:
        """Get detailed model information."""
        response = await self._client.show(name)
        return dict(response)

    async def health_check(self) -> bool:
        """Check if Ollama is reachable."""
        try:
            await self._client.list()
            return True
        except Exception:
            return False

    async def _retry_with_timeout(self, func, **kwargs):
        """
        Call an async function with retry + timeout.

        Retries on failure with exponential backoff: 1s, 2s, 4s, ...
        Times out after ollama_timeout seconds.
        """
        last_error = None

        for attempt in range(1, self._max_retries + 1):
            try:
                return await asyncio.wait_for(
                    func(**kwargs),
                    timeout=self._timeout,
                )
            except TimeoutError:
                last_error = TimeoutError(f"Ollama request timed out after {self._timeout}s")
                logger.warning(
                    "ollama_timeout",
                    attempt=attempt,
                    max_retries=self._max_retries,
                    timeout=self._timeout,
                )
            except Exception as e:
                last_error = e
                logger.warning(
                    "ollama_retry",
                    attempt=attempt,
                    max_retries=self._max_retries,
                    error=str(e),
                )

            if attempt < self._max_retries:
                backoff = 2 ** (attempt - 1)  # 1s, 2s, 4s
                await asyncio.sleep(backoff)

        raise last_error  # type: ignore[misc]
