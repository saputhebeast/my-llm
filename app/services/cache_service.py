"""
Prompt cache — Redis-backed cache for repeated prompt+response pairs.

Caches based on SHA256(model + messages). Only caches non-session requests
(session conversations are unique and shouldn't be cached).
"""

from __future__ import annotations

import hashlib
import json

import structlog

from app.models.chat import ChatMessage

logger = structlog.get_logger()

CACHE_KEY_PREFIX = "llm:cache:"
DEFAULT_TTL = 3600  # 1 hour


class PromptCache:
    """Redis-backed prompt+response cache."""

    def __init__(self, redis_client) -> None:
        self._redis = redis_client

    def hash_prompt(self, messages: list[ChatMessage], model: str) -> str:
        """Generate a cache key from messages + model."""
        payload = json.dumps(
            {"model": model, "messages": [m.model_dump() for m in messages]},
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    async def get(self, prompt_hash: str) -> str | None:
        """Get cached response."""
        try:
            key = f"{CACHE_KEY_PREFIX}{prompt_hash}"
            cached = await self._redis.get(key)
            if cached:
                logger.debug("cache_hit", hash=prompt_hash[:12])
                return cached.decode() if isinstance(cached, bytes) else cached
        except Exception:
            pass  # Cache miss is not an error
        return None

    async def set(self, prompt_hash: str, response: str, ttl: int = DEFAULT_TTL) -> None:
        """Cache a response."""
        try:
            key = f"{CACHE_KEY_PREFIX}{prompt_hash}"
            await self._redis.setex(key, ttl, response)
            logger.debug("cache_set", hash=prompt_hash[:12], ttl=ttl)
        except Exception:
            pass  # Cache write failure is non-critical
