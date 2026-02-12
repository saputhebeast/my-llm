"""
Dependency injection — provides shared instances to routers.

FastAPI's Depends() makes these injectable and testable.
"""

from functools import lru_cache

import redis.asyncio as redis

from app.config import settings
from app.providers.ollama_provider import OllamaProvider
from app.services.agent_service import AgentService
from app.services.cache_service import PromptCache
from app.services.llm_service import LLMService
from app.services.model_router import ModelRouter
from app.services.model_service import ModelService
from app.services.rag_service import RAGService
from app.services.session_service import SessionService
from app.tools import ToolRegistry
from app.tools.builtin import BUILTIN_TOOLS


@lru_cache
def get_redis_client() -> redis.Redis:
    """Singleton Redis client."""
    return redis.from_url(
        settings.redis_url,
        decode_responses=False,
    )


@lru_cache
def get_ollama_provider() -> OllamaProvider:
    """Singleton Ollama provider."""
    return OllamaProvider()


@lru_cache
def get_model_router() -> ModelRouter:
    """Singleton model router."""
    return ModelRouter()


@lru_cache
def get_tool_registry() -> ToolRegistry:
    """Singleton tool registry with built-in tools."""
    registry = ToolRegistry()
    for tool in BUILTIN_TOOLS:
        registry.register(tool)
    return registry


def get_session_service() -> SessionService:
    """Get session service with Redis client."""
    return SessionService(get_redis_client())


def get_prompt_cache() -> PromptCache:
    """Get prompt cache with Redis client."""
    return PromptCache(get_redis_client())


def get_llm_service() -> LLMService:
    """Get LLM service with provider and session service."""
    return LLMService(
        provider=get_ollama_provider(),
        session_service=get_session_service(),
        model_router=get_model_router(),
        prompt_cache=get_prompt_cache(),
    )


def get_model_service() -> ModelService:
    """Get model service with provider."""
    return ModelService(get_ollama_provider())


def get_rag_service() -> RAGService:
    """Get RAG service."""
    return RAGService()


def get_agent_service() -> AgentService:
    """Get agent service with provider, tools, and router."""
    return AgentService(
        provider=get_ollama_provider(),
        tool_registry=get_tool_registry(),
        model_router=get_model_router(),
    )
