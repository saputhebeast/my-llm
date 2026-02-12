"""
Shared test fixtures.

Uses dependency overrides for FastAPI's DI system and patches
for middleware that imports dependencies directly.
"""

from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from app.models.chat import TokenUsage


@pytest.fixture
def mock_ollama_provider():
    """Mock Ollama provider."""
    provider = AsyncMock()
    provider.name = "ollama"
    provider._default_model = "llama3.2"
    provider._timeout = 30
    provider._max_retries = 1

    provider.chat.return_value = (
        "Hello! How can I help?",
        TokenUsage(prompt_tokens=10, completion_tokens=8, total_tokens=18),
    )
    provider.list_models.return_value = [
        {"name": "llama3.2", "size": 2000000000, "modified_at": "2024-01-01", "digest": "abc123"}
    ]
    provider.health_check.return_value = True
    return provider


@pytest.fixture
def mock_redis():
    """Mock Redis client."""
    redis = AsyncMock()
    redis.ping.return_value = True
    redis.get.return_value = None
    redis.exists.return_value = False
    redis.delete.return_value = 0
    redis.setex.return_value = True
    redis.sadd.return_value = True
    redis.srem.return_value = True
    redis.smembers.return_value = set()
    redis.incr.return_value = 1
    redis.expire.return_value = True
    redis.set.return_value = True
    return redis


def _mock_settings(**overrides):
    """Create a mock settings object with defaults."""
    defaults = dict(
        api_key="",
        rate_limit_rpm=10,
        rate_limit_block_after=3,
        port=3001,
        environment="test",
        log_level="WARNING",
        is_production=False,
        ollama_url="http://localhost:11434",
        ollama_default_model="llama3.2",
        ollama_large_model="deepseek-r1:8b",
        ollama_timeout=30,
        ollama_max_retries=1,
        redis_url="redis://localhost:6379",
        session_ttl=3600,
        max_session_messages=50,
        max_sessions=100,
        cors_origins=["*"],
        chromadb_path="/tmp/test_chromadb",
    )
    defaults.update(overrides)

    s = AsyncMock()
    for k, v in defaults.items():
        setattr(s, k, v)
    return s


@pytest_asyncio.fixture
async def client(mock_ollama_provider, mock_redis):
    """Async test client with mocked dependencies."""
    from app.dependencies import (
        get_agent_service,
        get_llm_service,
        get_model_service,
        get_ollama_provider,
        get_rag_service,
        get_redis_client,
        get_session_service,
    )
    from app.services.agent_service import AgentService
    from app.services.llm_service import LLMService
    from app.services.model_router import ModelRouter
    from app.services.model_service import ModelService
    from app.services.rag_service import RAGService
    from app.services.session_service import SessionService
    from app.tools import ToolRegistry
    from app.tools.builtin import BUILTIN_TOOLS

    mock_settings = _mock_settings()

    with (
        patch("app.config.settings", mock_settings),
        patch("app.middleware.auth.get_redis_client", return_value=mock_redis),
    ):
        from app.main import create_app

        app = create_app()

        session_service = SessionService(mock_redis)
        router = ModelRouter()
        llm_service = LLMService(
            provider=mock_ollama_provider,
            session_service=session_service,
            model_router=router,
        )
        model_service = ModelService(mock_ollama_provider)
        rag_service = RAGService()

        tool_registry = ToolRegistry()
        for tool in BUILTIN_TOOLS:
            tool_registry.register(tool)
        agent_service = AgentService(
            provider=mock_ollama_provider,
            tool_registry=tool_registry,
            model_router=router,
        )

        app.dependency_overrides[get_ollama_provider] = lambda: mock_ollama_provider
        app.dependency_overrides[get_redis_client] = lambda: mock_redis
        app.dependency_overrides[get_session_service] = lambda: session_service
        app.dependency_overrides[get_llm_service] = lambda: llm_service
        app.dependency_overrides[get_model_service] = lambda: model_service
        app.dependency_overrides[get_rag_service] = lambda: rag_service
        app.dependency_overrides[get_agent_service] = lambda: agent_service

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            yield ac

        app.dependency_overrides.clear()
