"""
Auth and rate limiting tests.
"""

from unittest.mock import AsyncMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from app.models.chat import TokenUsage


def _make_app_with_auth(api_key, mock_redis, mock_provider=None, rate_limit_rpm=10):
    """Helper to create an app with auth enabled and mocked deps."""
    from app.dependencies import (
        get_llm_service,
        get_model_service,
        get_ollama_provider,
        get_redis_client,
        get_session_service,
    )
    from app.main import create_app
    from app.services.llm_service import LLMService
    from app.services.model_service import ModelService
    from app.services.session_service import SessionService

    if mock_provider is None:
        mock_provider = AsyncMock()
        mock_provider.name = "ollama"
        mock_provider._default_model = "llama3.2"
        mock_provider.chat.return_value = (
            "Test reply",
            TokenUsage(prompt_tokens=5, completion_tokens=3, total_tokens=8),
        )
        mock_provider.health_check.return_value = True
        mock_provider.list_models.return_value = []

    app = create_app()

    session_service = SessionService(mock_redis)
    llm_service = LLMService(provider=mock_provider, session_service=session_service)
    model_service = ModelService(mock_provider)

    app.dependency_overrides[get_ollama_provider] = lambda: mock_provider
    app.dependency_overrides[get_redis_client] = lambda: mock_redis
    app.dependency_overrides[get_session_service] = lambda: session_service
    app.dependency_overrides[get_llm_service] = lambda: llm_service
    app.dependency_overrides[get_model_service] = lambda: model_service

    return app


@pytest.mark.asyncio
async def test_auth_disabled_allows_all(client):
    """When API_KEY is empty, all requests should pass without auth."""
    response = await client.post(
        "/api/chat",
        json={"message": "Hello"},
    )
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_health_exempt_from_auth():
    """Health endpoint should always be accessible regardless of auth."""
    mock_redis = AsyncMock()
    mock_redis.ping.return_value = True
    mock_redis.exists.return_value = False

    with (
        patch("app.config.settings") as s,
        patch("app.middleware.auth.get_redis_client", return_value=mock_redis),
    ):
        s.api_key = "secret"
        s.rate_limit_rpm = 10
        s.rate_limit_block_after = 3
        s.port = 3001
        s.environment = "test"
        s.log_level = "WARNING"
        s.is_production = False
        s.ollama_url = "http://localhost:11434"
        s.ollama_default_model = "llama3.2"
        s.ollama_timeout = 30
        s.ollama_max_retries = 1
        s.redis_url = "redis://localhost:6379"
        s.session_ttl = 3600
        s.max_session_messages = 50
        s.max_sessions = 100
        s.cors_origins = ["*"]

        app = _make_app_with_auth("secret", mock_redis)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            response = await ac.get("/health")
            assert response.status_code == 200


@pytest.mark.asyncio
async def test_valid_api_key_passes():
    """Request with valid API key should pass auth."""
    mock_redis = AsyncMock()
    mock_redis.ping.return_value = True
    mock_redis.exists.return_value = False
    mock_redis.get.return_value = None
    mock_redis.setex.return_value = True
    mock_redis.sadd.return_value = True

    with (
        patch("app.config.settings") as s,
        patch("app.middleware.auth.get_redis_client", return_value=mock_redis),
    ):
        s.api_key = "my-secret"
        s.rate_limit_rpm = 10
        s.rate_limit_block_after = 3
        s.port = 3001
        s.environment = "test"
        s.log_level = "WARNING"
        s.is_production = False
        s.ollama_url = "http://localhost:11434"
        s.ollama_default_model = "llama3.2"
        s.ollama_timeout = 30
        s.ollama_max_retries = 1
        s.redis_url = "redis://localhost:6379"
        s.session_ttl = 3600
        s.max_session_messages = 50
        s.max_sessions = 100
        s.cors_origins = ["*"]

        app = _make_app_with_auth("my-secret", mock_redis)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            response = await ac.post(
                "/api/chat",
                json={"message": "Hello"},
                headers={"X-API-Key": "my-secret"},
            )
            assert response.status_code == 200


@pytest.mark.asyncio
async def test_rate_limit_exceeded():
    """Exceeding rate limit should return 429."""
    mock_redis = AsyncMock()
    mock_redis.ping.return_value = True
    mock_redis.exists.return_value = False
    mock_redis.incr.return_value = 100  # Way over limit

    with (
        patch("app.config.settings") as s,
        patch("app.middleware.auth.get_redis_client", return_value=mock_redis),
    ):
        s.api_key = "my-secret"
        s.rate_limit_rpm = 2
        s.rate_limit_block_after = 3
        s.port = 3001
        s.environment = "test"
        s.log_level = "WARNING"
        s.is_production = False
        s.ollama_url = "http://localhost:11434"
        s.ollama_default_model = "llama3.2"
        s.ollama_timeout = 30
        s.ollama_max_retries = 1
        s.redis_url = "redis://localhost:6379"
        s.session_ttl = 3600
        s.max_session_messages = 50
        s.max_sessions = 100
        s.cors_origins = ["*"]

        app = _make_app_with_auth("my-secret", mock_redis)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            response = await ac.post(
                "/api/chat",
                json={"message": "Hello"},
            )
            assert response.status_code == 429


@pytest.mark.asyncio
async def test_blocked_ip_rejected():
    """Blocked IP should get 403."""
    mock_redis = AsyncMock()
    mock_redis.ping.return_value = True
    mock_redis.exists.return_value = True  # IP is blocked

    with (
        patch("app.config.settings") as s,
        patch("app.middleware.auth.get_redis_client", return_value=mock_redis),
    ):
        s.api_key = "my-secret"
        s.rate_limit_rpm = 10
        s.rate_limit_block_after = 3
        s.port = 3001
        s.environment = "test"
        s.log_level = "WARNING"
        s.is_production = False
        s.ollama_url = "http://localhost:11434"
        s.ollama_default_model = "llama3.2"
        s.ollama_timeout = 30
        s.ollama_max_retries = 1
        s.redis_url = "redis://localhost:6379"
        s.session_ttl = 3600
        s.max_session_messages = 50
        s.max_sessions = 100
        s.cors_origins = ["*"]

        app = _make_app_with_auth("my-secret", mock_redis)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            response = await ac.post(
                "/api/chat",
                json={"message": "Hello"},
            )
            assert response.status_code == 403
