"""
Health endpoint tests.
"""

import pytest


@pytest.mark.asyncio
async def test_health_check(client, mock_ollama_provider, mock_redis):
    """GET /health should return service status."""
    response = await client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["service"] == "llm-service"
    assert "status" in data
    assert "ollama" in data
    assert "redis" in data
    assert "timestamp" in data


@pytest.mark.asyncio
async def test_health_check_shows_models(client, mock_ollama_provider):
    """GET /health should list available models when Ollama is healthy."""
    mock_ollama_provider.health_check.return_value = True
    mock_ollama_provider.list_models.return_value = [{"name": "llama3.2", "size": 2000000000}]
    response = await client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "llama3.2" in data["ollama_models"]


@pytest.mark.asyncio
async def test_health_degraded_when_ollama_down(client, mock_ollama_provider, mock_redis):
    """GET /health should return degraded when Ollama is down."""
    mock_ollama_provider.health_check.return_value = False
    mock_redis.ping.return_value = True
    response = await client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "degraded"
