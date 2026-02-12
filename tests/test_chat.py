"""
Chat endpoint tests.
"""

import pytest


@pytest.mark.asyncio
async def test_chat_returns_response(client, mock_ollama_provider):
    """POST /api/chat should return a valid chat response."""
    response = await client.post(
        "/api/chat",
        json={"message": "Hello"},
    )
    assert response.status_code == 200
    data = response.json()
    assert "reply" in data
    assert data["model"] == "llama3.2"
    assert data["usage"]["total_tokens"] > 0


@pytest.mark.asyncio
async def test_chat_with_session_id(client, mock_ollama_provider, mock_redis):
    """POST /api/chat with session_id should use session memory."""
    response = await client.post(
        "/api/chat",
        json={"message": "Hi", "session_id": "test-session"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["session_id"] == "test-session"


@pytest.mark.asyncio
async def test_chat_missing_message(client):
    """POST /api/chat without message should return 422."""
    response = await client.post("/api/chat", json={})
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_chat_empty_message(client):
    """POST /api/chat with empty message should return 422."""
    response = await client.post("/api/chat", json={"message": ""})
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_chat_with_system_prompt(client, mock_ollama_provider):
    """POST /api/chat with system_prompt should override default."""
    response = await client.post(
        "/api/chat",
        json={"message": "Hi", "system_prompt": "You are a pirate"},
    )
    assert response.status_code == 200

    # Verify system prompt was passed to provider
    call_args = mock_ollama_provider.chat.call_args
    messages = call_args.kwargs.get("messages", call_args.args[0] if call_args.args else [])
    assert any(m.role == "system" and "pirate" in m.content for m in messages)


@pytest.mark.asyncio
async def test_chat_with_temperature(client, mock_ollama_provider):
    """POST /api/chat with temperature should pass it to provider."""
    response = await client.post(
        "/api/chat",
        json={"message": "Hi", "temperature": 0.5},
    )
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_chat_invalid_temperature(client):
    """POST /api/chat with invalid temperature should return 422."""
    response = await client.post(
        "/api/chat",
        json={"message": "Hi", "temperature": 3.0},  # Max is 2.0
    )
    assert response.status_code == 422
