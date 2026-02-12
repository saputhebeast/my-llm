"""
Session endpoint tests.
"""

import json

import pytest


@pytest.mark.asyncio
async def test_list_sessions_empty(client, mock_redis):
    """GET /api/sessions should return empty list when no sessions."""
    mock_redis.smembers.return_value = set()
    response = await client.get("/api/sessions")
    assert response.status_code == 200
    data = response.json()
    assert data["sessions"] == []
    assert data["total"] == 0


@pytest.mark.asyncio
async def test_get_session_not_found(client, mock_redis):
    """GET /api/sessions/{id} should return 404 for missing session."""
    mock_redis.get.return_value = None
    response = await client.get("/api/sessions/nonexistent")
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_delete_session_not_found(client, mock_redis):
    """DELETE /api/sessions/{id} should return 404 for missing session."""
    mock_redis.delete.return_value = 0
    response = await client.delete("/api/sessions/nonexistent")
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_get_session_found(client, mock_redis):
    """GET /api/sessions/{id} should return session when found."""
    session_data = {
        "session_id": "test-1",
        "messages": [{"role": "user", "content": "Hello"}],
        "system_prompt": None,
        "model": "llama3.2",
        "created_at": "2024-01-01T00:00:00",
        "updated_at": "2024-01-01T00:00:00",
        "total_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "message_count": 1,
    }
    mock_redis.get.return_value = json.dumps(session_data).encode()
    response = await client.get("/api/sessions/test-1")
    assert response.status_code == 200
    data = response.json()
    assert data["session_id"] == "test-1"
    assert data["message_count"] == 1


@pytest.mark.asyncio
async def test_delete_session_success(client, mock_redis):
    """DELETE /api/sessions/{id} should return success when found."""
    mock_redis.delete.return_value = 1
    response = await client.delete("/api/sessions/test-1")
    assert response.status_code == 200
    data = response.json()
    assert data["deleted"] is True
