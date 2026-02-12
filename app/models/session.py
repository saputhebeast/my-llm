"""
Session schemas.
"""

from datetime import datetime

from pydantic import BaseModel, Field

from .chat import ChatMessage, TokenUsage


class Session(BaseModel):
    """A conversation session with message history."""

    session_id: str
    messages: list[ChatMessage] = Field(default_factory=list)
    system_prompt: str | None = None
    model: str | None = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    total_usage: TokenUsage = Field(default_factory=TokenUsage)
    message_count: int = 0


class SessionSummary(BaseModel):
    """Lightweight session info for listing."""

    session_id: str
    message_count: int
    model: str | None = None
    created_at: datetime
    updated_at: datetime


class SessionListResponse(BaseModel):
    """Response for listing sessions."""

    sessions: list[SessionSummary]
    total: int
