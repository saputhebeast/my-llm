"""
Chat request/response schemas.
"""

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """A single message in a conversation."""

    role: str = Field(
        ...,
        description="Message role: 'system', 'user', or 'assistant'",
        pattern="^(system|user|assistant)$",
    )
    content: str = Field(..., min_length=1, description="Message content")


class ChatRequest(BaseModel):
    """Chat API request body."""

    message: str = Field(..., min_length=1, description="User message")
    session_id: str | None = Field(default=None, description="Session ID for conversation memory")
    system_prompt: str | None = Field(
        default=None, description="Override system prompt for this request"
    )
    model: str | None = Field(default=None, description="Ollama model name (overrides routing)")
    task_type: str | None = Field(
        default=None,
        description="Task type for model routing: chat, classify, summarize, reason, agent, code",
    )
    temperature: float | None = Field(
        default=None, ge=0.0, le=2.0, description="Sampling temperature"
    )
    response_format: str | None = Field(
        default=None,
        description="Response format: 'json' for JSON output",
        pattern="^(json|text)$",
    )


class TokenUsage(BaseModel):
    """Token usage statistics."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatResponse(BaseModel):
    """Chat API response body."""

    reply: str
    session_id: str | None = None
    model: str
    usage: TokenUsage = Field(default_factory=TokenUsage)


class StreamChunk(BaseModel):
    """A single chunk in a streaming response."""

    content: str
    done: bool = False
    session_id: str | None = None
    model: str | None = None
    usage: TokenUsage | None = None
