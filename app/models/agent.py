"""
Agent schemas — request/response models for the agentic tool calling system.
"""

from pydantic import BaseModel, Field


class ToolDefinition(BaseModel):
    """Schema describing a tool the agent can call."""

    name: str = Field(..., description="Tool name")
    description: str = Field(..., description="What this tool does")
    parameters: dict = Field(default_factory=dict, description="JSON Schema describing parameters")


class ToolCall(BaseModel):
    """A tool call made by the agent."""

    tool: str = Field(..., description="Tool name")
    arguments: dict = Field(default_factory=dict, description="Tool arguments")


class ToolResult(BaseModel):
    """Result of executing a tool."""

    tool: str
    result: str
    success: bool = True


class AgentStep(BaseModel):
    """A single step in the agent's execution."""

    step: int
    thought: str | None = None
    tool_call: ToolCall | None = None
    tool_result: ToolResult | None = None
    response: str | None = None


class AgentRequest(BaseModel):
    """Agent execution request."""

    goal: str = Field(..., min_length=1, description="What the agent should accomplish")
    session_id: str | None = Field(default=None, description="Session ID for memory")
    tools: list[str] | None = Field(default=None, description="Tool names to enable (None = all)")
    max_steps: int = Field(default=5, ge=1, le=20, description="Max reasoning steps")
    model: str | None = Field(default=None, description="Override model")


class AgentResponse(BaseModel):
    """Agent execution result."""

    answer: str
    steps: list[AgentStep]
    total_steps: int
    session_id: str | None = None
    model: str
