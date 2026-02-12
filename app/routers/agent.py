"""
Agent router — execute agentic tasks with tool calling.
"""

from fastapi import APIRouter, Depends

from app.dependencies import get_agent_service
from app.models.agent import AgentRequest, AgentResponse
from app.services.agent_service import AgentService

router = APIRouter(prefix="/api/agent", tags=["agent"])


@router.post("/run", response_model=AgentResponse)
async def run_agent(
    request: AgentRequest,
    agent_service: AgentService = Depends(get_agent_service),
) -> AgentResponse:
    """
    Execute an agent to accomplish a goal.

    The agent uses a ReAct loop:
    1. Think about the goal
    2. Optionally call a tool
    3. Observe the tool result
    4. Repeat until done or max steps
    """
    return await agent_service.run(request)


@router.get("/tools")
async def list_tools(
    agent_service: AgentService = Depends(get_agent_service),
) -> dict:
    """List all available agent tools."""
    tools = agent_service._tools.schemas()
    return {"tools": tools, "count": len(tools)}
