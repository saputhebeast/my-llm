"""
Agent service — ReAct-style agent loop with tool calling.

The agent works by:
1. Building a system prompt that describes available tools
2. Sending the user's goal to the LLM
3. Parsing the LLM's response for tool calls (JSON format)
4. Executing the tool and feeding result back to the LLM
5. Repeating until the LLM produces a final answer or max steps reached
"""

from __future__ import annotations

import json
import re

import structlog

from app.models.agent import AgentRequest, AgentResponse, AgentStep, ToolCall, ToolResult
from app.models.chat import ChatMessage
from app.providers.ollama_provider import OllamaProvider
from app.services.model_router import ModelRouter
from app.tools import ToolRegistry

logger = structlog.get_logger()

AGENT_SYSTEM_PROMPT = """You are an AI agent that can use tools to accomplish tasks.

## Available Tools
{tool_descriptions}

## How to Use Tools
When you need to use a tool, respond with EXACTLY this JSON format on its own line:
```tool_call
{{"tool": "tool_name", "arguments": {{"arg1": "value1"}}}}
```

## Rules
1. Think step by step before acting.
2. Use tools when needed — don't guess at information you can look up.
3. After getting a tool result, reflect on it and decide next steps.
4. When you have enough information, give your FINAL answer directly (no tool_call block).
5. Be concise and direct in your final answer.
"""


class AgentService:
    """ReAct agent with tool calling support."""

    def __init__(
        self,
        provider: OllamaProvider,
        tool_registry: ToolRegistry,
        model_router: ModelRouter,
    ) -> None:
        self._provider = provider
        self._tools = tool_registry
        self._router = model_router

    async def run(self, request: AgentRequest) -> AgentResponse:
        """Execute the agent loop."""
        model = self._router.route(task_type="agent", explicit_model=request.model)
        tools = self._tools.list_tools(request.tools)

        # Build tool descriptions for the system prompt
        tool_desc = "\n".join(
            f"- **{t.name}**: {t.description}\n  Parameters: {json.dumps(t.parameters)}"
            for t in tools
        )
        system_prompt = AGENT_SYSTEM_PROMPT.format(tool_descriptions=tool_desc)

        messages: list[ChatMessage] = [
            ChatMessage(role="system", content=system_prompt),
            ChatMessage(role="user", content=request.goal),
        ]

        steps: list[AgentStep] = []

        for step_num in range(1, request.max_steps + 1):
            logger.info("agent_step", step=step_num, model=model)

            # Call the LLM
            reply, usage = await self._provider.chat(
                messages=messages,
                model=model,
                temperature=0.1,  # Low temp for deterministic tool calling
            )

            # Check if the LLM wants to call a tool
            tool_call = self._parse_tool_call(reply)

            if tool_call:
                # Execute the tool
                tool = self._tools.get(tool_call.tool)
                if tool:
                    try:
                        result_str = await tool.execute(**tool_call.arguments)
                        tool_result = ToolResult(
                            tool=tool_call.tool, result=result_str, success=True
                        )
                    except Exception as e:
                        tool_result = ToolResult(
                            tool=tool_call.tool, result=f"Error: {e}", success=False
                        )
                else:
                    tool_result = ToolResult(
                        tool=tool_call.tool,
                        result=f"Error: Unknown tool '{tool_call.tool}'",
                        success=False,
                    )

                steps.append(
                    AgentStep(
                        step=step_num,
                        thought=self._extract_thought(reply),
                        tool_call=tool_call,
                        tool_result=tool_result,
                    )
                )

                # Feed the tool result back to the LLM
                messages.append(ChatMessage(role="assistant", content=reply))
                messages.append(
                    ChatMessage(
                        role="user",
                        content=f"Tool result from {tool_call.tool}: {tool_result.result}",
                    )
                )

                logger.info(
                    "tool_executed",
                    tool=tool_call.tool,
                    success=tool_result.success,
                    step=step_num,
                )
            else:
                # No tool call — this is the final answer
                steps.append(
                    AgentStep(
                        step=step_num,
                        response=reply,
                    )
                )

                logger.info("agent_complete", steps=step_num, model=model)

                return AgentResponse(
                    answer=reply,
                    steps=steps,
                    total_steps=step_num,
                    session_id=request.session_id,
                    model=model,
                )

        # Max steps reached — return last response
        final_answer = steps[-1].response or "I reached the maximum number of steps."
        return AgentResponse(
            answer=final_answer,
            steps=steps,
            total_steps=len(steps),
            session_id=request.session_id,
            model=model,
        )

    def _parse_tool_call(self, text: str) -> ToolCall | None:
        """Extract a tool call JSON from the LLM response."""
        # Look for ```tool_call ... ``` blocks
        pattern = r"```tool_call\s*\n?(.*?)\n?\s*```"
        match = re.search(pattern, text, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(1).strip())
                return ToolCall(tool=data["tool"], arguments=data.get("arguments", {}))
            except (json.JSONDecodeError, KeyError):
                pass

        # Fallback: look for raw JSON with "tool" key
        pattern2 = r'\{[^{}]*"tool"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{[^}]*\}[^}]*\}'
        match2 = re.search(pattern2, text)
        if match2:
            try:
                data = json.loads(match2.group(0))
                return ToolCall(tool=data["tool"], arguments=data.get("arguments", {}))
            except (json.JSONDecodeError, KeyError):
                pass

        return None

    def _extract_thought(self, text: str) -> str | None:
        """Extract the thinking/reasoning part before a tool call."""
        # Everything before the tool_call block is the "thought"
        pattern = r"```tool_call"
        match = re.search(pattern, text)
        if match:
            thought = text[: match.start()].strip()
            return thought if thought else None
        return None
