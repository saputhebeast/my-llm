"""
Tool base class and registry.

Every tool is a simple class with:
- name, description, parameters (JSON Schema)
- execute(**kwargs) -> str

Tools are registered in the ToolRegistry, which the agent uses
to discover available tools and execute them.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import structlog

logger = structlog.get_logger()


class Tool(ABC):
    """Base class for agent tools."""

    name: str
    description: str
    parameters: dict  # JSON Schema for the tool's parameters

    @abstractmethod
    async def execute(self, **kwargs: object) -> str:
        """Execute the tool and return a string result."""
        ...

    def schema(self) -> dict:
        """Return the tool schema for the LLM prompt."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


class ToolRegistry:
    """Registry of available tools."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        """Register a tool."""
        self._tools[tool.name] = tool
        logger.info("tool_registered", tool=tool.name)

    def get(self, name: str) -> Tool | None:
        """Get a tool by name."""
        return self._tools.get(name)

    def list_tools(self, filter_names: list[str] | None = None) -> list[Tool]:
        """List tools, optionally filtered by name."""
        if filter_names:
            return [t for n, t in self._tools.items() if n in filter_names]
        return list(self._tools.values())

    def schemas(self, filter_names: list[str] | None = None) -> list[dict]:
        """Get schemas for all (or filtered) tools — used in agent prompts."""
        return [t.schema() for t in self.list_tools(filter_names)]
