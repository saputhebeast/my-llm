"""
Model router — routes tasks to the optimal Ollama model.

Simple strategy: small model for cheap tasks, large model for reasoning/agents.
Explicit model in request always takes precedence.
"""

import structlog

from app.config import settings

logger = structlog.get_logger()

# Task → model mapping
ROUTING_MAP: dict[str, str] = {
    "chat": "small",
    "classify": "small",
    "summarize": "small",
    "extract": "small",
    "reason": "large",
    "agent": "large",
    "code": "large",
}


class ModelRouter:
    """Routes tasks to the optimal model based on task type."""

    def __init__(self) -> None:
        self._small = settings.ollama_default_model
        self._large = settings.ollama_large_model

    def route(self, task_type: str | None = None, explicit_model: str | None = None) -> str:
        """
        Determine which model to use.

        Priority:
        1. Explicit model in request
        2. Task-type routing
        3. Default (small) model
        """
        if explicit_model:
            return explicit_model

        if task_type:
            size_class = ROUTING_MAP.get(task_type, "small")
            model = self._large if size_class == "large" else self._small
            logger.debug("model_routed", task_type=task_type, model=model)
            return model

        return self._small
