"""
Built-in tools — available out of the box.

These are general-purpose tools useful for any agent.
Domain-specific tools (calendar, shopping, etc.) are registered
by the client bots via the API.
"""

import json
import math
from datetime import UTC, datetime

from app.tools import Tool


class CalculateTool(Tool):
    """Evaluate mathematical expressions safely."""

    name = "calculate"
    description = (
        "Evaluate a mathematical expression. "
        "Use for any math: arithmetic, percentages, conversions."
    )
    parameters = {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "Math expression to evaluate, e.g. '15 * 249 / 100' or 'sqrt(144)'",
            }
        },
        "required": ["expression"],
    }

    async def execute(self, **kwargs: object) -> str:
        expr = str(kwargs.get("expression", ""))
        if not expr:
            return "Error: No expression provided"

        # Safe math evaluation — only allow math operations
        allowed = {
            "abs": abs,
            "round": round,
            "min": min,
            "max": max,
            "sum": sum,
            "pow": pow,
            "sqrt": math.sqrt,
            "log": math.log,
            "log10": math.log10,
            "ceil": math.ceil,
            "floor": math.floor,
            "pi": math.pi,
            "e": math.e,
        }
        try:
            result = eval(expr, {"__builtins__": {}}, allowed)  # noqa: S307
            return str(result)
        except Exception as e:
            return f"Error: {e}"


class DateTimeTool(Tool):
    """Get current date and time."""

    name = "datetime_now"
    description = (
        "Get the current date and time. "
        "Use when the user asks about today's date, current time, or day of the week."
    )
    parameters = {
        "type": "object",
        "properties": {
            "timezone": {
                "type": "string",
                "description": "Timezone like 'UTC', 'US/Eastern'. Default: UTC",
            }
        },
    }

    async def execute(self, **kwargs: object) -> str:
        tz_name = str(kwargs.get("timezone", "UTC"))
        now = datetime.now(UTC)
        return json.dumps(
            {
                "datetime": now.isoformat(),
                "date": now.strftime("%Y-%m-%d"),
                "time": now.strftime("%H:%M:%S"),
                "day": now.strftime("%A"),
                "timezone": tz_name,
            }
        )


class JsonExtractTool(Tool):
    """Extract fields from JSON data."""

    name = "json_extract"
    description = "Extract specific fields from a JSON string. Useful for parsing structured data."
    parameters = {
        "type": "object",
        "properties": {
            "json_string": {
                "type": "string",
                "description": "The JSON string to parse",
            },
            "fields": {
                "type": "array",
                "items": {"type": "string"},
                "description": "List of field names to extract",
            },
        },
        "required": ["json_string"],
    }

    async def execute(self, **kwargs: object) -> str:
        json_str = str(kwargs.get("json_string", "{}"))
        fields = kwargs.get("fields")

        try:
            data = json.loads(json_str)
        except json.JSONDecodeError as e:
            return f"Error: Invalid JSON — {e}"

        if fields and isinstance(fields, list):
            extracted = {f: data.get(f) for f in fields if f in data}
            return json.dumps(extracted)
        return json.dumps(data)


# All built-in tools
BUILTIN_TOOLS = [
    CalculateTool(),
    DateTimeTool(),
    JsonExtractTool(),
]
