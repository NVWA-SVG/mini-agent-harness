"""Base tool abstraction and runtime-injected ToolContext (RBAC-style isolation)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

if TYPE_CHECKING:
    from mini_agent.tools.todo import TodoStore


@dataclass
class ToolContext:
    """Trusted execution context injected strictly by AgentRuntime.

    Identity/isolation fields (user_id, session_id) live here and MUST NEVER be
    exposed in any tool's public JSON Schema.
    """

    user_id: str
    session_id: str
    todo_store: TodoStore
    docs_dir: Path | None = None


class BaseTool(ABC):
    name: str
    description: str
    args_schema: type[BaseModel]

    @abstractmethod
    def execute(self, args: BaseModel, ctx: ToolContext) -> Any:
        """Execute the tool with validated arguments and trusted context."""

    def to_openai_schema(self) -> dict[str, Any]:
        """Export OpenAI-compatible function tool schema with clean parameter definitions."""
        raw_schema = self.args_schema.model_json_schema()
        parameters: dict[str, Any] = {
            "type": "object",
            "properties": raw_schema.get("properties", {}),
            "required": raw_schema.get("required", []),
            "additionalProperties": False,
        }
        if "$defs" in raw_schema:
            parameters["$defs"] = raw_schema["$defs"]
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": parameters,
            },
        }
