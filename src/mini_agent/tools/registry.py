"""Tool registry with KV-cache-stable schema ordering, validation, and bounded outputs."""

from __future__ import annotations

import json
import time
from typing import Any

from pydantic import ValidationError

from mini_agent.tools.base import BaseTool, ToolContext
from mini_agent.types import ToolCall, ToolResult


def truncate_bounded_output(text: str, max_chars: int = 2000) -> tuple[str, bool]:
    """Keep 60% head + 40% tail when tool output exceeds max_chars."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text, False
    head_len = int(max_chars * 0.6)
    tail_len = max(0, max_chars - head_len - 40)
    omitted = len(text) - head_len - tail_len
    marker = f"\n... [truncated {omitted} chars] ...\n"
    if tail_len > 0:
        return f"{text[:head_len]}{marker}{text[-tail_len:]}", True
    return f"{text[:head_len]}{marker}", True


def _error_payload(error_type: str, message: str, hint: str) -> str:
    return json.dumps(
        {
            "ok": False,
            "error_type": error_type,
            "error": message,
            "hint": hint,
        },
        ensure_ascii=False,
    )


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered.")
        self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool | None:
        return self._tools.get(name)

    def list_names(self) -> list[str]:
        return sorted(self._tools.keys())

    def get_schemas(self) -> list[dict[str, Any]]:
        """Return schemas sorted by tool name so the LLM prompt prefix stays cache-stable."""
        return [self._tools[name].to_openai_schema() for name in self.list_names()]

    def execute(
        self,
        tool_call: ToolCall,
        ctx: ToolContext,
        max_output_chars: int = 2000,
    ) -> ToolResult:
        start = time.perf_counter()

        def _finish(
            ok: bool,
            content: str,
            error_type: str | None = None,
            truncated: bool = False,
        ) -> ToolResult:
            return ToolResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                ok=ok,
                content=content,
                error_type=error_type,
                duration_ms=(time.perf_counter() - start) * 1000.0,
                truncated=truncated,
            )

        if tool_call.parse_error:
            return _finish(
                ok=False,
                error_type="arg_parse_error",
                content=_error_payload(
                    "arg_parse_error",
                    tool_call.parse_error,
                    "Return valid JSON object matching the tool parameter schema.",
                ),
            )

        tool = self.get(tool_call.name)
        if tool is None:
            available = ", ".join(self.list_names())
            return _finish(
                ok=False,
                error_type="unknown_tool",
                content=_error_payload(
                    "unknown_tool",
                    f"Tool '{tool_call.name}' does not exist.",
                    f"Choose one of the available tools: {available}.",
                ),
            )

        try:
            validated_args = tool.args_schema.model_validate(tool_call.arguments or {})
        except ValidationError as exc:
            return _finish(
                ok=False,
                error_type="arg_validation_error",
                content=_error_payload(
                    "arg_validation_error",
                    exc.errors(include_url=False).__repr__(),
                    "Fix the argument names/types according to the tool schema and retry.",
                ),
            )

        try:
            raw_result = tool.execute(validated_args, ctx)
            if isinstance(raw_result, str):
                serialized = raw_result
            else:
                serialized = json.dumps(raw_result, ensure_ascii=False)
            bounded, truncated = truncate_bounded_output(serialized, max_chars=max_output_chars)
            return _finish(ok=True, content=bounded, truncated=truncated)
        except Exception as exc:
            return _finish(
                ok=False,
                error_type="tool_execution_error",
                content=_error_payload(
                    "tool_execution_error",
                    f"{type(exc).__name__}: {exc}",
                    "Inspect the error message and adjust arguments or try another approach.",
                ),
            )
