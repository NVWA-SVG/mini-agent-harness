"""Parse raw LLM responses into structured thoughts, tool calls, and final answers."""

from __future__ import annotations

import json
import re
from typing import Any

from mini_agent.types import LLMResponse, ParsedOutput, ToolCall

_THOUGHT_TAG_RE = re.compile(r"<(?:thought|think)>(.*?)</(?:thought|think)>", re.DOTALL | re.IGNORECASE)


def parse_tool_arguments(raw_arguments: str) -> tuple[dict[str, Any] | None, str | None]:
    """Safely parse JSON tool arguments; return (args_dict, error_message)."""
    if raw_arguments is None or raw_arguments.strip() == "":
        return {}, None
    try:
        parsed = json.loads(raw_arguments)
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON arguments at pos {exc.pos}: {exc.msg}"
    if not isinstance(parsed, dict):
        return None, f"Tool arguments must be a JSON object, got {type(parsed).__name__}."
    return parsed, None


def parse_llm_response(response: LLMResponse) -> ParsedOutput:
    """Extract thought (for trace only), parsed tool calls, and clean final answer."""
    thoughts: list[str] = []
    if response.reasoning_content and response.reasoning_content.strip():
        thoughts.append(response.reasoning_content.strip())

    raw_content = response.content or ""
    for match in _THOUGHT_TAG_RE.finditer(raw_content):
        inner = match.group(1).strip()
        if inner:
            thoughts.append(inner)
    clean_answer = _THOUGHT_TAG_RE.sub("", raw_content).strip()

    tool_calls: list[ToolCall] = []
    for idx, tc in enumerate(response.tool_calls or []):
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "").strip()
        raw_args = fn.get("arguments")
        if not isinstance(raw_args, str):
            raw_args = json.dumps(raw_args, ensure_ascii=False) if raw_args is not None else "{}"
        parsed_args, parse_error = parse_tool_arguments(raw_args)
        tool_calls.append(
            ToolCall(
                id=str(tc.get("id") or f"call_{idx}"),
                name=name,
                raw_arguments=raw_args,
                arguments=parsed_args,
                parse_error=parse_error,
            )
        )

    thought = "\n".join(thoughts) if thoughts else None
    return ParsedOutput(
        thought=thought,
        tool_calls=tool_calls,
        final_answer=clean_answer,
    )
