"""Core data structures for messages, tool calls, state, and execution traces."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal


Role = Literal["system", "user", "assistant", "tool"]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class ToolCall:
    id: str
    name: str
    raw_arguments: str
    arguments: dict[str, Any] | None = None
    parse_error: str | None = None

    def to_openai_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.raw_arguments,
            },
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "raw_arguments": self.raw_arguments,
            "arguments": self.arguments,
            "parse_error": self.parse_error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolCall:
        return cls(
            id=str(data["id"]),
            name=str(data["name"]),
            raw_arguments=str(data.get("raw_arguments", "")),
            arguments=data.get("arguments"),
            parse_error=data.get("parse_error"),
        )


@dataclass
class ToolResult:
    tool_call_id: str
    name: str
    ok: bool
    content: str
    error_type: str | None = None
    duration_ms: float = 0.0
    truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_call_id": self.tool_call_id,
            "name": self.name,
            "ok": self.ok,
            "content": self.content,
            "error_type": self.error_type,
            "duration_ms": round(self.duration_ms, 2),
            "truncated": self.truncated,
        }


@dataclass
class Message:
    role: Role
    content: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None
    name: str | None = None
    turn_id: int | None = None
    timestamp: str = field(default_factory=utc_now_iso)

    def to_openai_dict(self) -> dict[str, Any]:
        """Serialize to OpenAI-compatible payload dict.

        Note: reasoning_content is intentionally never stored on Message so it is
        never echoed back across turns to providers that reject or degrade on it.
        """
        payload: dict[str, Any] = {"role": self.role}
        if self.role == "assistant" and self.tool_calls:
            payload["content"] = self.content or ""
            payload["tool_calls"] = self.tool_calls
        else:
            payload["content"] = self.content if self.content is not None else ""
        if self.tool_call_id is not None:
            payload["tool_call_id"] = self.tool_call_id
        if self.name is not None:
            payload["name"] = self.name
        return payload

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp,
        }
        if self.tool_calls is not None:
            data["tool_calls"] = self.tool_calls
        if self.tool_call_id is not None:
            data["tool_call_id"] = self.tool_call_id
        if self.name is not None:
            data["name"] = self.name
        if self.turn_id is not None:
            data["turn_id"] = self.turn_id
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Message:
        return cls(
            role=data["role"],
            content=data.get("content"),
            tool_calls=data.get("tool_calls"),
            tool_call_id=data.get("tool_call_id"),
            name=data.get("name"),
            turn_id=data.get("turn_id"),
            timestamp=data.get("timestamp") or utc_now_iso(),
        )


@dataclass
class LLMResponse:
    content: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    reasoning_content: str | None = None
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cache_hit_tokens: int = 0
    cache_miss_tokens: int = 0
    latency_ms: float = 0.0
    raw_model: str = ""


@dataclass
class ParsedOutput:
    thought: str | None
    tool_calls: list[ToolCall]
    final_answer: str


@dataclass
class HarnessState:
    user_id: str
    session_id: str
    running_summary: str = ""
    messages: list[Message] = field(default_factory=list)
    compacted_turns: int = 0
    total_turns: int = 0
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)


@dataclass
class StepTrace:
    trace_id: str
    user_id: str
    session_id: str
    turn_id: int
    step: int
    event_type: str  # "llm" | "tool" | "compaction" | "loop_break" | "final" | "error"
    timestamp: str = field(default_factory=utc_now_iso)
    llm_ms: float | None = None
    tool_ms: float | None = None
    usage: dict[str, int] | None = None
    reasoning: str | None = None
    tool_call: dict[str, Any] | None = None
    tool_result: dict[str, Any] | None = None
    compacted: bool = False
    error_type: str | None = None
    detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "trace_id": self.trace_id,
            "user_id": self.user_id,
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "step": self.step,
            "event_type": self.event_type,
            "timestamp": self.timestamp,
        }
        if self.llm_ms is not None:
            data["llm_ms"] = round(self.llm_ms, 2)
        if self.tool_ms is not None:
            data["tool_ms"] = round(self.tool_ms, 2)
        if self.usage is not None:
            data["usage"] = self.usage
        if self.reasoning is not None:
            data["reasoning"] = self.reasoning
        if self.tool_call is not None:
            data["tool_call"] = self.tool_call
        if self.tool_result is not None:
            data["tool_result"] = self.tool_result
        if self.compacted:
            data["compacted"] = True
        if self.error_type is not None:
            data["error_type"] = self.error_type
        if self.detail is not None:
            data["detail"] = self.detail
        return data


@dataclass
class TurnResult:
    session_id: str
    turn_id: int
    trace_id: str
    answer: str
    steps: int
    compacted: bool
    stopped_reason: Literal["completed", "max_steps", "loop_detected", "error", "empty_input"]
    tool_calls_made: list[str] = field(default_factory=list)
