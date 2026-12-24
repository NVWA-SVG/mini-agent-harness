"""KV-cache-friendly context assembly and high-watermark atomic compaction."""

from __future__ import annotations

import copy
import json
import math
from typing import Any

from mini_agent.llm.base import LLMProvider
from mini_agent.types import HarnessState, Message

DEFAULT_SYSTEM_PROMPT = (
    "You are a concise, reliable AI assistant running inside a minimal Agent Harness. "
    "Use the provided tools when you need external facts, calculations, document reads, "
    "or to manage the user's current session todo list. "
    "Each session has an isolated todo list and conversation history; never assume data from another session. "
    "When a tool returns an error, inspect the error payload and try to recover cleanly. "
    "Answer clearly in the user's language."
)

SUMMARY_ACK_TEXT = "Understood, I have noted the earlier conversation summary."
_MAX_SUMMARY_CHARS = 3000
_MAX_LLM_SUMMARY_INPUT_CHARS = 12000


def _bound_text(text: str, max_chars: int, marker_label: str) -> str:
    if len(text) <= max_chars:
        return text
    head_len = int(max_chars * 0.6)
    tail_len = max(0, max_chars - head_len - 40)
    omitted = len(text) - head_len - tail_len
    return f"{text[:head_len]}\n... [{marker_label}: omitted {omitted} chars] ...\n{text[-tail_len:]}"


def estimate_tokens(text: str) -> int:
    """Lightweight heuristic token estimator (handles mixed CJK & ASCII)."""
    if not text:
        return 0
    cjk_count = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other_count = len(text) - cjk_count
    # Rough estimate: ~1 token per CJK char, ~1 token per 4 ASCII/other chars.
    return max(1, cjk_count + math.ceil(other_count / 4))


def estimate_messages_tokens(
    messages: list[Message],
    running_summary: str = "",
    system_prompt: str = "",
    tool_schemas: list[dict[str, Any]] | None = None,
) -> int:
    total = estimate_tokens(running_summary) + estimate_tokens(system_prompt)
    if tool_schemas:
        total += estimate_tokens(json.dumps(tool_schemas, ensure_ascii=False))
    for msg in messages:
        total += 4  # per-message framing overhead
        if msg.content:
            total += estimate_tokens(msg.content)
        if msg.tool_calls:
            total += estimate_tokens(json.dumps(msg.tool_calls, ensure_ascii=False))
    return total


def split_into_turns(messages: list[Message]) -> list[list[Message]]:
    """Group messages into complete user turns so tool_call/tool pairs are never split."""
    turns: list[list[Message]] = []
    current: list[Message] = []
    for msg in messages:
        if msg.role == "user" and current:
            turns.append(current)
            current = [msg]
        else:
            current.append(msg)
    if current:
        turns.append(current)
    return turns


def validate_tool_call_pairing(messages: list[Message]) -> bool:
    """Verify every assistant tool_call id has a matching following tool message."""
    pending_ids: set[str] = set()
    for msg in messages:
        if msg.role == "assistant" and msg.tool_calls:
            if pending_ids:
                return False
            for tc in msg.tool_calls:
                tc_id = tc.get("id")
                if not tc_id:
                    return False
                pending_ids.add(str(tc_id))
        elif msg.role == "tool":
            if not msg.tool_call_id or msg.tool_call_id not in pending_ids:
                return False
            pending_ids.discard(msg.tool_call_id)
        else:
            if pending_ids:
                return False
    return not pending_ids


def _clip(text: str, limit: int = 160) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[:limit] + "..."


def _rule_based_summarize(existing_summary: str, older_turns: list[list[Message]]) -> str:
    """Deterministic fallback summarizer (Extract & Elevate key facts, fold verbose noise)."""
    lines: list[str] = []
    if existing_summary.strip():
        lines.append(existing_summary.strip())

    for idx, turn in enumerate(older_turns, start=1):
        user_text = ""
        tool_highlights: list[str] = []
        assistant_final = ""
        for msg in turn:
            if msg.role == "user" and msg.content:
                user_text = _clip(msg.content, 160)
            elif msg.role == "tool" and msg.content:
                tool_name = msg.name or "tool"
                tool_highlights.append(f"{tool_name}: {_clip(msg.content, 120)}")
            elif msg.role == "assistant" and not msg.tool_calls and msg.content:
                assistant_final = _clip(msg.content, 180)
        entry_parts: list[str] = []
        if user_text:
            entry_parts.append(f"User: {user_text}")
        if tool_highlights:
            entry_parts.append("Tools: " + " | ".join(tool_highlights[:3]))
        if assistant_final:
            entry_parts.append(f"Assistant: {assistant_final}")
        if entry_parts:
            turn_label = next((m.turn_id for m in turn if m.turn_id is not None), idx)
            lines.append(f"- [Turn #{turn_label}] " + "; ".join(entry_parts))

    # Bound total running summary size to prevent unbounded growth across 200+ turns.
    summary = "\n".join(lines)
    if len(summary) > 3000:
        header = lines[0] if lines else ""
        tail = lines[-12:]
        if header and header not in tail:
            summary = header + "\n... [earlier summary folded] ...\n" + "\n".join(tail)
        else:
            summary = "\n".join(tail)
    return summary


class ContextManager:
    def __init__(
        self,
        max_context_tokens: int = 6000,
        high_watermark: float = 0.75,
        turn_threshold: int = 12,
        keep_recent_turns: int = 4,
    ) -> None:
        self.max_context_tokens = max_context_tokens
        self.high_watermark = high_watermark
        self.turn_threshold = turn_threshold
        self.keep_recent_turns = max(1, keep_recent_turns)

    def should_compact(
        self,
        state: HarnessState,
        system_prompt: str = "",
        tool_schemas: list[dict[str, Any]] | None = None,
    ) -> bool:
        """High-watermark low-frequency compaction trigger (with early-turn overflow guard)."""
        turns = split_into_turns(state.messages)
        if len(turns) < 2:
            return False
        token_threshold = int(self.max_context_tokens * self.high_watermark)
        estimated = estimate_messages_tokens(
            state.messages,
            state.running_summary,
            system_prompt=system_prompt,
            tool_schemas=tool_schemas,
        )
        # Normal path: wait until we have more than keep_recent_turns.
        if len(turns) > self.keep_recent_turns:
            return estimated >= token_threshold or len(turns) >= self.turn_threshold
        # Emergency early-turn guard: if 2-4 heavy turns already blew the token watermark, compact.
        return estimated >= token_threshold

    def compact(
        self,
        state: HarnessState,
        llm: LLMProvider | None = None,
        use_llm_summary: bool = False,
        system_prompt: str = "",
        tool_schemas: list[dict[str, Any]] | None = None,
    ) -> bool:
        """Fold older complete turns into running_summary while keeping recent turns intact."""
        turns = split_into_turns(state.messages)
        if len(turns) > self.keep_recent_turns:
            keep_count = self.keep_recent_turns
        elif len(turns) >= 2:
            token_threshold = int(self.max_context_tokens * self.high_watermark)
            estimated = estimate_messages_tokens(
                state.messages,
                state.running_summary,
                system_prompt=system_prompt,
                tool_schemas=tool_schemas,
            )
            if estimated < token_threshold:
                return False
            keep_count = 1
        else:
            return False

        older_turns = turns[:-keep_count]
        recent_turns = turns[-keep_count:]
        kept_messages = [msg for turn in recent_turns for msg in turn]

        # Enforce atomic pairing invariant before mutating state.
        if not validate_tool_call_pairing(kept_messages):
            return False

        new_summary: str | None = None
        if use_llm_summary and llm is not None:
            new_summary = self._llm_summarize(llm, state.running_summary, older_turns)
        if not new_summary:
            new_summary = _rule_based_summarize(state.running_summary, older_turns)

        state.running_summary = new_summary
        state.messages = kept_messages
        state.compacted_turns += len(older_turns)
        return True

    def _llm_summarize(
        self,
        llm: LLMProvider,
        existing_summary: str,
        older_turns: list[list[Message]],
    ) -> str | None:
        transcript_lines: list[str] = []
        for turn in older_turns:
            for msg in turn:
                if msg.role == "user":
                    transcript_lines.append(f"User: {msg.content or ''}")
                elif msg.role == "tool":
                    transcript_lines.append(f"Tool({msg.name}): {_clip(msg.content or '', 240)}")
                elif msg.role == "assistant" and not msg.tool_calls:
                    transcript_lines.append(f"Assistant: {msg.content or ''}")
        transcript_text = _bound_text(
            "\n".join(transcript_lines),
            _MAX_LLM_SUMMARY_INPUT_CHARS,
            "transcript truncated",
        )
        bounded_existing = _bound_text(
            existing_summary or "(none)",
            _MAX_SUMMARY_CHARS,
            "summary truncated",
        )
        prompt = (
            "Update the concise running summary below with key facts, user preferences, "
            "important tool findings, and open tasks from the older conversation turns. "
            "Omit verbose filler.\n\n"
            f"Existing Summary:\n{bounded_existing}\n\n"
            f"Older Turns:\n{transcript_text}"
        )
        try:
            resp = llm.chat(
                messages=[
                    {"role": "system", "content": "You summarize conversation history concisely."},
                    {"role": "user", "content": prompt},
                ],
                tools=None,
                temperature=0.0,
            )
            raw_summary = (resp.content or "").strip()
            if not raw_summary:
                return None
            return _bound_text(raw_summary, _MAX_SUMMARY_CHARS, "summary truncated")
        except Exception:
            return None

    def build_messages(
        self,
        state: HarnessState,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        memory_context: str | None = None,
        budget_hint: str | None = None,
    ) -> list[dict[str, Any]]:
        """Assemble request payload with strict KV-cache layering and valid role alternation.

        L1-L6 static prefix: system_prompt (immutable).
        Semi-static summary: running_summary pair (only changes on high-watermark compaction).
        Active window: state.messages (complete tool_call/tool pairs).
        L7-L8 dynamic tail: memory_context (attached to latest user msg) and
                            budget_hint (attached to latest tool or user msg).
        """
        payload: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]

        if state.running_summary.strip():
            payload.append(
                {
                    "role": "user",
                    "content": f"[Earlier Conversation Summary]\n{state.running_summary.strip()}",
                }
            )
            payload.append({"role": "assistant", "content": SUMMARY_ACK_TEXT})

        for msg in state.messages:
            payload.append(copy.deepcopy(msg.to_openai_dict()))

        # Attach memory_context to the latest user message in payload copy (never mutates state).
        if memory_context and memory_context.strip():
            for idx in range(len(payload) - 1, -1, -1):
                if payload[idx]["role"] == "user":
                    original = payload[idx].get("content") or ""
                    payload[idx]["content"] = (
                        f"<memory_context>\n{memory_context.strip()}\n</memory_context>\n\n{original}"
                    )
                    break

        # Attach budget_hint to the trailing tool or user message to stay OpenAI/DeepSeek role-safe.
        if budget_hint and budget_hint.strip():
            notice = f"\n[Runtime Notice: {budget_hint.strip()}]"
            if payload and payload[-1]["role"] in ("tool", "user"):
                payload[-1]["content"] = f"{payload[-1].get('content') or ''}{notice}"
            else:
                for idx in range(len(payload) - 1, -1, -1):
                    if payload[idx]["role"] in ("tool", "user"):
                        payload[idx]["content"] = f"{payload[idx].get('content') or ''}{notice}"
                        break

        return payload
