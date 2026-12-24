"""Unit tests for output parser, turn splitting, tool pairing, and KV-cache-friendly compaction."""

from __future__ import annotations

from mini_agent.context import (
    ContextManager,
    DEFAULT_SYSTEM_PROMPT,
    split_into_turns,
    validate_tool_call_pairing,
)
from mini_agent.parser import parse_llm_response
from mini_agent.types import HarnessState, LLMResponse, Message


def test_parse_llm_response_extracts_thought_tool_calls_and_handles_bad_json() -> None:
    resp = LLMResponse(
        content="<thought>Need to check weather first.</thought>Checking now.",
        reasoning_content="Internal reasoning step.",
        tool_calls=[
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "weather", "arguments": '{"city": "厦门"}'},
            },
            {
                "id": "call_2",
                "type": "function",
                "function": {"name": "todo", "arguments": "{malformed json"},
            },
        ],
    )
    parsed = parse_llm_response(resp)
    assert parsed.thought is not None
    assert "Internal reasoning step." in parsed.thought
    assert "Need to check weather first." in parsed.thought
    assert parsed.final_answer == "Checking now."
    assert len(parsed.tool_calls) == 2
    assert parsed.tool_calls[0].arguments == {"city": "厦门"}
    assert parsed.tool_calls[0].parse_error is None
    assert parsed.tool_calls[1].arguments is None
    assert parsed.tool_calls[1].parse_error is not None


def _build_turn(turn_idx: int, with_tool: bool = False) -> list[Message]:
    msgs = [Message(role="user", content=f"Turn {turn_idx}: important fact #{turn_idx}", turn_id=turn_idx)]
    if with_tool:
        tc_id = f"tc_{turn_idx}"
        msgs.append(
            Message(
                role="assistant",
                content="",
                tool_calls=[
                    {
                        "id": tc_id,
                        "type": "function",
                        "function": {"name": "weather", "arguments": '{"city": "广州"}'},
                    }
                ],
                turn_id=turn_idx,
            )
        )
        msgs.append(
            Message(
                role="tool",
                name="weather",
                tool_call_id=tc_id,
                content='{"ok": true, "condition": "阵雨"}',
                turn_id=turn_idx,
            )
        )
    msgs.append(Message(role="assistant", content=f"Reply for turn {turn_idx}", turn_id=turn_idx))
    return msgs


def test_tool_call_pairing_validation() -> None:
    good = _build_turn(1, with_tool=True)
    assert validate_tool_call_pairing(good) is True

    broken_missing_tool = [good[0], good[1], good[3]]
    assert validate_tool_call_pairing(broken_missing_tool) is False

    broken_orphan_tool = [good[0], good[2], good[3]]
    assert validate_tool_call_pairing(broken_orphan_tool) is False


def test_high_watermark_compaction_preserves_atomic_tool_pairs_and_hysteresis() -> None:
    state = HarnessState(user_id="user_a", session_id="s1")
    for i in range(1, 9):
        state.messages.extend(_build_turn(i, with_tool=(i % 2 == 0)))

    cm = ContextManager(
        max_context_tokens=10000,
        high_watermark=0.75,
        turn_threshold=6,
        keep_recent_turns=3,
    )
    assert cm.should_compact(state) is True
    assert cm.compact(state) is True

    assert state.compacted_turns == 5
    assert "important fact #1" in state.running_summary
    assert len(split_into_turns(state.messages)) == 3
    assert validate_tool_call_pairing(state.messages) is True

    # Immediately after compaction it stays below threshold (low-frequency KV cache protection).
    assert cm.should_compact(state) is False


def test_build_messages_keeps_static_prefix_immutable_with_tail_injections() -> None:
    state = HarnessState(user_id="user_a", session_id="s1")
    state.messages.extend(_build_turn(1, with_tool=True))
    state.messages.append(Message(role="user", content="现在呢？", turn_id=2))

    cm = ContextManager()
    base_payload = cm.build_messages(state, system_prompt=DEFAULT_SYSTEM_PROMPT)
    enriched_payload = cm.build_messages(
        state,
        system_prompt=DEFAULT_SYSTEM_PROMPT,
        memory_context="用户偏好简洁结论",
        budget_hint="Only 1 step left.",
    )

    # Static system prefix (L1-L6) must stay byte-identical.
    assert base_payload[0] == enriched_payload[0] == {"role": "system", "content": DEFAULT_SYSTEM_PROMPT}
    # Dynamic injections live strictly in the trailing user message copy.
    assert "<memory_context>" in enriched_payload[-1]["content"]
    assert "Only 1 step left." in enriched_payload[-1]["content"]
    # Original persisted message must remain unmutated.
    assert state.messages[-1].content == "现在呢？"

    # When trailing message is a tool output, budget_hint attaches to the trailing tool message.
    state.messages.append(
        Message(
            role="assistant",
            content="",
            tool_calls=[{"id": "tc_last", "type": "function", "function": {"name": "search", "arguments": "{}"}}],
            turn_id=2,
        )
    )
    state.messages.append(
        Message(role="tool", name="search", tool_call_id="tc_last", content='{"ok": true}', turn_id=2)
    )
    tool_tail = cm.build_messages(state, system_prompt=DEFAULT_SYSTEM_PROMPT, budget_hint="Wrap up now.")
    assert tool_tail[-1]["role"] == "tool"
    assert "Wrap up now." in tool_tail[-1]["content"]


def test_repeated_compaction_preserves_real_turn_ids_and_counts_prefix_tokens() -> None:
    from mini_agent.context import estimate_messages_tokens

    state = HarnessState(user_id="user_a", session_id="s1")
    for i in range(1, 5):
        state.messages.extend(_build_turn(i))

    cm = ContextManager(max_context_tokens=5000, high_watermark=0.75, turn_threshold=4, keep_recent_turns=2)
    assert cm.compact(state) is True
    assert "[Turn #1]" in state.running_summary
    assert "[Turn #2]" in state.running_summary

    for i in range(5, 7):
        state.messages.extend(_build_turn(i))
    assert cm.compact(state) is True
    assert "[Turn #3]" in state.running_summary
    assert "[Turn #4]" in state.running_summary
    assert state.running_summary.count("[Turn #1]") == 1

    base_tokens = estimate_messages_tokens(state.messages, state.running_summary)
    full_tokens = estimate_messages_tokens(
        state.messages,
        state.running_summary,
        system_prompt=DEFAULT_SYSTEM_PROMPT,
        tool_schemas=[{"type": "function", "function": {"name": "todo", "parameters": {}}}],
    )
    assert full_tokens > base_tokens


def test_session_manager_skips_corrupted_jsonl_line(tmp_path) -> None:
    from mini_agent.session.manager import SessionManager

    mgr = SessionManager(tmp_path / "data")
    state = mgr.create_session("user_a", "crash_test")
    mgr.append_message(state, Message(role="user", content="Valid message", turn_id=1))
    path = mgr._session_path("user_a", "crash_test")
    with path.open("a", encoding="utf-8") as fh:
        fh.write('{"event": "message", "message": {"role": "user", "content": "trunca\n')

    reloaded = SessionManager(tmp_path / "data").get_or_create("user_a", "crash_test")
    assert [m.content for m in reloaded.messages] == ["Valid message"]


def test_early_turn_token_overflow_triggers_emergency_compaction_and_llm_summary_bounded() -> None:
    from mini_agent.llm.mock import MockLLMProvider

    state = HarnessState(user_id="user_a", session_id="s_overflow")
    # Only 2 turns (<= default keep_recent_turns=4), but huge token payload.
    state.messages.append(Message(role="user", content="请读取超长文档 A", turn_id=1))
    state.messages.append(Message(role="assistant", content="文档内容：" + ("很长的中文日志" * 120), turn_id=1))
    state.messages.append(Message(role="user", content="继续追问", turn_id=2))
    state.messages.append(Message(role="assistant", content="最新回答", turn_id=2))

    cm = ContextManager(max_context_tokens=800, high_watermark=0.75, turn_threshold=12, keep_recent_turns=4)
    assert cm.should_compact(state) is True

    oversized_summary = "SUMMARY_" + ("X" * 5000) + "_END"
    mock_llm = MockLLMProvider([LLMResponse(content=oversized_summary)])
    assert cm.compact(state, llm=mock_llm, use_llm_summary=True) is True
    assert state.compacted_turns == 1
    assert len(split_into_turns(state.messages)) == 1
    assert validate_tool_call_pairing(state.messages) is True
    assert len(state.running_summary) <= 3100
    assert state.running_summary.startswith("SUMMARY_")
    assert state.running_summary.endswith("_END")
