"""Data-driven offline evaluation suite (Stage 5 JSONL style) covering T01-T08."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mini_agent.config import AgentConfig
from mini_agent.context import ContextManager, validate_tool_call_pairing
from mini_agent.llm.mock import MockLLMProvider
from mini_agent.runtime import AgentRuntime
from mini_agent.session.manager import SessionManager
from mini_agent.tools.search import create_default_registry
from mini_agent.tracer import RunTracer
from mini_agent.types import LLMResponse

EVAL_FILE = Path(__file__).parent / "eval_cases.jsonl"


def _load_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for line in EVAL_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            cases.append(json.loads(line))
    return cases


def _to_llm_response(step_spec: dict[str, Any]) -> LLMResponse:
    tcs: list[dict[str, Any]] = []
    for tc in step_spec.get("tool_calls", []):
        raw_args = tc.get("raw_arguments")
        if raw_args is None:
            raw_args = json.dumps(tc.get("arguments", {}), ensure_ascii=False)
        tcs.append(
            {
                "id": tc["id"],
                "type": "function",
                "function": {"name": tc["name"], "arguments": raw_args},
            }
        )
    return LLMResponse(
        content=step_spec.get("content", ""),
        tool_calls=tcs,
        reasoning_content=step_spec.get("reasoning_content"),
        finish_reason="tool_calls" if tcs else "stop",
        prompt_tokens=10,
        completion_tokens=5,
        total_tokens=15,
        latency_ms=1.0,
        raw_model="mock-eval",
    )


@pytest.mark.parametrize("case", _load_cases(), ids=lambda c: f"{c['id']}_{c['name']}")
def test_eval_case(case: dict[str, Any], tmp_path: Path) -> None:
    overrides = case.get("config_override", {})
    config = AgentConfig(
        data_dir=tmp_path / "data",
        docs_dir=Path(__file__).resolve().parent.parent / "sample_docs",
        max_steps=overrides.get("max_steps", 8),
        loop_repeat_limit=overrides.get("loop_repeat_limit", 3),
        compact_turn_threshold=overrides.get("compact_turn_threshold", 12),
        keep_recent_turns=overrides.get("keep_recent_turns", 4),
    )

    scripted: list[LLMResponse] = []
    for turn in case["turns"]:
        for step_spec in turn["script"]:
            scripted.append(_to_llm_response(step_spec))

    mock_llm = MockLLMProvider(scripted)
    session_mgr = SessionManager(config.data_dir)
    registry = create_default_registry()
    context_mgr = ContextManager(
        max_context_tokens=config.max_context_tokens,
        high_watermark=config.compact_high_watermark,
        turn_threshold=config.compact_turn_threshold,
        keep_recent_turns=config.keep_recent_turns,
    )
    trace_path = tmp_path / "logs" / "trace.jsonl"
    tracer = RunTracer(trace_path)
    runtime = AgentRuntime(
        config=config,
        llm=mock_llm,
        registry=registry,
        session_manager=session_mgr,
        context_manager=context_mgr,
        tracer=tracer,
    )

    results = []
    for turn in case["turns"]:
        results.append(runtime.run_turn("user_a", turn["session"], turn["user"]))

    expect = case["expect"]
    last = results[-1]
    trace_events = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(trace_events) >= len(results)

    if "stopped_reason" in expect:
        assert last.stopped_reason == expect["stopped_reason"]
    if "tools_used" in expect:
        assert last.tool_calls_made == expect["tools_used"]
    if "answer_contains" in expect:
        assert expect["answer_contains"] in last.answer
    if expect.get("no_reasoning_echo"):
        for call in mock_llm.call_history:
            for msg in call["messages"]:
                assert "reasoning_content" not in msg
    if "todo_count" in expect:
        for sid, count in expect["todo_count"].items():
            assert len(session_mgr.get_todo_store().list_items("user_a", sid)) == count
    if "todos_exact" in expect:
        target_mgr = SessionManager(config.data_dir) if expect.get("reload_check") else session_mgr
        for sid, titles in expect["todos_exact"].items():
            items = target_mgr.get_todo_store().list_items("user_a", sid)
            assert [i["title"] for i in items] == titles
    if "history_contains_in_last_call" in expect:
        last_payload = json.dumps(mock_llm.call_history[-1]["messages"], ensure_ascii=False)
        assert expect["history_contains_in_last_call"] in last_payload
    if expect.get("compacted_happened"):
        assert any(r.compacted for r in results)
        state = session_mgr.get_or_create("user_a", "s1")
        assert expect["summary_contains"] in state.running_summary
        assert validate_tool_call_pairing(state.messages) is True
    if "error_types_seen" in expect:
        seen = {ev.get("error_type") for ev in trace_events if ev.get("event_type") == "tool"}
        for err in expect["error_types_seen"]:
            assert err in seen
    if "stopped_reasons_by_session" in expect:
        by_session = {r.session_id: r.stopped_reason for r in results}
        for sid, reason in expect["stopped_reasons_by_session"].items():
            assert by_session[sid] == reason


def test_reasoning_content_never_echoed_across_turns(tmp_path: Path) -> None:
    config = AgentConfig(data_dir=tmp_path / "data")
    mock_llm = MockLLMProvider(
        [
            LLMResponse(
                content="Turn 1 done",
                reasoning_content="SECRET_THOUGHT_DO_NOT_ECHO",
                finish_reason="stop",
            ),
            LLMResponse(content="Turn 2 done", finish_reason="stop"),
        ]
    )
    runtime = AgentRuntime(
        config=config,
        llm=mock_llm,
        registry=create_default_registry(),
        session_manager=SessionManager(config.data_dir),
        context_manager=ContextManager(),
        tracer=RunTracer(tmp_path / "trace.jsonl"),
    )
    runtime.run_turn("user_a", "s1", "First message")
    runtime.run_turn("user_a", "s1", "Second message")

    second_call_blob = json.dumps(mock_llm.call_history[1]["messages"], ensure_ascii=False)
    assert "SECRET_THOUGHT_DO_NOT_ECHO" not in second_call_blob
    assert "reasoning_content" not in second_call_blob

    trace_blob = (tmp_path / "trace.jsonl").read_text(encoding="utf-8")
    assert "SECRET_THOUGHT_DO_NOT_ECHO" in trace_blob


def test_loop_detector_cycle_and_consecutive_errors() -> None:
    from mini_agent.runtime import LoopDetector
    from mini_agent.types import ToolCall

    # 2-step alternating cycle: A -> B -> A -> B
    ld_cycle = LoopDetector(repeat_limit=3, consecutive_error_limit=4)
    tc_a = ToolCall(id="1", name="weather", raw_arguments="{}", arguments={"city": "北京"})
    tc_b = ToolCall(id="2", name="weather", raw_arguments="{}", arguments={"city": "上海"})
    assert ld_cycle.record(tc_a, True) is False
    assert ld_cycle.record(tc_b, True) is False
    assert ld_cycle.record(tc_a, True) is False
    assert ld_cycle.record(tc_b, True) is True

    # 4 consecutive failing calls with different arguments
    ld_err = LoopDetector(repeat_limit=3, consecutive_error_limit=4)
    for i in range(3):
        tc = ToolCall(id=str(i), name="calculator", raw_arguments="{}", arguments={"expression": f"{i}/0"})
        assert ld_err.record(tc, False) is False
    tc_4 = ToolCall(id="4", name="calculator", raw_arguments="{}", arguments={"expression": "9/0"})
    assert ld_err.record(tc_4, False) is True


def test_llm_provider_error_closes_turn_cleanly(tmp_path: Path) -> None:
    from mini_agent.llm.base import LLMProvider, LLMProviderError

    class _FlakyLLM(LLMProvider):
        def __init__(self) -> None:
            self.calls = 0
            self.seen_messages: list[list[dict[str, Any]]] = []

        def chat(self, messages, tools=None, temperature=0.2):
            self.calls += 1
            self.seen_messages.append(list(messages))
            if self.calls == 1:
                raise LLMProviderError("simulated timeout")
            return LLMResponse(content="Recovered on next turn.", finish_reason="stop")

    flaky = _FlakyLLM()
    session_mgr = SessionManager(tmp_path / "data")
    runtime = AgentRuntime(
        config=AgentConfig(data_dir=tmp_path / "data"),
        llm=flaky,
        registry=create_default_registry(),
        session_manager=session_mgr,
        context_manager=ContextManager(),
        tracer=RunTracer(tmp_path / "trace.jsonl"),
    )

    r1 = runtime.run_turn("user_a", "s1", "First prompt")
    assert r1.stopped_reason == "error"
    roles_after_error = [m.role for m in session_mgr.get_or_create("user_a", "s1").messages]
    assert roles_after_error == ["user", "assistant"]

    r2 = runtime.run_turn("user_a", "s1", "Second prompt")
    assert r2.stopped_reason == "completed"
    # Verify no two consecutive user messages were sent on the follow-up turn.
    sent_roles = [m["role"] for m in flaky.seen_messages[1]]
    for a, b in zip(sent_roles, sent_roles[1:]):
        assert not (a == "user" and b == "user")


def test_deepseek_cache_hit_usage_extraction_and_mock_unlimited_turns() -> None:
    from types import SimpleNamespace
    from mini_agent.llm.deepseek import DeepSeekProvider

    provider = DeepSeekProvider(api_key="dummy-test-value-not-real")
    fake_resp = SimpleNamespace(
        model="deepseek-chat",
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content="hi", tool_calls=None, reasoning_content=None),
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=1000,
            completion_tokens=20,
            total_tokens=1020,
            prompt_cache_hit_tokens=768,
            prompt_cache_miss_tokens=232,
        ),
    )
    normalized = provider._normalize_response(fake_resp, latency_ms=12.5)
    assert normalized.cache_hit_tokens == 768
    assert normalized.cache_miss_tokens == 232

    unlimited = MockLLMProvider(default_responder=lambda msgs, tools: LLMResponse(content="ok"))
    for _ in range(105):
        assert unlimited.chat([{"role": "user", "content": "ping"}]).content == "ok"
