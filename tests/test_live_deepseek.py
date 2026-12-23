"""Opt-in live smoke test against DeepSeek API (never prints or logs API keys)."""

from __future__ import annotations

from pathlib import Path

import pytest

from mini_agent.config import AgentConfig
from mini_agent.context import ContextManager
from mini_agent.llm.deepseek import DeepSeekProvider
from mini_agent.runtime import AgentRuntime
from mini_agent.session.manager import SessionManager
from mini_agent.tools.search import create_default_registry
from mini_agent.tracer import RunTracer


@pytest.mark.live
def test_live_deepseek_multi_session_weather_and_todo(tmp_path: Path) -> None:
    config = AgentConfig.from_env(data_dir=tmp_path / "data")
    if not config.api_key:
        pytest.skip("DEEPSEEK_API_KEY is not set in environment.")

    llm = DeepSeekProvider(
        api_key=config.api_key,
        base_url=config.base_url,
        model=config.model,
        timeout_seconds=config.llm_timeout_seconds,
        max_retries=config.llm_max_retries,
    )
    session_mgr = SessionManager(config.data_dir)
    runtime = AgentRuntime(
        config=config,
        llm=llm,
        registry=create_default_registry(),
        session_manager=session_mgr,
        context_manager=ContextManager(),
        tracer=RunTracer(tmp_path / "logs" / "trace.jsonl"),
    )

    r1 = runtime.run_turn("user_a", "win1", "请先查一下广州明天的天气，再把带伞提醒添加到当前待办列表。")
    r2 = runtime.run_turn("user_a", "win2", "请把“周五前完成周报初稿”添加到当前窗口的待办列表。")
    r3 = runtime.run_turn("user_a", "win1", "请列出我当前窗口的所有待办。")

    assert r1.stopped_reason == "completed"
    assert "weather" in r1.tool_calls_made
    assert "todo" in r1.tool_calls_made

    assert r2.stopped_reason == "completed"
    assert "todo" in r2.tool_calls_made

    assert r3.stopped_reason == "completed"
    assert "todo" in r3.tool_calls_made

    win1_todos = session_mgr.get_todo_store().list_items("user_a", "win1")
    win2_todos = session_mgr.get_todo_store().list_items("user_a", "win2")
    assert len(win1_todos) >= 1
    assert len(win2_todos) >= 1
    # Verify isolation: win2's weekly report item must not appear in win1.
    assert all("周报" not in item["title"] for item in win1_todos)
    assert any("周报" in item["title"] for item in win2_todos)
