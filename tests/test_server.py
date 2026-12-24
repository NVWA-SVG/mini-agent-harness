"""Offline tests for FastAPI backend, SSE streaming, per-session locking, and trace isolation."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from mini_agent.config import AgentConfig
from mini_agent.llm.base import LLMProvider
from mini_agent.llm.mock import MockLLMProvider
from mini_agent.server import create_app
from mini_agent.types import LLMResponse


def _parse_sse(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_text.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


def _make_config(tmp_path: Path, **overrides: object) -> AgentConfig:
    return AgentConfig(
        data_dir=tmp_path / "data",
        docs_dir=Path(__file__).resolve().parent.parent / "sample_docs",
        trace_path=tmp_path / "logs" / "trace.jsonl",
        **overrides,  # type: ignore[arg-type]
    )


def test_web_ui_health_sessions_and_todo_isolation(tmp_path: Path) -> None:
    app = create_app(config=_make_config(tmp_path), mock_mode=True)
    client = TestClient(app)

    index_resp = client.get("/")
    assert index_resp.status_code == 200
    assert "mini-agent-harness" in index_resp.text

    health = client.get("/api/health").json()
    assert health["ok"] is True
    assert "todo" in health["tools"]

    # Create two Chinese-named sessions under the same user.
    assert client.post("/api/sessions", json={"user_id": "user_a", "session_id": "查天气"}).status_code == 200
    assert client.post("/api/sessions", json={"user_id": "user_a", "session_id": "写周报"}).status_code == 200

    sessions = client.get("/api/sessions?user_id=user_a").json()["sessions"]
    assert {s["session_id"] for s in sessions} == {"查天气", "写周报"}

    # Add/complete/delete todos strictly isolated per session.
    added = client.post("/api/sessions/查天气/todos", json={"user_id": "user_a", "title": "带伞", "priority": "high"}).json()
    assert added["ok"] is True
    client.post("/api/sessions/写周报/todos", json={"user_id": "user_a", "title": "交周报"})

    assert [i["title"] for i in client.get("/api/sessions/查天气/todos?user_id=user_a").json()["items"]] == ["带伞"]
    assert [i["title"] for i in client.get("/api/sessions/写周报/todos?user_id=user_a").json()["items"]] == ["交周报"]

    done = client.patch("/api/sessions/查天气/todos/1/complete?user_id=user_a").json()
    assert done["item"]["done"] is True
    assert client.get("/api/sessions/写周报/todos?user_id=user_a").json()["items"][0]["done"] is False

    deleted = client.delete("/api/sessions/查天气/todos/1?user_id=user_a").json()
    assert deleted["items"] == []
    assert len(client.get("/api/sessions/写周报/todos?user_id=user_a").json()["items"]) == 1


def test_sync_chat_sse_stream_and_compact(tmp_path: Path) -> None:
    mock_llm = MockLLMProvider(
        [
            # Sync chat: weather -> todo -> answer
            LLMResponse(
                tool_calls=[
                    {
                        "id": "w1",
                        "type": "function",
                        "function": {"name": "weather", "arguments": '{"city": "广州", "day": "tomorrow"}'},
                    }
                ]
            ),
            LLMResponse(
                tool_calls=[
                    {
                        "id": "t1",
                        "type": "function",
                        "function": {"name": "todo", "arguments": '{"action": "add", "title": "广州带伞", "priority": "high"}'},
                    }
                ]
            ),
            LLMResponse(content="已查广州明天阵雨并记待办：广州带伞。", prompt_tokens=1000, cache_hit_tokens=800, cache_miss_tokens=200),
            # SSE stream: calculator -> answer
            LLMResponse(
                tool_calls=[
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "calculator", "arguments": '{"expression": "(10+5)*2"}'},
                    }
                ]
            ),
            LLMResponse(content="计算结果是 30。", prompt_tokens=1100, cache_hit_tokens=900, cache_miss_tokens=200),
            # Extra plain turns to trigger manual compact
            LLMResponse(content="ok 3"),
            LLMResponse(content="ok 4"),
        ]
    )
    app = create_app(config=_make_config(tmp_path, keep_recent_turns=1), llm=mock_llm)
    client = TestClient(app)

    # 1) Sync chat endpoint
    sync_resp = client.post(
        "/api/chat",
        json={"user_id": "user_a", "session_id": "win1", "message": "查广州明天天气并记待办"},
    ).json()
    assert sync_resp["stopped_reason"] == "completed"
    assert sync_resp["tool_calls_made"] == ["weather", "todo"]
    assert [i["title"] for i in sync_resp["todos"]] == ["广州带伞"]
    assert any(t["event_type"] == "tool" for t in sync_resp["traces"])

    # 2) Real-time SSE stream endpoint
    with client.stream(
        "POST",
        "/api/chat/stream",
        json={"user_id": "user_a", "session_id": "win1", "message": "算一下 (10+5)*2"},
    ) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        raw_sse = "".join(resp.iter_text())

    events = _parse_sse(raw_sse)
    trace_types = [payload["event_type"] for name, payload in events if name == "trace"]
    assert "llm" in trace_types and "tool" in trace_types and "final" in trace_types
    done_payload = next(payload for name, payload in events if name == "done")
    assert "30" in done_payload["answer"]
    assert done_payload["context_stats"]["last_usage"]["prompt_cache_hit_tokens"] == 900

    # 3) History + manual compact
    client.post("/api/chat", json={"user_id": "user_a", "session_id": "win1", "message": "第三轮"})
    client.post("/api/chat", json={"user_id": "user_a", "session_id": "win1", "message": "第四轮"})
    comp = client.post("/api/sessions/win1/compact", json={"user_id": "user_a"}).json()
    assert comp["compacted"] is True
    assert comp["compacted_turns"] >= 1
    assert "广州" in comp["running_summary"]

    hist = client.get("/api/sessions/win1/history?user_id=user_a").json()
    compaction_events = [ev for ev in hist["recent_traces"] if ev.get("event_type") == "compaction"]
    assert len(compaction_events) >= 1
    assert "manual_compact" in (compaction_events[-1].get("detail") or "")


def test_same_session_serialized_and_cross_session_traces_isolated(tmp_path: Path) -> None:
    class _SlowEchoLLM(LLMProvider):
        def __init__(self) -> None:
            self.active = 0
            self.max_active_same_session = 0
            self._lock = threading.Lock()
            self._per_session: dict[str, int] = {}

        def chat(self, messages, tools=None, temperature=0.2):
            last_user = next(m["content"] for m in reversed(messages) if m["role"] == "user")
            tag = last_user.split(":")[0]
            with self._lock:
                self._per_session[tag] = self._per_session.get(tag, 0) + 1
                self.max_active_same_session = max(self.max_active_same_session, self._per_session[tag])
            time.sleep(0.08)
            with self._lock:
                self._per_session[tag] -= 1
            return LLMResponse(content=f"reply-for-{last_user}", finish_reason="stop", latency_ms=80.0)

    slow_llm = _SlowEchoLLM()
    app = create_app(config=_make_config(tmp_path), llm=slow_llm)
    client = TestClient(app)

    # Concurrent requests targeting the SAME session must serialize under SessionLockPool.
    def _send(sid: str, msg: str) -> dict[str, Any]:
        return client.post("/api/chat", json={"user_id": "user_a", "session_id": sid, "message": msg}).json()

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_send, "same", "same:one")
        f2 = pool.submit(_send, "same", "same:two")
        r1, r2 = f1.result(), f2.result()

    assert slow_llm.max_active_same_session == 1
    assert r1["stopped_reason"] == "completed" and r2["stopped_reason"] == "completed"
    roles = [m["role"] for m in client.get("/api/sessions/same/history?user_id=user_a").json()["messages"]]
    assert roles == ["user", "assistant", "user", "assistant"]

    # Concurrent requests targeting DIFFERENT sessions must keep per-request traces strictly isolated.
    with ThreadPoolExecutor(max_workers=2) as pool:
        fa = pool.submit(_send, "alpha", "alpha:msg")
        fb = pool.submit(_send, "beta", "beta:msg")
        ra, rb = fa.result(), fb.result()

    assert all(ev["session_id"] == "alpha" for ev in ra["traces"])
    assert all(ev["session_id"] == "beta" for ev in rb["traces"])
    assert ra["trace_id"] != rb["trace_id"]
