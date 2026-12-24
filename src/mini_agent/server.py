"""FastAPI backend with per-session locking and real-time SSE streaming."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from mini_agent.config import AgentConfig
from mini_agent.context import ContextManager, DEFAULT_SYSTEM_PROMPT, estimate_messages_tokens
from mini_agent.llm.base import LLMProvider
from mini_agent.llm.deepseek import DeepSeekProvider
from mini_agent.llm.mock import MockLLMProvider
from mini_agent.runtime import AgentRuntime
from mini_agent.session.manager import SessionManager
from mini_agent.tools.search import create_default_registry
from mini_agent.tracer import RunTracer
from mini_agent.types import HarnessState, LLMResponse, StepTrace

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_STATIC_DIR = _PROJECT_ROOT / "static"


class SessionLockPool:
    """Provides one threading.Lock per (user_id, session_id) for single-writer safety."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._locks: dict[tuple[str, str], threading.Lock] = {}

    def get(self, user_id: str, session_id: str) -> threading.Lock:
        key = (user_id, session_id)
        with self._guard:
            lock = self._locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._locks[key] = lock
            return lock


class CreateSessionRequest(BaseModel):
    user_id: str = Field(default="user_a", min_length=1)
    session_id: str | None = Field(default=None)


class CompactRequest(BaseModel):
    user_id: str = Field(default="user_a", min_length=1)


class ChatRequest(BaseModel):
    user_id: str = Field(default="user_a", min_length=1)
    session_id: str = Field(default="win1", min_length=1)
    message: str = Field(..., min_length=1)


class AddTodoRequest(BaseModel):
    user_id: str = Field(default="user_a", min_length=1)
    title: str = Field(..., min_length=1)
    priority: Literal["low", "medium", "high"] = "medium"


def _build_default_mock_llm() -> MockLLMProvider:
    def _echo(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> LLMResponse:
        last_user = next(
            (str(m.get("content", "")) for m in reversed(messages) if m.get("role") == "user"),
            "",
        )
        return LLMResponse(
            content=f"[mock mode] 收到消息：{last_user}\n（配置 DEEPSEEK_API_KEY 后可启用真实工具调用。）",
            finish_reason="stop",
            prompt_tokens=120,
            completion_tokens=24,
            total_tokens=144,
            cache_hit_tokens=80,
            cache_miss_tokens=40,
            latency_ms=15.0,
            raw_model="mock-web",
        )

    return MockLLMProvider(default_responder=_echo)


def _format_sse(event_name: str, payload: dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def create_app(
    config: AgentConfig | None = None,
    llm: LLMProvider | None = None,
    mock_mode: bool = False,
) -> FastAPI:
    cfg = config or AgentConfig.from_env()
    env_mock = os.environ.get("MINI_AGENT_MOCK", "").strip() in {"1", "true", "yes"}
    use_mock = mock_mode or env_mock

    mode_label: str
    model_label: str
    provider: LLMProvider
    use_llm_summary = False

    if llm is not None:
        provider = llm
        mode_label = "custom"
        model_label = getattr(llm, "model", "custom-llm")
    elif use_mock:
        provider = _build_default_mock_llm()
        mode_label = "mock"
        model_label = "mock-web"
    elif cfg.api_key:
        provider = DeepSeekProvider(
            api_key=cfg.api_key,
            base_url=cfg.base_url,
            model=cfg.model,
            timeout_seconds=cfg.llm_timeout_seconds,
            max_retries=cfg.llm_max_retries,
        )
        mode_label = "live"
        model_label = cfg.model
        use_llm_summary = True
    else:
        provider = _build_default_mock_llm()
        mode_label = "mock (missing DEEPSEEK_API_KEY)"
        model_label = "mock-web"

    session_manager = SessionManager(cfg.data_dir)
    registry = create_default_registry()
    tool_schemas = registry.get_schemas()
    context_manager = ContextManager(
        max_context_tokens=cfg.max_context_tokens,
        high_watermark=cfg.compact_high_watermark,
        turn_threshold=cfg.compact_turn_threshold,
        keep_recent_turns=cfg.keep_recent_turns,
    )
    tracer = RunTracer(cfg.trace_path)
    runtime = AgentRuntime(
        config=cfg,
        llm=provider,
        registry=registry,
        session_manager=session_manager,
        context_manager=context_manager,
        tracer=tracer,
        system_prompt=DEFAULT_SYSTEM_PROMPT,
        use_llm_summary=use_llm_summary,
    )
    locks = SessionLockPool()

    def _context_stats(state: HarnessState, recent_traces: list[dict[str, Any]]) -> dict[str, Any]:
        estimated = estimate_messages_tokens(
            state.messages,
            state.running_summary,
            system_prompt=DEFAULT_SYSTEM_PROMPT,
            tool_schemas=tool_schemas,
        )
        last_usage: dict[str, int] | None = None
        for ev in reversed(recent_traces):
            if ev.get("event_type") == "llm" and isinstance(ev.get("usage"), dict):
                last_usage = ev["usage"]
                break
        return {
            "total_turns": state.total_turns,
            "compacted_turns": state.compacted_turns,
            "active_messages": len(state.messages),
            "estimated_tokens": estimated,
            "max_context_tokens": cfg.max_context_tokens,
            "high_watermark": cfg.compact_high_watermark,
            "high_watermark_tokens": int(cfg.max_context_tokens * cfg.compact_high_watermark),
            "running_summary": state.running_summary,
            "last_usage": last_usage,
        }

    app = FastAPI(title="mini-agent-harness", version="0.1.0")
    app.state.runtime = runtime
    app.state.session_manager = session_manager
    app.state.locks = locks

    if _STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        index_path = _STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="static/index.html not found.")
        return FileResponse(index_path)

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "ok": True,
            "mode": mode_label,
            "model": model_label,
            "tools": registry.list_names(),
            "trace_path": str(cfg.trace_path),
        }

    @app.get("/api/sessions")
    def list_sessions(user_id: str = Query(default="user_a", min_length=1)) -> dict[str, Any]:
        return {
            "user_id": user_id,
            "sessions": session_manager.list_sessions(user_id),
        }

    @app.post("/api/sessions")
    def create_session(req: CreateSessionRequest) -> dict[str, Any]:
        sid = req.session_id.strip() if req.session_id else None
        if sid:
            with locks.get(req.user_id, sid):
                state = session_manager.create_session(req.user_id, sid)
        else:
            state = session_manager.create_session(req.user_id, None)
        return {
            "user_id": state.user_id,
            "session_id": state.session_id,
            "total_turns": state.total_turns,
            "compacted_turns": state.compacted_turns,
            "active_messages": len(state.messages),
            "updated_at": state.updated_at,
        }

    @app.get("/api/sessions/{session_id}/history")
    def get_history(
        session_id: str,
        user_id: str = Query(default="user_a", min_length=1),
    ) -> dict[str, Any]:
        with locks.get(user_id, session_id):
            state = session_manager.get_or_create(user_id, session_id)
            messages = [m.to_dict() for m in state.messages]
            recent_traces = tracer.read_session_traces(user_id, session_id, limit=60)
            stats = _context_stats(state, recent_traces)
        return {
            "user_id": user_id,
            "session_id": session_id,
            "messages": messages,
            "recent_traces": recent_traces,
            **stats,
        }

    @app.get("/api/sessions/{session_id}/todos")
    def list_todos(
        session_id: str,
        user_id: str = Query(default="user_a", min_length=1),
    ) -> dict[str, Any]:
        with locks.get(user_id, session_id):
            items = session_manager.get_todo_store().list_items(user_id, session_id)
        return {"user_id": user_id, "session_id": session_id, "items": items}

    @app.post("/api/sessions/{session_id}/todos")
    def add_todo(session_id: str, req: AddTodoRequest) -> dict[str, Any]:
        with locks.get(req.user_id, session_id):
            try:
                item = session_manager.get_todo_store().add(
                    req.user_id, session_id, req.title, req.priority
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            items = session_manager.get_todo_store().list_items(req.user_id, session_id)
        return {"ok": True, "item": item, "items": items}

    @app.patch("/api/sessions/{session_id}/todos/{todo_id}/complete")
    def complete_todo(
        session_id: str,
        todo_id: int,
        user_id: str = Query(default="user_a", min_length=1),
    ) -> dict[str, Any]:
        with locks.get(user_id, session_id):
            try:
                item = session_manager.get_todo_store().complete(user_id, session_id, todo_id)
            except ValueError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            items = session_manager.get_todo_store().list_items(user_id, session_id)
        return {"ok": True, "item": item, "items": items}

    @app.delete("/api/sessions/{session_id}/todos/{todo_id}")
    def delete_todo(
        session_id: str,
        todo_id: int,
        user_id: str = Query(default="user_a", min_length=1),
    ) -> dict[str, Any]:
        with locks.get(user_id, session_id):
            try:
                removed = session_manager.get_todo_store().delete(user_id, session_id, todo_id)
            except ValueError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            items = session_manager.get_todo_store().list_items(user_id, session_id)
        return {"ok": True, "removed": removed, "items": items}

    @app.post("/api/sessions/{session_id}/compact")
    def compact_session(session_id: str, req: CompactRequest) -> dict[str, Any]:
        with locks.get(req.user_id, session_id):
            state = session_manager.get_or_create(req.user_id, session_id)
            before_count = len(state.messages)
            compacted = context_manager.compact(
                state,
                llm=provider,
                use_llm_summary=use_llm_summary,
                system_prompt=DEFAULT_SYSTEM_PROMPT,
                tool_schemas=tool_schemas,
            )
            if compacted:
                session_manager.save_compaction(state)
                tracer.record(
                    StepTrace(
                        trace_id=uuid.uuid4().hex[:12],
                        user_id=req.user_id,
                        session_id=session_id,
                        turn_id=state.total_turns,
                        step=0,
                        event_type="compaction",
                        compacted=True,
                        detail=(
                            f"manual_compact: messages {before_count} -> {len(state.messages)}; "
                            f"compacted_turns={state.compacted_turns}"
                        ),
                    )
                )
            recent_traces = tracer.read_session_traces(req.user_id, session_id, limit=60)
            stats = _context_stats(state, recent_traces)
        return {"ok": True, "compacted": compacted, **stats}

    @app.post("/api/chat")
    def chat_sync(req: ChatRequest) -> dict[str, Any]:
        """V1 synchronous chat endpoint (runs in FastAPI threadpool, serialized per session)."""
        traces: list[dict[str, Any]] = []
        with locks.get(req.user_id, req.session_id):
            result = runtime.run_turn(
                req.user_id,
                req.session_id,
                req.message,
                on_event=lambda ev: traces.append(ev.to_dict()),
            )
            state = session_manager.get_or_create(req.user_id, req.session_id)
            todos = session_manager.get_todo_store().list_items(req.user_id, req.session_id)
            recent_traces = tracer.read_session_traces(req.user_id, req.session_id, limit=60)
            stats = _context_stats(state, recent_traces)
        return {
            **asdict(result),
            "traces": traces,
            "todos": todos,
            "context_stats": stats,
        }

    @app.post("/api/chat/stream")
    async def chat_stream(req: ChatRequest) -> StreamingResponse:
        """V2 real-time SSE endpoint streaming llm/tool/compaction/loop_break/final traces."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

        def _push(event_name: str, payload: dict[str, Any]) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, (event_name, payload))

        def _worker() -> None:
            try:
                with locks.get(req.user_id, req.session_id):
                    result = runtime.run_turn(
                        req.user_id,
                        req.session_id,
                        req.message,
                        on_event=lambda ev: _push("trace", ev.to_dict()),
                    )
                    state = session_manager.get_or_create(req.user_id, req.session_id)
                    todos = session_manager.get_todo_store().list_items(req.user_id, req.session_id)
                    recent_traces = tracer.read_session_traces(req.user_id, req.session_id, limit=60)
                    stats = _context_stats(state, recent_traces)
                    _push(
                        "done",
                        {
                            **asdict(result),
                            "todos": todos,
                            "context_stats": stats,
                        },
                    )
            except Exception as exc:
                _push("error", {"error": f"{type(exc).__name__}: {exc}"})
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        worker = threading.Thread(target=_worker, daemon=True)
        worker.start()

        async def _event_generator():
            while True:
                item = await queue.get()
                if item is None:
                    break
                event_name, payload = item
                yield _format_sse(event_name, payload)

        return StreamingResponse(
            _event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app


app = create_app()
