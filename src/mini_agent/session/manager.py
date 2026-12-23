"""Multi-session isolation manager with auditable JSONL persistence."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from mini_agent.tools.todo import TodoStore, sanitize_path_segment
from mini_agent.types import HarnessState, Message, utc_now_iso


class SessionManager:
    """Manages isolated sessions keyed by (user_id, session_id).

    Storage layout:
      - {data_dir}/sessions/{safe_user}/{safe_session}.jsonl
      - {data_dir}/todos/{safe_user}/{safe_session}.json
    """

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.sessions_dir = self.data_dir / "sessions"
        self.todos_dir = self.data_dir / "todos"
        self._todo_store = TodoStore(self.todos_dir)
        self._cache: dict[tuple[str, str], HarnessState] = {}

    def get_todo_store(self) -> TodoStore:
        return self._todo_store

    def _session_path(self, user_id: str, session_id: str) -> Path:
        return (
            self.sessions_dir
            / sanitize_path_segment(user_id)
            / f"{sanitize_path_segment(session_id)}.jsonl"
        )

    def _append_event(self, user_id: str, session_id: str, event: dict[str, Any]) -> None:
        path = self._session_path(user_id, session_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False) + "\n")

    def create_session(self, user_id: str, session_id: str | None = None) -> HarnessState:
        sid = session_id.strip() if session_id else f"sess-{uuid.uuid4().hex[:8]}"
        path = self._session_path(user_id, sid)
        if path.exists():
            return self.get_or_create(user_id, sid)
        now = utc_now_iso()
        state = HarnessState(
            user_id=user_id,
            session_id=sid,
            created_at=now,
            updated_at=now,
        )
        self._append_event(
            user_id,
            sid,
            {
                "event": "meta",
                "user_id": user_id,
                "session_id": sid,
                "created_at": now,
            },
        )
        self._cache[(user_id, sid)] = state
        return state

    def get_or_create(self, user_id: str, session_id: str) -> HarnessState:
        key = (user_id, session_id)
        if key in self._cache:
            return self._cache[key]

        path = self._session_path(user_id, session_id)
        if not path.exists():
            return self.create_session(user_id, session_id)

        state = self._load_from_jsonl(user_id, session_id, path)
        self._cache[key] = state
        return state

    def _load_from_jsonl(self, user_id: str, session_id: str, path: Path) -> HarnessState:
        now = utc_now_iso()
        state = HarnessState(user_id=user_id, session_id=session_id, created_at=now, updated_at=now)
        all_messages: list[Message] = []

        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    event = record.get("event")
                    if event == "meta":
                        state.created_at = record.get("created_at") or state.created_at
                    elif event == "message":
                        msg = Message.from_dict(record["message"])
                        all_messages.append(msg)
                        state.updated_at = msg.timestamp
                        if msg.role == "user":
                            state.total_turns += 1
                    elif event == "compaction":
                        state.running_summary = record.get("running_summary", "")
                        state.compacted_turns = int(record.get("compacted_turns", state.compacted_turns))
                        state.updated_at = record.get("timestamp") or state.updated_at
                        # Reset active window to exact snapshot recorded at compaction time.
                        if "kept_messages" in record:
                            all_messages = [Message.from_dict(m) for m in record["kept_messages"]]
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    # Skip truncated/corrupted lines caused by unexpected crashes.
                    continue

        state.messages = all_messages
        return state

    def list_sessions(self, user_id: str) -> list[dict[str, Any]]:
        user_dir = self.sessions_dir / sanitize_path_segment(user_id)
        if not user_dir.exists():
            return []
        summaries: list[dict[str, Any]] = []
        for path in sorted(user_dir.glob("*.jsonl")):
            sid = path.stem
            # Try reading the original session_id from meta line if available.
            try:
                first_line = path.read_text(encoding="utf-8").splitlines()[0]
                meta = json.loads(first_line)
                sid = meta.get("session_id", sid)
            except (IndexError, json.JSONDecodeError, OSError):
                pass
            state = self.get_or_create(user_id, sid)
            summaries.append(
                {
                    "session_id": state.session_id,
                    "total_turns": state.total_turns,
                    "compacted_turns": state.compacted_turns,
                    "active_messages": len(state.messages),
                    "updated_at": state.updated_at,
                }
            )
        return summaries

    def append_message(self, state: HarnessState, message: Message) -> None:
        state.messages.append(message)
        state.updated_at = message.timestamp
        if message.role == "user":
            state.total_turns += 1
        self._append_event(
            state.user_id,
            state.session_id,
            {"event": "message", "message": message.to_dict()},
        )

    def save_compaction(self, state: HarnessState) -> None:
        now = utc_now_iso()
        state.updated_at = now
        self._append_event(
            state.user_id,
            state.session_id,
            {
                "event": "compaction",
                "timestamp": now,
                "running_summary": state.running_summary,
                "compacted_turns": state.compacted_turns,
                "kept_messages": [m.to_dict() for m in state.messages],
            },
        )
