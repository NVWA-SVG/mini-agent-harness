"""Thread-safe structured JSONL execution tracer (minimal RunRecorder)."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Callable

from mini_agent.types import StepTrace

TraceCallback = Callable[[StepTrace], None]


class RunTracer:
    def __init__(
        self,
        log_path: Path,
        on_event: TraceCallback | None = None,
    ) -> None:
        self.log_path = Path(log_path)
        self.on_event = on_event
        self._write_lock = threading.Lock()

    def record(
        self,
        trace: StepTrace,
        extra_on_event: TraceCallback | None = None,
    ) -> None:
        line = json.dumps(trace.to_dict(), ensure_ascii=False) + "\n"
        with self._write_lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
        if self.on_event is not None:
            self.on_event(trace)
        if extra_on_event is not None:
            extra_on_event(trace)

    def read_session_traces(
        self,
        user_id: str,
        session_id: str,
        limit: int = 40,
    ) -> list[dict[str, Any]]:
        """Return the latest trace events matching (user_id, session_id)."""
        if limit <= 0 or not self.log_path.exists():
            return []
        matched: list[dict[str, Any]] = []
        with self._write_lock:
            with self.log_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if record.get("user_id") == user_id and record.get("session_id") == session_id:
                        matched.append(record)
        return matched[-limit:]
