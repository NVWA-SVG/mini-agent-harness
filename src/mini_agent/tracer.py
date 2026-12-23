"""Structured JSONL execution tracer (minimal RunRecorder)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from mini_agent.types import StepTrace


class RunTracer:
    def __init__(
        self,
        log_path: Path,
        on_event: Callable[[StepTrace], None] | None = None,
    ) -> None:
        self.log_path = Path(log_path)
        self.on_event = on_event

    def record(self, trace: StepTrace) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(trace.to_dict(), ensure_ascii=False) + "\n")
        if self.on_event is not None:
            self.on_event(trace)
