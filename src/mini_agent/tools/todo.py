"""Session-isolated Todo tool and filesystem store (no session_id in tool schema)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from mini_agent.tools.base import BaseTool, ToolContext
from mini_agent.types import utc_now_iso

_SAFE_SEGMENT_RE = re.compile(r"[^a-zA-Z0-9_\-]")


def sanitize_path_segment(value: str) -> str:
    """Convert arbitrary user/session IDs into collision-free, filesystem-safe names."""
    raw = value.strip() or "default"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]
    prefix = _SAFE_SEGMENT_RE.sub("_", raw).strip("_")[:32] or "id"
    return f"{prefix}_{digest}"


class TodoStore:
    """Physically isolates todo lists under data/todos/{user_id}/{session_id}.json."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = Path(base_dir)

    def _file_path(self, user_id: str, session_id: str) -> Path:
        return self.base_dir / sanitize_path_segment(user_id) / f"{sanitize_path_segment(session_id)}.json"

    def _load(self, user_id: str, session_id: str) -> list[dict[str, Any]]:
        path = self._file_path(user_id, session_id)
        if not path.exists():
            return []
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []

    def _save(self, user_id: str, session_id: str, items: list[dict[str, Any]]) -> None:
        path = self._file_path(user_id, session_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(items, ensure_ascii=False, indent=2)
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                delete=False,
                suffix=".tmp",
            ) as tmp:
                tmp.write(payload)
                tmp.flush()
                tmp_path = tmp.name
            os.replace(tmp_path, path)
            tmp_path = None
        finally:
            if tmp_path is not None and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def add(
        self,
        user_id: str,
        session_id: str,
        title: str,
        priority: Literal["low", "medium", "high"] = "medium",
    ) -> dict[str, Any]:
        cleaned = title.strip()
        if not cleaned:
            raise ValueError("Todo title cannot be empty.")
        items = self._load(user_id, session_id)
        next_id = max((int(item.get("id", 0)) for item in items), default=0) + 1
        record = {
            "id": next_id,
            "title": cleaned,
            "priority": priority,
            "done": False,
            "created_at": utc_now_iso(),
        }
        items.append(record)
        self._save(user_id, session_id, items)
        return record

    def list_items(self, user_id: str, session_id: str) -> list[dict[str, Any]]:
        return self._load(user_id, session_id)

    def complete(self, user_id: str, session_id: str, todo_id: int) -> dict[str, Any]:
        items = self._load(user_id, session_id)
        for item in items:
            if int(item.get("id", -1)) == todo_id:
                item["done"] = True
                item["completed_at"] = utc_now_iso()
                self._save(user_id, session_id, items)
                return item
        raise ValueError(f"Todo id={todo_id} not found in current session.")

    def delete(self, user_id: str, session_id: str, todo_id: int) -> dict[str, Any]:
        items = self._load(user_id, session_id)
        for idx, item in enumerate(items):
            if int(item.get("id", -1)) == todo_id:
                removed = items.pop(idx)
                self._save(user_id, session_id, items)
                return removed
        raise ValueError(f"Todo id={todo_id} not found in current session.")


class TodoArgs(BaseModel):
    """Public schema intentionally excludes user_id and session_id."""

    action: Literal["add", "list", "complete", "delete"] = Field(
        description="Operation to perform on the current session's todo list."
    )
    title: str | None = Field(
        default=None,
        description="Task description (required when action='add').",
    )
    todo_id: int | None = Field(
        default=None,
        description="Numeric todo ID (required when action='complete' or 'delete').",
    )
    priority: Literal["low", "medium", "high"] = Field(
        default="medium",
        description="Priority level for action='add'.",
    )


class TodoTool(BaseTool):
    name = "todo"
    description = (
        "Manage the current session's todo list (add, list, complete, delete). "
        "Each chat window has its own isolated todo list."
    )
    args_schema = TodoArgs

    def execute(self, args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, TodoArgs)
        if args.action == "add":
            if not args.title:
                raise ValueError("'title' is required when action='add'.")
            item = ctx.todo_store.add(ctx.user_id, ctx.session_id, args.title, args.priority)
            return {"ok": True, "action": "add", "item": item}
        if args.action == "list":
            items = ctx.todo_store.list_items(ctx.user_id, ctx.session_id)
            return {"ok": True, "action": "list", "count": len(items), "items": items}
        if args.action == "complete":
            if args.todo_id is None:
                raise ValueError("'todo_id' is required when action='complete'.")
            item = ctx.todo_store.complete(ctx.user_id, ctx.session_id, args.todo_id)
            return {"ok": True, "action": "complete", "item": item}
        if args.action == "delete":
            if args.todo_id is None:
                raise ValueError("'todo_id' is required when action='delete'.")
            item = ctx.todo_store.delete(ctx.user_id, ctx.session_id, args.todo_id)
            return {"ok": True, "action": "delete", "removed": item}
        raise ValueError(f"Unsupported todo action: {args.action}")
