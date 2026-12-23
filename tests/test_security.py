"""Static security checks: no hardcoded API keys and no session/user IDs in tool schemas."""

from __future__ import annotations

import re
from pathlib import Path

from mini_agent.tools.search import create_default_registry

REPO_ROOT = Path(__file__).resolve().parent.parent
_SECRET_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}\b")


def test_no_hardcoded_api_keys_in_repo() -> None:
    targets: list[Path] = []
    for folder in ("src", "tests", "static"):
        base = REPO_ROOT / folder
        if base.exists():
            targets.extend(
                p for p in base.rglob("*") if p.is_file() and p.suffix in {".py", ".jsonl", ".toml", ".md", ".html"}
            )
    for fname in ("cli.py", "server.py", ".env.example", "pyproject.toml"):
        candidate = REPO_ROOT / fname
        if candidate.exists():
            targets.append(candidate)

    findings: list[str] = []
    for path in targets:
        text = path.read_text(encoding="utf-8", errors="ignore")
        if _SECRET_KEY_RE.search(text):
            findings.append(str(path.relative_to(REPO_ROOT)))
    assert findings == [], f"Potential hardcoded API keys found in: {findings}"


def test_no_identity_fields_leaked_in_tool_schemas() -> None:
    forbidden = {"session_id", "user_id"}
    registry = create_default_registry()
    for schema in registry.get_schemas():
        name = schema["function"]["name"]
        props = set(schema["function"]["parameters"].get("properties", {}).keys())
        leaked = props & forbidden
        assert not leaked, f"Tool '{name}' leaked forbidden identity fields into schema: {leaked}"
