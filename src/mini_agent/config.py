"""Runtime configuration loaded strictly from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _default_root() -> Path:
    return _PROJECT_ROOT if (_PROJECT_ROOT / "pyproject.toml").exists() else Path.cwd()


@dataclass
class AgentConfig:
    api_key: str | None = field(default=None, repr=False)
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-chat"

    max_steps: int = 8
    budget_warning_threshold: int = 2
    loop_repeat_limit: int = 3

    max_context_tokens: int = 6000
    compact_high_watermark: float = 0.75
    compact_turn_threshold: int = 12
    keep_recent_turns: int = 4
    max_tool_output_chars: int = 2000

    llm_timeout_seconds: float = 60.0
    llm_max_retries: int = 3

    data_dir: Path = field(default_factory=lambda: _default_root() / "data")
    docs_dir: Path = field(default_factory=lambda: _default_root() / "sample_docs")
    trace_path: Path = field(default_factory=lambda: _default_root() / "logs" / "trace.jsonl")

    @classmethod
    def from_env(cls, env_file: Path | str | None = None, **overrides: object) -> AgentConfig:
        """Load configuration from .env (if present) and OS environment variables.

        Real API keys are never hardcoded, logged, or included in repr().
        """
        load_dotenv(dotenv_path=env_file, override=False)
        api_key = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY") or None
        base_url = os.environ.get("DEEPSEEK_BASE_URL") or "https://api.deepseek.com"
        model = os.environ.get("DEEPSEEK_MODEL") or "deepseek-chat"
        data = {
            "api_key": api_key,
            "base_url": base_url,
            "model": model,
        }
        data.update(overrides)
        return cls(**data)  # type: ignore[arg-type]
