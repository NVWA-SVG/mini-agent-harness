"""Mock web search tool and sandboxed read_docs tool with path-traversal protection."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from mini_agent.tools.base import BaseTool, ToolContext
from mini_agent.tools.calculator import CalculatorTool
from mini_agent.tools.registry import ToolRegistry
from mini_agent.tools.todo import TodoTool
from mini_agent.tools.weather import WeatherTool

_ASCII_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]{2,}")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")

_MOCK_KB: list[dict[str, str]] = [
    {
        "title": "Agent Harness 核心架构",
        "source": "mock://agent-harness-overview",
        "snippet": "Agent Harness 负责工具注册与 Schema 校验、多 Session 隔离、上下文高水位压缩、步数预算控制以及 trace.jsonl 可观测日志。",
    },
    {
        "title": "KV Cache 分层优化实践",
        "source": "mock://kv-cache-layering",
        "snippet": "将静态 System Prompt 与排序稳定的 Tool Schema 置于前缀命中区（L1-L6），将动态记忆召回与步数预算提醒置于尾部增量区（L7-L8），并采用高水位低频压缩保护 Prefix Cache。",
    },
    {
        "title": "DeepSeek OpenAI-Compatible Tool Calling 注意事项",
        "source": "mock://deepseek-tool-calling",
        "snippet": "使用原生 tools/tool_calls 协议时，必须保证每条 assistant(tool_calls) 后紧跟匹配 tool_call_id 的 tool 消息；跨回合不回填 reasoning_content，仅落盘 Trace。",
    },
    {
        "title": "高效周报写作模板",
        "source": "mock://weekly-report-tips",
        "snippet": "周报结构建议包含：本周核心完成（量化结果）、关键阻塞与风险、下周优先事项与需要协作支持的资源。",
    },
    {
        "title": "差旅与天气出行清单",
        "source": "mock://travel-weather-checklist",
        "snippet": "雨天出行前建议在待办中加入携带雨伞、提前 15 分钟出门、检查防滑鞋履与重要证件防水收纳。",
    },
]


def _tokenize_search(text: str) -> tuple[set[str], set[str]]:
    """Extract ASCII words (>=2 chars) and CJK bigrams to avoid single-char false positives."""
    ascii_tokens = {tok.lower() for tok in _ASCII_TOKEN_RE.findall(text)}
    cjk_bigrams: set[str] = set()
    for run in _CJK_RUN_RE.findall(text):
        if len(run) >= 2:
            for i in range(len(run) - 1):
                cjk_bigrams.add(run[i : i + 2])
    return ascii_tokens, cjk_bigrams


class SearchArgs(BaseModel):
    query: str = Field(description="Search keywords or question.")
    top_k: int = Field(default=3, ge=1, le=5, description="Maximum number of results to return.")


class SearchTool(BaseTool):
    name = "search"
    description = "Search the mock local knowledge base for relevant articles and snippets."
    args_schema = SearchArgs

    def execute(self, args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, SearchArgs)
        q_lower = args.query.lower().strip()
        q_ascii, q_bigrams = _tokenize_search(args.query)
        single_cjk_fallback = (
            q_lower if (not q_ascii and not q_bigrams and len(q_lower) == 1 and "\u4e00" <= q_lower <= "\u9fff") else None
        )
        scored: list[tuple[int, dict[str, str]]] = []
        for entry in _MOCK_KB:
            haystack = f"{entry['title']} {entry['snippet']}"
            h_lower = haystack.lower()
            h_ascii, h_bigrams = _tokenize_search(haystack)
            score = 2 * len(q_ascii & h_ascii) + 2 * len(q_bigrams & h_bigrams)
            if len(q_lower) >= 2 and q_lower in h_lower:
                score += 5
            elif single_cjk_fallback and single_cjk_fallback in h_lower:
                score += 2
            if score >= 2:
                scored.append((score, entry))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        results = [item for _, item in scored[: args.top_k]]
        return {
            "ok": True,
            "query": args.query,
            "count": len(results),
            "results": results,
        }


class ReadDocsArgs(BaseModel):
    filename: str = Field(
        description="Relative file path inside the allowed docs directory, e.g. 'agent_harness_guide.md'."
    )


class ReadDocsTool(BaseTool):
    name = "read_docs"
    description = "Safely read a UTF-8 document inside the sandboxed docs directory (blocks path traversal)."
    args_schema = ReadDocsArgs

    def execute(self, args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, ReadDocsArgs)
        if ctx.docs_dir is None:
            raise ValueError("Document directory is not configured.")
        base = Path(ctx.docs_dir).resolve()
        candidate = (base / args.filename).resolve()
        if not candidate.is_relative_to(base):
            raise ValueError("Path traversal blocked: filename must stay inside the docs directory.")
        if not candidate.exists() or not candidate.is_file():
            raise FileNotFoundError(f"Document '{args.filename}' not found in docs directory.")
        content = candidate.read_text(encoding="utf-8")
        return {
            "ok": True,
            "filename": candidate.relative_to(base).as_posix(),
            "length": len(content),
            "content": content,
        }


def create_default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(TodoTool())
    registry.register(CalculatorTool())
    registry.register(WeatherTool())
    registry.register(SearchTool())
    registry.register(ReadDocsTool())
    return registry
