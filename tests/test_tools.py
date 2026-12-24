"""Unit tests for ToolRegistry, Todo isolation, AST Calculator, Weather, Search, and ReadDocs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import BaseModel

from mini_agent.tools.base import BaseTool, ToolContext
from mini_agent.tools.calculator import safe_eval_math
from mini_agent.tools.registry import ToolRegistry, truncate_bounded_output
from mini_agent.tools.search import create_default_registry
from mini_agent.tools.todo import TodoStore
from mini_agent.types import ToolCall


class _BoomArgs(BaseModel):
    msg: str


class _BoomTool(BaseTool):
    name = "boom"
    description = "Always raises an error."
    args_schema = _BoomArgs

    def execute(self, args: BaseModel, ctx: ToolContext) -> dict:
        raise RuntimeError("intentional failure")


def _make_ctx(tmp_path: Path, user_id: str = "user_a", session_id: str = "win1") -> ToolContext:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(exist_ok=True)
    (docs_dir / "guide.md").write_text("Hello Agent Harness! " * 20, encoding="utf-8")
    return ToolContext(
        user_id=user_id,
        session_id=session_id,
        todo_store=TodoStore(tmp_path / "todos"),
        docs_dir=docs_dir,
    )


def test_registry_deterministic_schema_order_and_duplicate_rejection() -> None:
    registry = create_default_registry()
    names = [s["function"]["name"] for s in registry.get_schemas()]
    assert names == sorted(names)
    assert {"todo", "calculator", "weather", "search", "read_docs"}.issubset(set(names))

    with pytest.raises(ValueError, match="already registered"):
        registry.register(registry.get("todo"))  # type: ignore[arg-type]


def test_registry_wraps_parse_unknown_validation_and_execution_errors(tmp_path: Path) -> None:
    registry = create_default_registry()
    registry.register(_BoomTool())
    ctx = _make_ctx(tmp_path)

    r_parse = registry.execute(
        ToolCall(id="1", name="todo", raw_arguments="{bad", parse_error="Invalid JSON"),
        ctx,
    )
    assert not r_parse.ok and r_parse.error_type == "arg_parse_error"

    r_unknown = registry.execute(
        ToolCall(id="2", name="nonexistent", raw_arguments="{}", arguments={}),
        ctx,
    )
    assert not r_unknown.ok and r_unknown.error_type == "unknown_tool"
    assert "todo" in r_unknown.content

    r_valid = registry.execute(
        ToolCall(id="3", name="todo", raw_arguments='{"action":"invalid"}', arguments={"action": "invalid"}),
        ctx,
    )
    assert not r_valid.ok and r_valid.error_type == "arg_validation_error"

    r_exec = registry.execute(
        ToolCall(id="4", name="boom", raw_arguments='{"msg":"x"}', arguments={"msg": "x"}),
        ctx,
    )
    assert not r_exec.ok and r_exec.error_type == "tool_execution_error"
    assert "intentional failure" in r_exec.content


def test_calculator_safe_ast_eval_and_injection_blocking() -> None:
    assert safe_eval_math("(12 + 8) * 3 / 4") == 15.0
    assert safe_eval_math("sqrt(144) + 2**3") == 20.0
    assert safe_eval_math("round(pi, 2)") == 3.14

    with pytest.raises(ZeroDivisionError):
        safe_eval_math("1 / 0")
    with pytest.raises(ValueError, match="whitelisted"):
        safe_eval_math("__import__('os').system('echo pwned')")
    with pytest.raises(ValueError, match="Disallowed|whitelisted"):
        safe_eval_math("(lambda: 1)()")
    with pytest.raises(ValueError, match="safe limit"):
        safe_eval_math("2 ** 5000")


def test_todo_physical_isolation_and_persistence_reload(tmp_path: Path) -> None:
    registry = create_default_registry()
    todo_store_dir = tmp_path / "todos"
    ctx1 = ToolContext("user_a", "win1", TodoStore(todo_store_dir))
    ctx2 = ToolContext("user_a", "win2", TodoStore(todo_store_dir))

    # Add items in two separate sessions under the same user.
    registry.execute(
        ToolCall(id="t1", name="todo", raw_arguments="{}", arguments={"action": "add", "title": "广州下雨记得带伞", "priority": "high"}),
        ctx1,
    )
    registry.execute(
        ToolCall(id="t2", name="todo", raw_arguments="{}", arguments={"action": "add", "title": "周五前写完周报"}),
        ctx2,
    )

    # Reload from disk using a fresh TodoStore instance.
    reloaded = TodoStore(todo_store_dir)
    win1_items = reloaded.list_items("user_a", "win1")
    win2_items = reloaded.list_items("user_a", "win2")
    assert [i["title"] for i in win1_items] == ["广州下雨记得带伞"]
    assert [i["title"] for i in win2_items] == ["周五前写完周报"]

    # Complete and delete inside win1 does not affect win2.
    reloaded.complete("user_a", "win1", 1)
    assert reloaded.list_items("user_a", "win1")[0]["done"] is True
    assert reloaded.list_items("user_a", "win2")[0]["done"] is False
    reloaded.delete("user_a", "win1", 1)
    assert reloaded.list_items("user_a", "win1") == []
    assert len(reloaded.list_items("user_a", "win2")) == 1


def test_weather_search_read_docs_and_bounded_output(tmp_path: Path) -> None:
    registry = create_default_registry()
    ctx = _make_ctx(tmp_path)

    w_res = registry.execute(
        ToolCall(id="w1", name="weather", raw_arguments="{}", arguments={"city": "guangzhou", "day": "tomorrow"}),
        ctx,
    )
    w_data = json.loads(w_res.content)
    assert w_res.ok and w_data["ok"] is True and w_data["city"] == "广州"

    w_miss = registry.execute(
        ToolCall(id="w2", name="weather", raw_arguments="{}", arguments={"city": "Atlantis"}),
        ctx,
    )
    assert json.loads(w_miss.content)["ok"] is False

    s_res = registry.execute(
        ToolCall(id="s1", name="search", raw_arguments="{}", arguments={"query": "KV Cache", "top_k": 2}),
        ctx,
    )
    s_data = json.loads(s_res.content)
    assert s_res.ok and s_data["count"] >= 1

    d_ok = registry.execute(
        ToolCall(id="d1", name="read_docs", raw_arguments="{}", arguments={"filename": "guide.md"}),
        ctx,
    )
    assert d_ok.ok and "Hello Agent Harness" in d_ok.content

    # Path traversal must be blocked.
    d_bad = registry.execute(
        ToolCall(id="d2", name="read_docs", raw_arguments="{}", arguments={"filename": "../secret.txt"}),
        ctx,
    )
    assert not d_bad.ok and "Path traversal blocked" in d_bad.content

    # Bounded output keeps head and tail with omission notice.
    long_text = "HEAD_" + ("X" * 3000) + "_TAIL"
    bounded, was_truncated = truncate_bounded_output(long_text, max_chars=200)
    assert was_truncated is True
    assert bounded.startswith("HEAD_")
    assert bounded.endswith("_TAIL")
    assert "truncated" in bounded


def test_unicode_session_ids_do_not_collide(tmp_path: Path) -> None:
    from mini_agent.session.manager import SessionManager
    from mini_agent.tools.todo import sanitize_path_segment
    from mini_agent.types import Message

    assert sanitize_path_segment("测试") != sanitize_path_segment("周报")

    mgr = SessionManager(tmp_path / "data")
    s1 = mgr.get_or_create("用户甲", "测试")
    s2 = mgr.get_or_create("用户甲", "周报")
    mgr.append_message(s1, Message(role="user", content="窗口测试内容", turn_id=1))
    mgr.append_message(s2, Message(role="user", content="窗口周报内容", turn_id=1))
    mgr.get_todo_store().add("用户甲", "测试", "待办A")
    mgr.get_todo_store().add("用户甲", "周报", "待办B")

    # Reload from disk to verify zero collision on both JSONL and Todo JSON files.
    reloaded = SessionManager(tmp_path / "data")
    assert [m.content for m in reloaded.get_or_create("用户甲", "测试").messages] == ["窗口测试内容"]
    assert [m.content for m in reloaded.get_or_create("用户甲", "周报").messages] == ["窗口周报内容"]
    assert [i["title"] for i in reloaded.get_todo_store().list_items("用户甲", "测试")] == ["待办A"]
    assert [i["title"] for i in reloaded.get_todo_store().list_items("用户甲", "周报")] == ["待办B"]


def test_nested_pydantic_schema_preserves_defs() -> None:
    class _Inner(BaseModel):
        tag: str

    class _OuterArgs(BaseModel):
        item: _Inner

    class _NestedTool(BaseTool):
        name = "nested"
        description = "Nested schema test."
        args_schema = _OuterArgs

        def execute(self, args: BaseModel, ctx: ToolContext) -> dict:
            return {"ok": True}

    schema = _NestedTool().to_openai_schema()
    assert "$defs" in schema["function"]["parameters"]
    assert "_Inner" in schema["function"]["parameters"]["$defs"]


def test_calculator_dos_protections() -> None:
    with pytest.raises(ValueError, match="magnitude"):
        safe_eval_math("(10 ** 100) ** 100")
    with pytest.raises(ValueError, match="magnitude"):
        safe_eval_math("99999999 ** 1000")
    with pytest.raises(ValueError, match="magnitude"):
        safe_eval_math("pow(1000000, 100)")
    with pytest.raises(ValueError, match="length"):
        safe_eval_math("1+" * 200 + "1")
    with pytest.raises(ValueError, match="depth"):
        safe_eval_math("abs(" * 15 + "1" + ")" * 15)
    with pytest.raises(ValueError, match="node"):
        # Balanced binary tree has shallow depth (<= 6) while exceeding 64 AST nodes.
        pair = "(1+1)"
        quad = f"({pair}+{pair})"
        octa = f"({quad}+{quad})"
        safe_eval_math(f"({octa}+{octa})+({octa}+{octa})")


def test_search_chinese_bigram_prevents_single_char_false_positive(tmp_path: Path) -> None:
    registry = create_default_registry()
    ctx = _make_ctx(tmp_path)

    # Regression for real trace.jsonl bug: "红楼梦 作者" must NOT match "高效周报写作模板" on "作".
    miss = registry.execute(
        ToolCall(id="s_miss", name="search", raw_arguments="{}", arguments={"query": "红楼梦 作者"}),
        ctx,
    )
    miss_data = json.loads(miss.content)
    assert miss.ok and miss_data["count"] == 0 and miss_data["results"] == []

    # Valid Chinese bigram & ASCII queries still hit expected entries.
    hit_cn = registry.execute(
        ToolCall(id="s_cn", name="search", raw_arguments="{}", arguments={"query": "周报模板"}),
        ctx,
    )
    hit_cn_data = json.loads(hit_cn.content)
    assert hit_cn.ok and hit_cn_data["count"] >= 1
    assert "周报" in hit_cn_data["results"][0]["title"]

    hit_en = registry.execute(
        ToolCall(id="s_en", name="search", raw_arguments="{}", arguments={"query": "KV Cache"}),
        ctx,
    )
    hit_en_data = json.loads(hit_en.content)
    assert hit_en.ok and hit_en_data["count"] >= 1
    assert "KV Cache" in hit_en_data["results"][0]["title"]
