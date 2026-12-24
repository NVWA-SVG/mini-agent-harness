"""Interactive multi-session CLI for mini-agent-harness."""

from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path

from rich.console import Console
from rich.markup import escape

# Allow running `python cli.py` directly without editable install.
_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from mini_agent.config import AgentConfig
from mini_agent.context import ContextManager, DEFAULT_SYSTEM_PROMPT
from mini_agent.llm.base import LLMProvider, LLMProviderError
from mini_agent.llm.deepseek import DeepSeekProvider
from mini_agent.llm.mock import MockLLMProvider
from mini_agent.runtime import AgentRuntime
from mini_agent.session.manager import SessionManager
from mini_agent.tools.search import create_default_registry
from mini_agent.tracer import RunTracer
from mini_agent.types import LLMResponse, StepTrace

HELP_TEXT = """Commands:
  /new [id]      Create and switch to a new session
  /switch <id>   Switch to an existing (or new) session
  /sessions      List all sessions for the current user
  /user <id>     Switch active user_id (loads that user's sessions)
  /todos         Show todos isolated to the current session
  /compact       Manually trigger context compaction if eligible
  /trace         Show trace log path
  /help          Show this help message
  /exit          Quit CLI"""


def _build_mock_provider() -> MockLLMProvider:
    def _echo_responder(messages: list[dict], tools: list[dict] | None) -> LLMResponse:
        last_user = next(
            (m.get("content", "") for m in reversed(messages) if m.get("role") == "user"),
            "",
        )
        return LLMResponse(
            content=f"[mock mode] Received: {last_user}",
            finish_reason="stop",
            raw_model="mock-cli",
        )

    return MockLLMProvider(default_responder=_echo_responder)


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive multi-session mini-agent CLI")
    parser.add_argument("--user", default="user_a", help="User ID for session isolation")
    parser.add_argument("--session", default="win1", help="Initial session ID")
    parser.add_argument("--verbose", action="store_true", help="Print live step traces")
    parser.add_argument("--mock", action="store_true", help="Run with offline mock LLM")
    args = parser.parse_args()

    console = Console()
    config = AgentConfig.from_env()
    session_manager = SessionManager(config.data_dir)
    registry = create_default_registry()
    context_manager = ContextManager(
        max_context_tokens=config.max_context_tokens,
        high_watermark=config.compact_high_watermark,
        turn_threshold=config.compact_turn_threshold,
        keep_recent_turns=config.keep_recent_turns,
    )
    trace_path = config.trace_path

    def _on_trace(event: StepTrace) -> None:
        if not args.verbose:
            return
        if event.event_type == "tool":
            name = escape(str((event.tool_call or {}).get("name")))
            ok = (event.tool_result or {}).get("ok")
            console.print(f"[dim]  \\[tool] {name} ok={ok} ({event.tool_ms:.1f}ms)[/dim]")
        elif event.event_type == "llm":
            cache_hit = (event.usage or {}).get("prompt_cache_hit_tokens", 0)
            cache_info = f" cache_hit={cache_hit}" if cache_hit else ""
            detail = escape(event.detail or "")
            console.print(
                f"[dim]  \\[llm] step={event.step} ({event.llm_ms:.1f}ms) {detail}{cache_info}[/dim]"
            )
        elif event.event_type == "compaction":
            console.print(f"[dim]  \\[compact] {escape(event.detail or '')}[/dim]")
        elif event.event_type in ("loop_break", "error"):
            console.print(
                f"[yellow]  \\[{escape(event.event_type)}] {escape(event.detail or '')}[/yellow]"
            )

    tracer = RunTracer(trace_path, on_event=_on_trace)

    llm: LLMProvider
    if args.mock:
        llm = _build_mock_provider()
        console.print("[yellow]Running in --mock mode (no live API calls).[/yellow]")
    else:
        try:
            llm = DeepSeekProvider(
                api_key=config.api_key,
                base_url=config.base_url,
                model=config.model,
                timeout_seconds=config.llm_timeout_seconds,
                max_retries=config.llm_max_retries,
            )
        except LLMProviderError as exc:
            console.print(f"[red]Startup error:[/red] {escape(str(exc))}")
            console.print("Hint: configure DEEPSEEK_API_KEY in .env / environment, or run with --mock.")
            raise SystemExit(1) from exc

    runtime = AgentRuntime(
        config=config,
        llm=llm,
        registry=registry,
        session_manager=session_manager,
        context_manager=context_manager,
        tracer=tracer,
        use_llm_summary=not args.mock,
    )

    current_user = args.user
    current_session = args.session
    session_manager.get_or_create(current_user, current_session)

    console.print(
        f"[bold green]mini-agent-harness[/bold green] | user=[cyan]{escape(current_user)}[/cyan] | "
        f"session=[cyan]{escape(current_session)}[/cyan] | trace=[dim]{escape(str(trace_path))}[/dim]"
    )
    console.print("Type /help for commands.")

    while True:
        try:
            user_input = input(f"\n[{current_user}/{current_session}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nBye.")
            break

        if not user_input:
            continue
        if user_input in ("/exit", "/quit"):
            console.print("Bye.")
            break
        if user_input == "/help":
            console.print(HELP_TEXT)
            continue
        if user_input == "/trace":
            console.print(f"Trace log: {trace_path.resolve()}")
            continue
        if user_input == "/sessions":
            for item in session_manager.list_sessions(current_user):
                marker = "*" if item["session_id"] == current_session else " "
                console.print(
                    f" {marker} {escape(item['session_id'])} | turns={item['total_turns']} "
                    f"compacted={item['compacted_turns']} active_msgs={item['active_messages']}"
                )
            continue
        if user_input == "/todos":
            items = session_manager.get_todo_store().list_items(current_user, current_session)
            if not items:
                console.print("(no todos in this session)")
            else:
                for item in items:
                    box = "x" if item.get("done") else " "
                    console.print(
                        f"  \\[{box}] #{item['id']} ({escape(str(item['priority']))}) "
                        f"{escape(str(item['title']))}"
                    )
            continue
        if user_input.startswith("/new"):
            parts = user_input.split(maxsplit=1)
            new_id = parts[1].strip() if len(parts) > 1 else None
            state = session_manager.create_session(current_user, new_id)
            current_session = state.session_id
            console.print(f"Switched to new session: [cyan]{escape(current_session)}[/cyan]")
            continue
        if user_input.startswith("/switch"):
            parts = user_input.split(maxsplit=1)
            if len(parts) < 2 or not parts[1].strip():
                console.print("[yellow]Usage: /switch <session_id>[/yellow]")
                continue
            current_session = parts[1].strip()
            session_manager.get_or_create(current_user, current_session)
            console.print(f"Switched to session: [cyan]{escape(current_session)}[/cyan]")
            continue
        if user_input.startswith("/user"):
            parts = user_input.split(maxsplit=1)
            if len(parts) < 2 or not parts[1].strip():
                console.print(
                    f"Current user: [cyan]{escape(current_user)}[/cyan] | "
                    "[yellow]Usage: /user <user_id>[/yellow]"
                )
                continue
            current_user = parts[1].strip()
            existing = session_manager.list_sessions(current_user)
            current_session = existing[0]["session_id"] if existing else "win1"
            session_manager.get_or_create(current_user, current_session)
            console.print(
                f"Switched to user: [cyan]{escape(current_user)}[/cyan] | "
                f"session: [cyan]{escape(current_session)}[/cyan]"
            )
            continue
        if user_input == "/compact":
            state = session_manager.get_or_create(current_user, current_session)
            before_count = len(state.messages)
            ok = context_manager.compact(
                state,
                llm=llm,
                use_llm_summary=not args.mock,
                system_prompt=DEFAULT_SYSTEM_PROMPT,
                tool_schemas=registry.get_schemas(),
            )
            if ok:
                session_manager.save_compaction(state)
                tracer.record(
                    StepTrace(
                        trace_id=uuid.uuid4().hex[:12],
                        user_id=current_user,
                        session_id=current_session,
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
                console.print(
                    f"Compacted. compacted_turns={state.compacted_turns}, active_msgs={len(state.messages)}"
                )
            else:
                console.print("Nothing to compact (not enough turns yet).")
            continue

        result = runtime.run_turn(current_user, current_session, user_input)
        console.print(f"\n[bold]Assistant:[/bold] {escape(result.answer)}")
        if args.verbose:
            console.print(
                f"[dim]turn={result.turn_id} steps={result.steps} "
                f"reason={result.stopped_reason} compacted={result.compacted} "
                f"trace={result.trace_id}[/dim]"
            )


if __name__ == "__main__":
    main()
