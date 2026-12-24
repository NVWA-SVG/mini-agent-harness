"""Core framework-free Agent Runtime Loop with budget guards, loop detection, and tracing."""

from __future__ import annotations

import json
import uuid
from typing import Callable

from mini_agent.config import AgentConfig
from mini_agent.context import ContextManager, DEFAULT_SYSTEM_PROMPT
from mini_agent.llm.base import LLMProvider, LLMProviderError
from mini_agent.parser import parse_llm_response
from mini_agent.session.manager import SessionManager
from mini_agent.tools.base import ToolContext
from mini_agent.tools.registry import ToolRegistry
from mini_agent.tracer import RunTracer
from mini_agent.types import HarnessState, Message, StepTrace, ToolCall, TurnResult

MemoryRetriever = Callable[[str, str, str], str | None]


class LoopDetector:
    """Circuit breaker for repeated identical calls, 2-step cycles, and repeated failures."""

    def __init__(self, repeat_limit: int = 3, consecutive_error_limit: int = 4) -> None:
        self.repeat_limit = max(2, repeat_limit)
        self.consecutive_error_limit = max(2, consecutive_error_limit)
        self._history: list[tuple[str, str, bool]] = []

    def reset(self) -> None:
        self._history.clear()

    def record(self, tool_call: ToolCall, ok: bool) -> bool:
        """Return True if the loop detector trips on this call."""
        if tool_call.arguments is not None:
            arg_sig = json.dumps(tool_call.arguments, sort_keys=True, ensure_ascii=False)
        else:
            arg_sig = tool_call.raw_arguments.strip()
        signature = (tool_call.name, arg_sig, ok)
        self._history.append(signature)

        # 1) Identical consecutive calls (A -> A -> A)
        if len(self._history) >= self.repeat_limit:
            recent = self._history[-self.repeat_limit :]
            if all(item == signature for item in recent):
                return True

        # 2) Alternating 2-step cycle (A -> B -> A -> B)
        if len(self._history) >= 4:
            if self._history[-4:-2] == self._history[-2:] and self._history[-1] != self._history[-2]:
                return True

        # 3) Consecutive failing tool calls (even with varying arguments)
        if len(self._history) >= self.consecutive_error_limit:
            recent_errors = self._history[-self.consecutive_error_limit :]
            if all(not item[2] for item in recent_errors):
                return True

        return False


class AgentRuntime:
    def __init__(
        self,
        config: AgentConfig,
        llm: LLMProvider,
        registry: ToolRegistry,
        session_manager: SessionManager,
        context_manager: ContextManager,
        tracer: RunTracer,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        memory_retriever: MemoryRetriever | None = None,
        use_llm_summary: bool = False,
    ) -> None:
        self.config = config
        self.llm = llm
        self.registry = registry
        self.session_manager = session_manager
        self.context_manager = context_manager
        self.tracer = tracer
        self.system_prompt = system_prompt
        self.memory_retriever = memory_retriever
        self.use_llm_summary = use_llm_summary

    def _wrap_up(
        self,
        state: HarnessState,
        turn_id: int,
        trace_id: str,
        step: int,
        reason: str,
        fallback_text: str,
        on_event: Callable[[StepTrace], None] | None = None,
    ) -> str:
        """Request a graceful final summary with tools disabled."""
        messages = self.context_manager.build_messages(
            state,
            system_prompt=self.system_prompt,
            budget_hint=reason,
        )
        try:
            resp = self.llm.chat(messages=messages, tools=None, temperature=0.2)
            parsed = parse_llm_response(resp)
            answer = parsed.final_answer or fallback_text
            self.tracer.record(
                StepTrace(
                    trace_id=trace_id,
                    user_id=state.user_id,
                    session_id=state.session_id,
                    turn_id=turn_id,
                    step=step,
                    event_type="llm",
                    llm_ms=resp.latency_ms,
                    usage={
                        "prompt_tokens": resp.prompt_tokens,
                        "completion_tokens": resp.completion_tokens,
                        "total_tokens": resp.total_tokens,
                        "prompt_cache_hit_tokens": resp.cache_hit_tokens,
                        "prompt_cache_miss_tokens": resp.cache_miss_tokens,
                    },
                    reasoning=parsed.thought,
                    detail="graceful_wrap_up",
                ),
                extra_on_event=on_event,
            )
            return answer
        except Exception as exc:
            self.tracer.record(
                StepTrace(
                    trace_id=trace_id,
                    user_id=state.user_id,
                    session_id=state.session_id,
                    turn_id=turn_id,
                    step=step,
                    event_type="error",
                    error_type=type(exc).__name__,
                    detail=f"Wrap-up failed: {exc}",
                ),
                extra_on_event=on_event,
            )
            return fallback_text

    def run_turn(
        self,
        user_id: str,
        session_id: str,
        user_input: str,
        on_event: Callable[[StepTrace], None] | None = None,
    ) -> TurnResult:
        trace_id = uuid.uuid4().hex[:12]
        cleaned_input = user_input.strip()
        state = self.session_manager.get_or_create(user_id, session_id)
        if not cleaned_input:
            return TurnResult(
                session_id=session_id,
                turn_id=state.total_turns,
                trace_id=trace_id,
                answer="Please enter a non-empty message.",
                steps=0,
                compacted=False,
                stopped_reason="empty_input",
            )

        turn_id = state.total_turns + 1
        compacted = False
        tool_schemas = self.registry.get_schemas()

        # Pre-turn high-watermark compaction check (low-frequency to protect KV Cache).
        if self.context_manager.should_compact(
            state,
            system_prompt=self.system_prompt,
            tool_schemas=tool_schemas,
        ):
            before_count = len(state.messages)
            compacted = self.context_manager.compact(
                state,
                llm=self.llm,
                use_llm_summary=self.use_llm_summary,
                system_prompt=self.system_prompt,
                tool_schemas=tool_schemas,
            )
            if compacted:
                self.session_manager.save_compaction(state)
                self.tracer.record(
                    StepTrace(
                        trace_id=trace_id,
                        user_id=user_id,
                        session_id=session_id,
                        turn_id=turn_id,
                        step=0,
                        event_type="compaction",
                        compacted=True,
                        detail=f"messages {before_count} -> {len(state.messages)}; compacted_turns={state.compacted_turns}",
                    ),
                    extra_on_event=on_event,
                )

        # Optional L7-L8 memory retrieval hook (never mutates static system prompt).
        memory_context = (
            self.memory_retriever(user_id, session_id, cleaned_input)
            if self.memory_retriever is not None
            else None
        )

        # Persist user message.
        user_msg = Message(role="user", content=cleaned_input, turn_id=turn_id)
        self.session_manager.append_message(state, user_msg)

        ctx = ToolContext(
            user_id=user_id,
            session_id=session_id,
            todo_store=self.session_manager.get_todo_store(),
            docs_dir=self.config.docs_dir,
        )
        loop_detector = LoopDetector(repeat_limit=self.config.loop_repeat_limit)
        tool_calls_made: list[str] = []

        for step in range(1, self.config.max_steps + 1):
            remaining = self.config.max_steps - step + 1
            budget_hint: str | None = None
            if remaining <= self.config.budget_warning_threshold:
                budget_hint = (
                    f"Only {remaining} step(s) left in this turn. "
                    "Converge quickly and prepare a clear final answer."
                )

            request_messages = self.context_manager.build_messages(
                state,
                system_prompt=self.system_prompt,
                memory_context=memory_context,
                budget_hint=budget_hint,
            )

            try:
                resp = self.llm.chat(messages=request_messages, tools=tool_schemas)
            except LLMProviderError as exc:
                error_answer = f"Sorry, the LLM request failed: {exc}"
                # Close the turn so session history never retains a dangling user/tool message.
                self.session_manager.append_message(
                    state,
                    Message(role="assistant", content=error_answer, turn_id=turn_id),
                )
                self.tracer.record(
                    StepTrace(
                        trace_id=trace_id,
                        user_id=user_id,
                        session_id=session_id,
                        turn_id=turn_id,
                        step=step,
                        event_type="error",
                        error_type="llm_provider_error",
                        detail=str(exc),
                    ),
                    extra_on_event=on_event,
                )
                return TurnResult(
                    session_id=session_id,
                    turn_id=turn_id,
                    trace_id=trace_id,
                    answer=error_answer,
                    steps=step,
                    compacted=compacted,
                    stopped_reason="error",
                    tool_calls_made=tool_calls_made,
                )

            parsed = parse_llm_response(resp)
            self.tracer.record(
                StepTrace(
                    trace_id=trace_id,
                    user_id=user_id,
                    session_id=session_id,
                    turn_id=turn_id,
                    step=step,
                    event_type="llm",
                    llm_ms=resp.latency_ms,
                    usage={
                        "prompt_tokens": resp.prompt_tokens,
                        "completion_tokens": resp.completion_tokens,
                        "total_tokens": resp.total_tokens,
                        "prompt_cache_hit_tokens": resp.cache_hit_tokens,
                        "prompt_cache_miss_tokens": resp.cache_miss_tokens,
                    },
                    reasoning=parsed.thought,
                    detail=f"tool_calls={len(parsed.tool_calls)}",
                ),
                extra_on_event=on_event,
            )

            # Final answer path (no tool calls requested).
            if not parsed.tool_calls:
                answer = parsed.final_answer or "(empty response)"
                self.session_manager.append_message(
                    state,
                    Message(role="assistant", content=answer, turn_id=turn_id),
                )
                self.tracer.record(
                    StepTrace(
                        trace_id=trace_id,
                        user_id=user_id,
                        session_id=session_id,
                        turn_id=turn_id,
                        step=step,
                        event_type="final",
                        detail="completed",
                    ),
                    extra_on_event=on_event,
                )
                return TurnResult(
                    session_id=session_id,
                    turn_id=turn_id,
                    trace_id=trace_id,
                    answer=answer,
                    steps=step,
                    compacted=compacted,
                    stopped_reason="completed",
                    tool_calls_made=tool_calls_made,
                )

            # Persist assistant message with tool_calls (never persist reasoning_content).
            assistant_msg = Message(
                role="assistant",
                content=parsed.final_answer or "",
                tool_calls=[tc.to_openai_dict() for tc in parsed.tool_calls],
                turn_id=turn_id,
            )
            self.session_manager.append_message(state, assistant_msg)

            # Execute every requested tool call and persist matched tool results.
            tripped_tool: str | None = None
            for tc in parsed.tool_calls:
                result = self.registry.execute(
                    tc,
                    ctx,
                    max_output_chars=self.config.max_tool_output_chars,
                )
                tool_calls_made.append(tc.name)
                self.session_manager.append_message(
                    state,
                    Message(
                        role="tool",
                        name=tc.name,
                        tool_call_id=tc.id,
                        content=result.content,
                        turn_id=turn_id,
                    ),
                )
                self.tracer.record(
                    StepTrace(
                        trace_id=trace_id,
                        user_id=user_id,
                        session_id=session_id,
                        turn_id=turn_id,
                        step=step,
                        event_type="tool",
                        tool_ms=result.duration_ms,
                        tool_call=tc.to_dict(),
                        tool_result=result.to_dict(),
                        error_type=result.error_type,
                    ),
                    extra_on_event=on_event,
                )
                if tripped_tool is None and loop_detector.record(tc, result.ok):
                    tripped_tool = tc.name

            if tripped_tool is not None:
                self.tracer.record(
                    StepTrace(
                        trace_id=trace_id,
                        user_id=user_id,
                        session_id=session_id,
                        turn_id=turn_id,
                        step=step,
                        event_type="loop_break",
                        error_type="loop_detected",
                        detail=f"Repeated call detected on tool '{tripped_tool}'.",
                    ),
                    extra_on_event=on_event,
                )
                fallback = (
                    f"Stopped early because tool '{tripped_tool}' was called repeatedly "
                    "with the same arguments. Please review the latest tool outputs or rephrase."
                )
                answer = self._wrap_up(
                    state,
                    turn_id,
                    trace_id,
                    step=step + 1,
                    reason=(
                        f"Loop detected on tool '{tripped_tool}'. Stop retrying and summarize "
                        "what succeeded, what failed, and suggested next steps."
                    ),
                    fallback_text=fallback,
                    on_event=on_event,
                )
                self.session_manager.append_message(
                    state,
                    Message(role="assistant", content=answer, turn_id=turn_id),
                )
                self.tracer.record(
                    StepTrace(
                        trace_id=trace_id,
                        user_id=user_id,
                        session_id=session_id,
                        turn_id=turn_id,
                        step=step + 1,
                        event_type="final",
                        detail="loop_detected",
                    ),
                    extra_on_event=on_event,
                )
                return TurnResult(
                    session_id=session_id,
                    turn_id=turn_id,
                    trace_id=trace_id,
                    answer=answer,
                    steps=step,
                    compacted=compacted,
                    stopped_reason="loop_detected",
                    tool_calls_made=tool_calls_made,
                )

        # max_steps exhausted -> graceful summary rather than crashing.
        fallback = (
            f"Reached maximum step limit ({self.config.max_steps}). "
            "Please ask a follow-up question to continue from the current progress."
        )
        answer = self._wrap_up(
            state,
            turn_id,
            trace_id,
            step=self.config.max_steps + 1,
            reason=(
                "Maximum tool-calling steps reached. Do not invoke more tools. "
                "Provide a concise summary of current progress and remaining items."
            ),
            fallback_text=fallback,
            on_event=on_event,
        )
        self.session_manager.append_message(
            state,
            Message(role="assistant", content=answer, turn_id=turn_id),
        )
        self.tracer.record(
            StepTrace(
                trace_id=trace_id,
                user_id=user_id,
                session_id=session_id,
                turn_id=turn_id,
                step=self.config.max_steps + 1,
                event_type="final",
                detail="max_steps",
            ),
            extra_on_event=on_event,
        )
        return TurnResult(
            session_id=session_id,
            turn_id=turn_id,
            trace_id=trace_id,
            answer=answer,
            steps=self.config.max_steps,
            compacted=compacted,
            stopped_reason="max_steps",
            tool_calls_made=tool_calls_made,
        )
