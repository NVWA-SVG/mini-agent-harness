"""Deterministic MockLLMProvider for offline tests, eval suites, and CLI demo mode."""

from __future__ import annotations

import copy
from typing import Any, Callable, Sequence

from mini_agent.llm.base import LLMProvider
from mini_agent.types import LLMResponse

MockResponder = LLMResponse | Callable[[list[dict[str, Any]], list[dict[str, Any]] | None], LLMResponse]


class MockLLMProvider(LLMProvider):
    def __init__(
        self,
        responses: Sequence[MockResponder] | None = None,
        default_responder: MockResponder | None = None,
    ) -> None:
        self._responses: list[MockResponder] = list(responses) if responses else []
        self._default_responder = default_responder
        self._index: int = 0
        self.call_history: list[dict[str, Any]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
    ) -> LLMResponse:
        # Deep-copy request snapshots so tests can assert prefix immutability and no leakage.
        self.call_history.append(
            {
                "messages": copy.deepcopy(messages),
                "tools": copy.deepcopy(tools),
                "temperature": temperature,
            }
        )
        if self._index >= len(self._responses):
            if self._default_responder is not None:
                if callable(self._default_responder):
                    return self._default_responder(messages, tools)
                return copy.deepcopy(self._default_responder)
            return LLMResponse(
                content="[mock] No scripted response remaining.",
                finish_reason="stop",
                raw_model="mock-llm",
            )
        item = self._responses[self._index]
        self._index += 1
        if callable(item):
            return item(messages, tools)
        return copy.deepcopy(item)
