"""Abstract interface for OpenAI-compatible and mock LLM providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from mini_agent.types import LLMResponse


class LLMProviderError(RuntimeError):
    """Raised when the LLM provider fails after retries or is misconfigured."""


class LLMProvider(ABC):
    @abstractmethod
    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
    ) -> LLMResponse:
        """Send a chat completion request and return a normalized LLMResponse."""
