"""DeepSeek OpenAI-compatible provider with retry and reasoning extraction."""

from __future__ import annotations

import random
import time
from typing import Any

from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

from mini_agent.llm.base import LLMProvider, LLMProviderError
from mini_agent.types import LLMResponse


class DeepSeekProvider(LLMProvider):
    def __init__(
        self,
        api_key: str | None,
        base_url: str = "https://api.deepseek.com",
        model: str = "deepseek-chat",
        timeout_seconds: float = 60.0,
        max_retries: int = 3,
        retry_base_delay: float = 0.5,
    ) -> None:
        if not api_key:
            raise LLMProviderError(
                "Missing API key. Set DEEPSEEK_API_KEY in your environment or .env file."
            )
        self.model = model
        self.max_retries = max(1, max_retries)
        self.retry_base_delay = retry_base_delay
        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_seconds,
            max_retries=0,  # Handle retries explicitly for deterministic trace & backoff.
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            start = time.perf_counter()
            try:
                resp = self._client.chat.completions.create(**kwargs)
                latency_ms = (time.perf_counter() - start) * 1000.0
                return self._normalize_response(resp, latency_ms)
            except (APITimeoutError, RateLimitError, APIConnectionError, InternalServerError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    delay = self.retry_base_delay * (2 ** (attempt - 1))
                    delay += random.uniform(0, 0.25 * delay)
                    time.sleep(delay)
                    continue
                break
            except APIError as exc:
                raise LLMProviderError(f"LLM API error ({type(exc).__name__}): {exc}") from exc
            except Exception as exc:
                raise LLMProviderError(f"Unexpected LLM error ({type(exc).__name__}): {exc}") from exc

        raise LLMProviderError(
            f"LLM call failed after {self.max_retries} attempts: {type(last_exc).__name__}: {last_exc}"
        )

    def _normalize_response(self, resp: Any, latency_ms: float) -> LLMResponse:
        if not getattr(resp, "choices", None):
            raise LLMProviderError("LLM returned empty choices.")

        choice = resp.choices[0]
        message = choice.message

        tool_calls: list[dict[str, Any]] = []
        raw_tcs = getattr(message, "tool_calls", None) or []
        for idx, tc in enumerate(raw_tcs):
            fn = getattr(tc, "function", None)
            if fn is None:
                continue
            tool_calls.append(
                {
                    "id": getattr(tc, "id", None) or f"call_{idx}",
                    "type": "function",
                    "function": {
                        "name": getattr(fn, "name", "") or "",
                        "arguments": getattr(fn, "arguments", "") or "{}",
                    },
                }
            )

        reasoning_content = getattr(message, "reasoning_content", None)
        usage = getattr(resp, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0
        total_tokens = int(getattr(usage, "total_tokens", 0) or 0) if usage else 0
        cache_hit_tokens = 0
        cache_miss_tokens = 0
        if usage:
            raw_hit = getattr(usage, "prompt_cache_hit_tokens", None)
            if raw_hit is None:
                details = getattr(usage, "prompt_tokens_details", None)
                raw_hit = getattr(details, "cached_tokens", 0) if details else 0
            cache_hit_tokens = int(raw_hit or 0)
            raw_miss = getattr(usage, "prompt_cache_miss_tokens", None)
            if raw_miss is None and prompt_tokens > 0:
                raw_miss = max(0, prompt_tokens - cache_hit_tokens)
            cache_miss_tokens = int(raw_miss or 0)

        return LLMResponse(
            content=getattr(message, "content", None),
            tool_calls=tool_calls,
            reasoning_content=reasoning_content,
            finish_reason=getattr(choice, "finish_reason", None),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cache_hit_tokens=cache_hit_tokens,
            cache_miss_tokens=cache_miss_tokens,
            latency_ms=latency_ms,
            raw_model=getattr(resp, "model", self.model) or self.model,
        )
