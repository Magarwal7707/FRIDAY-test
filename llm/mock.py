"""
llm/mock.py – Mock LLM Implementation
======================================
Mock LLM class for testing without API calls.

Team: LLM Team
Phase: 0 (Scaffold) → Phase 1 (Implementation)
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import datetime

from llm.base import BaseLLM
from llm.response import LLMResponse, LLMUsage


class MockLLM(BaseLLM):
    """
    Mock LLM for testing.
    Returns configurable canned responses.
    """

    def __init__(
        self,
        model: str = "mock-model",
        temperature: float = 0.0,
        max_tokens: int = 1024,
        default_response: str = "Mock response",
        response_delay_ms: float = 0.0,
    ) -> None:
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._default_response = default_response
        self._response_delay_ms = response_delay_ms
        self._responses: list[str] = []
        self._call_count = 0

    @property
    def model(self) -> str:
        return self._model

    @property
    def temperature(self) -> float:
        return self._temperature

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    async def complete(
        self,
        messages: list[dict[str, str]],
        **kwargs: object,
    ) -> LLMResponse:
        self._call_count += 1
        if self._responses:
            content = self._responses.pop(0)
        else:
            content = self._default_response

        return LLMResponse(
            content=content,
            model=self.model,
            finish_reason="stop",
            usage=LLMUsage(
                prompt_tokens=10,
                completion_tokens=len(content.split()),
                total_tokens=10 + len(content.split()),
            ),
            provider=self.provider_name,
            latency_ms=float(self._response_delay_ms),
            timestamp=datetime.now(),
            raw=None,
        )

    async def stream(
        self,
        messages: list[dict[str, str]],
        **kwargs: object,
    ) -> AsyncIterator[str]:
        if self._responses:
            content = self._responses.pop(0)
        else:
            content = self._default_response

        # Simulate token streaming
        for word in content.split():
            yield word + " "

    def set_response(self, response: str) -> None:
        """Queue a single response."""
        self._responses.append(response)

    def set_responses(self, responses: list[str]) -> None:
        """Queue multiple responses."""
        self._responses.extend(responses)

    def reset(self) -> None:
        """Reset call counter and response queue."""
        self._call_count = 0
        self._responses.clear()

    @property
    def call_count(self) -> int:
        return self._call_count

    @property
    def provider_name(self) -> str:
        return "mock"
