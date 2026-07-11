"""
llm/mock.py – Mock LLM Implementation
=======================================
Mock LLM class for testing.
All methods raise NotImplementedError.

Team: LLM Team
Phase: 0 (Scaffold)
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from llm.base import BaseLLM
from llm.response import LLMResponse


class MockLLM(BaseLLM):
    """
    Mock LLM.
    All methods raise NotImplementedError.
    """

    def __init__(self, default_response: str, response_delay_ms: float) -> None:
        """
        Initialise MockLLM.
        """
        raise NotImplementedError

    async def complete(
        self,
        messages: list[dict[str, str]],
        **kwargs: object,
    ) -> LLMResponse:
        """
        Complete a sequence.
        TODO: Implement mock completion.
        """
        raise NotImplementedError

    async def stream(
        self,
        messages: list[dict[str, str]],
        **kwargs: object,
    ) -> AsyncIterator[str]:
        """
        Stream mock tokens.
        TODO: Implement mock streaming.
        """
        raise NotImplementedError

    def set_response(self, response: str) -> None:
        """
        Update mock response text.
        TODO: Implement mock setter.
        """
        raise NotImplementedError

    def reset(self) -> None:
        """
        Reset call counters.
        TODO: Implement state reset.
        """
        raise NotImplementedError
