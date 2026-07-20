"""
llm/base.py – Abstract LLM Base Class
=======================================
Defines the abstract base class for LLMs.
Uses the ABC class style.

Team: LLM Team
Phase: 0 (Scaffold) → Phase 1 (Implementation)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from llm.response import LLMResponse


class BaseLLM(ABC):
    """
    Abstract Base Class for LLM providers.
    """

    def __init__(
        self,
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> None:
        """
        Initialise settings.
        """
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens

    @property
    def model(self) -> str:
        return self._model

    @property
    def temperature(self) -> float:
        return self._temperature

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    @abstractmethod
    async def complete(
        self,
        messages: list[dict[str, str]],
        **kwargs: object,
    ) -> LLMResponse:
        """
        Complete a chat sequence.
        """
        ...

    @abstractmethod
    async def stream(
        self,
        messages: list[dict[str, str]],
        **kwargs: object,
    ) -> AsyncIterator[str]:
        """
        Stream chat tokens.
        """
        ...

    def build_system_message(self, content: str) -> dict[str, str]:
        """Format a system message dictionary."""
        return {"role": "system", "content": content}

    def build_user_message(self, content: str) -> dict[str, str]:
        """Format a user message dictionary."""
        return {"role": "user", "content": content}

    def build_assistant_message(self, content: str) -> dict[str, str]:
        """Format an assistant message dictionary."""
        return {"role": "assistant", "content": content}

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Get the provider identifier."""
        ...
