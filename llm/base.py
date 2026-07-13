"""
llm/base.py – Abstract LLM Base Class
=======================================
Defines the abstract base class for LLMs.
Uses the ABC class style.

Team: LLM Team
Phase: 0 (Scaffold)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import AsyncIterator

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
        raise NotImplementedError

    @abstractmethod
    async def complete(
        self,
        messages: list[dict[str, str]],
        **kwargs: object,
    ) -> LLMResponse:
        """
        Complete a chat sequence.
        TODO: Implement in concrete LLM provider.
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
        TODO: Implement in concrete LLM provider.
        """
        ...

    def build_system_message(self, content: str) -> dict[str, str]:
        """
        Format a system message dictionary.
        TODO: Implement system message formatter.
        """
        raise NotImplementedError

    def build_user_message(self, content: str) -> dict[str, str]:
        """
        Format a user message dictionary.
        TODO: Implement user message formatter.
        """
        raise NotImplementedError

    def build_assistant_message(self, content: str) -> dict[str, str]:
        """
        Format an assistant message dictionary.
        TODO: Implement assistant message formatter.
        """
        raise NotImplementedError

    @property
    def provider_name(self) -> str:
        """
        Get the provider identifier.
        TODO: Implement provider name getter.
        """
        raise NotImplementedError
