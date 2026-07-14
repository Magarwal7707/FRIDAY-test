"""
llm/nvidia.py – NVIDIA NIM LLM Implementation
===============================================
NVIDIA NIM LLM integration.
All methods raise NotImplementedError.

Team: LLM Team
Phase: 0 (Scaffold)
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

from llm.base import BaseLLM
from llm.response import LLMResponse

if TYPE_CHECKING:
    from config.settings import Settings


class NvidiaLLM(BaseLLM):
    """
    NVIDIA NIM LLM.
    All methods raise NotImplementedError.
    """

    def __init__(self, settings: Settings) -> None:
        """
        Initialise NvidiaLLM.
        """
        raise NotImplementedError

    async def complete(
        self,
        messages: list[dict[str, str]],
        **kwargs: object,
    ) -> LLMResponse:
        """
        Complete chat using NIM API.
        TODO: Implement NVIDIA NIM API call.
        """
        raise NotImplementedError

    async def stream(
        self,
        messages: list[dict[str, str]],
        **kwargs: object,
    ) -> AsyncIterator[str]:
        """
        Stream chat using NIM API.
        TODO: Implement NVIDIA NIM API streaming call.
        """
        raise NotImplementedError
