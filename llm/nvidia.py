"""
llm/nvidia.py – NVIDIA NIM LLM Client
======================================
Production LLM provider using NVIDIA NIM endpoints
via the OpenAI-compatible API.

Team: LLM Team
Phase: 0 (Scaffold) → Phase 1 (Implementation)
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from datetime import datetime

from openai import AsyncOpenAI

from llm.base import BaseLLM
from llm.response import LLMResponse, LLMUsage


class NvidiaLLM(BaseLLM):
    """
    NVIDIA NIM LLM Provider.
    Uses OpenAI-compatible async client.
    """

    def __init__(
        self,
        model: str,
        temperature: float,
        max_tokens: int,
        base_url: str,
        api_key: str,
    ) -> None:
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
        )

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
        start = time.perf_counter()
        response = await self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=kwargs.get("temperature", self.temperature),
            max_tokens=kwargs.get("max_tokens", self.max_tokens),
            stream=False,
        )
        latency_ms = (time.perf_counter() - start) * 1000

        choice = response.choices[0]
        usage = response.usage
        return LLMResponse(
            content=choice.message.content or "",
            model=response.model,
            finish_reason=choice.finish_reason or "stop",
            usage=LLMUsage(
                prompt_tokens=usage.prompt_tokens if usage else 0,
                completion_tokens=usage.completion_tokens if usage else 0,
                total_tokens=usage.total_tokens if usage else 0,
            ),
            provider=self.provider_name,
            latency_ms=latency_ms,
            timestamp=datetime.now(),
            raw=response,
        )

    async def stream(
        self,
        messages: list[dict[str, str]],
        **kwargs: object,
    ) -> AsyncIterator[str]:
        stream = await self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=kwargs.get("temperature", self.temperature),
            max_tokens=kwargs.get("max_tokens", self.max_tokens),
            stream=True,
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta
            if delta.content:
                yield delta.content

    @property
    def provider_name(self) -> str:
        return "nvidia"
