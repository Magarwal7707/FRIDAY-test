"""
planner/planner.py – Task Planner
===================================
Defines the task decomposition engine interface.
All methods raise NotImplementedError.

Team: Planner Team
Phase: 0 (Scaffold)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from llm.base import BaseLLM
    from intelligence.intent_detector import DetectedIntent
    from intelligence.task import Task


class Planner:
    """
    Decomposes intents into structured tasks.
    All methods raise NotImplementedError.
    """

    def __init__(self, llm: BaseLLM, max_steps: int = 10) -> None:
        """
        Initialise Planner.
        """
        raise NotImplementedError

    async def plan(self, intent: DetectedIntent) -> list[Task]:
        """
        Generate a sequence of tasks from a detected intent.
        TODO: Implement plan generation logic using the LLM.
        """
        raise NotImplementedError
