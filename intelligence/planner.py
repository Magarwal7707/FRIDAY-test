"""
planner/planner.py – Task Planner
===================================
Defines the task decomposition engine interface.

Team: Planner Team
Phase: 2 (Planning & Routing)
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING, Any

from intelligence.task import Task, TaskStatus

if TYPE_CHECKING:
    from llm.base import BaseLLM
    from intelligence.intent_detector import DetectedIntent


class Planner:
    """
    Decomposes intents into structured tasks.
    """

    def __init__(self, llm: BaseLLM | None = None, max_steps: int = 10) -> None:
        """
        Initialise Planner.
        """
        self.llm = llm
        self.max_steps = max_steps

    async def plan(self, intent: DetectedIntent) -> list[Task]:
        """
        Generate a sequence of tasks from a detected intent.
        Supports multi-step requests for combined intents.
        """
        tasks = []
        entities = intent.entities.copy()
        
        # Support multi-step requests like "Open Chrome and search AI news"
        if intent.intent in ("search_web", "open_website") and "application" in entities:
            # Step 1: Open Application
            task1 = self._create_task(
                intent="open_application",
                parameters={"application": entities.pop("application")},
                dependencies=[]
            )
            tasks.append(task1)
            
            # Step 2: Execute main intent (search_web or open_website)
            task2 = self._create_task(
                intent=intent.intent,
                parameters=entities,
                dependencies=[task1.task_id]
            )
            tasks.append(task2)
        else:
            # Single-step task
            task = self._create_task(
                intent=intent.intent,
                parameters=entities,
                dependencies=[]
            )
            tasks.append(task)
            
        return tasks

    def _create_task(self, intent: str, parameters: dict[str, Any], dependencies: list[str]) -> Task:
        """Helper to instantiate a Task dataclass."""
        return Task(
            task_id=str(uuid.uuid4()),
            skill_name="",  # Router will populate this
            intent=intent,
            parameters=parameters,
            status=TaskStatus.PENDING,
            result=None,
            error=None,
            created_at=datetime.utcnow(),
            completed_at=None,
            dependencies=dependencies,
            metadata={}
        )
