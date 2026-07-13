"""
planner/router.py – Task Router
=================================
Defines the task routing engine interface.
All methods raise NotImplementedError.

Team: Planner Team
Phase: 0 (Scaffold)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from intelligence.task import Task
    from skills.manager import SkillManager


class TaskRouter:
    """
    Routes tasks to skills in dependency order.
    All methods raise NotImplementedError.
    """

    def __init__(self, skill_manager: SkillManager) -> None:
        """
        Initialise TaskRouter.
        """
        raise NotImplementedError

    async def route(self, tasks: list[Task]) -> list[Task]:
        """
        Execute task pipeline in dependency order.
        TODO: Implement DAG validation and execution dispatch.
        """
        raise NotImplementedError

    async def execute_task(self, task: Task) -> Any:
        """
        Dispatch a single task execution to SkillManager.
        TODO: Implement dispatching logic and state transitions.
        """
        raise NotImplementedError
