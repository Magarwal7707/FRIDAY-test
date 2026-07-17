"""
planner/router.py – Task Router
=================================
Defines the task routing engine interface using rule-based routing.

Team: Planner Team
Phase: 2 (Planning & Routing)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from skills.system_skills import (
    ApplicationSkill, BrowserSkill, ClockSkill, MathSkill,
    WeatherSkill, ScreenshotSkill, FolderSkill, VolumeSkill, DefaultSkill
)

if TYPE_CHECKING:
    from intelligence.task import Task
    from skills.manager import SkillManager


class TaskRouter:
    """
    Routes tasks to skills.
    """
    
    ROUTING_TABLE = {
        "greeting": DefaultSkill,
        "general_chat": DefaultSkill,
        "weather": WeatherSkill,
        "news": DefaultSkill,
        "time": ClockSkill,
        "date": ClockSkill,
        "calculator": MathSkill,
        "open_application": ApplicationSkill,
        "close_application": ApplicationSkill,
        "system_control": VolumeSkill,
        "search_web": BrowserSkill,
        "open_website": BrowserSkill,
        "file_operation": FolderSkill,
        "screenshot": ScreenshotSkill,
        "clipboard": DefaultSkill,
        "notes": DefaultSkill,
        "reminder": DefaultSkill,
        "help": DefaultSkill
    }

    def __init__(self, skill_manager: SkillManager | None = None) -> None:
        """
        Initialise TaskRouter.
        """
        self.skill_manager = skill_manager

    async def route(self, tasks: list[Task]) -> list[Task]:
        """
        Populate routing information (skill_name and skill_class) for each task.
        """
        for task in tasks:
            skill_class = self.ROUTING_TABLE.get(task.intent, DefaultSkill)
            task.skill_name = skill_class.name
            task.metadata["skill_class"] = skill_class
        return tasks

    async def execute_task(self, task: Task) -> Any:
        """
        Do not execute tasks in Phase 2 router (moved to Executor).
        """
        pass

