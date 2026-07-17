"""
skills/base.py – Abstract Skill Base Class
===========================================
Defines the Skill abstract base class.
Uses ABC abstract method signatures.

Team: Skills Team
Phase: 0 (Scaffold) → Phase 2 (Implementation)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class Skill(ABC):
    """
    Abstract Base Class representing a modular skill.

    Skills are the unit of executable capability in JARVIS / FRIDAY.
    The Planner emits :class:`~intelligence.task.Task` objects whose
    ``skill_name`` maps to a registered :class:`Skill`.  The SkillManager
    resolves the skill by name and invokes :meth:`execute` with the
    task's ``parameters`` dict, keeping skills decoupled from the
    planning data structures.
    """

    name: str
    description: str
    version: str
    enabled: bool

    def __init__(self) -> None:
        """Initialise skill metadata. Subclasses set declared class attributes."""
        if not getattr(self, "name", ""):
            raise ValueError(f"{type(self).__name__} must define a non-empty 'name' attribute")
        if not getattr(self, "description", ""):
            raise ValueError(f"{type(self).__name__} must define a 'description' attribute")
        if not getattr(self, "version", ""):
            setattr(self, "version", "0.1.0")
        if not hasattr(self, "enabled"):
            self.enabled = True

    @abstractmethod
    async def execute(self, parameters: dict[str, Any]) -> Any:
        """
        Execute skill logic.

        Args:
            parameters: Task parameters dict produced by the Planner.

        Returns:
            Skill-specific result data.  Routing layer stores this on
            ``Task.result`` and exposes it to downstream dependent tasks.
        """
        ...

    async def on_load(self) -> None:
        """Lifecycle startup hook, invoked by SkillManager."""
        pass

    async def on_unload(self) -> None:
        """Lifecycle teardown hook, invoked by SkillManager."""
        pass

    def validate_parameters(self, parameters: dict[str, Any]) -> bool:
        """
        Validate task parameters.

        Args:
            parameters: Task parameters dict

        Returns:
            True if valid, raises ValueError if invalid
        """
        return True

    @property
    def skill_info(self) -> dict[str, Any]:
        """Serialised metadata used by help / listing endpoints."""
        return {
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "enabled": self.enabled,
            "skill_id": self.name,
        }

    @property
    def skill_id(self) -> str:
        """Unique identifier for this skill instance (defaults to name)."""
        return self.name