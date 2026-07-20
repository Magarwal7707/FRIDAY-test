"""
skills/manager.py – Skill Manager
===================================
Coordinates skill lifecycles and execution dispatch.

Holds a :class:`~skills.registry.SkillRegistry`, drives lifecycle hooks
(``on_load`` / ``on_unload``), and dispatches execution requests by skill
name.  Execution is decoupled from the planning data structures – callers
that already hold a :class:`~intelligence.task.Task` may dispatch by
extracting ``task.skill_name`` and ``task.parameters``; the canonical
entry point is :meth:`SkillManager.execute` with ``(skill_name, parameters)``.

Team: Skills Team
Phase: 0 (Scaffold) → Phase 2 (Implementation)
"""

from __future__ import annotations

from typing import Any

from skills.base import Skill
from skills.registry import SkillRegistry


class SkillManager:
    """
    Coordinates lifecycle triggers and dispatch for all skills.
    """

    def __init__(self) -> None:
        """Initialise SkillManager with a fresh SkillRegistry."""
        self._registry = SkillRegistry()

    async def load(self, skill: Skill) -> None:
        """
        Load skill and trigger ``on_load`` hook.

        Args:
            skill: Skill instance to load
        """
        self._registry.register(skill)
        await skill.on_load()

    async def load_all(self, skills: list[Skill]) -> None:
        """Load multiple skills sequentially (order matters for deps)."""
        for skill in skills:
            await self.load(skill)

    async def unload(self, name: str) -> None:
        """
        Unload skill and trigger ``on_unload`` hook.

        Args:
            name: Skill name to unload
        """
        skill = self._registry.get(name)
        await skill.on_unload()
        self._registry.unregister(name)

    async def unload_all(self) -> None:
        """Unload all active skills in reverse-load order."""
        for name in reversed(self._registry.skill_names()):
            await self.unload(name)

    def get(self, name: str) -> Skill:
        """Fetch a skill by name. Raises KeyError if not registered."""
        return self._registry.get(name)

    def has(self, name: str) -> bool:
        """Check if manager holds a skill."""
        return self._registry.has(name)

    async def execute(self, skill_name: str, parameters: dict[str, Any] | None = None) -> Any:
        """
        Validate parameters and trigger skill execution.

        This is the canonical dispatcher used by the :class:`~intelligence.router.TaskRouter`
        and the orchestrator. Tasks are resolved to ``(skill_name, parameters)``
        before reaching this method so the Skills subsystem stays decoupled
        from the planning data structures.

        Args:
            skill_name: Name of the registered skill to run
            parameters: Skill input parameters (defaults to empty dict)

        Returns:
            Skill execution result

        Raises:
            KeyError: If the skill is not registered
            RuntimeError: If the skill is disabled
            ValueError: If parameter validation fails
        """
        skill = self.get(skill_name)
        params = parameters or {}

        if not skill.enabled:
            raise RuntimeError(f"Skill '{skill_name}' is disabled")

        if not skill.validate_parameters(params):
            raise ValueError(f"Invalid parameters for skill '{skill_name}'")

        return await skill.execute(params)

    def enable(self, name: str) -> None:
        """Enable a registered skill."""
        self.get(name).enabled = True

    def disable(self, name: str) -> None:
        """Disable a registered skill without deregistering it."""
        self.get(name).enabled = False

    def list_skills(self) -> list[dict[str, Any]]:
        """Return info dicts for every registered skill."""
        return [skill.skill_info for skill in self._registry.all_skills()]

    @property
    def registry(self) -> SkillRegistry:
        """Access the underlying registry (for discovery / iteration)."""
        return self._registry
