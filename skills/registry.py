"""
skills/registry.py – Skill Registry
======================================
Registry for mapping skill names to instances.

Team: Skills Team
Phase: 0 (Scaffold) → Phase 1 (Implementation)
"""

from __future__ import annotations

from collections.abc import Iterator

from skills.base import Skill


class SkillRegistry:
    """
    Registry for mapping skill names to instances.
    Thread-safe for single-threaded asyncio use.
    """

    def __init__(self) -> None:
        """
        Initialise SkillRegistry.
        """
        self._skills: dict[str, Skill] = {}

    def register(self, skill: Skill) -> None:
        """
        Register a new skill.

        Args:
            skill: Skill instance to register

        Raises:
            ValueError: If skill with same name already registered
        """
        if skill.name in self._skills:
            raise ValueError(f"Skill '{skill.name}' already registered")
        self._skills[skill.name] = skill

    def replace(self, skill: Skill) -> None:
        """
        Force-replace a skill registration.

        Args:
            skill: Skill instance to replace with
        """
        self._skills[skill.name] = skill

    def unregister(self, name: str) -> None:
        """
        Deregister a skill.

        Args:
            name: Skill name to remove

        Raises:
            KeyError: If skill not found
        """
        if name not in self._skills:
            raise KeyError(f"Skill '{name}' not registered")
        del self._skills[name]

    def get(self, name: str) -> Skill:
        """
        Retrieve a registered skill.

        Args:
            name: Skill name

        Returns:
            Skill instance

        Raises:
            KeyError: If skill not found
        """
        if name not in self._skills:
            raise KeyError(f"Skill '{name}' not registered")
        return self._skills[name]

    def has(self, name: str) -> bool:
        """
        Check registration presence.

        Args:
            name: Skill name

        Returns:
            True if registered
        """
        return name in self._skills

    def all_skills(self) -> list[Skill]:
        """
        Get all registered skill instances.

        Returns:
            List of all skills
        """
        return list(self._skills.values())

    def enabled_skills(self) -> list[Skill]:
        """
        Get only active skill instances.

        Returns:
            List of enabled skills
        """
        return [s for s in self._skills.values() if s.enabled]

    def skill_names(self) -> list[str]:
        """
        Get sorted names of all skills.

        Returns:
            Sorted list of skill names
        """
        return sorted(self._skills.keys())

    def __iter__(self) -> Iterator[Skill]:
        """
        Iterate over registered skills.
        """
        return iter(self._skills.values())

    def __len__(self) -> int:
        """
        Get registry size.
        """
        return len(self._skills)

    def __contains__(self, name: str) -> bool:
        """
        Check name presence.
        """
        return name in self._skills
