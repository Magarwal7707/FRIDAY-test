"""
skills/__init__.py – Skills Package
====================================
The ``skills`` package provides the extensible skill system for JARVIS / FRIDAY.

Architecture:
    - :class:`~skills.base.Skill` is the abstract base for all skills.
    - :class:`~skills.registry.SkillRegistry` maps skill names to instances.
    - :class:`~skills.manager.SkillManager` coordinates lifecycle and execution.
    - :mod:`skills.builtin` ships the Phase 2 foundational skills
      (:class:`~skills.builtin.chat.ChatSkill` and
      :class:`~skills.builtin.skill_help.SkillHelpSkill`).

Team: Skills Team
Phase: 0 (Scaffold) → Phase 2 (Implementation)
"""

from skills.base import Skill
from skills.builtin import ChatSkill, SkillHelpSkill, get_builtin_skills
from skills.manager import SkillManager
from skills.registry import SkillRegistry

__all__: list[str] = [
    "Skill",
    "SkillRegistry",
    "SkillManager",
    "ChatSkill",
    "SkillHelpSkill",
    "get_builtin_skills",
]
