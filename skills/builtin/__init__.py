"""
skills/builtin/__init__.py – Built-in Skills
==============================================
Phase 2 ships two foundational skills so the intent → plan → route pipeline
has working executors out of the box:

    - :class:`ChatSkill`       – conversational fallback routed for ``chat`` intents.
    - :class:`SkillHelpSkill`  – lists / describes registered skills (``skill_help`` intent).

Additional skills (weather, calculator, system control, file ops, …) are
added in Phase 3 (Skills Framework).  Importing this package registers
nothing automatically; use :func:`get_builtin_skills` to obtain fresh
instances for the :class:`~skills.manager.SkillManager`.

Team: Skills Team
Phase: 2 (Implementation)
"""

from __future__ import annotations

from skills.base import Skill
from skills.builtin.chat import ChatSkill
from skills.builtin.skill_help import SkillHelpSkill


def get_builtin_skills() -> list[Skill]:
    """Return fresh instances of every built-in Phase 2 skill."""
    return [ChatSkill(), SkillHelpSkill()]


__all__: list[str] = [
    "ChatSkill",
    "SkillHelpSkill",
    "get_builtin_skills",
]
