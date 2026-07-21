"""
skills/builtin/__init__.py – Built-in Skills
==============================================
Phase 2 + Phase 3 built-in skills so the intent → plan → route pipeline
has working executors out of the box:

    - :class:`ChatSkill`       – conversational fallback routed for ``chat`` intents.
    - :class:`SkillHelpSkill`  – lists / describes registered skills (``skill_help`` intent).
    - :class:`WebSearchSkill`  – live DuckDuckGo web search (``web_search`` intent).

Additional skills (weather, calculator, system control, file ops, …) ship
later in Phase 3.  Importing this package registers nothing automatically;
use :func:`get_builtin_skills` to obtain fresh instances for the
:class:`~skills.manager.SkillManager`.

Team: Skills Team
Phase: 2 + 3 (Implementation)
"""

from __future__ import annotations

from skills.base import Skill
from skills.builtin.chat import ChatSkill
from skills.builtin.skill_help import SkillHelpSkill
from skills.builtin.web_search import WebSearchSkill


def get_builtin_skills() -> list[Skill]:
    """Return fresh instances of every built-in skill."""
    return [ChatSkill(), SkillHelpSkill(), WebSearchSkill()]


__all__: list[str] = [
    "ChatSkill",
    "SkillHelpSkill",
    "WebSearchSkill",
    "get_builtin_skills",
]
