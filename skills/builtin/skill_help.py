"""
skills/builtin/skill_help.py – Skill Help Skill
=================================================
Implements the ``skill_help`` intent.  Returns a human-readable summary of
every registered skill (or a single skill's details when
``skill_name`` is supplied).  Useful for debugging the registry and gives
users a discoverability path via voice / text.

The SkillManager reference is injected via :meth:`bind_manager` by the
:class:`~core.orchestrator.Orchestrator` so the skill reads live registry
state without holding its own copy.

Team: Skills Team
Phase: 2 (Implementation)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from skills.base import Skill

if TYPE_CHECKING:
    from skills.manager import SkillManager


class SkillHelpSkill(Skill):
    """
    Lists and describes registered skills.
    """

    name = "skill_help"
    description = "List registered skills and describe what each one does."
    version = "0.1.0"
    enabled = True

    def __init__(self) -> None:
        super().__init__()
        self._manager: SkillManager | None = None

    def bind_manager(self, manager: SkillManager) -> None:
        """Inject the SkillManager so the skill reflects the live registry."""
        self._manager = manager

    def validate_parameters(self, parameters: dict[str, Any]) -> bool:
        name = parameters.get("skill_name")
        if name is not None and not isinstance(name, str):
            raise ValueError("'skill_name' must be a string if provided")
        return True

    async def execute(self, parameters: dict[str, Any]) -> str:
        if self._manager is None:
            raise RuntimeError("SkillHelpSkill has no bound SkillManager")

        target = parameters.get("skill_name")
        skills = self._manager.list_skills()

        if not skills:
            return "No skills are currently registered."

        if target:
            match = next((s for s in skills if s["name"] == target), None)
            if match is None:
                return f"No skill named '{target}' is registered."
            return (
                f"Skill: {match['name']} v{match['version']}\n"
                f"  Description: {match['description']}\n"
                f"  Enabled: {match['enabled']}"
            )

        lines = [f"Registered skills ({len(skills)}):"]
        for s in skills:
            state = "ON" if s["enabled"] else "OFF"
            lines.append(f"  - {s['name']} [{state}]: {s['description']}")
        return "\n".join(lines)
