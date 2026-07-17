"""
intelligence/planner.py – Task Planner
======================================
Decomposes intents into structured task DAGs for execution.

The Planner consumes a :class:`~intelligence.intent_detector.DetectedIntent`
and a list of registered skill names (typically sourced from the
:class:`~skills.manager.SkillManager`) and produces an ordered list of
:class:`~intelligence.task.Task` objects.  Simple, single-skill intents are
mapped to a single task without invoking the LLM; complex intents are
decomposed by the LLM into a multi-task DAG whose ``dependencies`` reference
prior task ids.  The :class:`~intelligence.router.TaskRouter` then executes
the DAG.

Team: Planner Team
Phase: 0 (Scaffold) → Phase 2 (Implementation)
"""

from __future__ import annotations

import uuid
from datetime import datetime

from llm.base import BaseLLM
from intelligence.parser import ResponseParser
from intelligence.intent_detector import DetectedIntent
from intelligence.task import Task, TaskStatus


class Planner:
    """
    Decomposes intents into structured tasks for execution.
    """

    # Skill parameter schemas for LLM reference.  Kept as a class-level
    # constant so it's cheap to introspect / extend as Phase 3 lands.
    SKILL_SCHEMAS: dict[str, dict[str, str]] = {
        "open_app": {"app": "string (name or path)", "args": "string? (optional args)"},
        "web_search": {"query": "string", "num_results": "int? (default 5)"},
        "system_control": {
            "action": "string (volume_up/down/mute, brightness_up/down, shutdown, restart, sleep, lock)",
            "value": "int? (for volume/brightness)",
        },
        "calculator": {"expression": "string (e.g., '2 + 2' or 'sqrt(16)')"},
        "weather": {"location": "string (city name)", "days": "int? (1-7)"},
        "reminder": {"message": "string", "delay_seconds": "int", "recurring": "bool?"},
        "note": {
            "action": "string (create/read/update/delete/list)",
            "title": "string?",
            "content": "string?",
            "note_id": "string?",
        },
        "clipboard": {"action": "string (copy/paste/history/clear)", "text": "string?"},
        "file_search": {"query": "string", "path": "string? (default home)", "recursive": "bool?"},
        "screenshot": {"region": "string? (full/window/region)", "save_path": "string?"},
        "skill_help": {"skill_name": "string? (default all)"},
    }

    def __init__(
        self,
        llm: BaseLLM,
        available_skills: list[str] | None = None,
        max_steps: int = 10,
    ) -> None:
        """
        Initialise Planner.

        Args:
            llm: LLM instance used for plan generation
            available_skills: Skill names the planner may emit.  If ``None``,
                every schema in :attr:`SKILL_SCHEMAS` is assumed available.
                The orchestrator typically passes the live list from the
                :class:`~skills.manager.SkillManager`.
            max_steps: Maximum tasks in a plan (safety guardrail)
        """
        self._llm = llm
        self._max_steps = max(1, max_steps)
        self._available_skills = available_skills
        self._parser = ResponseParser()

    def update_available_skills(self, skill_names: list[str]) -> None:
        """Refresh the set of skills the planner may emit (typically called
        after SkillManager loads new skills)."""
        self._available_skills = list(skill_names)

    @property
    def available_skills(self) -> list[str]:
        """The skills the planner may emit, canonicalised."""
        if self._available_skills is not None:
            return sorted(self._available_skills)
        return sorted(self.SKILL_SCHEMAS.keys())

    async def plan(self, intent: DetectedIntent) -> list[Task]:
        """
        Generate a sequence of tasks from a detected intent.

        - ``chat`` intents return an empty list (handled directly by the
          ChatSkill during routing).
        - Simple, single-skill intents map to one task with no LLM call.
        - Anything else is decomposed via the LLM into a multi-task DAG.
        """
        if intent.intent == "chat":
            return []

        simple_intents = {
            "open_app", "web_search", "calculator", "weather",
            "reminder", "note", "clipboard", "file_search",
            "screenshot", "skill_help", "system_control",
        }

        if intent.intent in simple_intents and intent.intent in self.available_skills:
            return self._make_single_task(intent)

        return await self._llm_plan(intent)

    def _make_single_task(self, intent: DetectedIntent) -> list[Task]:
        """Create a single task for straightforward intents."""
        now = datetime.now()
        return [
            Task(
                task_id=f"task-{uuid.uuid4().hex[:8]}",
                skill_name=intent.intent,
                intent=intent.intent,
                parameters=dict(intent.entities),
                status=TaskStatus.PENDING,
                result=None,
                error=None,
                created_at=now,
                completed_at=None,
                dependencies=[],
                metadata={"from_intent": True},
            ),
        ]

    async def _llm_plan(self, intent: DetectedIntent) -> list[Task]:
        """Use the LLM to decompose a complex intent into a task DAG."""
        available = self.available_skills
        schemas = {
            name: self.SKILL_SCHEMAS[name]
            for name in available
            if name in self.SKILL_SCHEMAS
        }
        schemas_block = "\n".join(f"  {k}: {v}" for k, v in schemas.items()) or "  (none)"

        prompt = f"""Decompose the user's request into a sequence of executable tasks.

Available skills and their parameters:
{schemas_block}

User request: "{intent.raw_utterance}"
Detected intent: {intent.intent}
Entities: {intent.entities}

Return ONLY valid JSON with this schema:
{{
  "tasks": [
    {{
      "skill_name": "skill_name",
      "parameters": {{"key": "value"}},
      "dependencies": [0, 1]
    }}
  ]
}}

Rules:
- Each task must use one of the available skills
- ``dependencies`` is a list of zero-based integer indices into the tasks array
- Max {self._max_steps} tasks
- Order tasks so dependencies come before dependents
- Extract parameters from the user request

JSON:"""

        messages = [
            {"role": "system", "content": "You are a task planner. Output only valid JSON."},
            {"role": "user", "content": prompt},
        ]

        response = await self._llm.complete(
            messages=messages,
            temperature=0.2,
            max_tokens=512,
        )

        try:
            parsed = self._parser.parse_json(response.content)
            tasks_data = parsed.get("tasks", [])
            if not isinstance(tasks_data, list):
                return self._make_single_task(intent)

            available_set = set(available)
            now = datetime.now()

            # Pre-allocate ids so dependents can reference them reliably
            task_id_map = {i: f"task-{uuid.uuid4().hex[:8]}" for i in range(len(tasks_data))}

            tasks: list[Task] = []
            for i, t in enumerate(tasks_data):
                if not isinstance(t, dict):
                    continue
                skill_name = str(t.get("skill_name", "")).strip()
                if skill_name not in available_set:
                    continue

                deps_raw = t.get("dependencies", [])
                deps = [
                    task_id_map[d]
                    for d in deps_raw
                    if isinstance(d, int) and d in task_id_map and d < i
                ]

                tasks.append(Task(
                    task_id=task_id_map[i],
                    skill_name=skill_name,
                    intent=intent.intent,
                    parameters=dict(t.get("parameters", {}) or {}),
                    status=TaskStatus.PENDING,
                    result=None,
                    error=None,
                    created_at=now,
                    completed_at=None,
                    dependencies=deps,
                    metadata={"from_llm_plan": True},
                ))

            if not tasks:
                return self._make_single_task(intent)

            return tasks[: self._max_steps]

        except (ValueError, KeyError, TypeError, AttributeError):
            return self._make_single_task(intent)
