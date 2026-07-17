"""
intelligence/router.py – Task Router
=====================================
Routes and executes tasks via SkillManager with dependency resolution.

The router consumes a list of :class:`~intelligence.task.Task` objects
(emitted by the :class:`~intelligence.planner.Planner`) and executes them
in dependency order.  Tasks whose dependencies are all satisfied run in
parallel via :func:`asyncio.gather`; the result of each completed task is
injected into downstream task parameters via ``${{task_id.field}}``
placeholders, enabling multi-step data flow.

Team: Planner Team
Phase: 0 (Scaffold) → Phase 2 (Implementation)
"""

from __future__ import annotations

import asyncio
import re
from datetime import datetime
from typing import Any

from intelligence.task import Task, TaskStatus
from skills.manager import SkillManager


# Matches ${{task_id.field}} or ${{task_id}} placeholders in task parameters
_PLACEHOLDER_RE = re.compile(r"\$\{\{([^}]+)\}\}")


class TaskRouter:
    """
    Routes tasks to skills in dependency order.
    Handles parallel execution of independent tasks.
    """

    def __init__(self, skill_manager: SkillManager) -> None:
        """
        Initialise TaskRouter.

        Args:
            skill_manager: SkillManager instance for skill execution
        """
        self._skill_manager = skill_manager

    async def route(self, tasks: list[Task]) -> list[Task]:
        """
        Execute task pipeline in dependency order.

        Independent tasks (no unmet dependencies) run in parallel.
        Tasks wait for their dependencies to complete first.

        Args:
            tasks: Ordered task list produced by the Planner

        Returns:
            The same task list, mutated in place with status / result / error
            populated as execution progresses.
        """
        if not tasks:
            return tasks

        pending: dict[str, Task] = {t.task_id: t for t in tasks}
        completed: set[str] = set()
        results: dict[str, Any] = {}

        while pending:
            ready = [
                t for t in pending.values()
                if all(dep in completed for dep in t.dependencies)
            ]

            if not ready:
                for t in pending.values():
                    t.status = TaskStatus.FAILED
                    t.error = RuntimeError(f"Unmet dependencies: {t.dependencies}")
                    t.completed_at = datetime.now()
                break

            await asyncio.gather(
                *(self._execute_task(t, results) for t in ready)
            )

            for t in ready:
                del pending[t.task_id]
                completed.add(t.task_id)
                if t.status == TaskStatus.COMPLETED:
                    results[t.task_id] = t.result

        return tasks

    async def _execute_task(self, task: Task, results: dict[str, Any]) -> None:
        """Execute a single task via SkillManager. Updates task in place."""
        task.status = TaskStatus.RUNNING
        try:
            params = self._inject_dependencies(task.parameters, results)
            result = await self._skill_manager.execute(
                skill_name=task.skill_name,
                parameters=params,
            )
            task.result = result
            task.status = TaskStatus.COMPLETED
        except Exception as exc:
            task.error = exc
            task.status = TaskStatus.FAILED
        finally:
            task.completed_at = datetime.now()

    def _inject_dependencies(
        self,
        params: dict[str, Any],
        results: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Replace ``${{task_id.field}}`` (or ``${{task_id}}``) placeholders
        in any string value within ``params`` with the actual results of
        already-completed tasks.
        """
        def resolve(match: re.Match[str]) -> str:
            key = match.group(1).strip()
            if "." in key:
                task_id, field = key.split(".", 1)
                if task_id in results:
                    val = results[task_id]
                    if isinstance(val, dict) and field in val:
                        return str(val[field])
                    return str(val)
            elif key in results:
                return str(results[key])
            return match.group(0)

        def process(obj: Any) -> Any:
            if isinstance(obj, str):
                return _PLACEHOLDER_RE.sub(resolve, obj)
            if isinstance(obj, dict):
                return {k: process(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [process(v) for v in obj]
            return obj

        return process(params)

    async def execute_task(self, task: Task) -> Any:
        """
        Dispatch a single task outside the full pipeline.

        Raises the underlying exception on failure (unlike :meth:`route`
        which records the error on the task object).
        """
        task.status = TaskStatus.RUNNING
        try:
            result = await self._skill_manager.execute(
                skill_name=task.skill_name,
                parameters=task.parameters,
            )
            task.result = result
            task.status = TaskStatus.COMPLETED
            return result
        except Exception as exc:
            task.error = exc
            task.status = TaskStatus.FAILED
            raise
        finally:
            task.completed_at = datetime.now()