"""
intelligence/__init__.py – Intelligence Package
================================================
The ``intelligence`` package provides intent detection, task planning,
and routing capabilities for JARVIS / FRIDAY.

Architecture:
    - :class:`~intelligence.intent_detector.IntentDetector` classifies user utterances.
    - :class:`~intelligence.planner.Planner` decomposes intents into task DAGs.
    - :class:`~intelligence.router.TaskRouter` executes tasks via skills.
    - :class:`~intelligence.parser.ResponseParser` parses LLM structured output.
    - :class:`~intelligence.task.Task` and :class:`~intelligence.task.TaskStatus` define task structure.

Team: Planner Team
Phase: 0 (Scaffold) → Phase 1 (Implementation)
"""

from intelligence.intent_detector import DetectedIntent, IntentDetector
from intelligence.parser import ResponseParser
from intelligence.planner import Planner
from intelligence.router import TaskRouter
from intelligence.task import Task, TaskStatus

__all__: list[str] = [
    "DetectedIntent",
    "IntentDetector",
    "Planner",
    "TaskRouter",
    "ResponseParser",
    "Task",
    "TaskStatus",
]
