"""
core/validator.py – Task Validator
====================================
Ensures tasks have required parameters and are valid before execution.

Team: Core Platform Team
Phase: 2 (Executor)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from intelligence.task import Task, TaskStatus

@dataclass
class ValidationResult:
    valid: bool
    message: str
    task: Task
    warnings: list[str] = field(default_factory=list)
    missing_parameters: list[str] = field(default_factory=list)


class TaskValidator:
    """
    Validates tasks before execution.
    """

    def validate(self, task: Task) -> ValidationResult:
        task.status = TaskStatus.VALIDATING
        
        intent = task.intent
        params = task.parameters
        
        if intent in ["open_application", "close_application"]:
            if not params.get("application"):
                task.status = TaskStatus.INVALID
                return ValidationResult(
                    valid=False,
                    message="Application name missing.",
                    task=task,
                    missing_parameters=["application"]
                )
                
        elif intent == "calculator":
            if not params.get("expression"):
                task.status = TaskStatus.INVALID
                return ValidationResult(
                    valid=False,
                    message="Invalid mathematical expression.",
                    task=task,
                    missing_parameters=["expression"]
                )
                
        elif intent in ["search_web", "open_website"]:
            if not params.get("url") and not params.get("search_query") and not params.get("website"):
                task.status = TaskStatus.INVALID
                return ValidationResult(
                    valid=False,
                    message="Missing 'url' or 'search_query'.",
                    task=task,
                    missing_parameters=["url", "search_query"]
                )
                
        elif intent == "weather":
            if not params.get("location"):
                params["location"] = "Current Location"
                
        elif intent in ["screenshot", "greeting", "time", "date"]:
            pass  # Always valid
            
        task.status = TaskStatus.VALID
        return ValidationResult(
            valid=True,
            message="Validation Passed",
            task=task
        )
