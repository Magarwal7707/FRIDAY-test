"""
core/orchestrator.py – Task Orchestrator
========================================
Coordinates the Phase 2 intent → plan → route pipeline.

For each user utterance the orchestrator:

1. Publishes a :class:`~core.event_bus.UserInputEvent` for downstream
   subscribers (logging, memory, UI, …).
2. Runs :class:`~intelligence.intent_detector.IntentDetector.detect` to
   classify the utterance and publishes
   :class:`~core.event_bus.IntentDetectedEvent`.
3. If the intent is conversational (``chat``), routes directly to the
   :class:`~skills.builtin.chat.ChatSkill` so the user gets a natural
   reply.
4. Otherwise delegates to :class:`~intelligence.planner.Planner.plan`
   to produce a task DAG (publishes
   :class:`~core.event_bus.PlanReadyEvent`), then
   :class:`~intelligence.router.TaskRouter.route` executes it.
5. Publishes a :class:`~core.event_bus.TaskCompletedEvent` per finished
   task and a final :class:`~core.event_bus.ResponseReadyEvent` with the
   assistant's reply.

Team: Core Platform Team
Phase: 0 (Implementation) → Phase 2 (Implementation)
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any

from config.logging_config import get_logger
from core.event_bus import (
    ErrorEvent,
    IntentDetectedEvent,
    PlanReadyEvent,
    ResponseReadyEvent,
    TaskCompletedEvent,
    UserInputEvent,
)
from core.state import AssistantState, AssistantRuntimeState, ConversationTurn
from intelligence.task import TaskStatus

logger = get_logger("orchestrator")

if TYPE_CHECKING:
    from core.container import ServiceContainer
    from core.event_bus import EventBus
    from intelligence.intent_detector import DetectedIntent, IntentDetector
    from intelligence.planner import Planner
    from intelligence.router import TaskRouter
    from intelligence.task import Task
    from skills.manager import SkillManager


class Orchestrator:
    """
    Coordinates the intent-detection → planning → routing pipeline.

    The orchestrator owns no state; every collaborator is resolved lazily
    from the :class:`~core.container.ServiceContainer` so the pipeline is
    easy to compose (and easy to test by injecting mocks).
    """

    def __init__(
        self,
        container: ServiceContainer,
        event_bus: EventBus,
        state: AssistantRuntimeState,
    ) -> None:
        self._container = container
        self._event_bus = event_bus
        self._state = state

    # ── Lazy collaborators (resolved from the DI container) ──────────────

    @property
    def intent_detector(self) -> IntentDetector:
        return self._container.intent_detector

    @property
    def planner(self) -> Planner:
        return self._container.planner

    @property
    def task_router(self) -> TaskRouter:
        return self._container.task_router

    @property
    def skill_manager(self) -> SkillManager:
        return self._container.skill_manager

    # ── Pipeline ─────────────────────────────────────────────────────────

    async def run(self, user_input: str, *, history: list[dict[str, str]] | None = None) -> str:
        """
        Run the full intent → plan → route pipeline for a single utterance.

        Args:
            user_input: Raw user text (already STT-transcribed in Phase 1).
            history: Optional prior conversation turns for the chat fallback.

        Returns:
            The assistant's text reply (also published as a
            :class:`ResponseReadyEvent`).
        """
        if not isinstance(user_input, str) or not user_input.strip():
            reply = "I didn't catch that – could you say it again?"
            await self._record_response_and_idle(reply)
            return reply

        # Record the user turn + flip state to THINKING.
        self._state.last_user_input = user_input
        self._state.conversation_history.append(
            ConversationTurn(role="user", content=user_input, timestamp=datetime.now())
        )
        self._set_state(AssistantState.THINKING)

        await self._event_bus.publish(UserInputEvent(text=user_input, source="text"))

        try:
            intent = await self.intent_detector.detect(user_input)
        except Exception as exc:  # noqa: BLE001 - surface as ErrorEvent, fall back to chat
            logger.exception("Intent detection failed: {}", exc)
            await self._event_bus.publish(ErrorEvent(error=exc, context="intent_detection"))
            self._state.error_count += 1
            return await self._chat_fallback(user_input, history or [])

        await self._event_bus.publish(
            IntentDetectedEvent(
                intent=intent.intent,
                confidence=intent.confidence,
                entities=dict(intent.entities),
                raw_utterance=intent.raw_utterance,
            )
        )
        logger.info(
            "Intent: {} (confidence={:.2f}) entities={}",
            intent.intent,
            intent.confidence,
            intent.entities,
        )

        # Conversational intents bypass the planner and go straight to ChatSkill.
        if not intent.is_actionable():
            return await self._chat_fallback(user_input, history or [])

        # If the detected intent names a skill that is not actually registered,
        # the planner would hallucinate a fallback plan (e.g. route "calculator"
        # to skill_help).  Detect that up front and chat instead so the user
        # still gets a meaningful LLM reply.
        registered = self.skill_manager.registry.skill_names()
        if intent.intent not in registered:
            logger.info(
                "Intent '{}' has no registered skill ({}); falling back to chat.",
                intent.intent,
                ", ".join(sorted(registered)) or "<none>",
            )
            return await self._chat_fallback(user_input, history or [])

        # Plan + route.
        self._set_state(AssistantState.EXECUTING)
        tasks = await self.planner.plan(intent)
        await self._event_bus.publish(
            PlanReadyEvent(
                intent=intent.intent,
                task_count=len(tasks),
                task_ids=[t.task_id for t in tasks],
            )
        )

        if not tasks:
            # Intent recognised but planner produced nothing – fall back to chat.
            return await self._chat_fallback(user_input, history or [])

        # Only route tasks whose skill is actually registered; if none are
        # registered (e.g. planner hallucinated a calculator skill), fall back
        # to chat so the user still gets a meaningful reply.
        registered = self.skill_manager.registry.skill_names()
        runnable = [t for t in tasks if t.skill_name in registered]
        if not runnable:
            logger.warning(
                "Plan referenced skills not registered ({}); falling back to chat.",
                ", ".join(t.skill_name for t in tasks),
            )
            return await self._chat_fallback(user_input, history or [])

        await self.task_router.route(runnable)

        # Publish per-task outcomes for fine-grained subscribers.
        for task in runnable:
            if task.status in (TaskStatus.COMPLETED, TaskStatus.FAILED):
                await self._event_bus.publish(
                    TaskCompletedEvent(
                        task_id=task.task_id,
                        skill_name=task.skill_name,
                        status=task.status.value,
                        result=task.result,
                        error=str(task.error) if task.error else None,
                    )
                )

        # If every planned task failed, fall back to chat so the user gets
        # a conversational reply rather than a "Failed: ..." summary.
        if all(t.status == TaskStatus.FAILED for t in runnable):
            logger.warning("All planned tasks failed; falling back to chat.")
            return await self._chat_fallback(user_input, history or [])

        summary = _summarise(runnable)
        await self._record_response_and_idle(summary)
        return summary

    # ── Helpers ─────────────────────────────────────────────────────────

    async def _chat_fallback(self, user_input: str, history: list[dict[str, str]]) -> str:
        """Invoke the ChatSkill directly for conversational turns."""
        try:
            reply = await self.skill_manager.execute(
                skill_name="chat",
                parameters={"message": user_input, "history": history},
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("ChatSkill execution failed: {}", exc)
            await self._event_bus.publish(ErrorEvent(error=exc, context="chat_skill"))
            self._state.error_count += 1
            reply = "I had trouble responding just then – please try again."
        reply_str = str(reply)
        await self._record_response_and_idle(reply_str)
        return reply_str

    def _set_state(self, mode: AssistantState) -> None:
        """Update the runtime state (sync; no event published)."""
        self._state.mode = mode

    async def _record_response_and_idle(self, reply: str) -> None:
        """Record the assistant turn, store last_response, flip to IDLE, publish event."""
        self._state.last_response = reply
        self._state.conversation_history.append(
            ConversationTurn(role="assistant", content=reply, timestamp=datetime.now())
        )
        self._state.mode = AssistantState.IDLE
        await self._event_bus.publish(ResponseReadyEvent(response=reply))


def _summarise(tasks: list[Task]) -> str:
    """Build a human-readable summary of a routed plan (pure function)."""
    succeeded = [t for t in tasks if t.status == TaskStatus.COMPLETED]
    failed = [t for t in tasks if t.status == TaskStatus.FAILED]
    skipped = [
        t for t in tasks
        if t.status not in (TaskStatus.COMPLETED, TaskStatus.FAILED)
    ]

    ok_lines = [f"  - {t.skill_name}: {_fmt_result(t.result)}" for t in succeeded]
    fail_lines = [f"  - {t.skill_name}: {t.error}" for t in failed]
    pend_lines = [f"  - {t.skill_name}" for t in skipped]

    parts: list[str] = []
    if ok_lines:
        parts.append("Completed:\n" + "\n".join(ok_lines))
    if fail_lines:
        parts.append("Failed:\n" + "\n".join(fail_lines))
    if pend_lines:
        parts.append("Did not run:\n" + "\n".join(pend_lines))

    return "\n".join(parts) if parts else "Nothing to do."


def _fmt_result(result: Any) -> str:
    if result is None:
        return "<no output>"
    text = str(result)
    if len(text) > 200:
        return text[:197] + "..."
    return text
