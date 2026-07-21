"""
tests/test_orchestrator.py â€“ Orchestrator Pipeline Tests
=========================================================
End-to-end coverage for the Phase 2 orchestrator using MockLLM, Mock skill
manager, and an in-memory EventBus.

Team: Core Team
Phase: 2 (Implementation)
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import SecretStr

from config.settings import Settings
from core.event_bus import (
    ErrorEvent,
    IntentDetectedEvent,
    PlanReadyEvent,
    ResponseReadyEvent,
    TaskCompletedEvent,
    UserInputEvent,
)
from core.orchestrator import Orchestrator
from core.state import AssistantRuntimeState, AssistantState
from intelligence.intent_detector import IntentDetector
from intelligence.planner import Planner
from intelligence.router import TaskRouter
from intelligence.task import TaskStatus
from llm.mock import MockLLM
from skills.builtin import ChatSkill, SkillHelpSkill, get_builtin_skills
from skills.manager import SkillManager


def make_settings() -> Settings:
    return Settings(
        app_name="FRIDAY",
        app_version="0.1.0",
        app_env="test",
        debug=True,
        log_level="DEBUG",
        log_dir=Path("logs"),
        nvidia_api_key=SecretStr(""),
        nvidia_base_url="https://integrate.api.nvidia.com/v1",
        nvidia_model="meta/llama-3.1-8b-instruct",
        llm_temperature=0.0,
        llm_max_tokens=256,
        llm_timeout_seconds=30,
        stt_engine="whisper",
        tts_engine="kokoro",
        tts_voice_rate=175,
        tts_voice_volume=1.0,
        audio_sample_rate=16000,
        audio_channels=1,
        audio_chunk_size=1024,
        wakeword_engine="openwakeword",
        wakeword_keyword="hey_jarvis",
        wakeword_threshold=0.5,
        intent_confidence_threshold=0.5,
        max_plan_steps=5,
        secret_key=SecretStr("dev_secret_key"),
    )


class _StubContainer:
    """Plain container exposing only the Phase 2 collaborators the orchestrator needs."""

    def __init__(self, llm: MockLLM, skill_manager: SkillManager,
                 intent_detector: IntentDetector, planner: Planner, task_router: TaskRouter) -> None:
        self.llm = llm
        self.skill_manager = skill_manager
        self._intent_detector = intent_detector
        self._planner = planner
        self._task_router = task_router

    @property
    def intent_detector(self) -> IntentDetector:
        return self._intent_detector

    @property
    def planner(self) -> Planner:
        return self._planner

    @property
    def task_router(self) -> TaskRouter:
        return self._task_router


async def _make_orchestrator(llm: MockLLM, available_skills: list[str] | None = None) -> tuple[Orchestrator, AssistantRuntimeState, "_StubContainer"]:
    """Build an orchestrator wired against a MockLLM + mounted built-in skills."""
    settings = make_settings()
    state = AssistantRuntimeState()
    state.mode = AssistantState.IDLE

    from core.event_bus import EventBus
    bus = EventBus()

    skill_manager = SkillManager()
    for skill in get_builtin_skills():
        skill_manager.registry.register(skill)
    skill_manager.get("chat").bind_llm(llm)  # type: ignore[attr-defined]
    skill_manager.get("skill_help").bind_manager(skill_manager)  # type: ignore[attr-defined]

    detector = IntentDetector(llm, confidence_threshold=settings.intent_confidence_threshold)
    planner = Planner(
        llm,
        available_skills=available_skills or skill_manager.registry.skill_names(),
        max_steps=settings.max_plan_steps,
    )
    router = TaskRouter(skill_manager)

    container = _StubContainer(llm, skill_manager, detector, planner, router)
    orchestrator = Orchestrator(container=container, event_bus=bus, state=state)  # type: ignore[arg-type]
    return orchestrator, state, container


# â”€â”€ Tests â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


async def test_chat_pipeline_round_trip() -> None:
    # First LLM call: intent detection â†’ chat intent.
    # Second LLM call: ChatSkill reply.
    llm = MockLLM(default_response="Hello there, human.")
    llm.set_response(json.dumps({
        "intent": "chat", "confidence": 0.95, "entities": {},
    }))
    orchestrator, state, _ = await _make_orchestrator(llm)

    reply = await orchestrator.run("hi")

    assert reply == "Hello there, human."
    assert state.last_response == reply
    assert state.mode == AssistantState.IDLE
    # We recorded both turns of the conversation.
    assert len(state.conversation_history) == 2
    assert state.conversation_history[0].role == "user"
    assert state.conversation_history[1].role == "assistant"


async def test_skill_help_pipeline_round_trip() -> None:
    # Intent detection returns skill_help, planner produces one task.
    llm = MockLLM(default_response=json.dumps({
        "intent": "skill_help", "confidence": 0.98, "entities": {},
    }))
    orchestrator, state, _ = await _make_orchestrator(llm)

    reply = await orchestrator.run("what skills do you have?")

    assert "Registered skills" in reply
    assert "skill_help" in reply and "chat" in reply
    assert state.mode == AssistantState.IDLE
    assert state.error_count == 0


async def test_empty_input_returns_can_you_say_that() -> None:
    orchestrator, state, _ = await _make_orchestrator(MockLLM())
    reply = await orchestrator.run("   ")
    assert "didn't catch" in reply
    assert state.mode == AssistantState.IDLE


async def test_intent_detection_failure_falls_back_to_chat() -> None:
    # First LLM call returns garbage (intent JSON parse fails â†’ chat fallback).
    # Second LLM call is the actual chat reply.
    llm = MockLLM(default_response="Sorry, my recognition was fuzzy.")
    llm.set_response("not json")
    orchestrator, state, container = await _make_orchestrator(llm)

    reply = await orchestrator.run("hello world")

    # Garbage JSON â†’ fallback chat â†’ second LLM response is the chat reply.
    assert reply == "Sorry, my recognition was fuzzy."
    assert state.mode == AssistantState.IDLE


async def test_events_emitted_for_chat() -> None:
    from core.event_bus import EventBus
    llm = MockLLM(default_response="I am JARVIS.")
    llm.set_response(json.dumps({
        "intent": "chat", "confidence": 0.95, "entities": {},
    }))
    orchestrator, state, _ = await _make_orchestrator(llm)

    events_seen: list[str] = []

    async def on_user_input(event: UserInputEvent) -> None:
        events_seen.append("UserInputEvent")

    async def on_intent(event: IntentDetectedEvent) -> None:
        events_seen.append("IntentDetectedEvent")

    async def on_response(event: ResponseReadyEvent) -> None:
        events_seen.append("ResponseReadyEvent")

    # Access orchestrator's event bus directly via attribute
    orchestrator._event_bus.subscribe(UserInputEvent, on_user_input)
    orchestrator._event_bus.subscribe(IntentDetectedEvent, on_intent)
    orchestrator._event_bus.subscribe(ResponseReadyEvent, on_response)

    await orchestrator.run("hi")

    assert events_seen == ["UserInputEvent", "IntentDetectedEvent", "ResponseReadyEvent"]


async def test_plan_ready_event_for_actionable_intent() -> None:
    from core.event_bus import EventBus
    llm = MockLLM(default_response=json.dumps({
        "intent": "skill_help", "confidence": 0.99, "entities": {},
    }))
    orchestrator, state, _ = await _make_orchestrator(llm)

    plan_events: list[PlanReadyEvent] = []

    async def on_plan(event: PlanReadyEvent) -> None:
        plan_events.append(event)

    orchestrator._event_bus.subscribe(PlanReadyEvent, on_plan)
    await orchestrator.run("what can you do")

    assert len(plan_events) == 1
    assert plan_events[0].task_count == 1
    assert plan_events[0].intent == "skill_help"
