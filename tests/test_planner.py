"""
tests/test_planner.py – Intelligence Module Tests
==================================================
Phase 2 tests for ResponseParser, IntentDetector, Planner, TaskRouter.
Uses MockLLM so no network / API key is required.

Team: Planner Team
Phase: 2 (Implementation)
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import SecretStr

from config.settings import Settings
from intelligence.intent_detector import DetectedIntent, IntentDetector
from intelligence.parser import ResponseParser
from intelligence.planner import Planner
from intelligence.router import TaskRouter
from intelligence.task import Task, TaskStatus
from llm.mock import MockLLM
from skills.base import Skill
from skills.manager import SkillManager


# ── Fixtures ───────────────────────────────────────────────────────────────


def make_settings() -> Settings:
    """Settings with no NVIDIA key so MockLLM is the natural fallback."""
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
        llm_temperature=0.5,
        llm_max_tokens=256,
        llm_timeout_seconds=30,
        stt_engine="whisper",
        tts_engine="pyttsx3",
        tts_voice_rate=175,
        tts_voice_volume=1.0,
        audio_sample_rate=16000,
        audio_channels=1,
        audio_chunk_size=1024,
        wakeword_engine="porcupine",
        wakeword_keyword="friday",
        picovoice_access_key=SecretStr(""),
        wakeword_sensitivity=0.5,
        intent_confidence_threshold=0.75,
        max_plan_steps=10,
        secret_key=SecretStr("dev_secret_key"),
    )


# ── ResponseParser ────────────────────────────────────────────────────────


class TestResponseParser:
    def test_direct_json(self) -> None:
        out = ResponseParser.parse_json('{"intent": "chat", "confidence": 0.9}')
        assert out["intent"] == "chat"

    def test_fence_extraction(self) -> None:
        text = 'Here is the result:\n```json\n{"intent": "open_app"}\n```\nDone.'
        out = ResponseParser.parse_json(text)
        assert out["intent"] == "open_app"

    def test_embedded_json_with_surrounding_text(self) -> None:
        text = 'noise before {"tasks": [{"skill_name": "weather"}]} noise after'
        out = ResponseParser.parse_json(text)
        assert "tasks" in out and out["tasks"][0]["skill_name"] == "weather"

    def test_no_json_raises(self) -> None:
        with pytest.raises(ValueError):
            ResponseParser.parse_json("just plain text, no JSON here")

    def test_parse_json_list_returns_list(self) -> None:
        result = ResponseParser.parse_json_list('{"tasks": [{"a": 1}]}')
        assert result == [{"a": 1}]

    def test_extract_first_json_returns_none_on_failure(self) -> None:
        assert ResponseParser.extract_first_json("no json") is None


# ── IntentDetector ────────────────────────────────────────────────────────


class TestIntentDetector:
    async def test_detect_parses_json(self) -> None:
        llm = MockLLM(default_response=json.dumps({
            "intent": "weather",
            "confidence": 0.99,
            "entities": {"location": "Mumbai"},
        }))
        detector = IntentDetector(llm, confidence_threshold=0.75)
        result = await detector.detect("What is the weather in Mumbai?")
        assert result.intent == "weather"
        assert result.confidence == 0.99
        assert result.entities == {"location": "Mumbai"}
        assert result.is_actionable() is True

    async def test_detect_falls_back_on_garbage(self) -> None:
        llm = MockLLM(default_response="not json at all")
        detector = IntentDetector(llm, confidence_threshold=0.75)
        result = await detector.detect("hello")
        assert result.intent == "chat"
        assert result.confidence < 0.75
        assert result.is_actionable() is False

    async def test_is_actionable_respects_threshold(self) -> None:
        llm = MockLLM(default_response=json.dumps({
            "intent": "weather", "confidence": 0.5, "entities": {},
        }))
        detector = IntentDetector(llm, confidence_threshold=0.75)
        result = await detector.detect("weather in Delhi")
        assert detector.is_actionable(result) is False


# ── Planner ──────────────────────────────────────────────────────────────


class TestPlanner:
    async def test_plan_chat_returns_empty(self) -> None:
        llm = MockLLM()
        planner = Planner(llm, available_skills=["chat", "weather"], max_steps=5)
        intent = DetectedIntent(intent="chat", confidence=0.9, raw_utterance="hi")
        assert await planner.plan(intent) == []

    async def test_plan_simple_intent_single_task(self) -> None:
        llm = MockLLM()
        planner = Planner(
            llm,
            available_skills=["open_app", "web_search", "weather"],
            max_steps=5,
        )
        intent = DetectedIntent(
            intent="weather",
            confidence=0.95,
            entities={"location": "Pune"},
            raw_utterance="weather in Pune please",
        )
        tasks = await planner.plan(intent)
        assert len(tasks) == 1
        assert tasks[0].skill_name == "weather"
        assert tasks[0].parameters == {"location": "Pune"}
        assert tasks[0].status == TaskStatus.PENDING
        assert tasks[0].dependencies == []

    async def test_plan_filters_skills_not_registered(self) -> None:
        llm = MockLLM(default_response=json.dumps({"tasks": [
            {"skill_name": "weather", "parameters": {}, "dependencies": []},
            {"skill_name": "system_control", "parameters": {}, "dependencies": []},
        ]}))
        # Only "weather" is registered – system_control should be filtered out
        planner = Planner(llm, available_skills=["weather"], max_steps=5)
        intent = DetectedIntent(
            intent="complex",
            confidence=0.9,
            raw_utterance="do multiple things",
        )
        tasks = await planner.plan(intent)
        assert len(tasks) == 1
        assert tasks[0].skill_name == "weather"

    async def test_plan_resolves_integer_dependencies(self) -> None:
        llm = MockLLM(default_response=json.dumps({"tasks": [
            {"skill_name": "web_search", "parameters": {"query": "python"}, "dependencies": []},
            {"skill_name": "weather", "parameters": {"q": "${{0.output}}"}, "dependencies": [0]},
        ]}))
        planner = Planner(llm, available_skills=["web_search", "weather"], max_steps=5)
        intent = DetectedIntent(
            intent="multi",
            confidence=0.9,
            raw_utterance="search and weather",
        )
        tasks = await planner.plan(intent)
        assert len(tasks) == 2
        assert tasks[1].dependencies == [tasks[0].task_id]

    async def test_plan_caps_to_max_steps(self) -> None:
        # Build a response with 5 tasks; max_steps=2 should cap the result
        response = {"tasks": [
            {"skill_name": "weather", "parameters": {}, "dependencies": []}
        ] * 5}
        llm = MockLLM(default_response=json.dumps(response))
        planner = Planner(llm, available_skills=["weather"], max_steps=2)
        intent = DetectedIntent(intent="multi", confidence=0.9, raw_utterance="x")
        tasks = await planner.plan(intent)
        assert len(tasks) == 2

    def test_update_available_skills(self) -> None:
        planner = Planner(MockLLM(), available_skills=["a"], max_steps=3)
        planner.update_available_skills(["a", "b", "c"])
        assert planner.available_skills == ["a", "b", "c"]


# ── TaskRouter ────────────────────────────────────────────────────────────


class _EchoSkill(Skill):
    name = "echo"
    description = "echoes parameters back"
    version = "0.1.0"
    enabled = True

    async def execute(self, parameters: dict) -> dict:
        return parameters


class _FailingSkill(Skill):
    name = "boom"
    description = "always raises"
    version = "0.1.0"
    enabled = True

    async def execute(self, parameters: dict) -> dict:
        raise RuntimeError("boom")


def _make_router(skills) -> TaskRouter:  # type: ignore[no-untyped-def]
    manager = SkillManager()
    for skill in skills:
        manager.registry.register(skill)
    return TaskRouter(manager)


class TestTaskRouter:
    async def test_route_empty_returns_empty(self) -> None:
        router = _make_router([])
        assert await router.route([]) == []

    async def test_route_executes_single_task(self) -> None:
        router = _make_router([_EchoSkill()])
        task = Task(
            task_id="t1",
            skill_name="echo",
            intent="test",
            parameters={"hello": "world"},
            status=TaskStatus.PENDING,
            result=None,
            error=None,
            created_at=__import__("datetime").datetime.now(),
            completed_at=None,
            dependencies=[],
            metadata={},
        )
        out = await router.route([task])
        assert out[0].status == TaskStatus.COMPLETED
        assert out[0].result == {"hello": "world"}

    async def test_route_records_failure(self) -> None:
        router = _make_router([_FailingSkill()])
        task = Task(
            task_id="t1",
            skill_name="boom",
            intent="test",
            parameters={},
            status=TaskStatus.PENDING,
            result=None,
            error=None,
            created_at=__import__("datetime").datetime.now(),
            completed_at=None,
            dependencies=[],
            metadata={},
        )
        out = await router.route([task])
        assert out[0].status == TaskStatus.FAILED
        assert isinstance(out[0].error, RuntimeError)

    async def test_route_resolves_dependencies(self) -> None:
        router = _make_router([_EchoSkill()])

        from datetime import datetime
        t0 = Task(
            task_id="dep",
            skill_name="echo",
            intent="test",
            parameters={"value": "data"},
            status=TaskStatus.PENDING,
            result=None,
            error=None,
            created_at=datetime.now(),
            completed_at=None,
            dependencies=[],
            metadata={},
        )
        t1 = Task(
            task_id="child",
            skill_name="echo",
            intent="test",
            parameters={"injected": "${{dep.value}}"},
            status=TaskStatus.PENDING,
            result=None,
            error=None,
            created_at=datetime.now(),
            completed_at=None,
            dependencies=["dep"],
            metadata={},
        )
        out = await router.route([t0, t1])
        assert out[1].status == TaskStatus.COMPLETED
        assert out[1].result == {"injected": "data"}

    async def test_route_detects_circular_dependency(self) -> None:
        router = _make_router([_EchoSkill()])
        from datetime import datetime
        a = Task("a", "echo", "test", {}, TaskStatus.PENDING, None, None,
                 datetime.now(), None, ["b"], {})
        b = Task("b", "echo", "test", {}, TaskStatus.PENDING, None, None,
                 datetime.now(), None, ["a"], {})
        out = await router.route([a, b])
        assert all(t.status == TaskStatus.FAILED for t in out)
