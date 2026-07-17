"""
tests/test_skills.py – Skills Module Tests
===========================================
Phase 2 tests for the Skill base class, SkillRegistry, SkillManager,
and the built-in Chat / SkillHelp skills.

Team: Skills Team
Phase: 2 (Implementation)
"""

from __future__ import annotations

import pytest

from llm.mock import MockLLM
from skills.base import Skill
from skills.builtin import ChatSkill, SkillHelpSkill, get_builtin_skills
from skills.manager import SkillManager
from skills.registry import SkillRegistry


# ── SkillRegistry ───────────────────────────────────────────────────────


class TestSkillRegistry:
    def test_register_and_get(self) -> None:
        reg = SkillRegistry()
        skill = ChatSkill()
        reg.register(skill)
        assert reg.has("chat")
        assert reg.get("chat") is skill

    def test_duplicate_register_raises(self) -> None:
        reg = SkillRegistry()
        reg.register(ChatSkill())
        with pytest.raises(ValueError):
            reg.register(ChatSkill())

    def test_unregister(self) -> None:
        reg = SkillRegistry()
        reg.register(ChatSkill())
        reg.unregister("chat")
        assert not reg.has("chat")
        with pytest.raises(KeyError):
            reg.get("chat")

    def test_unregister_missing_raises(self) -> None:
        reg = SkillRegistry()
        with pytest.raises(KeyError):
            reg.unregister("nope")

    def test_enabled_skills_filter(self) -> None:
        reg = SkillRegistry()
        on = ChatSkill()
        off = SkillHelpSkill()
        off.enabled = False
        reg.register(on)
        reg.register(off)
        enabled = reg.enabled_skills()
        assert on in enabled and off not in enabled
        assert len(enabled) == 1

    def test_iter_len_contains(self) -> None:
        reg = SkillRegistry()
        assert len(reg) == 0
        reg.register(ChatSkill())
        assert len(reg) == 1
        assert "chat" in reg
        assert list(iter(reg)) == [reg.get("chat")]

    def test_skill_names_sorted(self) -> None:
        reg = SkillRegistry()
        reg.register(SkillHelpSkill())
        reg.register(ChatSkill())
        assert reg.skill_names() == ["chat", "skill_help"]


# ── SkillManager ────────────────────────────────────────────────────────


class TestSkillManager:
    async def test_load_calls_on_load(self) -> None:
        called: list[bool] = []
        from skills.base import Skill as Base

        class TrackedSkill(Base):
            name = "tracked"
            description = "tracks"
            version = "0.1.0"
            enabled = True

            async def on_load(self) -> None:
                called.append(True)

            async def execute(self, parameters: dict) -> str:
                return "ok"

        manager = SkillManager()
        await manager.load(TrackedSkill())
        assert called == [True]
        assert manager.has("tracked")

    async def test_unload_calls_on_unload(self) -> None:
        called: list[bool] = []
        from skills.base import Skill as Base

        class UnloadSkill(Base):
            name = "unloadable"
            description = "unload"
            version = "0.1.0"
            enabled = True

            async def on_unload(self) -> None:
                called.append(True)

            async def execute(self, parameters: dict) -> str:
                return "ok"

        manager = SkillManager()
        await manager.load(UnloadSkill())
        await manager.unload("unloadable")
        assert called == [True]
        assert not manager.has("unloadable")

    async def test_execute_signature(self) -> None:
        from skills.base import Skill as Base

        class EchoSkill(Base):
            name = "echo"
            description = "echo"
            version = "0.1.0"
            enabled = True

            async def execute(self, parameters: dict) -> dict:
                return parameters

        manager = SkillManager()
        await manager.load(EchoSkill())
        out = await manager.execute("echo", {"hello": "world"})
        assert out == {"hello": "world"}

    async def test_execute_unknown_raises(self) -> None:
        manager = SkillManager()
        with pytest.raises(KeyError):
            await manager.execute("does_not_exist", {})

    async def test_execute_disabled_raises(self) -> None:
        from skills.base import Skill as Base

        class DisabledSkill(Base):
            name = "disabled"
            description = "off"
            version = "0.1.0"
            enabled = False

            async def execute(self, parameters: dict) -> str:
                return "nope"

        manager = SkillManager()
        await manager.load(DisabledSkill())
        with pytest.raises(RuntimeError):
            await manager.execute("disabled", {})

    async def test_enable_disable_toggles(self) -> None:
        manager = SkillManager()
        await manager.load(ChatSkill())
        manager.disable("chat")
        assert not manager.get("chat").enabled
        with pytest.raises(RuntimeError):
            await manager.execute("chat", {"message": "hi"})
        manager.enable("chat")
        assert manager.get("chat").enabled

    def test_list_skills_returns_info_dicts(self) -> None:
        manager = SkillManager()
        manager.registry.register(ChatSkill())
        infos = manager.list_skills()
        assert len(infos) == 1
        info = infos[0]
        assert info["name"] == "chat"
        assert "description" in info and "version" in info and "enabled" in info

    async def test_load_all_then_unload_all(self) -> None:
        manager = SkillManager()
        await manager.load_all(get_builtin_skills())
        assert len(manager.list_skills()) >= 2
        await manager.unload_all()
        assert len(manager.list_skills()) == 0


# ── ChatSkill ────────────────────────────────────────────────────────────


class TestChatSkill:
    def test_requires_message_param(self) -> None:
        chat = ChatSkill()
        with pytest.raises(ValueError):
            chat.validate_parameters({})
        with pytest.raises(ValueError):
            chat.validate_parameters({"message": 123})
        with pytest.raises(ValueError):
            chat.validate_parameters({"message": "hi", "history": "not-a-list"})

    async def test_execute_without_llm_raises(self) -> None:
        chat = ChatSkill()
        with pytest.raises(RuntimeError):
            await chat.execute({"message": "hi"})

    async def test_execute_returns_llm_content(self) -> None:
        chat = ChatSkill()
        llm = MockLLM(default_response="hello back")
        chat.bind_llm(llm)
        out = await chat.execute({"message": "hi", "history": []})
        assert out == "hello back"

    async def test_execute_uses_history(self) -> None:
        chat = ChatSkill()
        llm = MockLLM(default_response="ack")
        chat.bind_llm(llm)
        await chat.execute({
            "message": "follow up",
            "history": [{"role": "user", "content": "first"}],
        })
        # MockLLM ignores history but should not raise; verify the bound LLM was used.
        assert llm.call_count == 1


# ── SkillHelpSkill ──────────────────────────────────────────────────────────


class TestSkillHelpSkill:
    def test_skill_name_validation(self) -> None:
        help_skill = SkillHelpSkill()
        with pytest.raises(ValueError):
            help_skill.validate_parameters({"skill_name": 123})
        assert help_skill.validate_parameters({"skill_name": "chat"}) is True
        assert help_skill.validate_parameters({}) is True

    async def test_execute_without_manager_raises(self) -> None:
        help_skill = SkillHelpSkill()
        with pytest.raises(RuntimeError):
            await help_skill.execute({})

    async def test_execute_lists_skills(self) -> None:
        manager = SkillManager()
        manager.registry.register(ChatSkill())
        manager.registry.register(SkillHelpSkill())
        help_skill = manager.get("skill_help")
        help_skill.bind_manager(manager)
        out = await help_skill.execute({})
        assert "chat" in out and "skill_help" in out
        assert out.startswith("Registered skills (2):")

    async def test_execute_single_skill(self) -> None:
        manager = SkillManager()
        manager.registry.register(ChatSkill())
        help_skill = SkillHelpSkill()
        help_skill.bind_manager(manager)
        out = await help_skill.execute({"skill_name": "chat"})
        assert out.startswith("Skill: chat")
        assert "Description: " in out

    async def test_execute_unknown_skill(self) -> None:
        manager = SkillManager()
        manager.registry.register(ChatSkill())  # register something so we reach the lookup branch
        help_skill = SkillHelpSkill()
        help_skill.bind_manager(manager)
        out = await help_skill.execute({"skill_name": "ghost"})
        assert "No skill named 'ghost'" in out


# ── Built-in Skill base contract ────────────────────────────────────────


class TestSkillBase:
    def test_skill_without_name_raises(self) -> None:
        from abc import ABC

        from skills.base import Skill as Base

        class EmptySkill(Base):
            description = "no name"
            version = "0.1.0"

            async def execute(self, parameters: dict) -> str:
                return "ok"

        with pytest.raises(ValueError):
            EmptySkill()

    def test_skill_info_dict(self) -> None:
        chat = ChatSkill()
        info = chat.skill_info
        assert info["name"] == "chat"
        assert info["enabled"] is True
        assert info["skill_id"] == "chat"

    def test_skill_id_defaults_to_name(self) -> None:
        assert ChatSkill().skill_id == "chat"
