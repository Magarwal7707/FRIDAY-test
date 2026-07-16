"""
core/container.py – Dependency Injection Container
====================================================
Lazily creates and resolves application configuration and core services.

Team: Core Platform Team
Phase: 0 (Implementation)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from core.event_bus import EventBus
from config.logging_config import get_logger
from utils.exceptions import ServiceNotFoundError

if TYPE_CHECKING:
    from config.settings import Settings
    from core.assistant import Assistant
    from core.orchestrator import Orchestrator
    from core.state import AssistantRuntimeState
    from llm.base import BaseLLM
    from planner.planner import Planner
    from skills.manager import SkillManager
    from speech.speech_to_text import Transcriber, Recorder
    from speech.text_to_speech import Speaker, Player


class ServiceContainer:
    """
    Service container responsible for dependency injection.
    Manages lazy initialization of core services.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._registry: dict[str, Any] = {}
        self._logger = get_logger("container")

    async def initialise(self) -> None:
        """
        Eagerly initialize core services.
        """
        self._logger.info("Initializing ServiceContainer core services...")
        # Eagerly construct the event bus
        _ = self.event_bus
        self._logger.info("ServiceContainer core services ready.")

    async def shutdown(self) -> None:
        """
        Gracefully dispose services and release resources.
        """
        self._logger.info("Shutting down ServiceContainer services...")
        # Placeholder for cleanup
        self._registry.clear()
        self._logger.info("ServiceContainer shutdown complete.")

    @property
    def settings(self) -> Settings:
        """Get the loaded application Settings."""
        return self._settings

    @property
    def event_bus(self) -> EventBus:
        """Get the shared EventBus instance, lazily initialized."""
        if "event_bus" not in self._registry:
            self._registry["event_bus"] = EventBus()
        return self._registry["event_bus"]

    @property
    def logger(self):
        """Get the default logger."""
        return get_logger("application")

    @property
    def state(self) -> AssistantRuntimeState:
        """Get the shared AssistantRuntimeState instance, lazily initialized."""
        if "state" not in self._registry:
            from core.state import AssistantRuntimeState
            self._registry["state"] = AssistantRuntimeState()
        return self._registry["state"]

    @property
    def assistant(self) -> Assistant:
        """Get the Assistant instance, lazily initialized."""
        if "assistant" not in self._registry:
            from core.assistant import Assistant
            self._registry["assistant"] = Assistant(container=self)
        return self._registry["assistant"]

    @property
    def orchestrator(self) -> Orchestrator:
        """Get the Orchestrator instance, lazily initialized."""
        if "orchestrator" not in self._registry:
            from core.orchestrator import Orchestrator
            self._registry["orchestrator"] = Orchestrator(
                container=self,
                event_bus=self.event_bus,
                state=self.state
            )
        return self._registry["orchestrator"]

    @property
    def llm(self) -> BaseLLM:
        raise NotImplementedError("LLM module is not implemented in Phase 0.")

    @property
    def stt(self) -> Transcriber:
        """Get the SpeechToText (Transcriber) instance, lazily initialized."""
        if "stt" not in self._registry:
            from speech.speech_to_text import Transcriber
            self._registry["stt"] = Transcriber()
        return self._registry["stt"]

    @property
    def tts(self) -> Speaker:
        """Get the TextToSpeech (Speaker) instance, lazily initialized."""
        if "tts" not in self._registry:
            from speech.text_to_speech import Speaker
            self._registry["tts"] = Speaker()
        return self._registry["tts"]

    @property
    def recorder(self) -> Recorder:
        """Get the Recorder instance, lazily initialized."""
        if "recorder" not in self._registry:
            from speech.speech_to_text import Recorder
            self._registry["recorder"] = Recorder()
        return self._registry["recorder"]

    @property
    def audio_player(self) -> Player:
        """Get the AudioPlayer (Player) instance, lazily initialized."""
        if "audio_player" not in self._registry:
            from speech.text_to_speech import Player
            self._registry["audio_player"] = Player()
        return self._registry["audio_player"]

    @property
    def intent_detector(self):
        """Get the IntentDetector instance, lazily initialized."""
        if "intent_detector" not in self._registry:
            from intelligence.intent_detector import IntentDetector
            self._registry["intent_detector"] = IntentDetector()
        return self._registry["intent_detector"]

    @property
    def planner(self) -> Planner:
        """Get the Planner instance, lazily initialized."""
        if "planner" not in self._registry:
            from intelligence.planner import Planner
            self._registry["planner"] = Planner()
        return self._registry["planner"]

    @property
    def router(self):
        """Get the TaskRouter instance, lazily initialized."""
        if "router" not in self._registry:
            from intelligence.router import TaskRouter
            self._registry["router"] = TaskRouter()
        return self._registry["router"]
        
    @property
    def validator(self):
        """Get the TaskValidator instance, lazily initialized."""
        if "validator" not in self._registry:
            from core.validator import TaskValidator
            self._registry["validator"] = TaskValidator()
        return self._registry["validator"]

    @property
    def skill_manager(self) -> SkillManager:
        raise NotImplementedError("SkillManager module is not implemented in Phase 0.")

    @property
    def permission_manager(self):
        """Get the PermissionManager instance, lazily initialized."""
        if "permission_manager" not in self._registry:
            from core.permissions import PermissionManager
            self._registry["permission_manager"] = PermissionManager()
        return self._registry["permission_manager"]

    @property
    def executor(self):
        """Get the Executor instance, lazily initialized."""
        if "executor" not in self._registry:
            from intelligence.executor import Executor
            self._registry["executor"] = Executor(container=self)
        return self._registry["executor"]

    def get(self, key: str) -> Any:
        """
        Resolve a custom registered service by its key name.
        """
        if key not in self._registry:
            raise ServiceNotFoundError(f"Service '{key}' not found in container registry.")
        return self._registry[key]

    def register(self, key: str, instance: Any) -> None:
        """
        Manually register a custom service instance into the container.
        """
        self._registry[key] = instance
        self._logger.debug(f"Registered custom service instance under key '{key}'.")

