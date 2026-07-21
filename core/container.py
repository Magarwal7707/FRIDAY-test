"""
core/container.py – Dependency Injection Container
====================================================
Lazily creates and resolves application configuration and core services.

Phase 2 extends the container with the intent/planning/routing pipeline:
    - :class:`~llm.base.BaseLLM` (NvidiaLLM by default, MockLLM in tests)
    - :class:`~skills.manager.SkillManager` (pre-loaded with built-ins)
    - :class:`~intelligence.intent_detector.IntentDetector`
    - :class:`~intelligence.planner.Planner`
    - :class:`~intelligence.router.TaskRouter`

Team: Core Platform Team
Phase: 0 (Implementation) → Phase 2 (Implementation)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from config.logging_config import get_logger
from core.event_bus import EventBus
from utils.exceptions import ServiceNotFoundError

if TYPE_CHECKING:
    from config.settings import Settings
    from core.assistant import Assistant
    from core.orchestrator import Orchestrator
    from core.state import AssistantRuntimeState
    from intelligence.intent_detector import IntentDetector
    from intelligence.planner import Planner
    from intelligence.router import TaskRouter
    from llm.base import BaseLLM
    from skills.manager import SkillManager
    from speech.microphone import Microphone
    from speech.recorder import Recorder
    from wakeword.detector import WakeWordDetector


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
        Eagerly initialize core services, including the Phase 2 pipeline.
        """
        self._logger.info("Initializing ServiceContainer core services...")
        # Eagerly construct the event bus
        _ = self.event_bus

        # Phase 2: spin up the skills + intelligence pipeline so the
        # orchestrator has a ready IntentDetector / Planner / TaskRouter.
        # We do this here (async context) so skill on_load hooks can be awaited.
        await self._initialise_skill_pipeline()

        skill_manager = self.skill_manager
        self._logger.info(
            "Loaded {} skill(s): {}",
            len(skill_manager.list_skills()),
            ", ".join(skill_manager.registry.skill_names()) or "<none>",
        )
        # Make sure the Planner knows which skills are live.
        self.planner.update_available_skills(skill_manager.registry.skill_names())

        self._logger.info("ServiceContainer core services ready.")

    async def _initialise_skill_pipeline(self) -> None:
        """Eagerly construct the SkillManager, load built-in skills, and bind deps."""
        if "skill_manager" in self._registry:
            return
        from skills.builtin import get_builtin_skills
        from skills.builtin.chat import ChatSkill
        from skills.builtin.skill_help import SkillHelpSkill
        from skills.manager import SkillManager

        manager = SkillManager()
        await manager.load_all(get_builtin_skills())

        chat = manager.get("chat")
        if isinstance(chat, ChatSkill):
            chat.bind_llm(self.llm)
        help_skill = manager.get("skill_help")
        if isinstance(help_skill, SkillHelpSkill):
            help_skill.bind_manager(manager)

        self._registry["skill_manager"] = manager

    async def shutdown(self) -> None:
        """
        Gracefully dispose services and release resources.
        """
        self._logger.info("Shutting down ServiceContainer services...")
        # Stop the wake-word detector first so the audio thread is released
        # before we tear down the microphone it depends on.
        if "wakeword_detector" in self._registry:
            try:
                self._registry["wakeword_detector"].stop()
            except Exception as exc:  # noqa: BLE001 - best-effort teardown
                self._logger.warning("Error stopping wake-word detector: {}", exc)
        # Unload every skill so on_unload hooks run.
        if "skill_manager" in self._registry:
            sm = self._registry["skill_manager"]
            try:
                await sm.unload_all()
            except Exception as exc:  # noqa: BLE001 - best-effort teardown
                self._logger.warning("Error during skill teardown: {}", exc)
        # Close shared TTS player resources if constructed.
        if "tts" in self._registry and hasattr(self._registry["tts"], "close"):
            try:
                self._registry["tts"].close()
            except Exception as exc:  # noqa: BLE001
                self._logger.debug("TTS close error: {}", exc)
        # Close the shared microphone if constructed.
        if "microphone" in self._registry:
            try:
                self._registry["microphone"].close()
            except Exception as exc:  # noqa: BLE001
                self._logger.debug("Microphone close error: {}", exc)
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
                state=self.state,
            )
        return self._registry["orchestrator"]

    # ── Phase 2: Intelligence / Skills pipeline ───────────────────────────

    @property
    def llm(self) -> BaseLLM:
        """Get the configured LLM instance, lazily initialized.

        Honours ``NVIDIA_API_KEY`` if set; falls back to :class:`~llm.mock.MockLLM`
        when no key is configured so dev / test environments work offline.
        """
        if "llm" not in self._registry:
            from llm.mock import MockLLM
            from llm.nvidia import NvidiaLLM

            api_key = self._settings.nvidia_api_key.get_secret_value()
            if api_key:
                llm: BaseLLM = NvidiaLLM(
                    model=self._settings.nvidia_model,
                    temperature=self._settings.llm_temperature,
                    max_tokens=self._settings.llm_max_tokens,
                    base_url=self._settings.nvidia_base_url,
                    api_key=api_key,
                )
            else:
                self._logger.warning(
                    "NVIDIA_API_KEY not set - falling back to MockLLM. "
                    "Set the key in your .env for real LLM responses."
                )
                llm = MockLLM(
                    model="mock-fallback",
                    temperature=self._settings.llm_temperature,
                    max_tokens=self._settings.llm_max_tokens,
                    default_response=(
                        "MockLLM fallback - set NVIDIA_API_KEY in .env to "
                        "enable real LLM responses."
                    ),
                )
            self._registry["llm"] = llm
        return self._registry["llm"]

    @property
    def skill_manager(self) -> SkillManager:
        """Get the SkillManager.

        Prefer accessing this *after* :meth:`initialise` has been awaited so
        the built-in skills' ``on_load`` hooks run.  If accessed lazily
        beforehand (e.g. from a test that doesn't bootstrap the lifecycle),
        we synchronously register the built-in skills – the built-ins have
        no-op ``on_load`` hooks, so this is safe.
        """
        if "skill_manager" not in self._registry:
            from skills.builtin import get_builtin_skills
            from skills.builtin.chat import ChatSkill
            from skills.builtin.skill_help import SkillHelpSkill
            from skills.manager import SkillManager

            manager = SkillManager()
            registry = manager.registry
            for skill in get_builtin_skills():
                registry.register(skill)

            chat = manager.get("chat")
            if isinstance(chat, ChatSkill):
                chat.bind_llm(self.llm)
            help_skill = manager.get("skill_help")
            if isinstance(help_skill, SkillHelpSkill):
                help_skill.bind_manager(manager)

            self._registry["skill_manager"] = manager
        return self._registry["skill_manager"]

    @property
    def intent_detector(self) -> IntentDetector:
        """Get the IntentDetector, lazily initialized."""
        if "intent_detector" not in self._registry:
            from intelligence.intent_detector import IntentDetector
            self._registry["intent_detector"] = IntentDetector(
                llm=self.llm,
                confidence_threshold=self._settings.intent_confidence_threshold,
            )
        return self._registry["intent_detector"]

    @property
    def planner(self) -> Planner:
        """Get the Planner, lazily initialized."""
        if "planner" not in self._registry:
            from intelligence.planner import Planner
            self._registry["planner"] = Planner(
                llm=self.llm,
                max_steps=self._settings.max_plan_steps,
            )
        return self._registry["planner"]

    @property
    def task_router(self) -> TaskRouter:
        """Get the TaskRouter, lazily initialized."""
        if "task_router" not in self._registry:
            from intelligence.router import TaskRouter
            self._registry["task_router"] = TaskRouter(
                skill_manager=self.skill_manager,
            )
        return self._registry["task_router"]

    # ── Phase 1: Voice pipeline (NVIDIA Riva STT + TTS) ─────────────────────────────

    @property
    def stt(self) -> Any:
        """Get the configured STT engine, lazily constructed and cached.

        Supports:
            - ``stt_engine='whisper'`` (default since v0.2) — local,
              faster-whisper with automatic language detection.
            - ``stt_engine='riva'``    — legacy NVIDIA Riva hosted ASR.
        """
        if "stt" not in self._registry:
            engine = self._settings.stt_engine
            if engine == "whisper":
                from speech.stt_whisper import WhisperSTT
                self._registry["stt"] = WhisperSTT(self._settings)
            elif engine == "riva":
                from speech.speech_to_text import SpeechToText
                self._registry["stt"] = SpeechToText(self._settings)
            else:
                raise NotImplementedError(
                    f"STT engine '{engine}' not implemented. "
                    "Use stt_engine='whisper' (local, free) or 'riva'."
                )
        return self._registry["stt"]

    @property
    def tts(self) -> Any:
        """Get the configured TTS engine, lazily constructed and cached.

        Supports:
            - ``tts_engine='kokoro'`` (default since v0.2) — local Kokoro
              v1.0 ONNX, multilingual, free, fast.
            - ``tts_engine='riva'``   — legacy NVIDIA Riva hosted TTS.
        """
        if "tts" not in self._registry:
            engine = self._settings.tts_engine
            if engine == "kokoro":
                from speech.tts_kokoro import KokoroTTS
                self._registry["tts"] = KokoroTTS(self._settings)
            elif engine == "riva":
                from speech.text_to_speech import TextToSpeech
                self._registry["tts"] = TextToSpeech(self._settings)
            else:
                raise NotImplementedError(
                    f"TTS engine '{engine}' not implemented. "
                    "Use tts_engine='kokoro' (local, free) or 'riva'."
                )
        return self._registry["tts"]

    @property
    def microphone(self) -> Microphone:
        """Get the shared :class:`Microphone` instance (lazily constructed)."""
        if "microphone" not in self._registry:
            from speech.microphone import Microphone

            self._registry["microphone"] = Microphone(self._settings)
        return self._registry["microphone"]

    @property
    def recorder(self) -> Recorder:
        """Get an utterance :class:`Recorder` (VAD-based, one-shot per utterance).

        Constructed lazily and bound to :attr:`microphone`.
        """
        if "recorder" not in self._registry:
            from speech.recorder import Recorder

            self._registry["recorder"] = Recorder(self.microphone, self._settings)
        return self._registry["recorder"]

    @property
    def wakeword_detector(self) -> WakeWordDetector:
        """Get the :class:`WakeWordDetector` (Picovoice Porcupine by default).

        Constructed lazily and bound to :attr:`microphone`.  Raises a
        :class:`utils.exceptions.WakeWordError` immediately if the
        required Porcupine access key is missing — start the voice loop
        only when the detector is properly configured.
        """
        if "wakeword_detector" not in self._registry:
            from wakeword.detector import WakeWordDetector

            self._registry["wakeword_detector"] = WakeWordDetector(
                settings=self._settings,
                event_bus=self.event_bus,
                microphone=self.microphone,
            )
        return self._registry["wakeword_detector"]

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

