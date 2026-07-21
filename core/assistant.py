"""
core/assistant.py – Top-Level Assistant Facade
================================================
Defines the Assistant facade class that coordinates the lifecycle and state transitions.

Team: Core Platform Team
Phase: 0 (Implementation)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from config.logging_config import get_logger
from core.lifecycle import ApplicationLifecycle
from core.state import AssistantState

logger = get_logger("assistant")

if TYPE_CHECKING:
    from core.container import ServiceContainer


class Assistant:
    """
    Assistant facade class.
    Handles startup, shutdown, and state management.
    """

    def __init__(self, container: ServiceContainer) -> None:
        self._container = container
        self._lifecycle: ApplicationLifecycle | None = None
        self._is_initialized = False

    def initialize(self) -> None:
        """
        Configure logging, load configuration, initialize EventBus and the ApplicationLifecycle.
        """
        if self._is_initialized:
            logger.warning("Assistant already initialized.")
            return

        logger.info("Initializing Assistant...")
        self._container.state.mode = AssistantState.STARTING

        # Initialize lifecycle manager
        self._lifecycle = ApplicationLifecycle(self._container)

        self._is_initialized = True
        logger.info("Assistant initialized.")

    async def start(self) -> None:
        """
        Transition status to STARTING, boot lifecycle infrastructure, then transition to IDLE.
        """
        if not self._is_initialized:
            self.initialize()

        logger.info("Starting Assistant...")

        # Run startup lifecycle sequence
        if self._lifecycle:
            await self._lifecycle.startup()

        # Set state to IDLE as required in Phase 0
        self._container.state.mode = AssistantState.IDLE
        logger.info("Assistant Ready.")
        logger.info(f"State: {self._container.state.mode.value}")

    async def stop(self) -> None:
        """
        Stop the assistant and shut down lifecycle infrastructure.
        """
        logger.info("Stopping Assistant...")
        self._container.state.mode = AssistantState.SHUTTING_DOWN

        if self._lifecycle:
            await self._lifecycle.shutdown()

        logger.info("Assistant stopped.")

    @property
    def state(self) -> AssistantState:
        """Get the current state of the assistant."""
        return self._container.state.mode

    async def handle_text_input(self, text: str, history: list[dict[str, str]] | None = None) -> str:
        """
        Handle a user's text input by routing it through the Orchestrator.

        Args:
            text: The user's text utterance.
            history: Optional list of prior turns for context (Phase 5 memory).

        Returns:
            The assistant's text reply.
        """
        orchestrator = self._container.orchestrator
        return await orchestrator.run(text, history=history or [])

    async def handle_voice_input(
        self,
        text: str,
        history: list[dict[str, str]] | None = None,
        detected_language: str | None = None,
        match_user_language: bool = False,
    ) -> str:
        """Fast-path for voice input: skip intent detection and go straight to chat.

        Voice interactions are conversational, latency-sensitive, and the
        assistant's only registered skill today is ``chat``; running intent
        detection (an extra LLM round-trip) just adds seconds to every reply.
        This path uses the FRIDAY voice persona, optional user-configured
        persona override, and the user's just-detected spoken language.

        Args:
            text: The user's transcribed utterance.
            history: Optional prior turns.
            detected_language: ISO 639-1 code from Whisper auto-detect,
                forwarded into the persona prompt so Friday replies in the
                same language.
            match_user_language: When True, instruct the persona to reply
                in ``detected_language``.

        Returns:
            The assistant's text reply.
        """
        from llm.prompts import PromptLibrary

        settings = self._container.settings
        persona_desc = settings.persona_description or None

        llm = self._container.llm
        messages = PromptLibrary.build_voice_prompt(
            history=history or [],
            user_message=text,
            persona_description=persona_desc,
            detected_language=detected_language,
            match_user_language=match_user_language,
        )
        response = await llm.complete(
            messages=messages,
            temperature=0.7,
            max_tokens=180,  # short voice replies
        )
        return response.content

    async def handle_audio_trigger(self) -> None:
        """Handle a wake-word audio trigger.

        Called by the voice loop immediately after the wake-word detector
        fires.  Flips the assistant into ``LISTENING`` so UI/event
        subscribers can reflect state, then the voice loop takes over the
        actual STT / chat / TTS round-trip.
        """
        from core.state import AssistantState

        self._container.state.mode = AssistantState.LISTENING
        logger.info("Wake word triggered – entering LISTENING state.")
