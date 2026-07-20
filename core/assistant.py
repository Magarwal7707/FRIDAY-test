"""
core/assistant.py – Top-Level Assistant Facade
================================================
Defines the Assistant facade class that coordinates the lifecycle and state transitions.

Team: Core Platform Team
Phase: 0 (Implementation)
"""

from __future__ import annotations

from typing import TYPE_CHECKING
import asyncio
from core.state import AssistantState
from core.lifecycle import ApplicationLifecycle
from core.event_bus import UserInputEvent, ResponseReadyEvent
from config.logging_config import configure_logging, get_logger
from utils.cli import CLI
from speech.text_to_speech.tts_pipeline import play_audio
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

        # Load settings
        settings = self._container.settings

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
        print(flush=True)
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

        # Subscribe to speech integration events
        self._container.event_bus.subscribe(UserInputEvent, self._handle_user_input)
        
        # Start listening loop in the background
        self._listen_task = asyncio.create_task(self._listen_loop())
        print(flush=True)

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

    async def handle_text_input(self, text: str) -> str:
        """
        Handle a user's text input. (Not functional in Phase 0).
        """
        raise NotImplementedError("Text input handling is not implemented in Phase 0.")

    async def handle_audio_trigger(self) -> None:
        """
        Handle a wake word audio trigger. (Not functional in Phase 0).
        """
        raise NotImplementedError("Audio trigger handling is not implemented in Phase 0.")

    async def _listen_loop(self) -> None:
        recorder = self._container.recorder
        stt = self._container.stt
        
        def _record_and_transcribe():
            logger.info("Waiting for wake word...")
            audio = recorder.listen()
            logger.info("Transcribing...")
            return stt.transcribe(audio)
            
        # Start the microphone stream
        recorder.start()
        try:
            while self._container.state.mode != AssistantState.SHUTTING_DOWN:
                self._container.state.mode = AssistantState.LISTENING
                
                # Use to_thread to offload blocking I/O
                transcript = await asyncio.to_thread(_record_and_transcribe)
                
                self._container.state.mode = AssistantState.THINKING
                if transcript:
                    await self._container.event_bus.publish(UserInputEvent(text=transcript, source="voice"))
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"Error in listening loop: {e}")
        finally:
            recorder.stop()

    async def _handle_user_input(self, event: UserInputEvent) -> None:
        """Process user input through Phase 2 Pipeline."""
        self._container.state.mode = AssistantState.THINKING

        # 1. Detect Intent
        intent_detector = self._container.intent_detector
        detected_intent = await intent_detector.detect(event.text)

        # 2. Plan Tasks
        planner = self._container.planner
        tasks = await planner.plan(detected_intent)

        # 3. Route Tasks
        router = self._container.router
        routed_tasks = await router.route(tasks)

        # 4. Terminal UI Output & Execution
        print("\n────────────────────────────────────────\n")
        print("🎤 You\n")
        print(f"{event.text}\n")
        print("🧠 Intent\n")
        print(f"{detected_intent.intent}\n")
        
        print("📦 Entities\n")
        if detected_intent.entities:
            for k, v in detected_intent.entities.items():
                print(f"{k} = {v}")
            print()
        else:
            print("None\n")
            
        task_word = "task" if len(routed_tasks) == 1 else "tasks"
        print("📋 Plan\n")
        print(f"{len(routed_tasks)} {task_word} generated\n")
        
        validator = self._container.validator
        permission_manager = self._container.permission_manager
        executor = self._container.executor
        
        from intelligence.task import TaskStatus
        
        for task in routed_tasks:
            # Validate
            validation_result = validator.validate(task)
            if not validation_result.valid:
                print("❌ Validation Failed\n")
                if validation_result.missing_parameters:
                    print("Missing parameter:\n")
                    print(f"{validation_result.missing_parameters[0]}\n")
                else:
                    print(f"{validation_result.message}\n")
                print("Execution Aborted.\n")
                print("────────────────────────────────────────\n")
                self._container.state.mode = AssistantState.IDLE
                return
            
            print("✔ Validation Passed\n")
            
            # Check permissions
            if not permission_manager.check_permission(task):
                task.status = TaskStatus.FAILED
                print("❌ Permission Denied\n")
                print("Execution Aborted.\n")
                print("────────────────────────────────────────\n")
                self._container.state.mode = AssistantState.IDLE
                return
                
            print("🔐 Permission Granted\n")
            task.status = TaskStatus.READY_FOR_EXECUTION
            print("🚀 Ready For Execution\n")
            print("⚡ Executing...\n")
            
            success, result_msg = await executor.execute(task)
            # Speak the response without blocking the event loop
            try:
                await asyncio.to_thread(play_audio, result_msg)
            except Exception as e:
                logger.error(f"TTS Error: {e}")

            if success:
                print(f"✅ {result_msg}\n")
            else:
                print(f"❌ {result_msg}\n")
            
        print("────────────────────────────────────────\n")
        self._container.state.mode = AssistantState.IDLE


