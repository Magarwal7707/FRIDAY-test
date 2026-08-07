"""
main.py – JARVIS / FRIDAY AI Desktop Assistant Bootstrapper
===========================================================
Entry point for the application. Sets up the DI container and boots
the assistant in either text or voice mode.

Voice mode pipeline:

    openWakeWord wake-word (continuous mic listening)
      -> wake event
      -> optional audible acknowledgment (TTS "yes?")
      -> VAD-based utterance recording (stops on 1.5 s of silence)
      -> Whisper STT (local, free, auto-language detect)
      -> assistant.handle_voice_input (FRIDAY persona, short replies,
        responds in the user's detected language)
      -> Kokoro TTS (local, free, multilingual, voice auto-picked from
        detected language)
      -> back to wake-word listening

The microphone is opened exactly once and shared by the wake-word
detector and the recorder.  Playback stops the wake-word stream
temporarily so the TTS audio doesn't trigger the detector (avoid
feedback loops).

Team: Core Platform Team
Phase: 3 (Implementation)
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from config.logging_config import configure_logging, get_logger
from config.settings import Settings
from core.container import ServiceContainer

if TYPE_CHECKING:
    from core.assistant import Assistant
    from speech.recorder import Recorder

logger = get_logger("boot")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        prog="friday",
        description="JARVIS / FRIDAY – AI Desktop Assistant",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to a custom .env configuration file",
    )
    parser.add_argument(
        "--voice",
        action="store_true",
        help="Enable microphone voice mode (wake-word triggered)",
    )
    parser.add_argument(
        "--no-wake",
        action="store_true",
        help="Voice mode without wake-word detection: push-to-talk "
             "(press Enter to record).",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


async def _process_one_turn(
    assistant: Assistant,
    recorder: Recorder,
    stt: Any,
    tts: Any,
    settings: Settings,
    history: list[dict[str, str]],
) -> None:
    """Record one utterance, transcribe, route via FRIDAY voice path, speak the reply."""
    try:
        # Pause the wake-word detector while we're recording so the user's
        # query and the TTS reply don't re-trigger the wake word.
        pcm = await recorder.record_async()
        if not pcm:
            print("(no speech detected)")
            return

        text = (await stt.transcribe_async(pcm)).strip()
        if not text:
            print("(empty transcription)")
            return

        # Whisper auto-detected the spoken language; expose it for TTS / LLM.
        detected_lang = getattr(stt, "detected_language", None) or settings.whisper_fallback_language
        print(f"You [{detected_lang}]: {text}")

        # Ask the TTS engine to pick a voice matching the user's language.
        # KokoroTTS exposes set_voice_for_language(); Riva's TextToSpeech doesn't
        # — wrap the call defensively so either engine works.
        if hasattr(tts, "set_voice_for_language"):
            try:
                tts.set_voice_for_language(detected_lang)
            except Exception as exc:  # noqa: BLE001
                logger.debug("TTS voice selection for lang=%s failed: %s", detected_lang, exc)

        response = await assistant.handle_voice_input(
            text,
            history=history,
            detected_language=detected_lang,
            match_user_language=settings.persona_match_user_language,
        )
        history.append({"role": "user", "content": text})
        history.append({"role": "assistant", "content": response})
        print(f"Assistant: {response}")

        await tts.speak_async(response)
    except Exception as exc:  # noqa: BLE001 - keep the loop alive
        logger.exception("Turn failed: {}", exc)
        print(f"(turn error: {exc})")


async def run_voice_loop(assistant: Assistant, container: ServiceContainer) -> None:
    """Wake-word-triggered voice loop.

    The microphone is shared between the openWakeWord wake-word detector and
    the VAD recorder.  When the wake word fires, we pause the detector,
    optionally play a short TTS acknowledgment, record one utterance,
    transcribe it (Whisper, with auto-language detect), run it through the
    assistant's voice fast-path (which picks a matching TTS voice), and
    speak the reply — then resume listening for the wake word.
    """
    stt = container.stt
    tts = container.tts
    recorder: Recorder = container.recorder
    settings: Settings = container.settings
    detector: Any | None = None
    if settings.wakeword_engine != "disabled":
        try:
            detector = container.wakeword_detector
            detector.start()
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Could not start wake-word detector ({}). Falling back to push-to-"
                "talk mode: press Enter to record.", exc,
            )
            detector = None
    else:
        logger.info("Wake-word engine disabled in settings; push-to-talk mode.")

    print("=" * 60)
    if detector is not None:
        print(f"Voice mode: say '{detector.keyword}' to address the assistant.")
    else:
        print("Voice mode: press Enter to record each turn.")
    print("Press Ctrl+C to stop.")
    print("=" * 60)

    history: list[dict[str, str]] = []
    try:
        while True:
            if detector is not None:
                if settings.wake_ack_text:
                    try:
                        await tts.speak_async(settings.wake_ack_text)
                    except Exception as exc:  # noqa: BLE001
                        logger.debug("wake ack TTS failed: {}", exc)
                await assistant.handle_audio_trigger()
                await _process_one_turn(assistant, recorder, stt, tts, settings, history)
            else:
                await asyncio.get_event_loop().run_in_executor(None, input, "")
                await _process_one_turn(assistant, recorder, stt, tts, settings, history)
    except KeyboardInterrupt:
        raise
    finally:
        if detector is not None:
            try:
                detector.stop()
            except Exception as exc:  # noqa: BLE001
                logger.debug("Detector stop error: {}", exc)


async def run(args: argparse.Namespace) -> None:
    """Bootstrap the application services and transition assistant to IDLE."""
    print("=" * 60)
    print("JARVIS / FRIDAY")
    print("=" * 60)
    sys.stdout.flush()

    settings = Settings.load(env_file=args.config)
    configure_logging(settings)

    logger.info("Loading configuration…")
    logger.info("Initializing logger…")
    logger.info("Initializing EventBus…")
    container = ServiceContainer(settings)
    await container.initialise()

    logger.info("Creating Assistant…")
    assistant = container.assistant
    assistant.initialize()
    await assistant.start()

    await asyncio.sleep(0.05)
    print(f"\nState: {assistant.state.value}\n")
    print("Application exits gracefully on Ctrl+C.")
    sys.stdout.flush()

    try:
        if args.voice:
            await run_voice_loop(assistant, container)
        else:
            # Non-voice mode: interactive text REPL so `python run.py` is usable
            async def interactive_repl() -> None:
                print("Entering interactive text mode. Type 'exit' or Ctrl+C to quit.")
                history: list[dict[str, str]] = []
                try:
                    while True:
                        try:
                            text = await asyncio.to_thread(input, "> ")
                        except (EOFError, KeyboardInterrupt):
                            break
                        if not text or not text.strip():
                            continue
                        if text.strip().lower() in ("exit", "quit"):
                            break
                        try:
                            reply = await assistant.handle_text_input(text, history=history)
                        except NotImplementedError:
                            print("Text handling is not available.")
                            continue
                        print(reply)
                        history.append({"role": "user", "content": text})
                        history.append({"role": "assistant", "content": reply})
                finally:
                    print("Exiting interactive mode...")

            await interactive_repl()
    except KeyboardInterrupt:
        pass
    except asyncio.CancelledError:
        pass
    finally:
        await assistant.stop()
        await container.shutdown()


def main() -> None:
    """Synchronous entry point."""
    args = parse_args()
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    main_task = loop.create_task(run(args))

    try:
        loop.run_until_complete(main_task)
    except KeyboardInterrupt:
        main_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            loop.run_until_complete(main_task)
    finally:
        loop.close()


if __name__ == "__main__":
    main()
