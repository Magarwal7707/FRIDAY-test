"""
main.py – JARVIS / FRIDAY AI Desktop Assistant Bootstrapper
===========================================================
Entry point for the application. Sets up DI container and boots the assistant.

Team: Core Platform Team
Phase: 0 (Implementation)
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Sequence
from config.settings import Settings
from config.logging_config import configure_logging, get_logger
from core.container import ServiceContainer

# Setup initial bootstrapped logger
logger = get_logger("boot")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """
    Parse command-line arguments.
    """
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
        help="Enable microphone-based voice input for the assistant",
    )
    parser.add_argument(
        "--listen-seconds",
        type=float,
        default=5.0,
        help="Seconds of audio to capture per turn in --voice mode (default: 5.0)",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def _record_pcm(seconds: float, sample_rate: int, channels: int) -> bytes:
    """Record raw 16-bit little-endian PCM audio from the default microphone."""
    import numpy as np
    import sounddevice as sd

    print(f"Listening for {seconds:.1f}s ...")
    audio = sd.rec(int(seconds * sample_rate), samplerate=sample_rate,
                   channels=channels, dtype="int16")
    sd.wait()
    # Flatten to mono if needed
    if channels > 1:
        audio = audio.mean(axis=1)
    return np.ascontiguousarray(audio, dtype="<i2").tobytes()


async def run_voice_loop(assistant: object, container: object, listen_seconds: float = 5.0) -> None:
    """
    Listen via microphone, transcribe via STT, route text to the assistant, speak the reply via TTS.

    Uses the wired ``container.stt`` and ``container.tts`` services (NVIDIA Riva by default).
    """
    stt = container.stt
    tts = container.tts
    settings = container.settings
    sample_rate = settings.audio_sample_rate
    channels = settings.audio_channels

    print("Voice mode enabled. Speak after the 'Listening' prompt.")
    print("Press Ctrl+C to stop.\n")

    history: list[dict[str, str]] = []
    while True:
        try:
            # Capture audio synchronously in a thread so the event loop stays free
            loop = asyncio.get_event_loop()
            pcm = await loop.run_in_executor(None, _record_pcm, listen_seconds,
                                              sample_rate, channels)

            # STT (async)
            text = (await stt.transcribe_async(pcm)).strip()
            if not text:
                print("(no speech detected)\n")
                continue
            print(f"You: {text}")

            # LLM via the assistant (chat history preserved)
            response = await assistant.handle_text_input(text, history=history)
            history.append({"role": "user", "content": text})
            history.append({"role": "assistant", "content": response})
            print(f"Assistant: {response}")

            # TTS (speak the reply aloud)
            await tts.speak_async(response)
        except KeyboardInterrupt:
            raise
        except Exception as exc:  # noqa: BLE001 - keep the loop alive
            print(f"(turn error: {exc})\n")


async def run(args: argparse.Namespace) -> None:
    """
    Bootstrap the application services and transition assistant to IDLE.
    """
    # 1. Print the startup banner
    print("======================================")
    print("JARVIS / FRIDAY\n")
    sys.stdout.flush()

    # Load configuration and configure logging
    settings = Settings.load(env_file=args.config)
    configure_logging(settings)

    # 2. Loading configuration log
    logger.info("Loading configuration…")

    # 3. Initializing logger log
    logger.info("Initializing logger…")

    # 4. Initializing EventBus log
    logger.info("Initializing EventBus…")
    container = ServiceContainer(settings)
    await container.initialise()

    # 5. Creating Assistant log
    logger.info("Creating Assistant…")
    assistant = container.assistant
    assistant.initialize()

    # 6. Start Assistant (transitions to IDLE)
    await assistant.start()

    # Allow async log flush
    await asyncio.sleep(0.05)

    # Print state and graceful exit notice (part of startup interface sequence)
    print(f"\nState: {assistant.state.value}\n")
    print("Application exits gracefully on Ctrl+C.")
    sys.stdout.flush()

    try:
        if args.voice:
            await run_voice_loop(assistant, container, listen_seconds=args.listen_seconds)
        else:
            while True:
                await asyncio.sleep(3600)
    except KeyboardInterrupt:
        pass
    except asyncio.CancelledError:
        # Graceful stop on cancellation
        pass
    finally:
        await assistant.stop()
        await container.shutdown()


def main() -> None:
    """
    Synchronous entry point.
    """
    args = parse_args()
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    
    main_task = loop.create_task(run(args))
    
    try:
        loop.run_until_complete(main_task)
    except KeyboardInterrupt:
        # Stop main run loop gracefully on Ctrl+C
        main_task.cancel()
        try:
            loop.run_until_complete(main_task)
        except asyncio.CancelledError:
            pass
    finally:
        loop.close()


if __name__ == "__main__":
    main()
