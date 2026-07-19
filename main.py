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
    import pyaudio

    print(f"Listening for {seconds:.1f}s ...")
    audio_interface = pyaudio.PyAudio()
    stream = audio_interface.open(
        format=pyaudio.paInt16,
        channels=channels,
        rate=sample_rate,
        input=True,
        frames_per_buffer=1024,
    )

    try:
        frames: list[bytes] = []
        total_chunks = max(1, int(seconds * sample_rate / 1024))
        for _ in range(total_chunks):
            data = stream.read(1024, exception_on_overflow=False)
            frames.append(data)
        return b"".join(frames)
    finally:
        stream.stop_stream()
        stream.close()
        audio_interface.terminate()


async def run_voice_loop(
    assistant: object,
    container: object,
    listen_seconds: float = 5.0,
    wake_words: tuple[str, ...] = ("friday", "jarvis"),
) -> None:
    """
    Wake-word-gated voice loop.

    Continuously records short audio chunks and transcribes them via STT.
    Only when the transcript starts with a wake word ("friday" or "jarvis")
    does the remainder of the utterance get routed to the assistant and the
    reply spoken aloud via TTS.

    Uses the wired ``container.stt`` and ``container.tts`` services
    (NVIDIA Riva by default).
    """
    stt = container.stt
    tts = container.tts
    settings = container.settings
    sample_rate = settings.audio_sample_rate
    channels = settings.audio_channels

    wake_lower = tuple(w.lower() for w in wake_words)
    print("Voice mode enabled.")
    print(f"Say {' or '.join(wake_words).upper()} followed by your command, e.g.")
    print(f"    '{wake_words[0].capitalize()}, what is the weather in Tokyo?'")
    print("Press Ctrl+C to stop.\n")

    history: list[dict[str, str]] = []
    while True:
        try:
            loop = asyncio.get_event_loop()

            # Short, continuous captures: we listen briefly and transcribe.
            pcm = await loop.run_in_executor(
                None, _record_pcm, listen_seconds, sample_rate, channels
            )
            text = (await stt.transcribe_async(pcm)).strip()
            if not text:
                continue

            # Wake-word gating: only act if the transcript starts with a wake word.
            # Strip leading "friday" / "jarvis" (and optional comma/colon) to get the command.
            lower = text.lower()
            matched_wake: str | None = None
            for wake in wake_lower:
                prefix = wake
                if lower.startswith(prefix):
                    matched_wake = wake
                    break
            if matched_wake is None:
                # Heard something but no wake word — ignore.
                continue

            # Strip wake word + separators ("friday,", "friday:", "friday what")
            command = text[len(matched_wake):].lstrip(",:;. -\t").strip()
            if not command:
                # Wake word only — alert and wait for the next utterance.
                print(f"(heard '{matched_wake}' — awaiting command)")
                await tts.speak_async("Yes?")
                continue

            print(f"You: {command}")

            # LLM via the assistant (chat history preserved)
            response = await assistant.handle_text_input(command, history=history)
            history.append({"role": "user", "content": command})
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
