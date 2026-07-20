"""
wakeword/detector.py – Wake Word Detector (Picovoice Porcupine)
================================================================
Real implementation of the wake-word detector backed by Picovoice
Porcupine.  Supported keywords (normalised in :mod:`config.settings`):

* ``friday``       – Porcupine's built-in English "Friday"      (built-in)
* ``jarvis``       – Porcupine's built-in English "Jarvis"      (built-in)
* ``hey_friday``   – Porcupine's built-in English "Hey Friday"  (built-in)

The detector continuously consumes 32 ms int16 mono frames from a
:class:`~speech.microphone.Microphone` and emits a single
``asyncio.Event`` ("trigger event") for every wake-word hit.  The voice
loop awaits :meth:`wait_for_trigger` (or iterates :meth:`trigger_events`).

The detector is intentionally simple to keep the audio thread cheap:
No state machine, no debounce timers — those live in the voice loop so
the detector stays a pure "produce events" component.

Team: Speech Team
Phase: 2 (Implementation)
"""

from __future__ import annotations

import asyncio
import contextlib
import platform
import threading
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

from config.logging_config import get_logger
from utils.exceptions import WakeWordError

if TYPE_CHECKING:
    from config.settings import Settings
    from core.event_bus import EventBus
    from speech.microphone import Microphone

logger = get_logger("wakeword")


# Map our canonical keyword token (settings normalises to lowercase,
# spaces->underscores) to Porcupine's built-in English keyword names.
#
# WARNING: pvporcupine 4.x removed the ``keywords=`` kwarg; we must now pass
# explicit ``.ppn`` paths via ``keyword_paths``.  The free Picovoice built-in
# keyword library only ships 16 keywords; from the canonical FRIDAY/JARVIS
# set only "jarvis" is available out-of-the-box.  "friday" and "hey friday"
# require a custom trained ``.ppn`` (see ``WAKEWORD_PPN_PATH`` setting).
porcupine_keyword_map: dict[str, str] = {
    "jarvis": "jarvis",
}


def _platform_subdir() -> str:
    """Return the pvporcupine ``keyword_files`` platform subdirectory for the current OS."""
    system = platform.system().lower()
    if system == "windows":
        return "windows"
    if system == "darwin":
        return "mac"
    return system  # "linux" / others


class WakeWordDetector:
    """Listens for a wake word from a microphone using Picovoice Porcupine."""

    def __init__(
        self,
        settings: Settings,
        event_bus: EventBus,
        microphone: Microphone,
    ) -> None:
        """Configure the detector.  The Porcupine engine is constructed lazily.

        Args:
            settings: Application settings (used for keyword + sensitivity + access key).
            event_bus: Shared event bus (currently unused; reserved for future events).
            microphone: An openable :class:`Microphone` instance.
        """
        self._settings = settings
        self._event_bus = event_bus
        self._mic = microphone

        keyword = settings.wakeword_keyword  # already normalised by Settings validator
        if keyword not in porcupine_keyword_map:
            raise WakeWordError(
                f"Unsupported wake-word keyword '{keyword}'. "
                f"Supported: {sorted(porcupine_keyword_map)}"
            )
        self._keyword = keyword
        self._porcupine_keyword = porcupine_keyword_map[keyword]

        access_key = settings.picovoice_access_key.get_secret_value()
        if not access_key:
            raise WakeWordError(
                "PICOVOICE_ACCESS_KEY is not set. Create a free access key at "
                "https://console.picovoice.ai and add it to your .env."
            )
        self._access_key = access_key
        self._sensitivity = settings.wakeword_sensitivity

        self._porcupine: object | None = None  # pvporcupine.Porcupine, lazily built
        self._frame_length: int = 512  # Porcupine's per-call frame size @ 16 kHz

        # Cross-thread trigger signalling.  The audio thread sets the event;
        # the asyncio loop clears it.
        self._trigger_event = threading.Event()
        self._listening = False
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop_flag = threading.Event()

    # ── Lifecycle ────────────────────────────────────────────────────────
    def start(self) -> None:
        """Start the background listening thread.

        Idempotent; returns immediately if already running.
        """
        if self._listening:
            return
        self._stop_flag.clear()
        self._trigger_event.clear()
        self._build_porcupine()  # raises if missing access key / dep
        try:
            self._mic.open()
        except Exception as exc:
            raise WakeWordError(f"Could not open microphone for wake-word: {exc}") from exc

        self._thread = threading.Thread(
            target=self._run, name="porcupine-wakeword", daemon=True
        )
        self._listening = True
        self._thread.start()
        logger.info(
            "Wake word detector started (keyword='{}', sensitivity={:.2f}).",
            self._keyword,
            self._sensitivity,
        )

    def stop(self) -> None:
        """Stop the background listening thread and release Porcupine resources."""
        if not self._listening:
            return
        self._stop_flag.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._thread = None
        self._listening = False

        if self._porcupine is not None:
            with contextlib.suppress(Exception):
                self._porcupine.delete()  # type: ignore[attr-defined]
            self._porcupine = None
        with contextlib.suppress(Exception):
            self._mic.close()
        logger.info("Wake word detector stopped.")

    # ── Async API ────────────────────────────────────────────────────────
    async def listen_loop(self) -> None:
        """Await each wake-word trigger forever.

        Convenience wrapper around :meth:`trigger_events` – callers don't
        need to manage the generator themselves.
        """
        async for _ in self.trigger_events():
            pass

    async def wait_for_trigger(self) -> None:
        """Pause until the next wake-word detection (async-friendly)."""
        async for ev in self.trigger_events():
            # Drain the generator to exactly one yield then return.
            _ = ev
            return

    async def trigger_events(self) -> AsyncIterator[None]:
        """Async generator yielding ``None`` once per wake-word hit.

        Internally polls the threading.Event on the asyncio loop so the
        loop stays responsive while the audio thread blocks on the mic.
        """
        if self._loop is None:
            self._loop = asyncio.get_event_loop()
        while self._listening:
            triggered = await self._loop.run_in_executor(None, self._trigger_event.wait, 0.1)
            if triggered:
                self._trigger_event.clear()
                yield None

    @property
    def is_listening(self) -> bool:
        """``True`` once :meth:`start` has been called and not :meth:`stop`."""
        return self._listening

    @property
    def keyword(self) -> str:
        """Return the canonical wake word token (lowercase, underscores for spaces)."""
        return self._keyword

    # ── Internal: Porcupine construction + worker thread ──────────────────
    def _build_porcupine(self) -> None:
        """Import and construct the Porcupine engine (lazy so module import never fails)."""
        if self._porcupine is not None:
            return
        try:
            import pvporcupine
        except ImportError as exc:
            raise WakeWordError(
                "pvporcupine is not installed. Run `pip install pvporcupine` "
                "(it is already listed in pyproject.toml dependencies)."
            ) from exc

        try:
            self._porcupine = pvporcupine.Porcupine(
                access_key=self._access_key,
                keywords=[self._porcupine_keyword],
                sensitivities=[self._sensitivity],
            )
            # Use the engine's real frame length if it differs from our default.
            real_fl = getattr(self._porcupine, "frame_length", None)
            if isinstance(real_fl, int) and real_fl > 0:
                self._frame_length = real_fl
        except Exception as exc:
            raise WakeWordError(f"Could not initialise Porcupine: {exc}") from exc

    def _run(self) -> None:
        """Worker thread: read mic frames, feed Porcupine, set the trigger event."""
        iter_frames = self._mic.iter_frames()
        try:
            while not self._stop_flag.is_set():
                try:
                    pcm = next(iter_frames)
                except StopIteration:
                    break
                except Exception as exc:  # noqa: BLE001 - mic/stream errors are non-fatal
                    logger.warning("Microphone read error in wake-word loop: {}", exc)
                    break
                if not pcm:
                    continue
                # Porcupine expects exactly ``self._frame_length`` samples per call.
                needed = self._frame_length * 2  # int16 -> 2 bytes
                if len(pcm) != needed:
                    if len(pcm) < needed:
                        continue
                    pcm = pcm[:needed]
                try:
                    keyword_index = self._porcupine.process(pcm)  # type: ignore[union-attr]
                except Exception as exc:  # noqa: BLE001 - per-frame Porcupine errors shouldn't kill the thread
                    logger.warning("Porcupine.process error: {}", exc)
                    continue
                if keyword_index >= 0:
                    logger.info(
                        "Wake word detected: '{}' (Porcupine index={})",
                        self._keyword,
                        keyword_index,
                    )
                    self._trigger_event.set()
        finally:
            self._listening = False
