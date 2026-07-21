"""
wakeword/detector.py – Wake Word Detector (openWakeWord)
=========================================================
Real implementation of the wake-word detector backed by openWakeWord
(https://github.comdscripka/openWakeWord).  Runs fully offline using
ONNX models; no API key required.

Built-in models (auto-downloaded on first run):
    - ``alexa``
    - ``hey_mycroft``
    - ``hey_jarvis``          ← default for JARVIS / FRIDAY
    - ``hey_rhasspy``
    - ``timer``
    - ``weather``

Custom models: drop a ``.onnx`` file trained via openWakeWord's training
pipeline (or any compatible ONNX wake-word model) and point
``WAKEWORD_MODEL_PATH`` at it.  The detector will load it by file path
and emit triggers using ``WAKEWORD_THRESHOLD``.

The detector continuously consumes 1280-sample int16 mono frames from a
:class:`~speech.microphone.Microphone` (openWakeWord's required frame
size at 16 kHz = 80 ms) and emits a single ``asyncio.Event`` per trigger.

Team: Speech Team
Phase: 2 (Implementation, openWakeWord backend)
"""

from __future__ import annotations

import asyncio
import contextlib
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


# Built-in openWakeWord model names that ship with the package.
# Anything else requires a custom .onnx file via WAKEWORD_MODEL_PATH.
BUILTIN_MODELS: frozenset[str] = frozenset({
    "alexa",
    "hey_mycroft",
    "hey_jarvis",
    "hey_rhasspy",
    "timer",
    "weather",
})

# openWakeWord's per-call frame size: 1280 int16 samples @ 16 kHz = 80 ms.
_FRAME_SAMPLES = 1280
_FRAME_BYTES = _FRAME_SAMPLES * 2  # int16 → 2 bytes


class WakeWordDetector:
    """Listens for a wake word from a microphone using openWakeWord."""

    def __init__(
        self,
        settings: Settings,
        event_bus: EventBus,
        microphone: Microphone,
    ) -> None:
        """Configure the detector.  The openWakeWord engine is built lazily.

        Args:
            settings: Application settings.  Uses ``wakeword_keyword`` for
                built-in names, ``wakeword_model_path`` for a custom .onnx,
                ``wakeword_threshold`` (0..1) for the trigger threshold, and
                ``wakeword_debounce_time`` to suppress duplicate triggers.
            event_bus: Shared event bus (currently unused; reserved for events).
            microphone: An openable :class:`Microphone` instance.
        """
        self._settings = settings
        self._event_bus = event_bus
        self._mic = microphone

        # Resolve the model identifier / path.
        keyword = (settings.wakeword_keyword or "").strip().lower()
        custom_path = (settings.wakeword_model_path or "").strip() or None

        if custom_path:
            self._keyword = custom_path  # the path is the user-facing label too
            self._model_arg = custom_path
            self._is_builtin = False
        elif keyword in BUILTIN_MODELS:
            self._keyword = keyword
            self._model_arg = keyword
            self._is_builtin = True
        else:
            raise WakeWordError(
                f"wakeword_keyword='{keyword}' is not a built-in openWakeWord "
                f"model.  Allowed: {sorted(BUILTIN_MODELS)}.  Or set "
                f"WAKEWORD_MODEL_PATH=<path/to/custom.onnx>."
            )

        self._threshold = max(0.0, min(1.0, settings.wakeword_threshold))
        self._debounce_seconds = max(0.0, settings.wakeword_debounce_time)

        self._model: object | None = None  # openwakeword.Model, lazily built
        self._prediction_key: str = ""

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
        self._build_model()  # raises WakeWordError on failure
        try:
            self._mic.open()
        except Exception as exc:
            raise WakeWordError(f"Could not open microphone for wake-word: {exc}") from exc

        self._thread = threading.Thread(
            target=self._run, name="openwakeword-wakeword", daemon=True
        )
        self._listening = True
        self._thread.start()
        logger.info(
            "Wake word detector started (model='{}', threshold={:.2f}, "
            "debounce={:.2f}s) using openWakeWord.",
            self._keyword,
            self._threshold,
            self._debounce_seconds,
        )

    def stop(self) -> None:
        """Stop the background listening thread and release model resources."""
        if not self._listening:
            return
        self._stop_flag.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._thread = None
        self._listening = False

        # openWakeWord's Model owns ONNX sessions; let GC reclaim them.
        self._model = None
        with contextlib.suppress(Exception):
            self._mic.close()
        logger.info("Wake word detector stopped.")

    # ── Async API ────────────────────────────────────────────────────────
    async def listen_loop(self) -> None:
        """Await each wake-word trigger forever (convenience wrapper)."""
        async for _ in self.trigger_events():
            pass

    async def wait_for_trigger(self) -> None:
        """Pause until the next wake-word detection (async-friendly)."""
        async for ev in self.trigger_events():
            _ = ev
            return

    async def trigger_events(self) -> AsyncIterator[None]:
        """Async generator yielding ``None`` once per wake-word hit."""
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
        """Return the active wake-word identifier (model name or .onnx path)."""
        return self._keyword

    # ── Internal: openWakeWord construction + worker thread ───────────────
    def _build_model(self) -> None:
        """Import and construct the openWakeWord Model (lazy import)."""
        if self._model is not None:
            return
        try:
            from openwakeword import Model
        except ImportError as exc:
            raise WakeWordError(
                "openwakeword is not installed. Run `pip install openwakeword onnxruntime`."
            ) from exc

        try:
            if self._is_builtin:
                # Loading all built-ins lets the score dict have a stable shape
                # and adds no extra inference cost (openWakeWord handles this).
                self._model = Model(inference_framework="onnx")
                # Canonical mapping: settings name -> internal model key.
                # openWakeWord split "timer" into multiple sub-models; we just
                # use the user's selected name verbatim if it exists.
                self._prediction_key = self._resolve_builtin_key(self._model)
            else:
                self._model = Model(
                    wakeword_model=[self._model_arg],
                    inference_framework="onnx",
                )
                # For custom models, the dict key = the file basename (sans ext).
                self._prediction_key = self._resolve_custom_key(self._model_arg)
        except Exception as exc:
            raise WakeWordError(f"Could not initialise openWakeWord: {exc}") from exc

    def _resolve_builtin_key(self, model: object) -> str:
        """Match the configured keyword to a model key in ``model.models``."""
        models = getattr(model, "models", None)
        if not models:
            raise WakeWordError("openWakeWord Model has no models loaded.")
        # Direct match.
        if self._keyword in models:
            return self._keyword
        # openWakeWord sometimes renames multi-subvoice models (e.g. "timer"
        # split into "1_minute_timer", etc.) → pick the longest-prefix match.
        candidates = [
            k for k in models
            if k.startswith(self._keyword) or self._keyword.startswith(k)
        ]
        if not candidates:
            raise WakeWordError(
                f"Built-in keyword '{self._keyword}' not found among loaded "
                f"models: {sorted(models)}"
            )
        # Prefer the shortest candidate (most general).
        return min(candidates, key=len)

    @staticmethod
    def _resolve_custom_key(path: str) -> str:
        """openWakeWord keys custom models by file basename without extension."""
        import os

        base = os.path.basename(path)
        stem, _ = os.path.splitext(base)
        return stem

    def _run(self) -> None:
        """Worker thread: read mic frames, score them, set trigger on hit."""
        import time

        iter_frames = self._mic.iter_frames()
        last_trigger_at = 0.0
        try:
            while not self._stop_flag.is_set():
                try:
                    pcm = next(iter_frames)
                except StopIteration:
                    break
                except Exception as exc:  # noqa: BLE001 - mic stream errors are non-fatal
                    logger.warning("Microphone read error in wake-word loop: {}", exc)
                    break
                if not pcm:
                    continue
                # openWakeWord needs exactly 1280 int16 samples per call.
                if len(pcm) < _FRAME_BYTES:
                    continue
                frame = pcm[:_FRAME_BYTES]

                try:
                    import numpy as np

                    x = np.frombuffer(frame, dtype=np.int16)
                    scores = self._model.predict(x)  # type: ignore[union-attr]
                except Exception as exc:  # noqa: BLE001 - per-frame errors shouldn't kill the thread
                    logger.warning("openWakeWord predict error: {}", exc)
                    continue

                score = scores.get(self._prediction_key, 0.0) if isinstance(scores, dict) else 0.0
                try:
                    score = float(score)
                except (TypeError, ValueError):
                    score = 0.0

                if score >= self._threshold:
                    now = time.perf_counter()
                    if (now - last_trigger_at) >= self._debounce_seconds:
                        logger.info(
                            "Wake word detected: '{}' (score={:.3f}, threshold={:.3f})",
                            self._keyword,
                            score,
                            self._threshold,
                        )
                        last_trigger_at = now
                        self._trigger_event.set()
        finally:
            self._listening = False
