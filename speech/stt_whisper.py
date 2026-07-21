"""
speech/stt_whisper.py – Whisper STT Engine (local, free, auto-language)
========================================================================
Implementation of the speech-to-text interface backed by faster-whisper
(CTranslate2-powered OpenAI Whisper, runs fully offline, no API key).

Auto-language detection
-----------------------
When ``Settings.whisper_auto_language`` is True (default), each
utterance is transcribed with Whisper's built-in language detection.
The detected ISO 639-1 code is exposed via :attr:`detected_language` so
the orchestrator can forward it to the TTS engine (Kokoro) to reply in
the same language the user spoke.

Performance notes
-----------------
- Model sizes: ``tiny`` (~40MB) up to ``large-v3`` (~3GB).
  ``base`` (~145MB) is a good default for real-time voice assistant use.
- CPU runtime uses ``int8`` quantisation by default — fast enough on a
  modern laptop for interactive use (200-400 ms for short utterances).
- GPU runtime: set ``WHISPER_DEVICE=cuda`` and ``WHISPER_COMPUTE_TYPE=float16``.

Team: Speech Team
Phase: 3 (Implementation, Whisper backend)
"""

from __future__ import annotations

import io
import wave
from typing import Any

from config.logging_config import get_logger
from config.settings import Settings
from utils.exceptions import STTError

logger = get_logger("stt.whisper")


def _to_raw_pcm(audio_bytes: bytes) -> tuple[bytes, int]:
    """Return (raw 16-bit LE PCM mono, sample_rate) from PCM or WAV bytes."""
    if audio_bytes.startswith(b"RIFF"):
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            sample_rate = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
        return raw, sample_rate
    return audio_bytes, 16000


def _pcm_to_float32(raw: bytes) -> Any:
    """Convert 16-bit LE PCM bytes to a float32 numpy array normalised to [-1, 1]."""
    import numpy as np

    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


class WhisperSTT:
    """Speech-to-text engine backed by faster-whisper."""

    def __init__(self, settings: Settings) -> None:
        """Initialise Whisper STT.

        Args:
            settings: Application settings.  Uses ``whisper_model``,
                ``whisper_device``, ``whisper_compute_type``,
                ``whisper_auto_language`` and ``whisper_fallback_language``.
        """
        self._settings = settings
        self._model_name = settings.whisper_model or "base"
        self._device = settings.whisper_device or None  # None = auto
        self._compute_type = settings.whisper_compute_type or "int8"
        self._auto_language = bool(settings.whisper_auto_language)
        self._fallback_language = (settings.whisper_fallback_language or "en").lower()

        # Lazy-loaded model.
        self._model: Any = None  # faster_whisper.WhisperModel

        # Latest detected language (read by the orchestrator).
        self._detected_language: str = self._fallback_language
        self._detected_language_prob: float = 0.0

    # ── Public API ───────────────────────────────────────────────────────
    def transcribe(self, audio_bytes: bytes) -> str:
        """Transcribe audio bytes to text (blocking).

        Args:
            audio_bytes: Raw 16-bit LE PCM bytes (mono) or WAV bytes.

        Returns:
            The transcribed text (plain string).
        """
        if not audio_bytes:
            return ""

        raw, sr = _to_raw_pcm(audio_bytes)
        if not raw:
            return ""
        audio_f32 = _pcm_to_float32(raw)

        model = self._load_model()

        language_arg: str | None = None if self._auto_language else self._fallback_language

        try:
            segments_iter, info = model.transcribe(
                audio_f32,
                language=language_arg,
                beam_size=1,
                vad_filter=True,
                without_timestamps=True,
            )
        except Exception as exc:
            raise STTError(f"Whisper transcribe failed: {exc}") from exc

        detected = (info.language or "").lower() or self._fallback_language
        prob = float(getattr(info, "language_probability", 0.0) or 0.0)
        if self._auto_language and prob < 0.40:
            detected = self._fallback_language
        self._detected_language = detected
        self._detected_language_prob = prob

        texts: list[str] = []
        for segment in segments_iter:
            seg_text = (segment.text or "").strip()
            if seg_text:
                texts.append(seg_text)
        transcript = " ".join(texts).strip()

        logger.debug(
            "Whisper transcribed: lang={} (p={:.2f}) text={!r}",
            self._detected_language, self._detected_language_prob, transcript,
        )
        return transcript

    async def transcribe_async(self, audio_bytes: bytes) -> str:
        """Asynchronously transcribe audio bytes.

        Runs the blocking transcription in a worker thread.
        """
        import asyncio

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.transcribe, audio_bytes)

    # ── Detected-language accessor (used by orchestrator) ─────────────────
    @property
    def detected_language(self) -> str:
        """ISO 639-1 code from the most recent transcription (e.g. 'en', 'hi')."""
        return self._detected_language

    @property
    def detected_language_probability(self) -> float:
        """Detection confidence in [0, 1]."""
        return self._detected_language_prob

    def reset_detected_language(self) -> None:
        """Clear the last detected language back to the configured fallback."""
        self._detected_language = self._fallback_language
        self._detected_language_prob = 0.0

    @property
    def engine_name(self) -> str:
        return f"whisper model={self._model_name} device={self._device or 'auto'}"

    # ── Internals ────────────────────────────────────────────────────────
    def _load_model(self) -> Any:
        """Lazily build the faster-whisper model (heavy — keep it singleton)."""
        if self._model is not None:
            return self._model

        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise STTError(
                "faster-whisper is not installed. Run `pip install faster-whisper`."
            ) from exc

        device = self._device
        if not device:
            try:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device = "cpu"

        try:
            logger.info(
                "Loading Whisper model {!r} on device={!r} compute_type={!r} ...",
                self._model_name, device, self._compute_type,
            )
            self._model = WhisperModel(
                model_size_or_path=self._model_name,
                device=device,
                compute_type=self._compute_type,
            )
        except Exception as exc:
            raise STTError(f"Could not load Whisper model: {exc}") from exc

        logger.info("Whisper model loaded.")
        return self._model
