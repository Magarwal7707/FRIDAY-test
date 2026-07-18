"""
speech/speech_to_text.py – Speech-to-Text (STT) Service
========================================================
Implements speech-to-text transcription using Whisper Large v3
via the faster-whisper (CTranslate2) backend.

Team: Speech Team
Phase: 1 (Implementation)
"""

from __future__ import annotations

import asyncio
import io
import wave
from typing import Any

import numpy as np

from config.settings import Settings


def _pcm_to_float32(pcm: bytes, channels: int = 1) -> np.ndarray:
    """Convert raw 16-bit little-endian PCM bytes to a mono float32 numpy array."""
    audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio


def _wav_to_float32(wav_bytes: bytes) -> np.ndarray:
    """Decode WAV bytes (16-bit PCM) to a mono float32 numpy array."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        if sample_width != 2:
            raise ValueError(f"Only 16-bit PCM WAV is supported, got sample width {sample_width}")
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    return _pcm_to_float32(raw, channels)


class SpeechToText:
    """
    Transcribes audio bytes to text using Whisper Large v3 (faster-whisper).

    Accepts either raw 16-bit little-endian PCM bytes or WAV-encoded bytes.
    """

    def __init__(self, settings: Settings) -> None:
        """
        Initialise STT. Lazily loads the Whisper model on first use.

        Args:
            settings: Application settings containing the model id and device/compute hints.
        """
        self._settings = settings
        self._model_name = settings.whisper_model
        self._device = settings.whisper_device
        self._compute_type = settings.whisper_compute_type
        self._language = settings.whisper_language
        self._channels = settings.audio_channels
        self._model: Any = None  # faster_whisper.WhisperModel, loaded lazily

    def _load_model(self) -> Any:
        """Lazily load the faster-whisper model."""
        if self._model is not None:
            return self._model
        from faster_whisper import WhisperModel

        device = self._device
        compute_type = self._compute_type
        if device == "auto":
            device = "cuda" if _cuda_available() else "cpu"
        if compute_type == "auto":
            compute_type = "float16" if device == "cuda" else "int8"
        self._model = WhisperModel(self._model_name, device=device, compute_type=compute_type)
        return self._model

    def _normalise(self, audio_bytes: bytes) -> np.ndarray:
        """Normalise incoming audio bytes to a mono float32 numpy array."""
        if audio_bytes.startswith(b"RIF"):
            # WAV container
            return _wav_to_float32(audio_bytes)
        return _pcm_to_float32(audio_bytes, self._channels)

    def transcribe(self, audio_bytes: bytes) -> str:
        """
        Transcribe audio bytes to text (synchronous).

        Args:
            audio_bytes: Raw 16-bit little-endian PCM bytes (mono) or WAV bytes.

        Returns:
            The transcribed text.
        """
        audio = self._normalise(audio_bytes)
        model = self._load_model()
        language = self._language if self._language != "auto" else None
        segments, _info = model.transcribe(audio, language=language, beam_size=5)
        return "".join(segment.text for segment in segments).strip()

    async def transcribe_async(self, audio_bytes: bytes) -> str:
        """
        Asynchronously transcribe audio bytes to text.

        Runs the blocking model inference in a worker thread so the event loop stays free.
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.transcribe, audio_bytes)

    @property
    def engine_name(self) -> str:
        """Get the name of the STT engine."""
        return f"whisper:{self._model_name}"


def _cuda_available() -> bool:
    """Best-effort check for CUDA availability (used to pick device/compute_type)."""
    try:
        import torch  # type: ignore

        return bool(torch.cuda.is_available())
    except (ImportError, OSError):
        return False
