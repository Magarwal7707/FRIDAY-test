"""
speech/audio_player.py – Audio File Playback
=============================================
Plays WAV byte arrays through a ``sounddevice.OutputStream``.  The
stream is created lazily on first call and is automatically rebuilt
whenever the incoming audio's sample rate changes (e.g. TTS at 22050 Hz).

Team: Speech Team
Phase: 1 (Implementation) → Phase 2 (cleanup)
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import os
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd

from utils.exceptions import SpeechError


def _wav_to_float_array(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    """Convert WAV bytes to normalized float32 mono audio and sample rate."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()  # bytes per sample
        framerate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
        if sample_width == 2:
            dtype = np.int16
        elif sample_width == 4:
            dtype = np.int32
        elif sample_width == 1:
            dtype = np.uint8
        else:
            raise SpeechError(f"Unsupported sample width: {sample_width}")
        audio = np.frombuffer(raw, dtype=dtype)
        if channels > 1:
            # Convert multi-channel to mono by averaging
            audio = audio.reshape(-1, channels).mean(axis=1)
        # Normalize to float32 [-1, 1]
        if np.issubdtype(dtype, np.integer):
            audio = audio.astype(np.float32) / np.iinfo(dtype).max
        else:
            # uint8 → 0..255 → [-1, 1)
            audio = (audio.astype(np.float32) - 128.0) / 128.0
        return audio, framerate


class AudioPlayer:
    """Plays audio files or audio byte arrays using sounddevice."""

    def __init__(self, volume: float = 1.0, sample_rate: int | None = None) -> None:
        """Initialise AudioPlayer.

        Args:
            volume: Playback volume (0.0 – 1.0). Default 1.0.
            sample_rate: Optional fixed output sample rate.  If ``None``
                (default), the stream follows each audio buffer's rate.
        """
        self._volume = max(0.0, min(1.0, volume))
        self._fixed_sample_rate = sample_rate
        self._stream: sd.OutputStream | None = None
        self._stream_sample_rate: int | None = None  # rate of the currently-open stream

    # ── Stream lifecycle ─────────────────────────────────────────────────
    def _ensure_stream(self, sample_rate: int) -> None:
        """Ensure an output stream is open with the given sample rate."""
        rate_mismatch = self._stream_sample_rate != sample_rate
        if self._stream is not None and rate_mismatch:
            self.close_stream()
        if self._stream is None or not self._stream.active:
            self.close_stream()
            try:
                self._stream = sd.OutputStream(
                    samplerate=sample_rate,
                    channels=1,
                    dtype="float32",
                    blocksize=0,
                )
                self._stream.start()
                self._stream_sample_rate = sample_rate
            except Exception as exc:
                raise SpeechError(f"Could not open audio output stream: {exc}") from exc

    def close_stream(self) -> None:
        """Close the audio stream if open."""
        if self._stream is not None:
            with contextlib.suppress(Exception):
                self._stream.stop()
                self._stream.close()
            self._stream = None
            self._stream_sample_rate = None

    # ── Playback API ─────────────────────────────────────────────────────
    def play_file(self, path: str | Path) -> None:
        """Play audio file from path (expects .wav)."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Audio file not found: {path}")
        with open(path, "rb") as f:
            data = f.read()
        self.play_bytes(data)

    def play_bytes(self, audio_bytes: bytes, sample_rate: int | None = None) -> None:
        """Play raw audio bytes (expects WAV format).

        ``sample_rate`` is honoured when the player was constructed with
        a fixed output rate; otherwise the stream adapts to the WAV's
        embedded framerate.
        """
        if not audio_bytes:
            return
        audio, sr = _wav_to_float_array(audio_bytes)
        target_rate = self._fixed_sample_rate or sample_rate or sr
        self._ensure_stream(target_rate)
        amplified = np.clip(audio * self._volume, -1.0, 1.0)
        if self._stream is not None:
            self._stream.write(amplified)
        else:  # fallback path for headless environments
            sd.play(amplified, target_rate)
            sd.wait()

    async def play_file_async(self, path: str | Path) -> None:
        """Asynchronously play audio file (runs sync playback in an executor)."""
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self.play_file, path)

    async def play_bytes_async(self, audio_bytes: bytes, sample_rate: int | None = None) -> None:
        """Asynchronously play raw audio bytes (runs sync playback in an executor)."""
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self.play_bytes, audio_bytes, sample_rate)

    def stop(self) -> None:
        """Stop any active playback."""
        self.close_stream()

    @property
    def volume(self) -> float:
        """Get current volume."""
        return self._volume

    @volume.setter
    def volume(self, value: float) -> None:
        """Set current volume (0.0 – 1.0)."""
        self._volume = max(0.0, min(1.0, value))

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close_stream()
