"""
speech/audio_player.py – Audio File Playback
==============================================
Implements audio playback using sounddevice.

Team: Speech Team
Phase: 1 (Implementation)
"""

from __future__ import annotations

import io
import os
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd


def _wav_to_float_array(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    """Convert WAV bytes to normalized float32 mono audio and sample rate.
    Assumes 16-bit PCM WAV (most common)."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()  # bytes per sample
        framerate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
        # Convert bytes to numpy array
        if sample_width == 2:
            dtype = np.int16
        elif sample_width == 4:
            dtype = np.int32
        else:
            raise ValueError(f"Unsupported sample width: {sample_width}")
        audio = np.frombuffer(raw, dtype=dtype)
        if channels > 1:
            # Convert stereo to mono by averaging
            audio = audio.reshape(-1, channels).mean(axis=1)
        # Normalize to float32 [-1, 1]
        if np.issubdtype(dtype, np.integer):
            audio = audio.astype(np.float32) / np.iinfo(dtype).max
        else:
            audio = audio.astype(np.float32)
        return audio, framerate


class AudioPlayer:
    """
    Plays audio files or audio byte arrays using sounddevice.
    """

    def __init__(self, volume: float = 1.0, sample_rate: int | None = None) -> None:
        """
        Initialise AudioPlayer.

        Args:
            volume: Playback volume (0.0 to 1.0). Default 1.0.
            sample_rate: Optional output sample rate; if None, uses rate from audio.
        """
        self._volume = max(0.0, min(1.0, volume))
        self._sample_rate = sample_rate
        self._stream: sd.OutputStream | None = None

    def _ensure_stream(self, sample_rate: int) -> None:
        """Ensure an output stream is open with the given sample rate."""
        if self._stream is None or not self._stream.active:
            # Close previous stream if any
            self.close_stream()
            self._stream = sd.OutputStream(
                samplerate=sample_rate,
                channels=1,
                dtype="float32",
                blocksize=0,
            )
            self._stream.start()

    def close_stream(self) -> None:
        """Close the audio stream if open."""
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def play_file(self, path: str | Path) -> None:
        """Play audio file from path (expects .wav)."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Audio file not found: {path}")
        with open(path, "rb") as f:
            data = f.read()
        self.play_bytes(data)

    def play_bytes(self, audio_bytes: bytes, sample_rate: int | None = None) -> None:
        """Play raw audio bytes (expects WAV format)."""
        audio, sr = _wav_to_float_array(audio_bytes)
        if sample_rate is not None:
            # Resampling not implemented; ignore for now
            pass
        self._ensure_stream(sr if self._sample_rate is None else self._sample_rate)
        # Apply volume
        amplified = audio * self._volume
        # Clip to avoid overflow
        amplified = np.clip(amplified, -1.0, 1.0)
        # Write to stream
        if self._stream is not None:
            self._stream.write(amplified)
        else:
            # Fallback: use sd.play (blocking)
            sd.play(amplified, sr)
            sd.wait()

    async def play_file_async(self, path: str | Path) -> None:
        """Asynchronously play audio file."""
        # For simplicity, run in executor; but we can just call sync version
        self.play_file(path)

    async def play_bytes_async(self, audio_bytes: bytes, sample_rate: int | None = None) -> None:
        """Asynchronously play raw audio bytes."""
        self.play_bytes(audio_bytes, sample_rate)

    def stop(self) -> None:
        """Stop any active playback."""
        self.close_stream()

    @property
    def volume(self) -> float:
        """Get current volume."""
        return self._volume

    @volume.setter
    def volume(self, value: float) -> None:
        """Set current volume."""
        self._volume = max(0.0, min(1.0, value))

    def __del__(self) -> None:
        self.close_stream()
