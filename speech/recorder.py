"""
speech/recorder.py – Audio Recorder with VAD
=============================================
Records until a configurable silence window has elapsed (end-of-speech
detection) or until a hard ceiling is reached.  Uses Google's
``webrtc-vad`` when available; otherwise degrades to an energy-based
fallback so the assistant still works in environments where the native
package cannot be installed.

Team: Speech Team
Phase: 2 (Implementation)
"""

from __future__ import annotations

import asyncio
import struct
import time
from typing import TYPE_CHECKING

from utils.exceptions import SpeechError

if TYPE_CHECKING:
    from config.settings import Settings
    from speech.microphone import Microphone


class Recorder:
    """Captures an utterance using voice-activity detection.

    Threaded recording runs in an executor so the asyncio loop stays free.
    Output is raw 16-bit little-endian mono PCM bytes.
    """

    # Each VAD frame must be 10, 20, or 30 ms long.  We use 30 ms by default
    # (best compatibility with webrtc-vad).
    _VAD_FRAME_MS = 30

    def __init__(self, microphone: Microphone, settings: Settings) -> None:
        self._mic = microphone
        self._settings = settings
        self._sample_rate = settings.audio_sample_rate

        # The mic's frame length is 512 samples @ 16 kHz = 32 ms.  webrtc-vad
        # requires exactly 10/20/30 ms frames, so we accumulate mic frames
        # into a buffer then slice into 30 ms chunks (480 samples at 16 kHz).
        self._vad_frame_samples = int(self._sample_rate * self._VAD_FRAME_MS / 1000)
        self._vad_frame_bytes = self._vad_frame_samples * 2  # int16, mono

        self._max_seconds = settings.vad_max_utterance_seconds
        self._silence_seconds = settings.vad_silence_seconds
        self._min_seconds = settings.vad_min_utterance_seconds
        self._aggressiveness = settings.vad_aggressiveness
        self._vad: object | None = None  # webrtcvad.Vad, lazily built

    # ── VAD backend ──────────────────────────────────────────────────────
    def _load_vad(self) -> object | None:
        """Try to build a webrtcvad.Vad.  Returns ``None`` on import failure."""
        if self._vad is not None:
            return self._vad
        try:
            import webrtcvad

            self._vad = webrtcvad.Vad(self._aggressiveness)
        except Exception:  # noqa: BLE001 - fall back to energy-based VAD
            self._vad = None  # fall back to energy-based VAD
        return self._vad

    def _is_speech(self, frame: bytes) -> bool:
        """Return True if the given 30 ms int16 PCM frame contains speech."""
        if len(frame) != self._vad_frame_bytes:
            return False
        vad = self._load_vad()
        if vad is not None:
            try:
                return bool(vad.is_speech(frame, self._sample_rate))
            except Exception:
                vad = None  # corrupt state — fall back below
        if vad is None:
            # Energy fallback: simple RMS threshold.  16-bit PCM: max value ~32767.
            # Threshold ~= 350 RMS (quiet room noise sits well below this).
            count = len(frame) // 2
            if count == 0:
                return False
            samples = struct.unpack(f"<{count}h", frame[: count * 2])
            sq_sum = sum(s * s for s in samples)
            rms = (sq_sum / count) ** 0.5
            return rms > 350
        return False

    # ── Recording loop ───────────────────────────────────────────────────
    def record(self) -> bytes:
        """Record an utterance, blocking until end-of-speech or max-seconds.

        Returns raw int16 LE PCM bytes.  May be empty if no speech was
        detected within a short grace period (caller should treat empty
        output as "no speech").
        """
        # Frame consumption must be exactly 30 ms for VAD.  Pull mic frames
        # (32 ms each) into a rolling buffer and slice into 30 ms pieces.
        buffer = bytearray()
        pcm_out = bytearray()
        start = time.perf_counter()
        silence_frames_required = max(1, int(self._silence_seconds * 1000 / self._VAD_FRAME_MS))
        min_frames_required = max(1, int(self._min_seconds * 1000 / self._VAD_FRAME_MS))
        speech_started = False
        silence_count = 0

        try:
            self._mic.open()
            iter_frames = self._mic.iter_frames()
            while True:
                elapsed = time.perf_counter() - start
                if elapsed >= self._max_seconds:
                    break
                try:
                    chunk = next(iter_frames)
                except StopIteration:
                    break
                buffer.extend(chunk)

                # Slice buffer into 30 ms VAD frames.
                while len(buffer) >= self._vad_frame_bytes:
                    frame = bytes(buffer[: self._vad_frame_bytes])
                    del buffer[: self._vad_frame_bytes]
                    is_speech = self._is_speech(frame)
                    pcm_out.extend(frame)

                    if is_speech:
                        speech_started = True
                        silence_count = 0
                    elif speech_started:
                        silence_count += 1
                        if silence_count >= silence_frames_required:
                            return self._finalise(pcm_out, min_frames_required)
        finally:
            pass

        return self._finalise(pcm_out, min_frames_required)

    def _finalise(self, pcm: bytearray, min_frames_required: int) -> bytes:
        min_bytes = min_frames_required * self._vad_frame_bytes
        if len(pcm) < min_bytes:
            # Too short: considered a nuisance / button press / cough.  Drop it.
            return b""
        return bytes(pcm)

    async def record_async(self) -> bytes:
        """Asynchronously record by running :meth:`record` in an executor."""
        loop = asyncio.get_event_loop()
        try:
            return await loop.run_in_executor(None, self.record)
        except Exception as exc:
            raise SpeechError(f"Recording failed: {exc}") from exc

    @property
    def is_speech_available(self) -> bool:
        """``True`` when webrtc-vad is installed and initialised successfully."""
        self._load_vad()
        return self._vad is not None
