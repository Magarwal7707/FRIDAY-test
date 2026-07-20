"""
speech/microphone.py – Microphone Abstraction
===============================================
A continuous-capture microphone built on top of ``sounddevice``.

The microphone owns a single ``InputStream`` and exposes both:

* :meth:`Microphone.read_frames` – blocking read returning ``int16`` PCM
  bytes for a fixed number of frames (used by the VAD recorder).

* :meth:`Microphone.iter_frames` – a generator yielding fixed-size ``int16``
  chunks suitable for feeding Porcupine while the wake-word loop blocks.

The stream is opened lazily on first use so importing the module is safe
even when no audio device is present (e.g. in CI / headless tests).

Team: Speech Team
Phase: 2 (Implementation)
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Iterator
from types import TracebackType
from typing import TYPE_CHECKING, Any

from utils.exceptions import MicrophoneError

if TYPE_CHECKING:
    from config.settings import Settings


# Porcupine's frame length is 512 samples at 16 kHz (32 ms).  We default our
# microphone frames to the same size so the wake-word loop can pass them
# straight to Porcupine without any extra buffering.
_DEFAULT_FRAME_LENGTH_FR = 512


class Microphone:
    """Abstraction over a sounddevice ``InputStream``.

    The microphone captures 16-bit little-endian mono PCM at the configured
    sample rate and exposes a thread-safe internal queue of fixed-size frames.
    """

    def __init__(self, settings: Settings, device_index: int | None = None) -> None:
        """Configure the microphone.  ``sounddevice`` itself is imported lazily.

        Args:
            settings: Application settings (sample_rate / channels / chunk size).
            device_index: Optional input device index; ``None`` uses the OS default.
        """
        self._settings = settings
        self._device_index = device_index
        self._sample_rate = settings.audio_sample_rate
        self._channels = settings.audio_channels
        self._frame_length = _DEFAULT_FRAME_LENGTH_FR
        self._chunk_bytes = self._frame_length * self._channels * 2  # int16 -> 2 bytes
        self._stream: Any = None  # sd.InputStream, lazily built
        self._queue: queue.Queue[bytes] = queue.Queue(maxsize=200)
        self._lock = threading.Lock()
        self._is_open = False

    # ── Context manager ────────────────────────────────────────────────────
    def __enter__(self) -> Microphone:
        self.open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    # ── Lifecycle ─────────────────────────────────────────────────────────
    def open(self) -> None:
        """Open the underlying input stream (lazy import to keep tests import-safe)."""
        if self._is_open:
            return
        import sounddevice as sd  # local import so module-import never fails on headless hosts

        try:
            self._stream = sd.InputStream(
                samplerate=self._sample_rate,
                channels=self._channels,
                dtype="int16",
                blocksize=self._frame_length,
                device=self._device_index,
                callback=self._callback,
            )
            self._stream.start()
        except Exception as exc:
            raise MicrophoneError(
                f"Failed to open microphone: {exc}. "
                "Check that an input device is available and the AUDIO_SAMPLE_RATE/CHANNELS match."
            ) from exc
        self._is_open = True

    def close(self) -> None:
        """Tear the input stream down and flush any queued frames."""
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:  # noqa: BLE001 - best-effort teardown
                pass
            self._stream = None
        # Drain the queue
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._is_open = False

    # ── Internal callback used by sounddevice ─────────────────────────────
    def _callback(self, indata: Any, frames: int, time_info: Any, status: Any) -> None:
        """sounddevice calls this from a high-priority audio thread.

        ``indata`` is a view into the buffer; copy it so the buffer can be
        reused by sounddevice after we return.  We drop the frame if the
        queue is full (best-effort real-time capture).
        """
        if not self._is_open:
            return
        try:
            self._queue.put_nowait(bytes(indata))
        except queue.Full:
            return

    # ── Read APIs ──────────────────────────────────────────────────────────
    def read_frames(self, num_frames: int) -> bytes:
        """Read exactly ``num_frames`` frames of int16 PCM, blocking until available.

        Returns raw bytes (``num_frames * channels * 2`` bytes long).
        """
        if not self._is_open:
            self.open()
        total_samples = num_frames * self._channels
        out = bytearray()
        # Each queued item is exactly ``self._frame_length`` frames.
        per_item_frames = self._frame_length
        per_item_samples = per_item_frames * self._channels
        per_item_bytes = per_item_samples * 2

        while len(out) < total_samples * 2:
            remaining_samples = total_samples - len(out) // 2
            chunk = self._queue.get()  # block
            if len(chunk) == per_item_bytes and remaining_samples >= per_item_samples:
                out.extend(chunk)
            else:
                # Slice to fit (handles edge cases when remaining < per_item_samples).
                needed_bytes = remaining_samples * 2
                out.extend(chunk[:needed_bytes])
        return bytes(out[: total_samples * 2])

    def iter_frames(self) -> Iterator[bytes]:
        """Yield fixed-size ``int16`` PCM chunks forever (until :meth:`close`).

        Each yielded chunk is exactly ``self._frame_length`` frames long
        (i.e. ``self._chunk_bytes`` bytes) – the shape Porcupine expects.
        """
        if not self._is_open:
            self.open()
        while self._is_open:
            chunk = self._queue.get()  # blocks until a frame arrives
            if chunk:
                yield chunk

    @property
    def frame_length(self) -> int:
        """Get the per-frame length in samples (matches Porcupine's 512 @ 16 kHz)."""
        return self._frame_length

    @property
    def sample_rate(self) -> int:
        """Get the configured sample rate (Hz)."""
        return self._sample_rate

    @property
    def channels(self) -> int:
        """Get the configured channel count."""
        return self._channels

    @property
    def is_open(self) -> bool:
        """``True`` when the underlying input stream is currently running."""
        return self._is_open

    @staticmethod
    def list_devices() -> list[dict[str, Any]]:
        """List available input devices via sounddevice."""
        import sounddevice as sd

        devices: list[dict[str, Any]] = []
        for idx, info in enumerate(sd.query_devices()):
            if info.get("max_input_channels", 0) > 0:
                devices.append({
                    "index": idx,
                    "name": info.get("name"),
                    "channels": info["max_input_channels"],
                    "default_sample_rate": info.get("default_samplerate"),
                })
        return devices
