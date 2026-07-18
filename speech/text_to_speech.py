"""
speech/text_to_speech.py – Text-to-Speech (TTS) Service
========================================================
Implements text-to-speech synthesis using Chatterbox Multilingual TTS
(open-source model by Resemble AI; supports 23+ languages).

Team: Speech Team
Phase: 1 (Implementation)
"""

from __future__ import annotations

import asyncio
import io
import wave
from typing import Any

from config.settings import Settings
from speech.audio_player import AudioPlayer


def _tensor_to_wav_bytes(wav: Any, sample_rate: int) -> bytes:
    """Convert a torch/numpy mono audio tensor to 16-bit PCM WAV bytes."""
    import numpy as np

    # Accept torch.Tensor or numpy array
    if hasattr(wav, "detach"):
        wav = wav.detach().cpu().numpy()
    arr = np.asarray(wav, dtype=np.float32)
    # Flatten / take mono channel if needed
    if arr.ndim == 2:
        # (C, T) -> mono via mean
        arr = arr.mean(axis=0)
    arr = arr.reshape(-1)
    # Clip and convert to 16-bit PCM
    clipped = np.clip(arr, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buffer.getvalue()


def _resolve_device(device_hint: str) -> str:
    """Resolve an 'auto' device hint to 'cuda' or 'cpu'."""
    if device_hint != "auto":
        return device_hint
    try:
        import torch  # type: ignore

        return "cuda" if torch.cuda.is_available() else "cpu"
    except (ImportError, OSError):
        return "cpu"


class TextToSpeech:
    """
    Synthesises speech from text strings using Chatterbox Multilingual TTS.
    """

    def __init__(self, settings: Settings) -> None:
        """
        Initialise TTS. The Chatterbox model is loaded lazily on first synthesis.

        Args:
            settings: Application settings containing language, device, and voice hints.
        """
        self._settings = settings
        self._language_id = settings.chatterbox_language
        self._device_hint = settings.chatterbox_device
        self._voice_ref_path = settings.chatterbox_voice_ref_path or None
        self._exaggeration = settings.chatterbox_exaggeration
        self._cfg_weight = settings.chatterbox_cfg_weight
        self._voice_rate = settings.tts_voice_rate
        self._voice_volume = settings.tts_voice_volume
        self._model: Any = None  # ChatterboxMultilingualTTS, loaded lazily
        self._sample_rate: int = 24000
        self._player = AudioPlayer(volume=settings.tts_voice_volume)

    def _load_model(self) -> Any:
        """Lazily load the Chatterbox Multilingual TTS model."""
        if self._model is not None:
            return self._model
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS

        device = _resolve_device(self._device_hint)
        self._model = ChatterboxMultilingualTTS.from_pretrained(device=device)
        self._sample_rate = getattr(self._model, "sr", 24000)
        return self._model

    def synth_sync(self, text: str) -> bytes:
        """Synthesise text to WAV bytes (internal blocking helper)."""
        model = self._load_model()
        kwargs: dict[str, Any] = {"language_id": self._language_id}
        if self._voice_ref_path:
            kwargs["audio_prompt_path"] = self._voice_ref_path
        gen_fn = getattr(model, "generate", None)
        co_varnames = getattr(getattr(gen_fn, "__code__", None), "co_varnames", ())
        if "exaggeration" in co_varnames:
            kwargs["exaggeration"] = self._exaggeration
            kwargs["cfg_weight"] = self._cfg_weight
        wav = model.generate(text, **kwargs)
        return _tensor_to_wav_bytes(wav, self._sample_rate)

    def synthesise_to_bytes(self, text: str) -> bytes:
        """
        Synthesise text to WAV audio bytes (16-bit PCM).
        """
        loop = asyncio.get_event_loop()
        return loop.run_until_complete(self.synthesise_to_bytes_async(text))

    async def synthesise_to_bytes_async(self, text: str) -> bytes:
        """
        Asynchronously synthesise text to WAV audio bytes.

        Runs the blocking model.generate in a worker thread.
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.synth_sync, text)

    def speak(self, text: str) -> None:
        """
        Synthesise text and play the audio through the default output (blocking).
        """
        audio_bytes = self.synthesise_to_bytes(text)
        self._player.play_bytes(audio_bytes)

    async def speak_async(self, text: str) -> None:
        """
        Asynchronously synthesise text and play the audio.
        """
        audio_bytes = await self.synthesise_to_bytes_async(text)
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._player.play_bytes, audio_bytes)

    def set_rate(self, rate: int) -> None:
        """
        Set speech rate (words per minute target; Chatterbox has no direct speed param,
        so we approximate by scaling the generated audio duration in the player).
        """
        self._voice_rate = rate
        # NOTE: Chatterbox does not expose a speed parameter; rate is applied at playback
        # via the AudioPlayer when supported.

    def set_volume(self, volume: float) -> None:
        """Set speech volume (0.0 – 1.0)."""
        self._voice_volume = max(0.0, min(1.0, volume))
        self._player.volume = self._voice_volume

    @property
    def engine_name(self) -> str:
        """Get the name of the TTS engine."""
        return (
            f"chatterbox:multilingual lang={self._language_id} "
            f"device={self._device_hint}"
        )
