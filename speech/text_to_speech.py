"""
speech/text_to_speech.py – Text-to-Speech (TTS) Service
========================================================
Implements text-to-speech synthesis using NVIDIA Riva's hosted TTS endpoint
(gRPC at grpc.nvcf.nvidia.com:443) via the nvidia-riva-client SDK. The hosted
Riva model behind this endpoint is Chatterbox-Multilingual.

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


def _pcm_to_wav_bytes(
    pcm: bytes,
    sample_rate: int,
    channels: int = 1,
    sample_width: int = 2,
) -> bytes:
    """Wrap raw 16-bit little-endian PCM bytes into a WAV container."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buffer.getvalue()


class TextToSpeech:
    """
    Synthesises speech from text strings using NVIDIA Riva hosted TTS.
    """

    def __init__(self, settings: Settings) -> None:
        """
        Initialise TTS. The Riva client is created eagerly; the heavy model
        inference happens server-side so there is no local model download.

        Args:
            settings: Application settings containing Riva connection + voice params.
        """
        self._settings = settings
        self._player = AudioPlayer(volume=settings.tts_voice_volume)
        self._service: Any = None  # riva.client.SpeechSynthesisService, lazily built
        self._api_key = settings.riva_api_key.get_secret_value()
        self._tts_function_id = settings.riva_tts_function_id
        self._voice = settings.riva_tts_voice
        self._language_code = settings.riva_tts_language_code
        self._sample_rate = settings.riva_tts_sample_rate_hz
        self._exaggeration = settings.riva_tts_exaggeration
        self._voice_ref_path = settings.riva_tts_voice_ref_path or None
        self._voice_volume = settings.tts_voice_volume
        self._voice_rate = settings.tts_voice_rate

    def _load_service(self) -> Any:
        """Lazily build the Riva SpeechSynthesisService."""
        if self._service is not None:
            return self._service
        import riva.client

        if not self._api_key:
            raise RuntimeError(
                "Riva TTS requires RIVA_API_KEY to be set in the environment."
            )
        metadata = [
            ["function-id", self._tts_function_id],
            ["authorization", f"Bearer {self._api_key}"],
        ]
        auth = riva.client.Auth(
            use_ssl=self._settings.riva_use_ssl,
            uri=self._settings.riva_server,
            metadata_args=metadata,
        )
        self._service = riva.client.SpeechSynthesisService(auth)
        return self._service

    def synth_sync(self, text: str) -> bytes:
        """Synthesise text to WAV bytes via the Riva hosted endpoint (blocking)."""
        import riva.client.proto.riva_audio_pb2 as riva_audio_pb2

        service = self._load_service()
        custom_config: dict[str, str] = {}
        if self._exaggeration is not None:
            # Model-specific parameter forwarded to the Chatterbox-Multilingual model
            custom_config["exaggeration_factor"] = str(self._exaggeration)

        kwargs: dict[str, Any] = dict(
            text=text,
            voice_name=self._voice,
            language_code=self._language_code,
            encoding=riva_audio_pb2.AudioEncoding.LINEAR_PCM,
            sample_rate_hz=self._sample_rate,
            custom_configuration=custom_config,
        )
        if self._voice_ref_path:
            kwargs["zero_shot_audio_prompt_file"] = self._voice_ref_path

        resp = service.synthesize(**kwargs)
        pcm = bytes(resp.audio)
        return _pcm_to_wav_bytes(pcm, self._sample_rate)

    def synthesise_to_bytes(self, text: str) -> bytes:
        """Synthesise text to WAV audio bytes (16-bit PCM)."""
        loop = asyncio.get_event_loop()
        return loop.run_until_complete(self.synthesise_to_bytes_async(text))

    async def synthesise_to_bytes_async(self, text: str) -> bytes:
        """
        Asynchronously synthesise text to WAV audio bytes.

        Runs the blocking gRPC call in a worker thread so the event loop stays free.
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.synth_sync, text)

    def speak(self, text: str) -> None:
        """Synthesise text and play the audio through the default output (blocking)."""
        audio_bytes = self.synthesise_to_bytes(text)
        self._player.play_bytes(audio_bytes)

    async def speak_async(self, text: str) -> None:
        """Asynchronously synthesise text and play the audio."""
        audio_bytes = await self.synthesise_to_bytes_async(text)
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._player.play_bytes, audio_bytes)

    def set_rate(self, rate: int) -> None:
        """Set speech rate (words per minute target)."""
        # Riva's hosted TTS does not expose a direct speech-rate parameter;
        # the value is retained in case future SDK versions add support.
        self._voice_rate = rate

    def set_volume(self, volume: float) -> None:
        """Set speech volume (0.0 – 1.0)."""
        self._voice_volume = max(0.0, min(1.0, volume))
        self._player.volume = self._voice_volume

    @property
    def engine_name(self) -> str:
        """Get the name of the TTS engine."""
        return f"riva_tts voice={self._voice} lang={self._language_code}"
