"""
speech/speech_to_text.py – Speech-to-Text (STT) Service
========================================================
Implements speech-to-text recognition using NVIDIA Riva's hosted ASR endpoint
(gRPC at grpc.nvcf.nvidia.com:443) via the nvidia-riva-client SDK.

Team: Speech Team
Phase: 1 (Implementation)
"""

from __future__ import annotations

import asyncio
import io
import wave
from typing import Any

from config.settings import Settings


def _to_raw_pcm(audio_bytes: bytes) -> tuple[bytes, int]:
    """Return (raw_16bit_pcm, sample_rate) from either raw PCM or WAV bytes."""
    if audio_bytes.startswith(b"RIFF"):
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            sample_rate = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
        return raw, sample_rate
    # Assume already raw 16-bit LE PCM at the configured sample rate
    return audio_bytes, 16000


class SpeechToText:
    """
    Transcribes audio bytes to text using NVIDIA Riva hosted ASR.

    Accepts either raw 16-bit little-endian PCM bytes (mono) or WAV bytes.
    """

    def __init__(self, settings: Settings) -> None:
        """
        Initialise STT. The Riva client is created lazily on first use.

        Args:
            settings: Application settings containing Riva connection + ASR params.
        """
        self._settings = settings
        self._service: Any = None  # riva.client.ASRService, lazily built
        self._api_key = settings.riva_api_key.get_secret_value()
        self._asr_function_id = settings.riva_asr_function_id
        self._language_code = settings.riva_asr_language_code
        self._sample_rate = settings.riva_asr_sample_rate_hz

    def _load_service(self) -> Any:
        """Lazily build the Riva ASRService."""
        if self._service is not None:
            return self._service
        if not self._api_key:
            raise RuntimeError("Riva STT requires RIVA_API_KEY to be set in the environment.")
        if not self._asr_function_id:
            raise RuntimeError(
                "Riva STT requires RIVA_ASR_FUNCTION_ID to be set in the environment "
                "(NVCF uses a separate function-id for the ASR endpoint)."
            )
        import riva.client

        metadata = [
            ["function-id", self._asr_function_id],
            ["authorization", f"Bearer {self._api_key}"],
        ]
        auth = riva.client.Auth(
            use_ssl=self._settings.riva_use_ssl,
            uri=self._settings.riva_server,
            metadata_args=metadata,
        )
        self._service = riva.client.ASRService(auth)
        return self._service

    def transcribe(self, audio_bytes: bytes) -> str:
        """
        Transcribe audio bytes to text (synchronous).

        Args:
            audio_bytes: Raw 16-bit little-endian PCM bytes (mono) or WAV bytes.

        Returns:
            The transcribed text.
        """
        raw, sr = _to_raw_pcm(audio_bytes)
        # Override sample rate if WAV had a different one
        sample_rate = sr or self._sample_rate
        config = self._build_config(sample_rate)
        service = self._load_service()
        resp = service.offline_recognize(audio_bytes=raw, config=config)
        # Results list -> concatenate transcripts from each result
        texts: list[str] = []
        for result in resp.results:
            if result.alternatives:
                texts.append(result.alternatives[0].transcript)
        return " ".join(texts).strip()

    async def transcribe_async(self, audio_bytes: bytes) -> str:
        """
        Asynchronously transcribe audio bytes to text.

        Runs the blocking gRPC call in a worker thread so the event loop stays free.
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.transcribe, audio_bytes)

    def _build_config(self, sample_rate: int) -> Any:
        """Build a Riva RecognitionConfig for offline ASR."""
        import riva.client.proto.riva_audio_pb2 as riva_audio_pb2
        from riva.client import RecognitionConfig

        config = RecognitionConfig(
            encoding=riva_audio_pb2.AudioEncoding.LINEAR_PCM,
            sample_rate_hertz=sample_rate,
            language_code=self._language_code,
            enable_automatic_punctuation=True,
            max_alternatives=1,
            profanity_filter=False,
        )
        return config

    @property
    def engine_name(self) -> str:
        """Get the name of the STT engine."""
        return f"riva_stt lang={self._language_code}"
