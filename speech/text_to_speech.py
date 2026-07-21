"""
speech/text_to_speech.py – Text-to-Speech (TTS) Service
======================================================
NVIDIA Riva hosted TTS via the nvidia-riva-client SDK.  The hosted
model behind this endpoint is **Magpie-Multilingual** (a true
multilingual model that supports ~10 languages including en-US,
en-GB, es-US, fr-FR, de-DE, zh-CN, vi-VN, it-IT, hi-IN, ja-JP, with
multiple voice identities and emotional variants per language).

The voice id format is ``Magpie-Multilingual.<LANG>.<NAME>[.<EMOTION>]``
where ``<LANG>`` MUST be in upper-case (e.g. ``EN-US``, not ``en-US`` —
the Riva server rejects lower-case subvoices with
``"subvoice requested not found"``).  Example valid voice ids:

    Magpie-Multilingual.EN-US.Jason          (male, US English, neutral)
    Magpie-Multilingual.EN-US.Aria.Happy     (female, US English, happy)
    Magpie-Multilingual.FR-FR.Pascal.Calm    (male, French, calm)

The full list of valid subvoices can be obtained by querying the Riva
``GetRivaSynthesisConfig`` endpoint (see ``scripts/riva_probe_config.py``).

The class is OSS both ways:

* Blocking API: :meth:`synth_sync` returns WAV bytes; :meth:`speak`
  synthesises and plays it through the audio output.
* Async API: :meth:`synthesise_to_bytes_async` runs the gRPC call in
  an executor thread; :meth:`speak_async` additionally plays it back.

Team: Speech Team
Phase: 1 (Implementation) → Phase 2 (cleanup)
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import wave
from typing import Any

from config.logging_config import get_logger
from config.settings import Settings
from speech.audio_player import AudioPlayer
from utils.exceptions import TTSError

logger = get_logger("tts")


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
    """Synthesises speech from text strings using NVIDIA Riva hosted TTS.

    The hosted endpoint runs the Chatterbox-Multilingual model; the voice
    name chosen via settings selects the language/gender combination.
    """

    def __init__(self, settings: Settings) -> None:
        """Initialise TTS.  The Riva client is constructed lazily on first use.

        Args:
            settings: Application settings containing Riva connection + voice params.
        """
        self._settings = settings
        self._player = AudioPlayer(volume=settings.tts_voice_volume)
        self._service: Any = None  # riva.client.SpeechSynthesisService, lazily built
        self._api_key = settings.riva_api_key.get_secret_value()
        self._tts_function_id = settings.riva_tts_function_id
        self._voice = self._normalise_voice_id(settings.riva_tts_voice)
        self._language_code = settings.riva_tts_language_code.lower()
        self._sample_rate = settings.riva_tts_sample_rate_hz
        self._exaggeration = settings.riva_tts_exaggeration
        self._voice_ref_path = settings.riva_tts_voice_ref_path or None
        self._voice_volume = settings.tts_voice_volume
        self._voice_rate = settings.tts_voice_rate

    @staticmethod
    def _normalise_voice_id(voice: str) -> str:
        """Upper-case the language segment of a Magpie-Multilingual voice id.

        Riva rejects lower-case sub-voice language codes with the cryptic
        ``"subvoice requested not found"`` error.  We defensively upper-case
        the segment right after the model name so a misconfigured ``.env``
        keeps working.  Example::

            Magpie-Multilingual.en-US.Jason        -> Magpie-Multilingual.EN-US.Jason
            Magpie-Multilingual.en-US.Aria.Happy   -> Magpie-Multilingual.EN-US.Aria.Happy
            Magpie-Multilingual.EN-US.Jason        -> unchanged
        """
        if not voice:
            return voice
        parts = voice.split(".")
        # Expected layout: ["Magpie-Multilingual", "<LANG>", "<NAME>", optional "<EMOTION>"]
        if len(parts) >= 2:
            parts[1] = parts[1].upper()
        return ".".join(parts)

    # ── Riva service ──────────────────────────────────────────────────────
    def _load_service(self) -> Any:
        """Lazily build the Riva SpeechSynthesisService."""
        if self._service is not None:
            return self._service
        if not self._api_key:
            raise TTSError("Riva TTS requires RIVA_API_KEY to be set in the environment.")
        if not self._tts_function_id:
            raise TTSError(
                "Riva TTS requires RIVA_TTS_FUNCTION_ID to be set in the environment "
                "(NVCF uses a separate function-id for the TTS endpoint)."
            )
        import riva.client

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

    # ── Synthesis ────────────────────────────────────────────────────────
    def synth_sync(self, text: str) -> bytes:
        """Synthesise ``text`` to WAV bytes via the Riva hosted endpoint (blocking)."""
        if not (text or "").strip():
            return b""
        import riva.client.proto.riva_audio_pb2 as riva_audio_pb2

        try:
            service = self._load_service()
        except TTSError:
            raise
        except Exception as exc:
            raise TTSError(f"Could not initialise Riva TTS service: {exc}") from exc

        custom_config: dict[str, str] = {}
        if self._exaggeration is not None:
            # Chatterbox-Multilingual-specific knob (0 = neutral, 1 = exaggerated).
            custom_config["exaggeration_factor"] = str(self._exaggeration)

        kwargs: dict[str, Any] = {
            "text": text,
            "voice_name": self._voice,
            "language_code": self._language_code,
            "encoding": riva_audio_pb2.AudioEncoding.LINEAR_PCM,
            "sample_rate_hz": self._sample_rate,
            "custom_configuration": custom_config,
        }
        if self._voice_ref_path:
            kwargs["zero_shot_audio_prompt_file"] = self._voice_ref_path

        try:
            resp = service.synthesize(**kwargs)
        except Exception as exc:
            msg = str(exc)
            # Re-raise with a human-actionable hint when the server reports
            # an invalid subvoice — the usual cause is a lower-case language
            # tag in the configured voice id.
            if "subvoice requested not found" in msg:
                raise TTSError(
                    f"Riva TTS rejected voice '{self._voice}' "
                    f"(language={self._language_code}). The language segment "
                    f"of the voice id must be UPPER-CASE (e.g. EN-US not en-US). "
                    f"Original error: {exc}"
                ) from exc
            raise TTSError(f"Riva TTS synthesize failed: {exc}") from exc

        pcm = bytes(resp.audio)
        return _pcm_to_wav_bytes(pcm, self._sample_rate)

    def synth_to_bytes_sync(self, text: str) -> bytes:
        """Synchronous alias for :meth:`synth_sync` (kept for backwards-compat)."""
        return self.synth_sync(text)

    async def synthesise_to_bytes_async(self, text: str) -> bytes:
        """Asynchronously synthesise text to WAV audio bytes.

        Runs the blocking gRPC call in a worker thread so the event loop stays free.
        """
        if not (text or "").strip():
            return b""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.synth_sync, text)

    # ── Playback ─────────────────────────────────────────────────────────
    def speak(self, text: str) -> None:
        """Synthesise text and play the audio through the default output (blocking)."""
        audio_bytes = self.synth_sync(text)
        if audio_bytes:
            self._player.play_bytes(audio_bytes)

    async def speak_async(self, text: str) -> None:
        """Asynchronously synthesise text and play the audio."""
        audio_bytes = await self.synthesise_to_bytes_async(text)
        if not audio_bytes:
            return
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._player.play_bytes, audio_bytes)

    # ── Runtime config setters ───────────────────────────────────────────
    def set_rate(self, rate: int) -> None:
        """Set speech rate hint (words per minute target).

        NVIDIA Riva hosted TTS does not expose a direct speech-rate
        parameter; the value is retained in case future SDK versions
        add support, and exposed back via :attr:`engine_name`.
        """
        self._voice_rate = rate

    def set_volume(self, volume: float) -> None:
        """Set speech volume (0.0 – 1.0)."""
        self._voice_volume = max(0.0, min(1.0, volume))
        self._player.volume = self._voice_volume

    @property
    def engine_name(self) -> str:
        """Get a human-readable name of the TTS engine configuration."""
        return f"riva_magpie_multilingual voice={self._voice} lang={self._language_code}"

    @property
    def voice(self) -> str:
        """Get the configured Chatterbox-Multilingual voice id."""
        return self._voice

    def close(self) -> None:
        """Release the underlying audio player resources."""
        with contextlib.suppress(Exception):
            self._player.close_stream()
