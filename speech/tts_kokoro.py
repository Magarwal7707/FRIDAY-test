"""
speech/tts_kokoro.py – Kokoro TTS Engine (local, free, multilingual)
=====================================================================
Implementation of the TextToSpeech interface backed by Kokoro v1.0
(ONNX, ~82M params, multilingual: en, es, fr, de, it, pt, hi, zh, ja,
ko, ru).  Runs fully offline — no API key, no vendor accounts.

The model + voices files are auto-downloaded from HuggingFace to
``speech/models/`` on first use if not already present.

Voice selection
---------------
Kokoro voices are encoded like ``af_heart`` (american-female "heart"),
``bm_george`` (british-male "george"), ``ef_dora`` (spanish-female
"dora"), etc.  See ``Settings.kokoro_lang_voice_map`` for the
language → voice map used by the orchestrator when STT auto-detects
the user's spoken language.

Team: Speech Team
Phase: 3 (Implementation, Kokoro backend)
"""

from __future__ import annotations

import io
import wave
from pathlib import Path
from typing import Any

import numpy as np

from config.logging_config import get_logger
from config.settings import Settings
from speech.audio_player import AudioPlayer
from utils.exceptions import TTSError

logger = get_logger("tts.kokoro")

# ── Kokoro model artefacts ──────────────────────────────────────────────
_DEFAULT_MODELS_DIR = Path(__file__).parent / "models"
_MODEL_FILENAME = "kokoro-v1.0.onnx"
_VOICES_FILENAME = "voices-v1.0.bin"
# Official GitHub release artefacts (no auth required, unlike HuggingFace).
_MODEL_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.0/kokoro-v1.0.onnx"
)
_VOICES_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.0/voices-v1.0.bin"
)

# Output sample rate is fixed by the model (24 kHz).
_KOKORO_SAMPLE_RATE = 24000

# Map ISO 639-1 → espeak/Kokoro language tags for the phonemizer.
# Kokoro voice ids encode language + gender in the prefix:
#   am_* = American male,  af_* = American female
#   bm_* = British male,    bf_* = British female
#   ef_* = Spanish female,  em_* = Spanish male
#   ff_* = French female,   fm_* = French male
#   df_*/dm_* = German,     if_*/im_* = Italian, ...
# The phonemizer needs the matching BCP-47 tag passed to ``create(lang=...)``.
_KOKORO_LANG_TAGS: dict[str, str] = {
    "en": "en-us",       # American English (default voice prefix a_*)
    "es": "es",          # Spanish
    "fr": "fr-fr",       # French
    "de": "de",          # German
    "it": "it",          # Italian
    "pt": "pt-br",       # Brazilian Portuguese (closest default)
    "hi": "hi",          # Hindi
    "zh": "cmn",         # Mandarin Chinese (espeak uses 'cmn' for Mandarin)
    "ja": "ja",          # Japanese
    "ko": "ko",          # Korean
    "ru": "ru",          # Russian
    "pl": "pl",          # Polish
    "nl": "nl",          # Dutch
    "tr": "tr",          # Turkish
    "ar": "ar",          # Arabic
    "cs": "cs",          # Czech
    "bn": "bn",          # Bengali
    "pa": "pa",          # Punjabi
    "vi": "vi",          # Vietnamese
}


class KokoroTTS:
    """Text-to-speech engine backed by Kokoro v1.0 ONNX."""

    def __init__(self, settings: Settings) -> None:
        """Initialise the Kokoro engine.

        Args:
            settings: Application settings.  Uses ``kokoro_model_path``,
                ``kokoro_voices_path``, ``kokoro_default_voice``,
                ``kokoro_speed``, and ``tts_voice_volume``.
        """
        self._settings = settings
        self._player = AudioPlayer(volume=settings.tts_voice_volume)
        self._speed = max(0.5, min(2.0, settings.kokoro_speed))
        self._default_voice = settings.kokoro_default_voice or "af_heart"
        self._lang_voice_map = dict(settings.kokoro_lang_voice_map)
        self._current_voice = self._default_voice
        self._current_lang = "en-us"

        # Resolve model + voices paths (auto-download if missing).
        self._model_path = self._resolve_or_download(
            settings.kokoro_model_path, _MODEL_FILENAME, _MODEL_URL
        )
        self._voices_path = self._resolve_or_download(
            settings.kokoro_voices_path, _VOICES_FILENAME, _VOICES_URL
        )

        # Lazily-built Kokoro instance (heavy — keep it singleton).
        self._kokoro: Any = None  # kokoro_onnx.Kokoro, lazily built

    # ── Public API ──────────────────────────────────────────────────────
    def synth_sync(self, text: str, voice: str | None = None, lang: str | None = None) -> bytes:
        """Synthesise ``text`` to WAV bytes (blocking).

        Args:
            text: Text to synthesise.
            voice: Optional voice override (e.g. "af_heart"); falls back
                to the current or default voice.
            lang: Optional BCP-47 language tag (e.g. "en-us", "hi", "fr-fr").
                Kokoro uses this for grapheme-to-phoneme selection.
        """
        if not (text or "").strip():
            return b""

        active_voice = voice or self._current_voice or self._default_voice
        active_lang = (lang or self._current_lang or "en-us").lower()

        kokoro = self._load_engine()
        try:
            audio, _sr = kokoro.create(
                text=text,
                voice=active_voice,
                speed=self._speed,
                lang=active_lang,
            )
        except Exception as exc:
            raise TTSError(f"Kokoro synthesis failed: {exc}") from exc

        return _pcm_float_to_wav_bytes(audio, _KOKORO_SAMPLE_RATE)

    def synth_to_bytes_sync(self, text: str) -> bytes:
        """Backwards-compat alias for :meth:`synth_sync`."""
        return self.synth_sync(text)

    async def synthesise_to_bytes_async(
        self, text: str, voice: str | None = None, lang: str | None = None
    ) -> bytes:
        """Asynchronously synthesise text to WAV bytes.

        Runs the blocking synthesis in a worker thread.
        """
        import asyncio

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, lambda: self.synth_sync(text, voice=voice, lang=lang)
        )

    def speak(self, text: str, voice: str | None = None, lang: str | None = None) -> None:
        """Synthesise text and play through the audio output (blocking)."""
        audio_bytes = self.synth_sync(text, voice=voice, lang=lang)
        if audio_bytes:
            self._player.play_bytes(audio_bytes)

    async def speak_async(self, text: str, voice: str | None = None, lang: str | None = None) -> None:
        """Asynchronously synthesise text and play audio."""
        import asyncio

        audio_bytes = await self.synthesise_to_bytes_async(text, voice=voice, lang=lang)
        if not audio_bytes:
            return
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._player.play_bytes, audio_bytes)

    # ── Voice + language selection ──────────────────────────────────────
    def set_voice_for_language(self, iso_lang: str) -> str:
        """Pick a Kokoro voice matching an ISO 639-1 language code from STT.

        Args:
            iso_lang: Two-letter code like "en", "hi", "es", "fr".  May
                include a region suffix ("en-US") — the prefix is used.

        Returns:
            The chosen Kokoro voice id (also stored as current).
        """
        prefix = (iso_lang or "").split("-")[0].lower()
        voice = self._lang_voice_map.get(prefix) or self._default_voice
        self._current_voice = voice
        # Kokoro's ``lang`` parameter is passed to espeak's phonemizer, which
        # uses BCP-47 tags like "en-us", "hi", "fr-fr", "zh".  Kokoro voices
        # encode language+gender in their id prefix (e.g. "af_heart" =
        # American-Female).  We honour the lang passed by the orchestrator
        # when it's a recognised espeak language; otherwise fall back to the
        # voice's own implied locale.
        self._current_lang = _KOKORO_LANG_TAGS.get(prefix, prefix)
        logger.debug(
            "Kokoro voice selected for lang={} -> voice={}, kokoro_lang={}",
            iso_lang, voice, self._current_lang,
        )
        return voice

    def set_voice(self, voice: str) -> None:
        """Manual voice override (e.g. 'bm_george' for British male)."""
        self._current_voice = voice or self._default_voice

    def set_rate(self, rate: int) -> None:
        """Set speech rate as words-per-minute hint (maps to speed multiplier)."""
        # 175 wpm ≈ speed 1.0; scale linearly.
        self._speed = max(0.5, min(2.0, rate / 175.0))

    def set_volume(self, volume: float) -> None:
        """Set speech volume (0.0 – 1.0)."""
        v = max(0.0, min(1.0, volume))
        self._player.volume = v

    @property
    def engine_name(self) -> str:
        return f"kokoro voice={self._current_voice} lang={self._current_lang}"

    @property
    def voice(self) -> str:
        return self._current_voice

    def close(self) -> None:
        """Release audio player resources."""
        with _suppress_exc():
            self._player.close_stream()
        self._kokoro = None

    # ── Internals ────────────────────────────────────────────────────────
    def _load_engine(self) -> Any:
        if self._kokoro is not None:
            return self._kokoro
        try:
            from kokoro_onnx import Kokoro
        except ImportError as exc:
            raise TTSError(
                "kokoro-onnx is not installed. Run "
                "`pip install kokoro-onnx faster-whisper`."
            ) from exc

        try:
            self._kokoro = Kokoro(
                model_path=str(self._model_path),
                voices_path=str(self._voices_path),
            )
        except Exception as exc:
            raise TTSError(f"Could not initialise Kokoro: {exc}") from exc

        logger.info(
            "Kokoro TTS engine initialised (model={}, voices={}).",
            self._model_path, self._voices_path,
        )
        return self._kokoro

    @staticmethod
    def _resolve_or_download(configured_path: str, filename: str, url: str) -> Path:
        """Resolve a model artefact path, downloading it on first use.

        Precedence: explicit config path → bundled ``speech/models/`` →
        download to ``speech/models/``.
        """
        if configured_path:
            p = Path(configured_path)
            if not p.exists():
                raise TTSError(f"Configured Kokoro artefact not found: {p}")
            return p

        cache = _DEFAULT_MODELS_DIR / filename
        if cache.exists() and cache.stat().st_size > 1000:
            return cache

        # Auto-download (only triggered the first time Kokoro is used).
        cache.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading Kokoro artefact {} from {} ...", filename, url)
        try:
            import urllib.request

            urllib.request.urlretrieve(url, cache)
        except Exception as exc:
            raise TTSError(
                f"Could not download {filename} from {url}. "
                f"Download manually and set KOKORO_MODEL_PATH / KOKORO_VOICES_PATH "
                f"in .env. Original error: {exc}"
            ) from exc
        logger.info(
            "Kokoro artefact {} downloaded ({} bytes).",
            filename, cache.stat().st_size,
        )
        return cache


# ── Helpers ─────────────────────────────────────────────────────────────

class _suppress_exc:
    """Suppress exceptions inside a `with` block (like contextlib.suppress)."""

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return exc_type is not None and issubclass(exc_type, Exception)


def _pcm_float_to_wav_bytes(pcm_float: np.ndarray, sample_rate: int) -> bytes:
    """Convert a float32 [-1.0, 1.0] audio array to a mono 16-bit WAV bytes."""
    # Clamp + convert to int16
    clipped = np.clip(pcm_float, -1.0, 1.0)
    pcm_int16 = (clipped * 32767).astype(np.int16)
    raw = pcm_int16.tobytes()

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(raw)
    return buffer.getvalue()
