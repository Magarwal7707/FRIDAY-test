"""
config/settings.py – Application Settings Schema
=================================================
Loads configuration from environment variables and dotenv file using Pydantic Settings.

Team: Core Platform Team
Phase: 0 (Implementation) → Phase 2 (Implementation)
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from utils.exceptions import ConfigurationError

# Public canonical keyword names.  Porcupine's built-in English keyword
# library ships exactly these (we lowercase on input for a tolerant match).
WAKE_KEYWORDS: frozenset[str] = frozenset({"friday", "jarvis", "hey friday", "hey_friday"})


class Settings(BaseSettings):
    """
    Application settings schema.
    Loads from .env and supports validation.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Application Settings ──
    app_name: str = "FRIDAY"
    app_version: str = "0.1.0"
    app_env: str = "development"
    debug: bool = False
    log_level: str = "INFO"
    log_dir: Path = Path("logs")

    # ── LLM Integration ──
    nvidia_api_key: SecretStr = SecretStr("")
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    nvidia_model: str = "meta/llama-3.1-8b-instruct"
    llm_temperature: float = 0.7
    llm_max_tokens: int = 1024
    llm_timeout_seconds: int = 30

    # ── Speech Settings ──
    stt_engine: Literal["riva", "whisper", "nvidia_nim"] = "riva"
    tts_engine: Literal["riva", "chatterbox", "pyttsx3", "nvidia_nim"] = "riva"
    tts_voice_rate: int = 175
    tts_voice_volume: float = 1.0
    audio_sample_rate: int = 16000
    audio_channels: int = 1
    audio_chunk_size: int = 512  # 32 ms @ 16 kHz, matches Porcupine frame size

    # ── NVIDIA Riva (hosted) Settings ──
    riva_server: str = "grpc.nvcf.nvidia.com:443"
    riva_use_ssl: bool = True
    riva_api_key: SecretStr = SecretStr("")
    # NVCF function-ids (TTS and ASR have separate ids on NVIDIA Cloud Functions)
    riva_tts_function_id: str = ""
    riva_asr_function_id: str = ""
    # TTS voice + language (default matches NVIDIA's hosted Chatterbox-Multilingual voice)
    riva_tts_voice: str = "Chatterbox-Multilingual.en-US.Male"
    riva_tts_language_code: str = "en-US"
    riva_tts_sample_rate_hz: int = 22050
    riva_tts_exaggeration: float = 0.5
    # Optional zero-shot voice cloning reference clip (3-10s WAV)
    riva_tts_voice_ref_path: str = ""
    # ASR language + model
    riva_asr_language_code: str = "en-US"
    riva_asr_sample_rate_hz: int = 16000

    # ── Wake Word Settings ──
    wakeword_engine: Literal["porcupine", "rasr", "disabled"] = "porcupine"
    # Canonical keyword.  Validated / normalised against WAKE_KEYWORDS.
    wakeword_keyword: str = "friday"
    picovoice_access_key: SecretStr = SecretStr("")
    wakeword_sensitivity: float = 0.5  # 0.0 (relaxed) – 1.0 (aggressive)

    # ── Voice Loop / VAD Settings ──
    # After the wake word fires we record with VAD end-of-speech detection.
    vad_aggressiveness: int = 1  # 0..3 (webrtc-vad)
    vad_silence_seconds: float = 1.5  # consecutive silence that ends an utterance
    vad_max_utterance_seconds: float = 15.0  # hard ceiling so we never record forever
    vad_min_utterance_seconds: float = 0.4  # anything shorter is treated as noise
    # Optional audible acknowledgment once the wake word fires.
    wake_ack_text: str = ""  # e.g. "Yes?" – leave empty to skip TTS ack

    # ── Orchestration & Security ──
    intent_confidence_threshold: float = 0.75
    max_plan_steps: int = 10
    secret_key: SecretStr = SecretStr("dev_secret_key_change_in_production")

    @field_validator("wakeword_keyword")
    @classmethod
    def _normalise_keyword(cls, v: str) -> str:
        v = (v or "").strip().lower()
        # Allow "hey_friday" / "hey friday" either form.
        canonical = v.replace("_", " ")
        if canonical not in WAKE_KEYWORDS and v not in WAKE_KEYWORDS:
            raise ValueError(
                f"wakeword_keyword must be one of {sorted(WAKE_KEYWORDS)}, got '{v}'"
            )
        # Return a stable lowercase token (spaces -> underscores) for downstream use.
        return canonical.replace(" ", "_")

    @field_validator("wakeword_sensitivity")
    @classmethod
    def _clamp_sensitivity(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("wakeword_sensitivity must be between 0.0 and 1.0")
        return v

    @field_validator("vad_aggressiveness")
    @classmethod
    def _clamp_vad_agg(cls, v: int) -> int:
        if not 0 <= v <= 3:
            raise ValueError("vad_aggressiveness must be 0, 1, 2, or 3")
        return v

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if v.upper() not in valid_levels:
            raise ValueError(f"log_level must be one of {valid_levels}")
        return v.upper()

    @field_validator("log_dir")
    @classmethod
    def validate_log_dir(cls, v: Path) -> Path:
        try:
            v.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            raise ValueError(f"Could not create log directory '{v}': {exc}") from exc
        return v

    @classmethod
    def load(cls, env_file: Path | None = None, debug: bool = False) -> Settings:
        """Load configuration from the environment and optional dotenv file."""
        try:
            if env_file:
                return cls(_env_file=env_file, debug=debug)
            return cls(debug=debug)
        except Exception as exc:
            raise ConfigurationError(f"Failed to load application settings: {exc}") from exc
