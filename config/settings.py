"""
config/settings.py – Application Settings Schema
==================================================
Loads configuration from environment variables and dotenv file using Pydantic Settings.

Team: Core Platform Team
Phase: 0 (Implementation)
"""

from __future__ import annotations

from pathlib import Path
from pydantic import SecretStr, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from utils.exceptions import ConfigurationError


class Settings(BaseSettings):
    """
    Application settings schema.
    Loads from .env and supports validation.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )

    # ── Application Settings ──
    app_name: str = Field(default="FRIDAY")
    app_version: str = Field(default="0.1.0")
    app_env: str = Field(default="development")
    debug: bool = Field(default=False)
    log_level: str = Field(default="INFO")
    log_dir: Path = Field(default=Path("logs"))

    # ── LLM Integration ──
    nvidia_api_key: SecretStr = Field(default=SecretStr(""))
    nvidia_base_url: str = Field(default="https://integrate.api.nvidia.com/v1")
    nvidia_model: str = Field(default="meta/llama-3.1-8b-instruct")
    llm_temperature: float = Field(default=0.7)
    llm_max_tokens: int = Field(default=1024)
    llm_timeout_seconds: int = Field(default=30)

    # ── Speech Settings ──
    stt_engine: str = Field(default="riva")
    tts_engine: str = Field(default="riva")
    tts_voice_rate: int = Field(default=175)
    tts_voice_volume: float = Field(default=1.0)
    audio_sample_rate: int = Field(default=16000)
    audio_channels: int = Field(default=1)
    audio_chunk_size: int = Field(default=1024)

    # ── NVIDIA Riva (hosted) Settings ──
    riva_server: str = Field(default="grpc.nvcf.nvidia.com:443")
    riva_use_ssl: bool = Field(default=True)
    riva_api_key: SecretStr = Field(default=SecretStr(""))
    # NVCF function-ids (TTS and ASR have separate ids on NVIDIA Cloud Functions)
    riva_tts_function_id: str = Field(default="ddacc747-1269-4fab-bfd9-8f593dead106")
    riva_asr_function_id: str = Field(default="")
    # TTS voice + language
    riva_tts_voice: str = Field(default="Chatterbox-Multilingual.en-US.Male")
    riva_tts_language_code: str = Field(default="en-US")
    riva_tts_sample_rate_hz: int = Field(default=22050)
    riva_tts_exaggeration: float = Field(default=0.5)
    # Optional zero-shot voice cloning reference clip (3-10s WAV)
    riva_tts_voice_ref_path: str = Field(default="")
    # ASR language + model
    riva_asr_language_code: str = Field(default="en-US")
    riva_asr_sample_rate_hz: int = Field(default=16000)

    @field_validator("stt_engine")
    @classmethod
    def validate_stt_engine(cls, v: str) -> str:
        allowed = {"riva", "whisper", "nvidia_nim"}
        if v not in allowed:
            raise ValueError(f"stt_engine must be one of {allowed}, got '{v}'")
        return v

    @field_validator("tts_engine")
    @classmethod
    def validate_tts_engine(cls, v: str) -> str:
        allowed = {"riva", "chatterbox", "pyttsx3", "nvidia_nim"}
        if v not in allowed:
            raise ValueError(f"tts_engine must be one of {allowed}, got '{v}'")
        return v

    # ── Wake Word Settings ──
    wakeword_engine: str = Field(default="porcupine")
    wakeword_keyword: str = Field(default="friday")
    picovoice_access_key: SecretStr = Field(default=SecretStr(""))
    wakeword_sensitivity: float = Field(default=0.5)

    # ── Orchestration & Security ──
    intent_confidence_threshold: float = Field(default=0.75)
    max_plan_steps: int = Field(default=10)
    secret_key: SecretStr = Field(default=SecretStr("dev_secret_key_change_in_production"))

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
        # Create directory if it doesn't exist
        try:
            v.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            raise ValueError(f"Could not create log directory '{v}': {exc}")
        return v

    @classmethod
    def load(cls, env_file: Path | None = None, debug: bool = False) -> Settings:
        """
        Load configuration from the environment and optional dotenv file.
        """
        try:
            if env_file:
                return cls(_env_file=env_file, debug=debug)
            return cls(debug=debug)
        except Exception as exc:
            raise ConfigurationError(f"Failed to load application settings: {exc}") from exc
