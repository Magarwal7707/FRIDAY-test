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
    stt_engine: str = Field(default="whisper")
    tts_engine: str = Field(default="chatterbox")
    tts_voice_rate: int = Field(default=175)
    tts_voice_volume: float = Field(default=1.0)
    audio_sample_rate: int = Field(default=16000)
    audio_channels: int = Field(default=1)
    audio_chunk_size: int = Field(default=1024)
    # ── Whisper (STT) Settings ──
    whisper_model: str = Field(default="large-v3")
    whisper_device: str = Field(default="auto")
    whisper_compute_type: str = Field(default="auto")
    whisper_language: str = Field(default="auto")
    # ── Chatterbox (TTS) Settings ──
    chatterbox_device: str = Field(default="auto")
    chatterbox_language: str = Field(default="en")
    chatterbox_voice_ref_path: str = Field(default="")
    chatterbox_exaggeration: float = Field(default=0.5)
    chatterbox_cfg_weight: float = Field(default=0.5)

    @field_validator("stt_engine")
    @classmethod
    def validate_stt_engine(cls, v: str) -> str:
        allowed = {"whisper", "nvidia_nim"}
        if v not in allowed:
            raise ValueError(f"stt_engine must be one of {allowed}, got '{v}'")
        return v

    @field_validator("tts_engine")
    @classmethod
    def validate_tts_engine(cls, v: str) -> str:
        allowed = {"chatterbox", "pyttsx3", "nvidia_nim"}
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
