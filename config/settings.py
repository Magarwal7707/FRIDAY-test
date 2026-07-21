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
    nvidia_model: str = "minimaxai/minimax-m3"
    llm_temperature: float = 0.7
    llm_max_tokens: int = 1024
    llm_timeout_seconds: int = 30

    # ── Speech Settings ──
    # STT: 'whisper' = faster-whisper (local, auto-language detect, free)
    #      'riva'    = legacy NVIDIA Riva hosted ASR (kept for compatibility)
    stt_engine: Literal["whisper", "riva"] = "whisper"
    # TTS: 'kokoro' = Kokoro v1.0 (local ONNX, free, multilingual, fast)
    #      'riva'   = legacy NVIDIA Riva hosted TTS (kept for compatibility)
    tts_engine: Literal["kokoro", "riva"] = "kokoro"
    tts_voice_rate: int = 175
    tts_voice_volume: float = 1.0
    audio_sample_rate: int = 16000
    audio_channels: int = 1
    audio_chunk_size: int = 512  # 32 ms @ 16 kHz

    # ── Whisper STT (local, free, multilingual auto-detect) ──
    # Model sizes: tiny | base | small | medium | large-v3 | distil-large-v3
    whisper_model: str = "base"
    # device: 'cpu' or 'cuda'. Auto-detected at runtime if blank.
    whisper_device: str = ""
    # compute_type: 'int8' (CPU friendly) | 'float16' (GPU) | 'int8_float16'
    whisper_compute_type: str = "int8"
    # When True, Whisper auto-detects the spoken language per utterance and
    # the orchestrator forwards the detected language to the TTS voice picker.
    whisper_auto_language: bool = True
    # Fallback language used when auto-detection confidence is low.
    whisper_fallback_language: str = "en"

    # ── Kokoro TTS (local ONNX, free, multilingual) ──
    # Path to kokoro .onnx model + voices.json. If blank, kokoro-onnx will
    # auto-download its bundled ~80MB model on first use.
    kokoro_model_path: str = ""
    kokoro_voices_path: str = ""
    # Default voice (used when language detection is off or fails).
    # Format: "<lang_tag><voice_index>" e.g. "af_heart" (american female, heart voice),
    #         "bm_george" (british male), "ef_dora" (spanish female), "ff_siwis" (french female).
    kokoro_default_voice: str = "af_heart"
    # Speed multiplier (1.0 = normal). Range 0.5–2.0.
    kokoro_speed: float = 1.0

    # ── Language → Kokoro voice map ──
    # When STT detects a language, the orchestrator picks the matching
    # Kokoro voice here for the reply.  ISO 639-1 codes from Whisper.
    # Override any of these in .env via JSON: KOKORO_LANGVOICE_MAP='{"hi":"hf_alpha",...}'
    kokoro_lang_voice_map: dict[str, str] = {
        "en": "af_heart",
        "es": "ef_dora",
        "fr": "ff_siwis",
        "de": "df_dieter",
        "it": "if_pizzi",
        "pt": "pf fernanda",
        "hi": "hf_alpha",
        "zh": "zf_xiaobei",
        "ja": "jf_alpha",
        "ko": "kf_alpha",
        "ru": "rf_alpha",
    }

    # ── NVIDIA Riva (hosted) — LEGACY, kept for the 'riva' engine options ──
    riva_server: str = "grpc.nvcf.nvidia.com:443"
    riva_use_ssl: bool = True
    riva_api_key: SecretStr = SecretStr("")
    riva_tts_function_id: str = ""
    riva_asr_function_id: str = ""
    riva_tts_voice: str = "Magpie-Multilingual.EN-US.Jason"
    riva_tts_language_code: str = "en-US"
    riva_tts_sample_rate_hz: int = 22050
    riva_tts_exaggeration: float = 0.5
    riva_tts_voice_ref_path: str = ""
    riva_asr_language_code: str = "en-US"
    riva_asr_sample_rate_hz: int = 16000

    # ── Wake Word Settings (openWakeWord, offline, no API key) ──
    wakeword_engine: Literal["openwakeword", "disabled"] = "openwakeword"
    # Built-in openWakeWord models: alexa, hey_mycroft, hey_jarvis,
    # hey_rhasspy, nvidia_neutral, timer, weather.  'hey_jarvis' is used by
    # default because openWakeWord does NOT ship a 'hey_friday' model; you
    # can train one and point WAKEWORD_MODEL_PATH at the .onnx file.
    wakeword_keyword: str = "hey_jarvis"
    wakeword_model_path: str = ""
    wakeword_threshold: float = 0.5
    wakeword_debounce_time: float = 3.0

    # ── Voice Loop / VAD Settings ──
    vad_aggressiveness: int = 1  # 0..3 (webrtc-vad)
    vad_silence_seconds: float = 1.5
    vad_max_utterance_seconds: float = 15.0
    vad_min_utterance_seconds: float = 0.4
    wake_ack_text: str = ""

    # ── Persona / "way of talking" ──
    # Free-form description appended to the LLM system prompt controlling
    # Friday's tone, persona, and conversational style.  Empty disables.
    persona_description: str = (
        "You are FRIDAY, a witty, concise, proactive AI assistant. "
        "Talk like a sharp human friend — short sentences, light dry humor, "
        "no robotic preambles.  Never list what you're about to do; just do it. "
        "When uncertain, ask one focused question.  Address the user as 'boss' "
        "occasionally but not every sentence."
    )
    # Whether Friday should adapt its reply language to match the user's
    # detected spoken language (requires whisper_auto_language=True).
    persona_match_user_language: bool = True

    # ── Orchestration & Security ──
    intent_confidence_threshold: float = 0.75
    max_plan_steps: int = 10
    secret_key: SecretStr = SecretStr("dev_secret_key_change_in_production")

    @field_validator("wakeword_keyword")
    @classmethod
    def _validate_keyword(cls, v: str) -> str:
        # Keyword validity is checked at runtime against built-in models — we
        # only trim whitespace and lower-case here for tolerant matching.
        return (v or "").strip().lower()

    @field_validator("wakeword_threshold")
    @classmethod
    def _clamp_threshold(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("wakeword_threshold must be between 0.0 and 1.0")
        return v

    @field_validator("wakeword_debounce_time")
    @classmethod
    def _non_negative_debounce(cls, v: float) -> float:
        if v < 0.0:
            raise ValueError("wakeword_debounce_time must be >= 0.0")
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
