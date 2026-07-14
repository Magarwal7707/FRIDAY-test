"""
speech/__init__.py – Speech Package
=====================================
The ``speech`` package handles all audio I/O for JARVIS / FRIDAY, including:

  - Microphone access and stream management
  - Audio recording with silence detection
  - Speech-to-text (STT) transcription
  - Text-to-speech (TTS) synthesis and playback
  - Audio file playback

Public surface:
    - :class:`~speech.microphone.Microphone`
    - :class:`~speech.recorder.Recorder`
    - :class:`~speech.speech_to_text.SpeechToText`
    - :class:`~speech.text_to_speech.TextToSpeech`
    - :class:`~speech.audio_player.AudioPlayer`

Team: Speech Team
Phase: 0 (Scaffold) → Phase 1 (Implementation)
"""

from speech.audio_player import AudioPlayer
from speech.microphone import Microphone
from speech.recorder import Recorder
from speech.speech_to_text import SpeechToText
from speech.text_to_speech import TextToSpeech

__all__: list[str] = [
    "Microphone",
    "Recorder",
    "SpeechToText",
    "TextToSpeech",
    "AudioPlayer",
]
