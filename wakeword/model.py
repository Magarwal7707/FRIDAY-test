"""
wakeword/model.py – Custom Wake Word Model
===========================================
Defines the interface for running custom wake word detection models.
All methods raise NotImplementedError.

Team: Speech Team / Wake Word Team
Phase: 0 (Scaffold)
"""

from __future__ import annotations

from pathlib import Path


class WakeWordModel:
    """
    Interface to load and evaluate custom ONNX wake word models.
    All methods raise NotImplementedError.
    """

    def __init__(self, model_path: Path, threshold: float = 0.5) -> None:
        """
        Initialise WakeWordModel.
        """
        raise NotImplementedError

    def load(self) -> None:
        """
        Load the model file.
        TODO: Implement ONNX model loading.
        """
        raise NotImplementedError

    def predict(self, audio_frame: bytes) -> float:
        """
        Score a single audio frame.
        TODO: Implement model inference logic.
        """
        raise NotImplementedError

    def is_triggered(self, audio_frame: bytes) -> bool:
        """
        Check if prediction exceeds threshold.
        TODO: Implement trigger checking.
        """
        raise NotImplementedError

    @property
    def frame_length(self) -> int:
        """
        Get expected frame length in samples.
        TODO: Implement frame length getter.
        """
        raise NotImplementedError

    @property
    def threshold(self) -> float:
        """
        Get detection threshold.
        TODO: Implement threshold getter.
        """
        raise NotImplementedError
