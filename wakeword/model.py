"""
wakeword/model.py – Custom Wake Word Model (Reserved)
======================================================
Reserved interface for plugging a custom ONNX wake-word model in the
future.  The current implementation uses Picovoice Porcupine exclusively
(see :mod:`wakeword.detector`); this module is kept in the package API
surface so existing imports keep working.

Phase: 0 (Scaffold, intentionally unimplemented – not used in the
Porcupine code path).

Team: Speech Team / Wake Word Team
"""

from __future__ import annotations

from utils.exceptions import WakeWordError


class WakeWordModel:
    """Placeholder for a future custom-ONNX wake-word model adapter.

    Instantiating this class is a configuration error: we deliberately
    raise ``WakeWordError`` rather than ``NotImplementedError`` so a
    misconfigured engine choice fails loud and clear at construction time.
    """

    def __init__(self, model_path: object, threshold: float = 0.5) -> None:
        raise WakeWordError(
            "Custom ONNX wake-word models are not supported yet. "
            "Use wakeword_engine='porcupine' (the default) in settings."
        )
