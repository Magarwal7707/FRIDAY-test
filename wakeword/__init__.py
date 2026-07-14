"""
wakeword/__init__.py – Wake Word Package
=========================================
The ``wakeword`` package provides wake-word detection for JARVIS / FRIDAY.

It abstracts the underlying detection engine (Picovoice Porcupine or a
custom model) behind a clean interface, allowing teams to swap engines
without touching any calling code.

Public surface:
    - :class:`~wakeword.detector.WakeWordDetector`
    - :class:`~wakeword.model.WakeWordModel`

Team: Speech Team / Wake Word Team
Phase: 0 (Scaffold) → Phase 2 (Implementation)
"""

from wakeword.detector import WakeWordDetector
from wakeword.model import WakeWordModel

__all__: list[str] = [
    "WakeWordDetector",
    "WakeWordModel",
]
