"""
wakeword/detector.py – Wake Word Detector
==========================================
Defines the wake word detector interface.
All methods raise NotImplementedError.

Team: Speech Team / Wake Word Team
Phase: 0 (Scaffold)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from config.settings import Settings
    from core.event_bus import EventBus
    from speech.microphone import Microphone


class WakeWordDetector:
    """
    Listens for a wake word from a microphone.
    All methods raise NotImplementedError.
    """

    def __init__(
        self,
        settings: Settings,
        event_bus: EventBus,
        microphone: Microphone,
    ) -> None:
        """
        Initialise WakeWordDetector.
        """
        raise NotImplementedError

    def start(self) -> None:
        """
        Start detection engine.
        TODO: Implement detection startup.
        """
        raise NotImplementedError

    def stop(self) -> None:
        """
        Stop detection engine.
        TODO: Implement detection shutdown/cleanup.
        """
        raise NotImplementedError

    async def listen_loop(self) -> None:
        """
        Continuously process frames and publish detection events.
        TODO: Implement async stream listening loop.
        """
        raise NotImplementedError

    @property
    def is_listening(self) -> bool:
        """
        Get detector status.
        TODO: Implement state checker.
        """
        raise NotImplementedError

    @property
    def keyword(self) -> str:
        """
        Get target wake word.
        TODO: Implement keyword getter.
        """
        raise NotImplementedError
