"""
planner/intent_detector.py – Intent Detector
==============================================
Defines the intent detection interface.
All methods raise NotImplementedError.

Team: Planner Team
Phase: 0 (Scaffold)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from llm.base import BaseLLM


@dataclass
class DetectedIntent:
    """
    Parsed intent classification result.
    Contains fields only.
    """

    intent: str
    confidence: float
    entities: dict[str, Any]
    raw_utterance: str


class IntentDetector:
    """
    Extracts intents and entities from text utterances.
    All methods raise NotImplementedError.
    """

    def __init__(self, llm: BaseLLM, confidence_threshold: float = 0.75) -> None:
        """
        Initialise IntentDetector.
        """
        raise NotImplementedError

    async def detect(self, utterance: str) -> DetectedIntent:
        """
        Detect intent from utterance.
        TODO: Implement LLM classification integration.
        """
        raise NotImplementedError

    def is_actionable(self, intent: DetectedIntent) -> bool:
        """
        Check confidence threshold.
        TODO: Implement actionable logic.
        """
        raise NotImplementedError
