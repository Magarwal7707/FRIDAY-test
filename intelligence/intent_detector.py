"""
intelligence/intent_detector.py – Intent Detector
==================================================
Detects user intent from raw text using LLM classification.

Team: Planner Team
Phase: 0 (Scaffold) → Phase 2 (Implementation)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from llm.base import BaseLLM
from llm.prompts import PromptLibrary


@dataclass
class DetectedIntent:
    """
    Result of intent classification.
    """
    intent: str
    confidence: float
    entities: dict[str, Any] = field(default_factory=dict)
    raw_utterance: str = ""

    def is_actionable(self) -> bool:
        """True if intent maps to a skill (not chat)."""
        return self.intent != "chat"


class IntentDetector:
    """
    Classifies user utterances into intents + extracts entities.

    Wraps a :class:`~llm.base.BaseLLM` and the
    :class:`~llm.prompts.PromptLibrary.INTENT_DETECTION` prompt. The
    `confidence_threshold` is used by callers (planner/orchestrator) to
    decide whether to honour the detected intent or fall back to chat.
    """

    def __init__(self, llm: BaseLLM, confidence_threshold: float = 0.75) -> None:
        """
        Initialise IntentDetector.

        Args:
            llm: LLM instance used for classification
            confidence_threshold: Minimum confidence to consider an
                intent actionable (advisory; consumers read it off
                ``self.confidence_threshold``)
        """
        self._llm = llm
        self.confidence_threshold = confidence_threshold

    async def detect(self, user_text: str) -> DetectedIntent:
        """
        Classify user text into intent + entities.

        Args:
            user_text: Raw user input

        Returns:
            DetectedIntent with intent, confidence, entities populated.
            On parse failure, falls back to ``chat`` with low confidence.
        """
        messages = PromptLibrary.build_intent_prompt(user_text)

        response = await self._llm.complete(
            messages=messages,
            temperature=0.0,
            max_tokens=128,
        )

        return self._parse_response(response.content, user_text)

    def _parse_response(self, content: str, raw_utterance: str) -> DetectedIntent:
        """Parse LLM JSON response into DetectedIntent. Falls back to chat."""
        try:
            data = json.loads(content)
            return DetectedIntent(
                intent=str(data.get("intent", "chat")).lower(),
                confidence=float(data.get("confidence", 0.5)),
                entities=dict(data.get("entities", {})),
                raw_utterance=raw_utterance,
            )
        except (json.JSONDecodeError, TypeError, ValueError, AttributeError):
            return DetectedIntent(
                intent="chat",
                confidence=0.3,
                entities={},
                raw_utterance=raw_utterance,
            )

    def is_actionable(self, intent: DetectedIntent) -> bool:
        """Check if intent maps to a skill (and meets confidence threshold)."""
        return intent.is_actionable() and intent.confidence >= self.confidence_threshold
