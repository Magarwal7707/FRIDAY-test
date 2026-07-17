"""
planner/intent_detector.py – Intent Detector
==============================================
Defines the intent detection interface using rule-based matching.

Team: Planner Team
Phase: 2 (Intent Detection)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from intelligence.parser import STTParser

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
    """

    def __init__(self, llm: BaseLLM | None = None, confidence_threshold: float = 0.75) -> None:
        """
        Initialise IntentDetector.
        """
        self.llm = llm
        self.confidence_threshold = confidence_threshold

    async def detect(self, utterance: str) -> DetectedIntent:
        """
        Detect intent from utterance using rule-based matching.
        """
        parsed_data = STTParser.parse(utterance)
        cleaned_text = parsed_data["normalized_text"]
        entities = parsed_data["entities"]
        
        intent = self._rule_based_match(cleaned_text)
        confidence = 1.0 if intent != "general_chat" else 0.5
        
        return DetectedIntent(
            intent=intent,
            confidence=confidence,
            entities=entities,
            raw_utterance=utterance
        )

    def _rule_based_match(self, text: str) -> str:
        """Match cleaned text to one of the 18 predefined intents."""
        if re.search(r'\b(weather|temperature|forecast|rain|sunny)\b', text): return 'weather'
        if re.search(r'\b(news|headlines)\b', text): return 'news'
        if re.search(r'\b(time is it|current time)\b', text): return 'time'
        if re.search(r'\b(date is it|today\'s date|what day is it)\b', text): return 'date'
        if re.search(r'\b(calculate|math|\d+\s*\+\s*\d+|\d+\s*-\s*\d+)\b', text): return 'calculator'
        if re.search(r'\b(close|exit|quit)\s+(app|application|program|\w+)\b', text): return 'close_application'
        if re.search(r'\b(go to|open|visit)\s+(\w+\.(com|org|net|io|co)|website)\b', text): return 'open_website'
        if re.search(r'\b(open|launch|start)\s+(app|application|program|\w+)\b', text): return 'open_application'
        if re.search(r'\b(search|look up|google|find)\b', text) and not re.search(r'\b(file|folder)\b', text): return 'search_web'
        if re.search(r'\b(volume|mute|unmute|brightness|shutdown|restart|sleep|lock)\b', text): return 'system_control'
        if re.search(r'\b(create|delete|move|copy|rename)\b', text) and re.search(r'\b(file|folder|directory)\b', text): return 'file_operation'
        if re.search(r'\b(screenshot|take a picture of the screen|screen capture)\b', text): return 'screenshot'
        if re.search(r'\b(clipboard|copy to clipboard|paste)\b', text): return 'clipboard'
        if re.search(r'\b(note|take a note|write down|jot down)\b', text): return 'notes'
        if re.search(r'\b(remind|reminder|set a timer|alarm)\b', text): return 'reminder'
        if re.search(r'\b(help|what can you do|commands)\b', text): return 'help'
        if re.search(r'\b(hello|hi|hey|greetings)\b', text): return 'greeting'
        
        return 'general_chat'

    def is_actionable(self, intent: DetectedIntent) -> bool:
        """
        Check confidence threshold.
        """
        return intent.confidence >= self.confidence_threshold
