"""
planner/parser.py – LLM Response Parser
==========================================
Defines parser utility functions for LLM structured output.
All methods raise NotImplementedError.

Team: Planner Team
Phase: 0 (Scaffold)
"""

from __future__ import annotations

from typing import Any


class ResponseParser:
    """
    Parser helper.
    All methods raise NotImplementedError.
    """

    @staticmethod
    def parse_json(text: str) -> dict[str, Any]:
        """
        Parse raw LLM string into JSON dictionary.
        TODO: Implement JSON extractor.
        """
        raise NotImplementedError

    @staticmethod
    def parse_json_list(text: str) -> list[dict[str, Any]]:
        """
        Parse raw LLM string into list of JSON objects.
        TODO: Implement JSON list extractor.
        """
        raise NotImplementedError

    @staticmethod
    def extract_first_json(text: str) -> str:
        """
        Regex extract JSON code block or object.
        TODO: Implement JSON regex extractor.
        """
        raise NotImplementedError
