"""
intelligence/parser.py – Response Parser
=========================================
Utilities for parsing structured LLM outputs (JSON, lists).

Team: Planner Team
Phase: 0 (Scaffold) → Phase 2 (Implementation)
"""

from __future__ import annotations

import json
import re
from typing import Any


class ResponseParser:
    """
    Robust parsing of LLM structured outputs.
    """

    @staticmethod
    def parse_json(text: str) -> dict[str, Any]:
        """
        Extract and parse JSON from text.
        Handles code fences, partial JSON, and trailing text.
        """
        # Try direct parse first
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Try to extract from code fences
        fence_match = re.search(
            r"```(?:json)?\s*(\{.*?\})\s*```",
            text,
            re.DOTALL,
        )
        if fence_match:
            try:
                return json.loads(fence_match.group(1))
            except json.JSONDecodeError:
                pass

        # Try to find the first complete JSON object
        brace_count = 0
        start = -1
        for i, ch in enumerate(text):
            if ch == "{":
                if brace_count == 0:
                    start = i
                brace_count += 1
            elif ch == "}":
                brace_count -= 1
                if brace_count == 0 and start != -1:
                    try:
                        return json.loads(text[start : i + 1])
                    except json.JSONDecodeError:
                        pass

        raise ValueError(f"No valid JSON found in: {text[:200]}...")

    @staticmethod
    def parse_json_list(text: str) -> list[dict[str, Any]]:
        """
        Parse a JSON array from text.
        """
        data = ResponseParser.parse_json(text)
        if isinstance(data, list):
            return data
        if isinstance(data, dict) and "tasks" in data:
            return data["tasks"]
        raise ValueError("Expected JSON array or object with 'tasks' key")

    @staticmethod
    def extract_first_json(text: str) -> dict[str, Any] | None:
        """
        Extract first valid JSON object, return None if none found.
        """
        try:
            return ResponseParser.parse_json(text)
        except ValueError:
            return None
