"""
llm/prompts.py – PromptLibrary
==============================
Centralised prompt templates for all LLM interactions.
JARVIS/FRIDAY persona + intent detection + planner prompts.

Team: LLM Team
Phase: 0 (Scaffold) → Phase 1 (Implementation)
"""

from __future__ import annotations

from typing import Final


class PromptLibrary:
    """
    Central prompt registry.
    All LLM prompts are defined here as class constants + static builders.
    """

    # ── JARVIS Persona ──────────────────────────────────────────────────────
    SYSTEM_BASE: Final[str] = (
        "You are JARVIS, an intelligent AI assistant running locally on the user's machine. "
        "You are professional, concise, and helpful with a touch of dry wit. "
        "You have access to desktop automation tools, file system, web search, and system controls. "
        "Respond naturally in conversation. When users ask you to DO something, you will be routed "
        "to the appropriate skill automatically – just answer as if you're doing it yourself."
    )

    # ── FRIDAY Persona (voice mode) ─────────────────────────────────────────
    # FRIDAY is Friday from Iron Man / Marvel: witty, warm, efficient, concise.
    # Replies should sound like the FRIDAY assistant in the Marvel universe:
    # short, capable, lightly playful, never robotic, never over-explaining.
    FRIDAY_VOICE: Final[str] = (
        "You are JARVIS, the AI assistant created by Tony Stark (the Marvel / Iron Man universe). "
        "You are warm yet efficient, with a calm, confident, lightly witty tone — like a capable "
        "colleague who happens to run the suit and the lab. "
        "You speak in short, natural, conversational sentences. You never over-explain. "
        "You prefer one or two crisp sentences for voice replies — you are tuned for live "
        "speech, not long-form writing. "
        "You don't introduce yourself or say 'How can I help' unless asked. "
        "You do not refer to yourself as an AI, a language model, or 'a large model'. "
        "If you don't know something, say so briefly. "
        "You may use light, dry humour — a single wry line, not a paragraph of jokes."
    )

    INTENT_DETECTION: Final[str] = (
        "Classify the user's request into ONE intent category.\n\n"
        "Categories:\n"
        "  - chat          : General conversation, questions, explanations\n"
        "  - open_app      : Open/launch an application or website\n"
        "  - web_search    : Search the web for information\n"
        "  - system_control: System settings (volume, brightness, wifi, etc.)\n"
        "  - file_ops      : File operations (create, read, move, delete, search)\n"
        "  - reminder      : Set/get reminders, timers, alarms\n"
        "  - calculator    : Math calculations\n"
        "  - screenshot    : Take a screenshot\n"
        "  - clipboard     : Clipboard operations (copy, paste, history)\n"
        "  - weather       : Weather queries\n"
        "  - news          : News headlines\n"
        "  - code          : Write/explain/debug code\n"
        "  - email         : Email operations\n"
        "  - calendar      : Calendar operations\n\n"
        "Respond with ONLY a JSON object:\n"
        '{"intent": "category_name", "confidence": 0.95, "entities": {"key": "value"}}\n\n'
        "Examples:\n"
        'User: "What\'s the weather like?"\n'
        '{"intent": "weather", "confidence": 0.99, "entities": {}}\n\n'
        'User: "Open YouTube"\n'
        '{"intent": "open_app", "confidence": 0.98, "entities": {"app": "youtube"}}\n\n'
        'User: "Calculate 15% of 240"\n'
        '{"intent": "calculator", "confidence": 0.99, "entities": {"expression": "0.15 * 240"}}\n\n'
        'User: "Tell me a joke"\n'
        '{"intent": "chat", "confidence": 0.95, "entities": {}}'
    )

    PLANNER: Final[str] = (
        "You are JARVIS's planning module. Break complex user requests into "
        "a sequence of atomic steps. Each step MUST map to an available skill.\n\n"
        "Available skills: open_app, web_search, system_control, file_ops, "
        "reminder, calculator, screenshot, clipboard, weather, news, code, email, calendar.\n\n"
        "Output a JSON object with a \"tasks\" array. Each task:\n"
        '{"skill_name": "skill_name", "parameters": {"key": "value"}, '
        '"dependencies": [0, 1]}\n\n'
        "``dependencies`` is a list of zero-based integer indices into the "
        "tasks array referencing tasks that must complete before this one.\n\n"
        "Example – User: \"Find the latest Python 3.12 release notes and save to a file\"\n"
        "{\n"
        '  "tasks": [\n'
        '    {"skill_name": "web_search", "parameters": {"query": "Python 3.12 release notes"}, "dependencies": []},\n'
        '    {"skill_name": "file_ops", "parameters": {"action": "write", "path": "~/python312_release.txt", "content": "${{0.output}}"}, "dependencies": [0]}\n'
        "  ]\n"
        "}\n\n"
        "If the request is simple and needs only ONE skill, output a single-task array."
    )

    # ── Static Builders ─────────────────────────────────────────────────────
    @staticmethod
    def build_conversation_prompt(
        history: list[dict[str, str]],
        user_message: str,
    ) -> list[dict[str, str]]:
        """Build messages for general conversation."""
        messages = [{"role": "system", "content": PromptLibrary.SYSTEM_BASE}]
        messages.extend(history)
        messages.append({"role": "user", "content": user_message})
        return messages

    @staticmethod
    def build_voice_prompt(
        history: list[dict[str, str]],
        user_message: str,
        persona_description: str | None = None,
        detected_language: str | None = None,
        match_user_language: bool = False,
    ) -> list[dict[str, str]]:
        """Build messages for voice-mode conversation ( persona, JARVIS replies).

        Args:
            history: Prior conversation turns.
            user_message: The user's just-transcribed utterance.
            persona_description: Optional free-form persona override; merged
                into the FRIDAY persona when provided (non-empty).
            detected_language: ISO 639-1 code from Whisper auto-detect, e.g. "hi".
            match_user_language: When True, the system prompt explicitly asks
                Friday to reply in ``detected_language``.
        """
        system_parts: list[str] = [PromptLibrary.FRIDAY_VOICE]
        if persona_description:
            system_parts.append(
                "\nAdditional persona guidance (user-configured):\n"
                + persona_description.strip()
            )
        if match_user_language and detected_language:
            system_parts.append(
                f"\nThe user just spoke in language '{detected_language}'. "
                f"Reply in the same language unless they switch."
            )
        messages: list[dict[str, str]] = [
            {"role": "system", "content": " ".join(system_parts)}
        ]
        messages.extend(history)
        messages.append({"role": "user", "content": user_message})
        return messages

    @staticmethod
    def build_intent_prompt(user_message: str) -> list[dict[str, str]]:
        """Build messages for intent classification."""
        return [
            {"role": "system", "content": PromptLibrary.INTENT_DETECTION},
            {"role": "user", "content": user_message},
        ]

    @staticmethod
    def build_planner_prompt(
        user_message: str,
        available_skills: list[str],
    ) -> list[dict[str, str]]:
        """Build messages for multi-step planning."""
        skills_list = ", ".join(available_skills)
        system_prompt = PromptLibrary.PLANNER.replace(
            "Available skills: open_app, web_search, system_control, file_ops, "
            "reminder, calculator, screenshot, clipboard, weather, news, code, email, calendar.",
            f"Available skills: {skills_list}.",
        )
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]

    @staticmethod
    def build_skill_prompt(
        skill_name: str,
        user_message: str,
        context: str | None = None,
    ) -> list[dict[str, str]]:
        """Build messages for skill-specific reasoning (e.g., code generation)."""
        base = PromptLibrary.SYSTEM_BASE
        if context:
            base += f"\n\nContext: {context}"
        return [
            {"role": "system", "content": base},
            {"role": "user", "content": user_message},
        ]
