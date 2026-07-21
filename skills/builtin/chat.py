"""
skills/builtin/chat.py – Conversational Skill
==============================================
Handles the ``chat`` intent by forwarding the user's utterance (plus any
optional conversation history) to the LLM and returning the assistant
reply.  ChatSkill stays deliberately thin – conversation history, memory,
and persona tuning all live upstream in the orchestrator / prompt library.

The LLM instance is injected via :meth:`bind_llm` (called by the
:class:`~core.orchestrator.Orchestrator` during pipeline setup) so that the
skill remains pluggable and easy to test with :class:`~llm.mock.MockLLM`.

Team: Skills Team
Phase: 2 (Implementation)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from skills.base import Skill

if TYPE_CHECKING:
    from llm.base import BaseLLM


class ChatSkill(Skill):
    """
    Conversational fallback skill.

    Parameters accepted:
        - ``message``  (str)  : The user's utterance to respond to.
        - ``history``  (list) : Optional list of ``{role, content}`` dicts.
    """

    name = "chat"
    description = "Conversational replies for general questions and chat."
    version = "0.1.0"
    enabled = True

    def __init__(self) -> None:
        super().__init__()
        self._llm: BaseLLM | None = None

    def bind_llm(self, llm: BaseLLM) -> None:
        """Inject the LLM instance used by :meth:`execute`."""
        self._llm = llm

    def validate_parameters(self, parameters: dict[str, Any]) -> bool:
        message = parameters.get("message")
        if message is None:
            raise ValueError("ChatSkill requires a 'message' parameter")
        if not isinstance(message, str):
            raise ValueError("ChatSkill 'message' must be a string")
        history = parameters.get("history", [])
        if not isinstance(history, list):
            raise ValueError("ChatSkill 'history' must be a list if provided")
        return True

    async def execute(self, parameters: dict[str, Any]) -> str:
        if self._llm is None:
            raise RuntimeError("ChatSkill has no bound LLM; call bind_llm() first")

        from llm.prompts import PromptLibrary

        message: str = parameters["message"]
        history: list[dict[str, str]] = list(parameters.get("history", []))

        # Optional voice-mode persona / language hooks.  Absent in the text
        # mode orchestrator path; present in the voice loop.
        persona = parameters.get("persona_description")
        detected_lang = parameters.get("detected_language")
        match_lang = bool(parameters.get("match_user_language", False))

        if persona or detected_lang:
            messages = PromptLibrary.build_voice_prompt(
                history=history,
                user_message=message,
                persona_description=persona,
                detected_language=detected_lang,
                match_user_language=match_lang,
            )
        else:
            messages = PromptLibrary.build_conversation_prompt(history, message)

        response = await self._llm.complete(
            messages=messages,
            temperature=self._llm.temperature,
            max_tokens=self._llm.max_tokens,
        )
        return response.content
