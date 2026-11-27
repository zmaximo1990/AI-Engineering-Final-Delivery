"""Classify user intent into semantic_query | tool_query | grade_response."""

from __future__ import annotations

import logging
import re
from typing import Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from api.agents.context import public_error, user_question
from api.schemas import Intent, IntentClassification
from api.state import MentorState

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You classify a mentor request for a PDA Analyst course.

Intents:
- semantic_query: conceptual question about PDA theory, axes, profiles, coaching tone knowledge.
- tool_query: needs database lookup (students, responses, challenges, coaching styles lists).
- grade_response: grade / correct / appreciate a student's ChallengeResponse.

If the user mentions a numeric response id (e.g. response 3, ChallengeResponse #2),
set response_id to that integer for grade_response.
Prefer grade_response when the user asks to calificar / corregir / grade / appreciate.
Prefer tool_query for listar / list / mostrar estudiantes / respuestas pendientes.
Otherwise semantic_query.
"""

_RESPONSE_ID = re.compile(
    r"(?:response|respuesta|challenge\s*response)\s*(?:id\s*)?#?\s*(\d+)",
    re.IGNORECASE,
)
_BARE_ID = re.compile(r"\bid\s*[:=]?\s*(\d+)\b", re.IGNORECASE)


def _heuristic_intent(question: str) -> IntentClassification:
    q = question.lower()
    rid = None
    match = _RESPONSE_ID.search(question) or _BARE_ID.search(question)
    if match:
        rid = int(match.group(1))

    grade_words = ("calific", "correg", "grade", "appreciate", "devoluci", "feedback al alumno")
    tool_words = ("listar", "lista", "mostrar estudiante", "sin appreciation", "pending", "pendiente")
    if any(w in q for w in grade_words) or (rid is not None and "response" in q):
        return IntentClassification(
            intent=Intent.GRADE_RESPONSE,
            reason="Heuristic: grading keywords or response id",
            response_id=rid,
        )
    if any(w in q for w in tool_words):
        return IntentClassification(
            intent=Intent.TOOL_QUERY,
            reason="Heuristic: database listing keywords",
            response_id=rid,
        )
    return IntentClassification(
        intent=Intent.SEMANTIC_QUERY,
        reason="Heuristic: default conceptual query",
        response_id=rid,
    )


def make_intent_classifier(get_model: Callable[[], BaseChatModel]):
    async def intent_classifier(state: MentorState) -> dict:
        question = user_question(state)
        try:
            decision = await get_model().with_structured_output(IntentClassification).ainvoke(
                [
                    SystemMessage(content=SYSTEM_PROMPT),
                    HumanMessage(content=question),
                ]
            )
            parsed = (
                decision
                if isinstance(decision, IntentClassification)
                else IntentClassification.model_validate(decision)
            )
        except Exception as exc:
            logger.exception("Intent classification failed; using heuristic")
            parsed = _heuristic_intent(question)
            parsed = IntentClassification(
                intent=parsed.intent,
                reason=f"{parsed.reason} ({public_error(exc)})",
                response_id=parsed.response_id,
            )

        # Prefer explicit id in the question text.
        match = _RESPONSE_ID.search(question) or _BARE_ID.search(question)
        response_id = parsed.response_id
        if match:
            response_id = int(match.group(1))
        if state.get("response_id") and not response_id:
            response_id = state.get("response_id")

        intent = parsed.intent.value if isinstance(parsed.intent, Intent) else str(parsed.intent)
        logger.info("Intent=%s response_id=%s", intent, response_id)
        return {
            "intent": intent,
            "response_id": response_id,
            "contributions": [
                {
                    "agent": "intent_classifier",
                    "kind": "intent",
                    "content": f"{intent}: {parsed.reason}",
                }
            ],
        }

    return intent_classifier


def route_from_intent(state: MentorState) -> str:
    intent = state.get("intent") or Intent.SEMANTIC_QUERY.value
    if intent == Intent.TOOL_QUERY.value:
        return "tool_agent"
    if intent == Intent.GRADE_RESPONSE.value:
        return "supervisor"
    return "rag_direct"
