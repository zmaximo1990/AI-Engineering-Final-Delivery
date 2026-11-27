"""Grade-path retriever: load challenge/response/pda from Postgres (no RAG)."""

from __future__ import annotations

import logging
import re
from typing import Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.prebuilt import create_react_agent

from api.agents.context import public_error, user_question
from api.db import session_scope
from api import repository as repo
from api.settings import settings
from api.state import MentorState
from api.tools.domain import get_grade_tools

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You load grading context from Postgres tools only.
Prefer get_response(response_id) when an id is known.
Do not invent rubric or PDA text. Summarize what you loaded.
"""

_RESPONSE_ID = re.compile(
    r"(?:response|respuesta|challenge\s*response)\s*(?:id\s*)?#?\s*(\d+)",
    re.IGNORECASE,
)


async def _load_direct(response_id: int) -> dict | None:
    async with session_scope() as session:
        return await repo.load_grade_context(session, response_id)


def make_retriever_node(get_model: Callable[[], BaseChatModel]):
    async def retriever_node(state: MentorState) -> dict:
        runs = int(state.get("retriever_runs") or 0) + 1
        question = user_question(state)
        response_id = state.get("response_id")
        if response_id is None:
            match = _RESPONSE_ID.search(question)
            if match:
                response_id = int(match.group(1))

        updates: dict = {"retriever_runs": runs}
        try:
            if response_id is not None:
                ctx = await _load_direct(int(response_id))
                if ctx:
                    updates.update(
                        {
                            "response_id": ctx["response_id"],
                            "response_body": ctx["response_body"],
                            "challenge_id": ctx["challenge_id"],
                            "challenge_name": ctx["challenge_name"],
                            "challenge_description": ctx["challenge_description"],
                            "challenge_rubric": ctx["challenge_rubric"],
                            "user_id": ctx["user_id"],
                            "user_pda": ctx["user_pda"],
                            "contributions": [
                                {
                                    "agent": "retriever",
                                    "kind": "retrieve",
                                    "content": (
                                        f"Loaded response={ctx['response_id']} "
                                        f"challenge={ctx['challenge_name']} user={ctx['user_email']}"
                                    ),
                                }
                            ],
                        }
                    )
                    return updates

            # Fallback: ReAct with tools (may discover response ids).
            agent = create_react_agent(get_model(), get_grade_tools())
            instruction = state.get("instruction") or "Load the challenge response to grade."
            result = await agent.ainvoke(
                {
                    "messages": [
                        SystemMessage(content=SYSTEM_PROMPT),
                        HumanMessage(
                            content=(
                                f"User request: {question}\n"
                                f"Instruction: {instruction}\n"
                                f"Known response_id: {response_id}"
                            )
                        ),
                    ]
                },
                {"recursion_limit": settings.specialist_recursion_limit},
            )
            # If still no context, try listing responses without appreciation and pick first.
            if not updates.get("response_body"):
                async with session_scope() as session:
                    rows = await repo.list_responses(session, without_appreciation=True)
                if rows:
                    ctx = await _load_direct(rows[0].id)
                    if ctx:
                        updates.update(
                            {
                                "response_id": ctx["response_id"],
                                "response_body": ctx["response_body"],
                                "challenge_id": ctx["challenge_id"],
                                "challenge_name": ctx["challenge_name"],
                                "challenge_description": ctx["challenge_description"],
                                "challenge_rubric": ctx["challenge_rubric"],
                                "user_id": ctx["user_id"],
                                "user_pda": ctx["user_pda"],
                            }
                        )
            messages = result.get("messages") or []
            summary = ""
            for message in reversed(messages):
                content = getattr(message, "content", None)
                if isinstance(content, str) and content.strip() and getattr(message, "type", "") != "tool":
                    summary = content.strip()
                    break
            updates["contributions"] = [
                {
                    "agent": "retriever",
                    "kind": "retrieve",
                    "content": summary[:1500] or f"retriever run {runs}",
                }
            ]
        except Exception as exc:
            logger.exception("Retriever failed")
            updates["last_error"] = public_error(exc)
            updates["contributions"] = [
                {
                    "agent": "retriever",
                    "kind": "error",
                    "content": public_error(exc),
                }
            ]
        return updates

    return retriever_node
