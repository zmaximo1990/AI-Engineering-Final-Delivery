"""Grade-path retriever: load challenge/response/pda from Postgres (no RAG)."""

from __future__ import annotations

import json
import logging
from typing import Any, Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.prebuilt import create_react_agent

from api.agents.context import public_error, user_question
from api.settings import settings
from api.state import TeacherState
from api.tools.domain import get_grade_tools
from api.trace_log import append_react, append_trace, format_failure, thread_id_from_config

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You load grading context from Postgres. You have one tool: get_grade_context.

Order:
1. If Known response_id is an integer, pass that response_id. It came from the initial state or a previous load, not from reading the request.
2. If Known response_id is none, copy only values written in the user request:
   - response_id if a response id is present
   - otherwise user_id or email when those are written
   - otherwise user_name, the student name copied from the request
   - challenge_id or the challenge name fragment, when the request names a challenge
   Do not invent ids.
3. Call get_grade_context once with those values. Do not pick the first row of a list.
4. If the tool returns not_found, ambiguous, user_mismatch, or already_appreciated, stop and say so. Do not call the tool again with a different student.

Do not invent rubric or PDA text.
"""

_GRADE_FIELDS = (
    "response_id",
    "response_body",
    "challenge_id",
    "challenge_name",
    "challenge_description",
    "challenge_rubric",
    "user_id",
    "user_pda",
)

_TOOL_ERRORS = {
    "not_found": "No challenge response matched the identifiers in the request. Please, check the challenge name/id, user name/email/id, or the response id.",
    "ambiguous": "More than one challenge response matched. A response id or a challenge name is required.",
    "user_mismatch": "The response id does not belong to the requested student.",
    "already_appreciated": "This response already has an appreciation. No new grade was generated.",
}


def _parse_tool_content(content: Any) -> dict | None:
    if isinstance(content, dict):
        return content
    if isinstance(content, list):
        texts: list[str] = []
        for block in content:
            if isinstance(block, str):
                texts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                texts.append(block["text"])
        return _parse_tool_content("".join(texts))
    if not isinstance(content, str) or not content.strip():
        return None
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _tool_payloads(messages: list[Any]) -> list[dict]:
    payloads: list[dict] = []
    for message in messages:
        if getattr(message, "type", "") != "tool":
            continue
        if getattr(message, "name", "") != "get_grade_context":
            continue
        data = _parse_tool_content(getattr(message, "content", None))
        if data is not None:
            payloads.append(data)
    return payloads


def _grade_payload(payloads: list[dict]) -> dict | None:
    found: dict | None = None
    for data in payloads:
        if data.get("error"):
            continue
        if data.get("response_id") and "user_pda" in data:
            found = data
    return found


def _appreciation_block(payloads: list[dict]) -> dict | None:
    found: dict | None = None
    for data in payloads:
        if data.get("error") == "already_appreciated":
            found = data
    return found


def _already_appreciated_message(data: dict) -> str:
    response_id = data.get("response_id")
    appreciation_id = data.get("appreciation_id")
    score = data.get("score")
    if data.get("approved"):
        return (
            f"Response {response_id} already has an approved appreciation "
            f"(id={appreciation_id}, score={score}). No new grade was generated."
        )
    return (
        f"Response {response_id} already has an appreciation "
        f"(id={appreciation_id}, score={score}) waiting for approval. "
        "No new grade was generated."
    )


def _last_tool_error(payloads: list[dict]) -> str:
    code = ""
    for data in payloads:
        if isinstance(data.get("error"), str):
            code = data["error"]
    if not code:
        return "Grade context was not loaded."
    return _TOOL_ERRORS.get(code, "Grade context was not loaded.")


def make_retriever_node(get_model: Callable[[], BaseChatModel]):
    async def retriever_node(state: TeacherState, config: RunnableConfig) -> dict:
        runs = int(state.get("retriever_runs") or 0) + 1
        question = user_question(state)
        thread_id = thread_id_from_config(config)
        response_id = state.get("response_id")
        known = response_id if response_id is not None else "none"
        updates: dict = {"retriever_runs": runs}
        try:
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
                                f"Known response_id: {known}"
                            )
                        ),
                    ]
                },
                {"recursion_limit": settings.specialist_recursion_limit},
            )
            messages = result.get("messages") or []
            append_react(thread_id, messages, node="retriever")
            summary = ""
            for message in reversed(messages):
                content = getattr(message, "content", None)
                if isinstance(content, str) and content.strip() and getattr(message, "type", "") != "tool":
                    summary = content.strip()
                    break
            payloads = _tool_payloads(messages)
            ctx = _grade_payload(payloads)
            if ctx is None:
                blocked = _appreciation_block(payloads)
                if blocked is not None:
                    message = _already_appreciated_message(blocked)
                    updates["last_error"] = message
                    updates["task_completed"] = True
                    updates["contributions"] = [
                        {
                            "agent": "retriever",
                            "kind": "error",
                            "content": message,
                        }
                    ]
                    return updates
                updates["last_error"] = _last_tool_error(payloads)
                updates["contributions"] = [
                    {
                        "agent": "retriever",
                        "kind": "error",
                        "content": summary[:1500] or updates["last_error"],
                    }
                ]
                return updates
            updates.update({key: ctx[key] for key in _GRADE_FIELDS})
            updates["last_error"] = ""
            updates["contributions"] = [
                {
                    "agent": "retriever",
                    "kind": "retrieve",
                    "content": summary[:1500]
                    or (
                        f"Loaded response={ctx['response_id']} "
                        f"challenge={ctx['challenge_name']} user={ctx['user_email']}"
                    ),
                }
            ]
        except Exception as exc:
            logger.exception("Retriever failed")
            append_trace(format_failure(thread_id, question, exc, node="retriever"))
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


def route_from_retriever(state: TeacherState) -> str:
    """Stop the grade path when context cannot be loaded."""
    if (state.get("last_error") or "").strip():
        return "end"
    return "supervisor"
