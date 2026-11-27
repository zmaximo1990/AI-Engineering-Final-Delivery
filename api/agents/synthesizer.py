"""Persist Appreciation (approved=false) and prepare HITL."""

from __future__ import annotations

import logging

from api.agents.context import public_error
from api.db import session_scope
from api import repository as repo
from api.state import TeacherState

logger = logging.getLogger(__name__)


_INCOMPLETE = "A full refund could not be generated."


async def synthesizer_node(state: TeacherState) -> dict:
    body = (state.get("draft_body") or "").strip()
    score = state.get("draft_score")
    response_id = state.get("response_id")
    validation_passed = bool(state.get("validation_passed"))

    if not body or score is None:
        message = (state.get("last_error") or "").strip() or _INCOMPLETE
        return {
            "last_error": message,
            "final_answer": "",
            "task_completed": True,
            "contributions": [
                {
                    "agent": "synthesizer",
                    "kind": "error",
                    "content": message,
                }
            ],
        }

    appreciation_id = None
    try:
        if response_id is not None:
            async with session_scope() as session:
                row = await repo.create_appreciation(
                    session,
                    response_id=int(response_id),
                    body=body,
                    score=int(score),
                    approved=False,
                )
                appreciation_id = row.id
    except Exception as exc:
        logger.exception("Failed to persist Appreciation")
        return {
            "last_error": public_error(exc),
            "final_answer": body,
            "contributions": [
                {
                    "agent": "synthesizer",
                    "kind": "error",
                    "content": public_error(exc),
                }
            ],
        }

    summary = (
        f"Appreciation draft ready (id={appreciation_id}, score={score}, "
        f"validation_passed={validation_passed}). Waiting for human approval.\n\n{body}"
    )
    return {
        "appreciation_id": appreciation_id,
        "final_answer": summary,
        "contributions": [
            {
                "agent": "synthesizer",
                "kind": "synthesis",
                "content": summary[:2000],
            }
        ],
    }


def route_from_synthesizer(state: TeacherState) -> str:
    """HITL only after a real Appreciation row exists."""
    if state.get("appreciation_id") is not None:
        return "hitl_gate"
    if (state.get("final_answer") or "").strip():
        return "hitl_gate"
    return "end"
