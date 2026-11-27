"""HITL gate after synthesizer: interrupt until approve endpoint resumes."""

from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from api.db import session_scope
from api import repository as repo
from api.state import TeacherState


async def hitl_gate_node(state: TeacherState) -> dict[str, Any]:
    """Pause until ``POST /tasks/{id}/approve`` resumes with approved=true."""
    decision = interrupt(
        {
            "type": "approve_appreciation",
            "reason": "Human must approve the Appreciation before it is marked approved.",
            "response_id": state.get("response_id"),
            "appreciation_id": state.get("appreciation_id"),
            "score": state.get("draft_score"),
            "preview": (state.get("draft_body") or "")[:500],
        }
    )

    approved = True
    if isinstance(decision, dict) and decision.get("approved") is False:
        approved = False

    response_id = state.get("response_id")
    final = state.get("final_answer") or state.get("draft_body") or ""

    if approved and response_id is not None:
        async with session_scope() as session:
            await repo.approve_appreciation(session, int(response_id))
        final = f"[APPROVED]\n{final}"
        return {
            "final_answer": final,
            "task_completed": True,
        }

    return {
        "final_answer": f"[REJECTED]\n{final}",
        "task_completed": True,
        "last_error": "Human rejected the appreciation.",
    }
