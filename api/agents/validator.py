"""Pydantic validation of grade-path draft before synthesis."""

from __future__ import annotations

from pydantic import ValidationError

from api.agents.context import has_grade_context, has_tone_brief
from api.schemas import TeacherDraft, ToneBrief
from api.settings import settings
from api.state import TeacherState


def validator_node(state: TeacherState) -> dict:
    feedback: list[str] = []

    if not has_grade_context(state):
        feedback.append("Missing grade context (rubric/response/pda). Send retriever.")
    if not has_tone_brief(state):
        feedback.append("Missing tone_brief. Send style_mapper.")
    else:
        try:
            ToneBrief.model_validate(state.get("tone_brief") or {})
        except ValidationError as exc:
            feedback.append(f"Invalid tone_brief: {exc}")

    body = (state.get("draft_body") or "").strip()
    score = state.get("draft_score")
    if not body:
        feedback.append("Missing draft body. Need style_mapper→teacher.")
    else:
        try:
            TeacherDraft.model_validate({"body": body, "score": score})
        except ValidationError as exc:
            feedback.append(f"Invalid teacher draft: {exc}")

    passed = not feedback
    text = "ok" if passed else "; ".join(feedback)
    return {
        "validation_passed": passed,
        "validation_feedback": text,
        "contributions": [
            {
                "agent": "validator",
                "kind": "validation",
                "content": text,
            }
        ],
    }


def route_from_validator(state: TeacherState) -> str:
    if state.get("validation_passed"):
        return "synthesizer"
    if int(state.get("step_count") or 0) >= settings.max_supervisor_steps:
        return "synthesizer"

    teacher_runs = int(state.get("teacher_runs") or 0)
    retriever_runs = int(state.get("retriever_runs") or 0)
    limit = settings.max_specialist_runs
    feedback = (state.get("validation_feedback") or "").lower()

    can_retry = (
        (teacher_runs < limit and ("draft" in feedback or "tone" in feedback or "style" in feedback))
        or (retriever_runs < limit and "retriever" in feedback)
        or (teacher_runs < limit)
    )
    if can_retry:
        return "supervisor"
    return "synthesizer"
