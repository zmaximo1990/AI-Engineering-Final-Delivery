"""Grade-path supervisor: routes retriever | style_mapper | validator."""

from __future__ import annotations

import logging
from typing import Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from api.agents.context import (
    excerpt,
    has_grade_context,
    has_tone_brief,
    public_error,
    user_question,
)
from api.schemas import SupervisorDecision
from api.settings import settings
from api.state import TeacherState

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You orchestrate grading of a PDA course ChallengeResponse. You do not write the appreciation.

Specialists you may choose:
- retriever: loads challenge (name, description, rubric), student response, and PDA from Postgres. No RAG.
- style_mapper: parses REPNA axes from the PDA and builds a ToneBrief from CoachingStyle playbooks.
- validator: checks that a draft appreciation exists and is valid.

Rules:
- Without grade context (rubric + response + pda), choose retriever.
- With context but without tone_brief, choose style_mapper (never teacher — teacher runs automatically after style_mapper).
- With draft + tone_brief, choose validator.
- instruction is a short task for the specialist, in the user's language.
"""


def normalize_route(choice: str, state: TeacherState) -> str:
    """Rewrite invalid supervisor choices."""
    # Teacher is never chosen directly.
    if choice == "teacher":
        choice = "style_mapper" if not has_tone_brief(state) else "validator"

    if choice not in {"retriever", "style_mapper", "validator"}:
        if not has_grade_context(state):
            choice = "retriever"
        elif not has_tone_brief(state):
            choice = "style_mapper"
        else:
            choice = "validator"

    if choice == "style_mapper" and not has_grade_context(state):
        choice = "retriever"

    if choice == "validator":
        if not has_grade_context(state):
            choice = "retriever"
        elif not has_tone_brief(state) or not (state.get("draft_body") or "").strip():
            choice = "style_mapper" if has_grade_context(state) and not has_tone_brief(state) else "retriever"
            if has_grade_context(state) and not has_tone_brief(state):
                choice = "style_mapper"
            elif has_grade_context(state) and has_tone_brief(state) and not (state.get("draft_body") or "").strip():
                # Need teacher; get there via style_mapper which always chains to teacher.
                # If tone already exists, still need a draft — re-run style_mapper→teacher.
                choice = "style_mapper"

    retriever_runs = int(state.get("retriever_runs") or 0)
    if choice == "retriever" and retriever_runs >= settings.max_specialist_runs and has_grade_context(state):
        choice = "style_mapper" if not has_tone_brief(state) else "validator"

    return choice


def _summary(state: TeacherState, step: int) -> str:
    return (
        f"Step {step} of {settings.max_supervisor_steps}\n"
        f"response_id: {state.get('response_id')}\n"
        f"has_grade_context: {has_grade_context(state)}\n"
        f"has_tone_brief: {has_tone_brief(state)}\n"
        f"has_draft: {bool((state.get('draft_body') or '').strip())}\n"
        f"draft_score: {state.get('draft_score')}\n"
        f"retriever_runs: {state.get('retriever_runs')}\n"
        f"style_mapper_runs: {state.get('style_mapper_runs')}\n"
        f"teacher_runs: {state.get('teacher_runs')}\n"
        f"validation_feedback: {state.get('validation_feedback') or '(none)'}\n\n"
        f"User question:\n{user_question(state)}\n\n"
        f"Challenge: {state.get('challenge_name') or '(none)'}\n"
        f"Rubric excerpt:\n{excerpt(state.get('challenge_rubric') or '', 800) or '(none)'}\n"
        f"Response excerpt:\n{excerpt(state.get('response_body') or '', 800) or '(none)'}\n"
        f"Tone brief:\n{excerpt(str(state.get('tone_brief') or ''), 600) or '(none)'}\n"
        f"Draft excerpt:\n{excerpt(state.get('draft_body') or '', 800) or '(none)'}"
    )


def make_supervisor_node(get_model: Callable[[], BaseChatModel]):
    async def supervisor_node(state: TeacherState) -> dict:
        step = int(state.get("step_count") or 0) + 1
        if step >= settings.max_supervisor_steps:
            return {
                "step_count": step,
                "next_agent": "synthesizer",
                "instruction": "Step cap reached; synthesize with the latest draft.",
                "contributions": [
                    {
                        "agent": "supervisor",
                        "kind": "route",
                        "content": "synthesizer: step cap",
                    }
                ],
            }

        try:
            decision = await get_model().with_structured_output(SupervisorDecision).ainvoke(
                [
                    SystemMessage(content=SYSTEM_PROMPT),
                    HumanMessage(content=_summary(state, step)),
                ]
            )
            parsed = (
                decision
                if isinstance(decision, SupervisorDecision)
                else SupervisorDecision.model_validate(decision)
            )
            choice = parsed.next_agent
            instruction = parsed.instruction.strip()
            reason = parsed.reason.strip()
        except Exception as exc:
            logger.exception("Supervisor failed")
            choice = "retriever" if not has_grade_context(state) else "style_mapper"
            instruction = "Continue grading from available context."
            reason = public_error(exc)

        choice = normalize_route(choice, state)
        instruction = instruction[:500] or "Continue."
        logger.info("Supervisor -> %s (step %s)", choice, step)
        return {
            "step_count": step,
            "next_agent": choice,
            "instruction": instruction,
            "contributions": [
                {
                    "agent": "supervisor",
                    "kind": "route",
                    "content": f"{choice}: {instruction} ({reason})",
                }
            ],
        }

    return supervisor_node


def route_from_supervisor(state: TeacherState) -> str:
    if int(state.get("step_count") or 0) >= settings.max_supervisor_steps:
        return "synthesizer"
    next_agent = state.get("next_agent") or "retriever"
    if next_agent in {"retriever", "style_mapper", "validator", "synthesizer"}:
        return next_agent
    return "retriever"
