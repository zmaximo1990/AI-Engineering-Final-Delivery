"""Teacher drafts an Appreciation using rubric + response + ToneBrief."""

from __future__ import annotations

import logging
from typing import Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from api.agents.context import public_error
from api.schemas import TeacherDraft, ToneBrief
from api.state import TeacherState

logger = logging.getLogger(__name__)


def make_teacher_node(get_model: Callable[[], BaseChatModel]):
    async def teacher_node(state: TeacherState) -> dict:
        runs = int(state.get("teacher_runs") or 0) + 1
        brief_raw = state.get("tone_brief") or {}
        try:
            brief = ToneBrief.model_validate(brief_raw) if brief_raw else None
        except Exception:
            brief = None

        tone_block = (brief.summary if brief else "") or (
            "Use a clear, professional mentoring tone."
        )
        system = (
            "You are a PDA course mentor writing an Appreciation (feedback).\n"
            "Score from 1 to 10 using the rubric.\n"
            "Write the body in markdown in the student's language (Spanish unless asked otherwise).\n"
            "Follow the Tone Brief strictly for tone, length, error signaling, and avoidances.\n\n"
            f"TONE BRIEF:\n{tone_block}"
        )
        human = (
            f"Challenge name: {state.get('challenge_name')}\n\n"
            f"Challenge description:\n{state.get('challenge_description')}\n\n"
            f"Rubric:\n{state.get('challenge_rubric')}\n\n"
            f"Student response:\n{state.get('response_body')}\n"
        )
        try:
            draft = await get_model().with_structured_output(TeacherDraft).ainvoke(
                [SystemMessage(content=system), HumanMessage(content=human)]
            )
            parsed = draft if isinstance(draft, TeacherDraft) else TeacherDraft.model_validate(draft)
        except Exception as exc:
            logger.exception("Teacher failed")
            return {
                "teacher_runs": runs,
                "last_error": public_error(exc),
                "contributions": [
                    {
                        "agent": "teacher",
                        "kind": "error",
                        "content": public_error(exc),
                    }
                ],
            }

        return {
            "teacher_runs": runs,
            "draft_body": parsed.body,
            "draft_score": parsed.score,
            "contributions": [
                {
                    "agent": "teacher",
                    "kind": "draft",
                    "content": f"score={parsed.score}\n{parsed.body[:1500]}",
                }
            ],
        }

    return teacher_node
