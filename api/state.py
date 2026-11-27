"""Shared LangGraph state for the PDA mentor."""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import HumanMessage
from langgraph.graph.message import MessagesState


class Contribution(TypedDict):
    agent: str
    kind: Literal[
        "intent",
        "route",
        "retrieve",
        "style",
        "draft",
        "validation",
        "synthesis",
        "rag",
        "tool",
        "error",
    ]
    content: str


def add_contributions(
    left: list[Contribution] | None,
    right: list[Contribution] | None,
) -> list[Contribution]:
    return [*(left or ()), *(right or ())]


class TeacherState(MessagesState):
    """Conversation plus grade-path artifacts."""

    intent: str
    next_agent: str
    instruction: str
    step_count: int
    task_completed: bool

    # Grade context (from Postgres via retriever)
    response_id: int | None
    response_body: str
    challenge_id: int | None
    challenge_name: str
    challenge_description: str
    challenge_rubric: str
    user_id: int | None
    user_pda: str

    tone_brief: dict[str, Any]
    draft_body: str
    draft_score: int | None
    appreciation_id: int | None

    validation_feedback: str
    validation_passed: bool
    last_error: str
    retriever_runs: int
    teacher_runs: int
    style_mapper_runs: int

    final_answer: str
    contributions: Annotated[list[Contribution], add_contributions]


def initial_state(question: str, *, response_id: int | None = None) -> TeacherState:
    return {
        "messages": [HumanMessage(content=question)],
        "intent": "",
        "next_agent": "",
        "instruction": "",
        "step_count": 0,
        "task_completed": False,
        "response_id": response_id,
        "response_body": "",
        "challenge_id": None,
        "challenge_name": "",
        "challenge_description": "",
        "challenge_rubric": "",
        "user_id": None,
        "user_pda": "",
        "tone_brief": {},
        "draft_body": "",
        "draft_score": None,
        "appreciation_id": None,
        "validation_feedback": "",
        "validation_passed": False,
        "last_error": "",
        "retriever_runs": 0,
        "teacher_runs": 0,
        "style_mapper_runs": 0,
        "final_answer": "",
        "contributions": [],
    }
