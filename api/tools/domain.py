"""Postgres-backed tools with Pydantic args/returns."""

from __future__ import annotations

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from api.db import session_scope
from api import repository as repo


class EmptyArgs(BaseModel):
    pass


class StudentLookupArgs(BaseModel):
    user_id: int | None = None
    email: str | None = None


class ResponseIdArgs(BaseModel):
    response_id: int = Field(..., ge=1)


class GradeContextArgs(BaseModel):
    response_id: int | None = Field(
        default=None,
        ge=1,
        description="ChallengeResponse id when the user request names one.",
    )
    user_id: int | None = Field(
        default=None,
        ge=1,
        description="User id when the user request names one.",
    )
    email: str | None = Field(
        default=None,
        description="Student email when the user request names one.",
    )
    user_name: str | None = Field(
        default=None,
        description="Student name copied from the user request when no id or email is written.",
    )
    challenge_id: int | None = Field(
        default=None,
        ge=1,
        description="Challenge id when the user request names one.",
    )
    challenge_name: str | None = Field(
        default=None,
        description="Challenge name or fragment copied from the user request.",
    )


class ListResponsesArgs(BaseModel):
    without_appreciation: bool = False
    pending_approval: bool = False
    approved_only: bool = False


class ChallengeLookupArgs(BaseModel):
    challenge_id: int | None = None
    name: str | None = None


class CoachingLookupArgs(BaseModel):
    style_id: str | None = None
    row_id: int | None = None


async def _list_students() -> dict:
    async with session_scope() as session:
        rows = await repo.list_students(session)
    return {"students": [r.model_dump() for r in rows]}


async def _get_student(user_id: int | None = None, email: str | None = None) -> dict:
    async with session_scope() as session:
        row = await repo.get_student(session, user_id=user_id, email=email)
    if row is None:
        return {"error": "student_not_found"}
    return row.model_dump()


async def _get_grade_context(
    response_id: int | None = None,
    user_id: int | None = None,
    email: str | None = None,
    challenge_id: int | None = None,
    challenge_name: str | None = None,
    user_name: str | None = None,
) -> dict:
    async with session_scope() as session:
        return await repo.find_grade_context(
            session,
            response_id=response_id,
            user_id=user_id,
            email=email,
            challenge_id=challenge_id,
            challenge_name=challenge_name,
            user_name=user_name,
        )


async def _get_response(response_id: int) -> dict:
    async with session_scope() as session:
        row = await repo.get_response(session, response_id)
    if row is None:
        return {"error": "response_not_found"}
    return row.model_dump()


async def _list_responses(
    without_appreciation: bool = False,
    pending_approval: bool = False,
    approved_only: bool = False,
) -> dict:
    async with session_scope() as session:
        rows = await repo.list_responses(
            session,
            without_appreciation=without_appreciation,
            pending_approval=pending_approval,
            approved_only=approved_only,
        )
    return {"responses": [r.model_dump() for r in rows]}


async def _get_challenge(challenge_id: int | None = None, name: str | None = None) -> dict:
    async with session_scope() as session:
        row = await repo.get_challenge(session, challenge_id=challenge_id, name=name)
    if row is None:
        return {"error": "challenge_not_found"}
    return row.model_dump()


async def _list_coaching_styles() -> dict:
    async with session_scope() as session:
        rows = await repo.list_coaching_styles(session)
    return {"styles": [r.model_dump() for r in rows]}


async def _get_coaching_style(style_id: str | None = None, row_id: int | None = None) -> dict:
    async with session_scope() as session:
        row = await repo.get_coaching_style(session, style_id=style_id, row_id=row_id)
    if row is None:
        return {"error": "coaching_style_not_found"}
    return row.model_dump()


def get_grade_tools() -> list[StructuredTool]:
    """Tools for the grade-path retriever node (Postgres only)."""
    return [
        StructuredTool.from_function(
            coroutine=_get_grade_context,
            name="get_grade_context",
            description=(
                "Load the single ChallengeResponse to grade. Pass only identifiers written "
                "in the user request: response_id, or user_id/email, or user_name when the "
                "request names a student without an id or email, plus challenge_id or "
                "challenge_name when a challenge is named. Returns the response, rubric, and "
                "PDA, or an error of not_found, ambiguous, user_mismatch, or already_appreciated."
            ),
            args_schema=GradeContextArgs,
        ),
    ]


def get_tool_query_tools() -> list[StructuredTool]:
    """Tools for tool_query intent (Postgres + optional search_knowledge)."""
    from api.tools.knowledge import search_knowledge_tool

    return [
        StructuredTool.from_function(
            coroutine=_list_students,
            name="list_students",
            description="List students that have a non-empty PDA report.",
            args_schema=EmptyArgs,
        ),
        StructuredTool.from_function(
            coroutine=_get_student,
            name="get_student",
            description="Load a User by id or email (includes pda text).",
            args_schema=StudentLookupArgs,
        ),
        StructuredTool.from_function(
            coroutine=_get_response,
            name="get_response",
            description="Load a ChallengeResponse by id, including Challenge and User.",
            args_schema=ResponseIdArgs,
        ),
        StructuredTool.from_function(
            coroutine=_list_responses,
            name="list_responses",
            description="List responses; filters: without_appreciation, pending_approval, approved_only.",
            args_schema=ListResponsesArgs,
        ),
        StructuredTool.from_function(
            coroutine=_get_challenge,
            name="get_challenge",
            description="Load a Challenge by id or name.",
            args_schema=ChallengeLookupArgs,
        ),
        StructuredTool.from_function(
            coroutine=_list_coaching_styles,
            name="list_coaching_styles",
            description="List coaching playbooks stored in Postgres.",
            args_schema=EmptyArgs,
        ),
        StructuredTool.from_function(
            coroutine=_get_coaching_style,
            name="get_coaching_style",
            description="Load one coaching playbook by style_id or row id.",
            args_schema=CoachingLookupArgs,
        ),
        search_knowledge_tool,
    ]
