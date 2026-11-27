"""Typed CRUD helpers over the domain models."""

from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from api.models import Appreciation, Challenge, ChallengeResponse, CoachingStyle, User
from api.schemas import (
    ChallengeOut,
    ChallengeResponseOut,
    CoachingStyleOut,
    UserOut,
)


def user_to_out(user: User) -> UserOut:
    return UserOut(
        id=user.id,
        first_name=user.first_name,
        last_name=user.last_name,
        email=user.email,
        pda=user.pda or "",
    )


def challenge_to_out(challenge: Challenge) -> ChallengeOut:
    return ChallengeOut(
        id=challenge.id,
        name=challenge.name,
        description=challenge.description,
        rubric=challenge.rubric,
    )


def response_to_out(response: ChallengeResponse, *, include_relations: bool = True) -> ChallengeResponseOut:
    payload = ChallengeResponseOut(
        id=response.id,
        body=response.body,
        challenge_id=response.challenge_id,
        user_id=response.user_id,
    )
    if include_relations:
        if response.challenge is not None:
            payload.challenge = challenge_to_out(response.challenge)
        if response.user is not None:
            payload.user = user_to_out(response.user)
    return payload


def coaching_to_out(style: CoachingStyle) -> CoachingStyleOut:
    tags = style.style_tags if isinstance(style.style_tags, list) else []
    return CoachingStyleOut(
        id=style.id,
        style_id=style.style_id,
        title=style.title,
        body=style.body,
        style_tags=[str(t) for t in tags],
        applies_when=style.applies_when or "",
        axes_json=style.axes_json,
    )


async def count_users(session: AsyncSession) -> int:
    result = await session.execute(select(User.id))
    return len(result.scalars().all())


async def count_challenges(session: AsyncSession) -> int:
    result = await session.execute(select(Challenge.id))
    return len(result.scalars().all())


async def list_students(session: AsyncSession) -> list[UserOut]:
    result = await session.execute(
        select(User).where(User.pda != "").order_by(User.id)
    )
    return [user_to_out(u) for u in result.scalars().all()]


async def get_student(
    session: AsyncSession,
    *,
    user_id: int | None = None,
    email: str | None = None,
) -> UserOut | None:
    stmt = select(User)
    if user_id is not None:
        stmt = stmt.where(User.id == user_id)
    elif email:
        stmt = stmt.where(User.email == email)
    else:
        return None
    result = await session.execute(stmt)
    user = result.scalar_one_or_none()
    return user_to_out(user) if user else None


async def get_challenge(
    session: AsyncSession,
    *,
    challenge_id: int | None = None,
    name: str | None = None,
) -> ChallengeOut | None:
    stmt = select(Challenge)
    if challenge_id is not None:
        stmt = stmt.where(Challenge.id == challenge_id)
    elif name:
        stmt = stmt.where(Challenge.name == name)
    else:
        return None
    result = await session.execute(stmt)
    challenge = result.scalar_one_or_none()
    return challenge_to_out(challenge) if challenge else None


async def get_response(session: AsyncSession, response_id: int) -> ChallengeResponseOut | None:
    result = await session.execute(
        select(ChallengeResponse)
        .where(ChallengeResponse.id == response_id)
        .options(
            selectinload(ChallengeResponse.challenge),
            selectinload(ChallengeResponse.user),
            selectinload(ChallengeResponse.appreciation),
        )
    )
    response = result.scalar_one_or_none()
    return response_to_out(response) if response else None


async def list_responses(
    session: AsyncSession,
    *,
    without_appreciation: bool = False,
    pending_approval: bool = False,
    approved_only: bool = False,
) -> list[ChallengeResponseOut]:
    stmt = (
        select(ChallengeResponse)
        .options(
            selectinload(ChallengeResponse.challenge),
            selectinload(ChallengeResponse.user),
            selectinload(ChallengeResponse.appreciation),
        )
        .order_by(ChallengeResponse.id)
    )
    result = await session.execute(stmt)
    rows = list(result.scalars().all())
    filtered: list[ChallengeResponse] = []
    for row in rows:
        appreciation = row.appreciation
        if without_appreciation and appreciation is not None:
            continue
        if pending_approval:
            if appreciation is None or appreciation.approved:
                continue
        if approved_only:
            if appreciation is None or not appreciation.approved:
                continue
        filtered.append(row)
    return [response_to_out(r) for r in filtered]


async def list_coaching_styles(session: AsyncSession) -> list[CoachingStyleOut]:
    result = await session.execute(select(CoachingStyle).order_by(CoachingStyle.style_id))
    return [coaching_to_out(s) for s in result.scalars().all()]


async def get_coaching_style(
    session: AsyncSession,
    *,
    style_id: str | None = None,
    row_id: int | None = None,
) -> CoachingStyleOut | None:
    stmt = select(CoachingStyle)
    if row_id is not None:
        stmt = stmt.where(CoachingStyle.id == row_id)
    elif style_id:
        stmt = stmt.where(CoachingStyle.style_id == style_id)
    else:
        return None
    result = await session.execute(stmt)
    style = result.scalar_one_or_none()
    return coaching_to_out(style) if style else None


async def create_appreciation(
    session: AsyncSession,
    *,
    response_id: int,
    body: str,
    score: int,
    approved: bool = False,
) -> Appreciation:
    existing = await session.execute(
        select(Appreciation).where(Appreciation.response_id == response_id)
    )
    row = existing.scalar_one_or_none()
    if row is not None:
        row.body = body
        row.score = score
        row.approved = approved
        await session.flush()
        return row
    row = Appreciation(
        response_id=response_id,
        body=body,
        score=score,
        approved=approved,
    )
    session.add(row)
    await session.flush()
    return row


async def approve_appreciation(session: AsyncSession, response_id: int) -> Appreciation | None:
    result = await session.execute(
        select(Appreciation).where(Appreciation.response_id == response_id)
    )
    row = result.scalar_one_or_none()
    if row is None:
        return None
    row.approved = True
    await session.flush()
    return row


async def load_grade_context(session: AsyncSession, response_id: int) -> dict[str, Any] | None:
    """Load challenge + response + user/pda package for the grade path."""
    out = await get_response(session, response_id)
    if out is None or out.challenge is None or out.user is None:
        return None
    return {
        "response_id": out.id,
        "response_body": out.body,
        "challenge_id": out.challenge.id,
        "challenge_name": out.challenge.name,
        "challenge_description": out.challenge.description,
        "challenge_rubric": out.challenge.rubric,
        "user_id": out.user.id,
        "user_email": out.user.email,
        "user_pda": out.user.pda,
    }
