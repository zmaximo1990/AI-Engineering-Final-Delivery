"""Typed CRUD helpers over the domain models."""

from __future__ import annotations

import re
from typing import Any

from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from api.models import Appreciation, Challenge, ChallengeResponse, CoachingStyle, User
from api.settings import settings
from api.schemas import (
    ChallengeOut,
    ChallengeResponseOut,
    CoachingStyleOut,
    UserOut,
)


def user_to_out(user: User) -> UserOut:
    return UserOut(
        id=user.id,
        name=user.name,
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
    """
    Create a new appreciation for a response. If the appreciation already exists, update it.
    """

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


def _grade_package(out: ChallengeResponseOut) -> dict[str, Any] | None:
    if out.challenge is None or out.user is None:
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


def _name_tokens(name: str) -> list[str]:
    """Words of 4+ characters. Short tokens like 'PDA' or 'del' are too broad."""
    return [token for token in re.findall(r"[0-9A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+", name) if len(token) >= 4]


def _ilike_pattern(token: str) -> str:
    escaped = token.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def _fulltext_name(column, phrase: str):
    """Spanish full-text match. unaccent runs on the stored name and the phrase."""
    document = func.to_tsvector("spanish", func.unaccent(column))
    query = func.plainto_tsquery("spanish", func.unaccent(phrase))
    return document.bool_op("@@")(query)


def _already_appreciated(row: Appreciation, response_id: int) -> dict[str, Any]:
    return {
        "error": "already_appreciated",
        "response_id": response_id,
        "appreciation_id": row.id,
        "score": row.score,
        "approved": row.approved,
    }


async def _appreciation_for(session: AsyncSession, response_id: int) -> Appreciation | None:
    result = await session.execute(
        select(Appreciation).where(Appreciation.response_id == response_id)
    )
    return result.scalar_one_or_none()


async def load_grade_context(session: AsyncSession, response_id: int) -> dict[str, Any] | None:
    """Load challenge + response + user/pda package for the grade path."""
    out = await get_response(session, response_id)
    if out is None:
        return None
    return _grade_package(out)


async def find_grade_context(
    session: AsyncSession,
    *,
    response_id: int | None = None,
    user_id: int | None = None,
    email: str | None = None,
    user_name: str | None = None,
    challenge_id: int | None = None,
    challenge_name: str | None = None,
) -> dict[str, Any]:
    """Resolve one grade package from identifiers. Never picks an arbitrary row."""
    email_norm = (email or "").strip()
    user_name_norm = (user_name or "").strip()
    challenge_name_norm = (challenge_name or "").strip()
    use_fulltext = settings.use_fulltext_search
    if response_id is not None:
        out = await get_response(session, response_id)
        if out is None or out.user is None:
            return {"error": "not_found"}
        if user_id is not None and out.user.id != user_id:
            return {"error": "user_mismatch"}
        if email_norm and out.user.email.strip().casefold() != email_norm.casefold():
            return {"error": "user_mismatch"}
        existing = await _appreciation_for(session, out.id)
        if existing is not None:
            return _already_appreciated(existing, out.id)
        package = _grade_package(out)
        return package if package is not None else {"error": "not_found"}

    if user_id is None and not email_norm and not user_name_norm:
        return {"error": "not_found"}

    stmt = (
        select(ChallengeResponse)
        .join(User, ChallengeResponse.user_id == User.id)
        .join(Challenge, ChallengeResponse.challenge_id == Challenge.id)
        .options(
            selectinload(ChallengeResponse.challenge),
            selectinload(ChallengeResponse.user),
        )
        .order_by(ChallengeResponse.id)
    )
    if user_id is not None:
        stmt = stmt.where(User.id == user_id)
    if email_norm:
        stmt = stmt.where(func.lower(User.email) == email_norm.casefold())
    if challenge_id is not None:
        stmt = stmt.where(Challenge.id == challenge_id)
    # Fulltext on both names. The student name also accepts a trigram match,
    # so a short form like "Maxi" reaches "Maximo" after stemming fails.
    # Challenge names stay lexeme-only: "eje del riesgo" must not pull other ejes.
    if use_fulltext:
        if user_name_norm:
            stmt = stmt.where(
                or_(
                    _fulltext_name(User.name, user_name_norm),
                    func.word_similarity(
                        func.unaccent(user_name_norm),
                        func.unaccent(User.name),
                    )
                    > settings.name_fuzzy_threshold,
                )
            )
        if challenge_name_norm:
            stmt = stmt.where(_fulltext_name(Challenge.name, challenge_name_norm))
    else:
        # Use ILIKE for name matching on User and Challenge.
        for token in _name_tokens(user_name_norm):
            stmt = stmt.where(User.name.ilike(_ilike_pattern(token), escape="\\"))
        for token in _name_tokens(challenge_name_norm):
            stmt = stmt.where(Challenge.name.ilike(_ilike_pattern(token), escape="\\"))

    result = await session.execute(stmt)
    rows = list(result.scalars().unique().all())
    if not rows:
        return {"error": "not_found"}
    if len(rows) > 1:
        return {
            "error": "ambiguous",
            "matches": [
                {
                    "id": row.id,
                    "email": row.user.email if row.user is not None else "",
                    "challenge_name": row.challenge.name if row.challenge is not None else "",
                }
                for row in rows
            ],
        }
    row = rows[0]
    existing = await _appreciation_for(session, row.id)
    if existing is not None:
        return _already_appreciated(existing, row.id)
    package = _grade_package(response_to_out(row))
    return package if package is not None else {"error": "not_found"}
