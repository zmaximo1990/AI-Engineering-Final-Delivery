"""Domain tables for the PDA mentor (Postgres)."""

from __future__ import annotations

from typing import Any

from sqlalchemy import Boolean, CheckConstraint, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Declarative base for domain models."""


class User(Base):
    """Student with an optional PDA report text."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    first_name: Mapped[str] = mapped_column(String(120), nullable=False)
    last_name: Mapped[str] = mapped_column(String(120), nullable=False)
    email: Mapped[str] = mapped_column(String(200), unique=True, nullable=False)
    pda: Mapped[str] = mapped_column(Text, nullable=False, default="")

    responses: Mapped[list[ChallengeResponse]] = relationship(back_populates="user")


class Challenge(Base):
    """Practical lesson with rubric text as source of truth for grading."""

    __tablename__ = "challenges"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200), unique=True, nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    rubric: Mapped[str] = mapped_column(Text, nullable=False, default="")

    responses: Mapped[list[ChallengeResponse]] = relationship(back_populates="challenge")


class ChallengeResponse(Base):
    """Student answer to a challenge (markdown body)."""

    __tablename__ = "challenge_responses"
    __table_args__ = (
        UniqueConstraint("challenge_id", "user_id", name="uq_response_challenge_user"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    body: Mapped[str] = mapped_column(Text, nullable=False, default="")
    challenge_id: Mapped[int] = mapped_column(ForeignKey("challenges.id"), nullable=False, index=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False, index=True)

    challenge: Mapped[Challenge] = relationship(back_populates="responses")
    user: Mapped[User] = relationship(back_populates="responses")
    appreciation: Mapped[Appreciation | None] = relationship(
        back_populates="response",
        uselist=False,
    )


class Appreciation(Base):
    """Teacher feedback draft; approved via HITL endpoint."""

    __tablename__ = "appreciations"
    __table_args__ = (
        CheckConstraint("score >= 1 AND score <= 10", name="ck_appreciation_score"),
        UniqueConstraint("response_id", name="uq_appreciation_response"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    body: Mapped[str] = mapped_column(Text, nullable=False)
    score: Mapped[int] = mapped_column(Integer, nullable=False)
    approved: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    response_id: Mapped[int] = mapped_column(
        ForeignKey("challenge_responses.id"),
        nullable=False,
        index=True,
    )

    response: Mapped[ChallengeResponse] = relationship(back_populates="appreciation")


class CoachingStyle(Base):
    """Playbook describing how to phrase feedback for a PDA profile."""

    __tablename__ = "coaching_styles"

    id: Mapped[int] = mapped_column(primary_key=True)
    style_id: Mapped[str] = mapped_column(String(120), unique=True, nullable=False)
    title: Mapped[str] = mapped_column(String(300), nullable=False, default="")
    body: Mapped[str] = mapped_column(Text, nullable=False, default="")
    style_tags: Mapped[list[Any]] = mapped_column(JSONB, nullable=False, default=list)
    applies_when: Mapped[str] = mapped_column(Text, nullable=False, default="")
    axes_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
