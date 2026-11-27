"""Shared helpers for agent nodes."""

from __future__ import annotations

from api.settings import settings
from api.state import TeacherState


def user_question(state: TeacherState) -> str:
    messages = state.get("messages") or []
    for message in messages:
        content = getattr(message, "content", None)
        if isinstance(content, str) and content.strip():
            return content.strip()
    return ""


def excerpt(text: str, limit: int | None = None) -> str:
    limit = limit or settings.artifact_excerpt_chars
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def public_error(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def has_grade_context(state: TeacherState) -> bool:
    return bool(
        (state.get("challenge_rubric") or "").strip()
        and (state.get("response_body") or "").strip()
        and (state.get("user_pda") or "").strip()
    )


def has_tone_brief(state: TeacherState) -> bool:
    brief = state.get("tone_brief") or {}
    if not isinstance(brief, dict):
        return False
    return bool((brief.get("summary") or "").strip())
