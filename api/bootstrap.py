"""Idempotent bootstrap: domain fixtures + optional RAG ingest."""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy import select

from api.db import create_tables, session_scope
from api.models import Challenge, ChallengeResponse, CoachingStyle, User
from api.rag.ingest import ingest_corpus_async
from api.rag.retriever import HybridRetriever
from api.rag.vectorstore import collection_count
from api.settings import settings

logger = logging.getLogger(__name__)


def _strip_frontmatter(raw: str) -> tuple[dict[str, Any], str]:
    if not raw.startswith("---"):
        return {}, raw
    parts = raw.split("---", 2)
    if len(parts) < 3:
        return {}, raw
    meta = yaml.safe_load(parts[1]) or {}
    body = parts[2].lstrip("\n")
    return meta if isinstance(meta, dict) else {}, body


def _load_users_from_csv() -> list[tuple[str, str, str, str]]:
    """Read personal data from data/users.csv and the PDA body from data/pdas/."""
    path = settings.users_csv
    if not path.is_file():
        logger.warning("Users CSV missing: %s", path)
        return []

    rows: list[tuple[str, str, str, str]] = []
    with path.open(encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            first = (raw.get("first_name") or "").strip()
            last = (raw.get("last_name") or "").strip()
            email = (raw.get("email") or "").strip()
            pda_name = Path((raw.get("pda") or "").strip()).name
            if not first or not email or not pda_name:
                logger.warning("Skipping user row missing first_name, email, or pda")
                continue
            pda_path = settings.pdas_dir / pda_name
            if not pda_path.is_file():
                logger.warning("PDA file missing for %s: %s", email, pda_path)
                continue
            rows.append((first, last, email, pda_path.read_text(encoding="utf-8")))
    return rows


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        logger.warning("CSV missing: %s", path)
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _load_challenges_from_csv() -> list[tuple[str, str, str, str]]:
    """Return rubric filename, description, challenge name, and rubric body."""
    rows: list[tuple[str, str, str, str]] = []
    for raw in _read_csv_rows(settings.challenges_csv):
        rubric_name = Path((raw.get("rubric") or "").strip()).name
        description = (raw.get("description") or "").strip()
        if not rubric_name or not description:
            logger.warning("Skipping challenge row missing rubric or description")
            continue
        rubric_path = settings.rubrics_dir / rubric_name
        if not rubric_path.is_file():
            logger.warning("Rubric file missing: %s", rubric_path)
            continue
        raw_text = rubric_path.read_text(encoding="utf-8")
        front, body = _strip_frontmatter(raw_text)
        title = str(front.get("title") or rubric_path.stem).strip()
        name = title[:200] or rubric_path.stem
        rows.append((rubric_name, description, name, body.strip() or raw_text))
    return rows


def _load_responses_from_csv() -> list[tuple[str, str, str]]:
    """Return email, rubric filename, and response body. Skips duplicate pairs."""
    rows: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    for raw in _read_csv_rows(settings.responses_csv):
        email = (raw.get("user") or "").strip()
        rubric_name = Path((raw.get("challenge") or "").strip()).name
        response_name = Path((raw.get("response") or "").strip()).name
        if not email or not rubric_name or not response_name:
            logger.warning("Skipping response row missing user, challenge, or response")
            continue
        key = (email, rubric_name)
        if key in seen:
            logger.warning("Skipping duplicate response for %s / %s", email, rubric_name)
            continue
        response_path = settings.responses_dir / response_name
        if not response_path.is_file():
            logger.warning("Response file missing for %s: %s", email, response_path)
            continue
        seen.add(key)
        rows.append((email, rubric_name, response_path.read_text(encoding="utf-8")))
    return rows


async def seed_domain() -> dict[str, int]:
    """Load users, challenges, coaching styles, and responses if DB is empty."""
    logger.info("Seeding domain")
    await create_tables()
    logger.info("Tables created")
    counts = {
        "users": 0,
        "challenges": 0,
        "coaching_styles": 0,
        "responses": 0,
    }

    async with session_scope() as session:
        existing_users = (await session.execute(select(User.id))).scalars().all()
        existing_challenges = (await session.execute(select(Challenge.id))).scalars().all()
        existing_responses = (await session.execute(select(ChallengeResponse.id))).scalars().all()
        existing_styles = (await session.execute(select(CoachingStyle.id))).scalars().all()

        if not existing_styles:
            logger.info("Seeding coaching styles")
            for path in sorted(settings.coaching_styles_dir.glob("*.md")):
                if path.name.lower() == "readme.md":
                    continue
                raw = path.read_text(encoding="utf-8")
                front, body = _strip_frontmatter(raw)
                style_id = str(front.get("style_id") or path.stem)
                title = str(front.get("title") or style_id)
                tags = front.get("style_tags") or []
                if not isinstance(tags, list):
                    tags = [str(tags)]
                applies = str(front.get("applies_when") or "")
                axes = front.get("axes_json")
                if axes is not None and not isinstance(axes, dict):
                    axes = None
                session.add(
                    CoachingStyle(
                        style_id=style_id,
                        title=title,
                        body=body.strip() or raw,
                        style_tags=tags,
                        applies_when=applies,
                        axes_json=axes,
                    )
                )
                counts["coaching_styles"] += 1

        if not existing_users:
            logger.info("Seeding users")
            for first, last, email, pda_text in _load_users_from_csv():
                session.add(
                    User(
                        first_name=first,
                        last_name=last,
                        email=email,
                        pda=pda_text,
                    )
                )
                counts["users"] += 1

        challenge_rows: list[tuple[str, str, str, str]] = []
        if not existing_challenges or not existing_responses:
            challenge_rows = _load_challenges_from_csv()

        if not existing_challenges:
            logger.info("Seeding challenges")
            for _rubric_name, description, name, rubric_body in challenge_rows:
                session.add(
                    Challenge(
                        name=name,
                        description=description,
                        rubric=rubric_body,
                    )
                )
                counts["challenges"] += 1

        await session.flush()

        users = list((await session.execute(select(User))).scalars().all())
        challenges = list((await session.execute(select(Challenge))).scalars().all())
        if not existing_responses and users and challenges:
            logger.info("Seeding responses")
            by_email = {user.email: user for user in users}
            by_name = {challenge.name: challenge for challenge in challenges}
            by_rubric: dict[str, Challenge] = {}
            for rubric_name, _description, name, _body in challenge_rows:
                challenge = by_name.get(name)
                if challenge is None:
                    logger.warning(
                        "Challenge %s not in database for rubric %s",
                        name,
                        rubric_name,
                    )
                    continue
                by_rubric[rubric_name] = challenge
            for email, rubric_name, body in _load_responses_from_csv():
                user = by_email.get(email)
                challenge = by_rubric.get(rubric_name)
                if user is None or challenge is None:
                    logger.warning(
                        "Skipping response; unknown user or challenge: %s / %s",
                        email,
                        rubric_name,
                    )
                    continue
                session.add(
                    ChallengeResponse(
                        body=body,
                        challenge_id=challenge.id,
                        user_id=user.id,
                    )
                )
                counts["responses"] += 1

    logger.info("Domain bootstrap counts=%s", counts)
    return counts


async def bootstrap() -> None:
    """Create tables, seed fixtures if empty, ingest Chroma if empty."""
    logger.info("Bootstrapping domain")
    await seed_domain()
    logger.info("Domain seeded")
    try:
        existing = await __import__("asyncio").to_thread(collection_count)
    except Exception:
        logger.exception("Could not read Chroma count; skipping ingest for now")
        return
    logger.info("Chroma count=%d", existing)
    if existing == 0:
        logger.info("Ingesting Chroma")
        try:
            n = await ingest_corpus_async()
            HybridRetriever.clear_cache()
            logger.info("RAG ingest wrote %d chunks", n)
        except Exception:
            logger.exception("RAG ingest failed")
    else:
        logger.info("Chroma already has %d chunks", existing)
