"""Idempotent bootstrap: domain fixtures + optional RAG ingest."""

from __future__ import annotations

import csv
import logging
import re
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


def _demo_response_body(challenge_name: str, user_name: str) -> str:
    return (
        f"# Respuesta de demo — {challenge_name}\n\n"
        f"Estudiante: {user_name}\n\n"
        "## Interpretación\n\n"
        "El eje se interpreta según los umbrales del Manual de Analista "
        "(bajo 0–33, situacional 34–66, alto 67–100). "
        "En el Perfil Natural se observa la tendencia dominante y se contrastan "
        "intensidad del eje e indicadores situacionales.\n\n"
        "## Evidencia\n\n"
        "- Se cita el nivel del eje y su intensidad.\n"
        "- Se distingue Perfil Natural vs Adaptado.\n"
        "- Se evita extrapolar ética u honestidad.\n"
    )


async def seed_domain() -> dict[str, int]:
    """Load users, challenges, coaching styles, and responses if DB is empty."""
    logger.info("Seeding domain")
    await create_tables()
    counts = {
        "users": 0,
        "challenges": 0,
        "coaching_styles": 0,
        "responses": 0,
    }

    async with session_scope() as session:
        existing_users = (await session.execute(select(User.id))).scalars().all()
        existing_challenges = (await session.execute(select(Challenge.id))).scalars().all()
        existing_styles = (await session.execute(select(CoachingStyle.id))).scalars().all()

        if not existing_styles:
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

        if not existing_challenges:
            rubric_files = sorted(
                p
                for p in settings.rubrics_dir.glob("*.md")
                if p.name.lower() != "readme.md"
            )
            limit = settings.fixtures_challenges_count
            for path in rubric_files[:limit]:
                raw = path.read_text(encoding="utf-8")
                front, body = _strip_frontmatter(raw)
                title = str(front.get("title") or path.stem)
                theme = str(front.get("theme") or path.stem)
                name = re.sub(r"[^a-zA-Z0-9_\- ]+", "", title).strip() or theme
                description = (
                    f"Desafío práctico: {title}.\n\n"
                    f"Tema: {theme}.\n"
                    "Respondé en markdown interpretando el concepto con evidencia del Manual."
                )
                session.add(
                    Challenge(
                        name=name[:200],
                        description=description,
                        rubric=body.strip() or raw,
                    )
                )
                counts["challenges"] += 1

        await session.flush()

        users = list((await session.execute(select(User))).scalars().all())
        challenges = list((await session.execute(select(Challenge))).scalars().all())
        existing_responses = (await session.execute(select(ChallengeResponse.id))).scalars().all()
        if not existing_responses and users and challenges:
            for challenge in challenges:
                for user in users:
                    session.add(
                        ChallengeResponse(
                            body=_demo_response_body(
                                challenge.name,
                                f"{user.first_name} {user.last_name}",
                            ),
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
