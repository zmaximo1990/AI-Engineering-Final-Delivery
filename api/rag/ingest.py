"""Ingest theory PDFs (and optionally coaching styles) into Chroma."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

import yaml

from api.rag.chunking import Chunkener
from api.rag.extraction import AssetExtractor
from api.rag.vectorstore import collection_count, upsert_chunks
from api.settings import settings

logger = logging.getLogger(__name__)


def _chunk_id(source: str, index: int, text: str) -> str:
    digest = hashlib.sha256(f"{source}\n{index}\n{text}".encode()).hexdigest()
    return digest


def _strip_frontmatter(raw: str) -> tuple[dict[str, Any], str]:
    if not raw.startswith("---"):
        return {}, raw
    parts = raw.split("---", 2)
    if len(parts) < 3:
        return {}, raw
    meta = yaml.safe_load(parts[1]) or {}
    body = parts[2].lstrip("\n")
    return meta if isinstance(meta, dict) else {}, body


def _iter_theory_chunks(
    extractor: AssetExtractor,
    chunkener: Chunkener,
) -> list[tuple[str, str, dict[str, Any]]]:
    theory_dir = settings.theory_dir
    if not theory_dir.is_dir():
        logger.warning("Theory directory missing: %s", theory_dir)
        return []
    rows: list[tuple[str, str, dict[str, Any]]] = []
    for path in sorted(theory_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in AssetExtractor.SUPPORTED_SUFFIXES:
            continue
        if path.name.startswith("."):
            continue
        try:
            segments = extractor.extract(path)
        except Exception:
            logger.exception("Failed to extract %s", path.name)
            continue
        chunk_index = 0
        for segment in segments:
            for chunk in chunkener.process_document(segment.text):
                meta: dict[str, Any] = {
                    "source": path.name,
                    "doc_type": "theory",
                    "chunk_index": chunk_index,
                }
                if segment.page is not None:
                    meta["page"] = segment.page
                rows.append((_chunk_id(path.name, chunk_index, chunk), chunk, meta))
                chunk_index += 1
        logger.info("Theory %s -> %d chunks", path.name, chunk_index)
    return rows


def _iter_coaching_chunks(
    chunkener: Chunkener,
) -> list[tuple[str, str, dict[str, Any]]]:
    styles_dir = settings.coaching_styles_dir
    if not styles_dir.is_dir():
        return []
    rows: list[tuple[str, str, dict[str, Any]]] = []
    for path in sorted(styles_dir.glob("*.md")):
        if path.name.upper() == "README.MD" or path.name.startswith("."):
            continue
        raw = path.read_text(encoding="utf-8")
        front, body = _strip_frontmatter(raw)
        text = body.strip() or raw
        style_id = str(front.get("style_id") or path.stem)
        title = str(front.get("title") or style_id)
        tags = front.get("style_tags") or []
        chunk_index = 0
        for chunk in chunkener.process_document(text):
            meta: dict[str, Any] = {
                "source": path.name,
                "doc_type": "coaching_style",
                "chunk_index": chunk_index,
                "title": title,
                "style_id": style_id,
            }
            if isinstance(tags, list) and tags:
                meta["style_tags"] = ",".join(str(t) for t in tags)
            rows.append((_chunk_id(path.name, chunk_index, chunk), chunk, meta))
            chunk_index += 1
        logger.info("Coaching style %s -> %d chunks", path.name, chunk_index)
    return rows


def ingest_corpus_sync(*, force: bool = False) -> int:
    """Sync ingest. Call from async via ``asyncio.to_thread``."""
    existing = collection_count()
    if existing > 0 and not force:
        logger.info("Chroma already has %d chunks; skipping ingest", existing)
        return 0

    extractor = AssetExtractor()
    chunkener = Chunkener()
    rows = _iter_theory_chunks(extractor, chunkener)
    if settings.rag_index_coaching_styles:
        rows.extend(_iter_coaching_chunks(chunkener))

    if not rows:
        raise ValueError("No chunks produced for RAG ingest")

    ids = [r[0] for r in rows]
    documents = [r[1] for r in rows]
    metadatas = [r[2] for r in rows]
    upsert_chunks(ids, documents, metadatas)
    return len(ids)


async def ingest_corpus_async(*, force: bool = False) -> int:
    import asyncio

    return await asyncio.to_thread(ingest_corpus_sync, force=force)
