"""Chroma HTTP client for the Docker chromadb service."""

from __future__ import annotations

import logging
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from api.factory import get_embeddings
from api.settings import settings

logger = logging.getLogger(__name__)

_client: chromadb.HttpClient | None = None
_store: Chroma | None = None


def get_chroma_client() -> chromadb.HttpClient:
    global _client
    if _client is None:
        _client = chromadb.HttpClient(
            host=settings.chroma_host,
            port=settings.chroma_port,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
    return _client


def get_vectorstore(embeddings: Embeddings | None = None) -> Chroma:
    """Return a LangChain Chroma wrapper against the HTTP server."""
    global _store
    if _store is not None:
        return _store
    emb = embeddings or get_embeddings()
    client = get_chroma_client()
    _store = Chroma(
        client=client,
        collection_name=settings.chroma_collection,
        embedding_function=emb,
        collection_metadata={"hnsw:space": "l2"},
    )
    return _store


def reset_vectorstore_cache() -> None:
    global _store, _client
    _store = None
    _client = None


def collection_count() -> int:
    store = get_vectorstore()
    collection = store._collection  # noqa: SLF001
    return int(collection.count())


def ping_chroma() -> bool:
    try:
        get_chroma_client().heartbeat()
        return True
    except Exception:
        return False


def upsert_chunks(
    ids: list[str],
    documents: list[str],
    metadatas: list[dict[str, Any]],
) -> None:
    store = get_vectorstore()
    batch = settings.embedding_batch_size
    for start in range(0, len(ids), batch):
        end = start + batch
        store.add_texts(
            texts=documents[start:end],
            metadatas=metadatas[start:end],
            ids=ids[start:end],
        )
    logger.info("Upserted %d chunks into Chroma collection %s", len(ids), settings.chroma_collection)


def as_retriever(k: int | None = None):
    return get_vectorstore().as_retriever(
        search_type="similarity",
        search_kwargs={"k": k or settings.hybrid_k},
    )


def load_all_documents() -> list[Document]:
    """Pull all indexed documents for BM25 (sync; call via to_thread)."""
    store = get_vectorstore()
    collection = store._collection  # noqa: SLF001
    total = collection.count()
    if total == 0:
        return []
    raw = collection.get(include=["documents", "metadatas"])
    docs: list[Document] = []
    for text, meta in zip(raw.get("documents") or [], raw.get("metadatas") or [], strict=False):
        if not text:
            continue
        docs.append(Document(page_content=text, metadata=meta or {}))
    return docs
