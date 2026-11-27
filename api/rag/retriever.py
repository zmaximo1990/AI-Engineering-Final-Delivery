"""Hybrid retriever: BM25 + vector similarity fused by EnsembleRetriever."""

from __future__ import annotations

import asyncio
import logging
from typing import ClassVar

from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from api.rag.vectorstore import as_retriever, load_all_documents
from api.schemas import KnowledgeHit, SearchKnowledgeResult
from api.settings import settings

logger = logging.getLogger(__name__)


class HybridRetriever:
    """Fuse lexical and vector search. Built off the event loop via to_thread."""

    _instances: ClassVar[dict[int, HybridRetriever]] = {}
    _lock: ClassVar[asyncio.Lock | None] = None

    def __init__(self, k: int = settings.hybrid_k) -> None:
        self.k = k
        documents = load_all_documents()
        if not documents:
            raise ValueError("No documents available for retrieval; run ingest first")
        lexical = BM25Retriever.from_documents(documents)
        lexical.k = k
        vector = as_retriever(k=k)
        self._ensemble = EnsembleRetriever(
            retrievers=[lexical, vector],
            weights=[0.5, 0.5],
        )
        logger.info("HybridRetriever ready k=%s corpus=%s", k, len(documents))

    @classmethod
    async def aget(cls, k: int = settings.hybrid_k) -> HybridRetriever:
        instance = cls._instances.get(k)
        if instance is not None:
            return instance
        if cls._lock is None:
            cls._lock = asyncio.Lock()
        async with cls._lock:
            instance = cls._instances.get(k)
            if instance is None:
                instance = await asyncio.to_thread(cls, k)
                cls._instances[k] = instance
            return instance

    @classmethod
    def clear_cache(cls) -> None:
        cls._instances.clear()

    async def asearch(self, query: str) -> list[Document]:
        docs = await self._ensemble.ainvoke(query)
        return list(docs)[: self.k]


async def search_knowledge(query: str, k: int | None = None) -> SearchKnowledgeResult:
    """Public RAG entry used by the semantic_query path / tool."""
    retriever = await HybridRetriever.aget(k or settings.hybrid_k)
    docs = await retriever.asearch(query)
    hits = [
        KnowledgeHit(
            content=doc.page_content,
            source=str((doc.metadata or {}).get("source") or ""),
            doc_type=str((doc.metadata or {}).get("doc_type") or ""),
        )
        for doc in docs
    ]
    return SearchKnowledgeResult(hits=hits, query=query)
