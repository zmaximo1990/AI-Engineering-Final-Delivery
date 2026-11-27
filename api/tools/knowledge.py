"""RAG search tool (semantic_query / optional tool_query)."""

from __future__ import annotations

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from api.rag.retriever import search_knowledge
from api.schemas import SearchKnowledgeResult


class SearchKnowledgeArgs(BaseModel):
    query: str = Field(..., min_length=1, description="Natural language question about PDA theory or coaching.")


async def _search_knowledge(query: str) -> dict:
    result: SearchKnowledgeResult = await search_knowledge(query)
    return result.model_dump()


search_knowledge_tool = StructuredTool.from_function(
    coroutine=_search_knowledge,
    name="search_knowledge",
    description=(
        "Hybrid RAG over the PDA theory corpus "
        "(and coaching styles only if they were indexed). "
        "Use for conceptual questions, not for grading."
    ),
    args_schema=SearchKnowledgeArgs,
)
