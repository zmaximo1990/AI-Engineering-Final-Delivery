"""Direct RAG path for semantic_query (no supervisor)."""

from __future__ import annotations

import logging
from typing import Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from api.agents.context import public_error, user_question
from api.rag.retriever import search_knowledge
from api.state import TeacherState

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are a PDA Analyst mentor. Answer using ONLY the retrieved context.
If the context is insufficient, say so clearly. Reply in the user's language.
Cite sources by filename when useful.
"""


def make_rag_direct_node(get_model: Callable[[], BaseChatModel]):
    async def rag_direct(state: TeacherState) -> dict:
        question = user_question(state)
        try:
            result = await search_knowledge(question)
            context_blocks = []
            for hit in result.hits:
                header = f"[{hit.doc_type}] {hit.source}".strip()
                context_blocks.append(f"{header}\n{hit.content}")
            context = "\n\n---\n\n".join(context_blocks) or "(no hits)"
            answer = await get_model().ainvoke(
                [
                    SystemMessage(content=SYSTEM_PROMPT),
                    HumanMessage(
                        content=(
                            f"Question:\n{question}\n\nRetrieved context:\n{context}"
                        )
                    ),
                ]
            )
            text = getattr(answer, "content", str(answer)).strip()
        except Exception as exc:
            logger.exception("RAG direct failed")
            text = f"Could not answer from the knowledge base: {public_error(exc)}"
            context = ""

        return {
            "final_answer": text,
            "task_completed": True,
            "contributions": [
                {
                    "agent": "rag_direct",
                    "kind": "rag",
                    "content": text[:2000],
                }
            ],
        }

    return rag_direct
