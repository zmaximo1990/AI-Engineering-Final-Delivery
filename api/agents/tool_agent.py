"""ReAct agent for tool_query intent (Postgres tools + optional RAG)."""

from __future__ import annotations

import logging
from typing import Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.prebuilt import create_react_agent

from api.agents.context import public_error, user_question
from api.settings import settings
from api.state import TeacherState
from api.tools.domain import get_tool_query_tools
from api.trace_log import append_react, append_trace, format_failure, thread_id_from_config

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are a PDA mentor assistant with database tools.
Use tools to answer listing/lookup questions about students, responses, challenges, coaching styles.
Summarize tool results clearly in the user's language. Do not invent ids.
"""


def make_tool_agent_node(get_model: Callable[[], BaseChatModel]):
    async def tool_agent(state: TeacherState, config: RunnableConfig) -> dict:
        question = user_question(state)
        thread_id = thread_id_from_config(config)
        try:
            agent = create_react_agent(get_model(), get_tool_query_tools())
            result = await agent.ainvoke(
                {
                    "messages": [
                        SystemMessage(content=SYSTEM_PROMPT),
                        HumanMessage(content=question),
                    ]
                },
                {"recursion_limit": settings.specialist_recursion_limit},
            )
            messages = result.get("messages") or []
            append_react(thread_id, messages, node="tool_agent")
            text = ""
            for message in reversed(messages):
                content = getattr(message, "content", None)
                if isinstance(content, str) and content.strip():
                    # Skip pure tool call placeholders when possible.
                    if getattr(message, "type", "") == "tool":
                        continue
                    text = content.strip()
                    break
            if not text:
                text = "Tools ran but produced no textual answer."
        except Exception as exc:
            logger.exception("Tool agent failed")
            append_trace(format_failure(thread_id, question, exc, node="tool_agent"))
            text = f"Tool query failed: {public_error(exc)}"

        return {
            "final_answer": text,
            "task_completed": True,
            "contributions": [
                {
                    "agent": "tool_agent",
                    "kind": "tool",
                    "content": text[:2000],
                }
            ],
        }

    return tool_agent
