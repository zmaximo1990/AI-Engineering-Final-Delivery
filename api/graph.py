"""Compile the mentor StateGraph (intent + grade hierarchy + HITL)."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from api.agents.hitl_gate import hitl_gate_node
from api.agents.intent_classifier import make_intent_classifier, route_from_intent
from api.agents.rag_direct import make_rag_direct_node
from api.agents.retriever import make_retriever_node, route_from_retriever
from api.agents.style_mapper import make_style_mapper_node
from api.agents.supervisor import make_supervisor_node, route_from_supervisor
from api.agents.synthesizer import route_from_synthesizer, synthesizer_node
from api.agents.teacher import make_teacher_node
from api.agents.tool_agent import make_tool_agent_node
from api.agents.validator import route_from_validator, validator_node
from api.factory import LLMFactory
from api.schemas import LLMConfig
from api.settings import settings
from api.state import TeacherState

logger = logging.getLogger(__name__)


def compile_graph(
    config: LLMConfig,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    cache: dict[str, BaseChatModel] = {}

    def get_model() -> BaseChatModel:
        if "model" not in cache:
            cache["model"] = LLMFactory.create_client(config).get_llm_model()
        return cache["model"]

    workflow = StateGraph(TeacherState)
    workflow.add_node("intent_classifier", make_intent_classifier(get_model))
    workflow.add_node("rag_direct", make_rag_direct_node(get_model))
    workflow.add_node("tool_agent", make_tool_agent_node(get_model))
    workflow.add_node("supervisor", make_supervisor_node(get_model))
    workflow.add_node("retriever", make_retriever_node(get_model))
    workflow.add_node("style_mapper", make_style_mapper_node(get_model))
    workflow.add_node("teacher", make_teacher_node(get_model))
    workflow.add_node("validator", validator_node)
    workflow.add_node("synthesizer", synthesizer_node)
    workflow.add_node("hitl_gate", hitl_gate_node)

    workflow.add_edge(START, "intent_classifier")
    workflow.add_conditional_edges(
        "intent_classifier",
        route_from_intent,
        {
            "rag_direct": "rag_direct",
            "tool_agent": "tool_agent",
            "supervisor": "supervisor",
        },
    )
    workflow.add_edge("rag_direct", END)
    workflow.add_edge("tool_agent", END)

    workflow.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {
            "retriever": "retriever",
            "style_mapper": "style_mapper",
            "validator": "validator",
            "synthesizer": "synthesizer",
        },
    )
    workflow.add_conditional_edges(
        "retriever",
        route_from_retriever,
        {"supervisor": "supervisor", "end": END},
    )
    # Fixed edge: style_mapper always produces tone_brief then teacher drafts.
    workflow.add_edge("style_mapper", "teacher")
    workflow.add_edge("teacher", "supervisor")
    workflow.add_conditional_edges(
        "validator",
        route_from_validator,
        {"supervisor": "supervisor", "synthesizer": "synthesizer"},
    )
    workflow.add_conditional_edges(
        "synthesizer",
        route_from_synthesizer,
        {"hitl_gate": "hitl_gate", "end": END},
    )
    workflow.add_edge("hitl_gate", END)

    return workflow.compile(checkpointer=checkpointer)


def run_config(job_id: str) -> dict[str, Any]:
    return {
        "configurable": {"thread_id": job_id},
        "recursion_limit": settings.recursion_limit,
    }


def interrupts_from_state(snapshot: Any) -> list[Any]:
    pending = getattr(snapshot, "tasks", None) or ()
    interrupts: list[Any] = []
    for task in pending:
        for item in getattr(task, "interrupts", None) or ():
            value = getattr(item, "value", item)
            interrupts.append(value)
    if not interrupts:
        # LangGraph versions may expose interrupts on the snapshot directly.
        direct = getattr(snapshot, "interrupts", None) or ()
        for item in direct:
            value = getattr(item, "value", item)
            interrupts.append(value)
    return interrupts


def final_answer_from_state(values: dict[str, Any] | None) -> str:
    if not values:
        return ""
    answer = (values.get("final_answer") or "").strip()
    if answer:
        return answer
    draft = (values.get("draft_body") or "").strip()
    return draft
