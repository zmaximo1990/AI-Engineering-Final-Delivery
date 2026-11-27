"""Append local execution traces to ``trace.log``.

LangSmith stays the remote trace. This file is the local turn log, same idea
as delivery5: one formatted block per job, plus the nested ReAct tool calls.
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from api.settings import settings

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()


def append_react(thread_id: str, messages: list[Any], *, node: str) -> None:
    """Format a nested ReAct turn and append it. A format error does not fail the node."""
    try:
        append_trace(format_messages(thread_id, messages, node=node))
    except Exception:
        logger.exception("Could not format %s trace", node)


def append_trace(text: str) -> None:
    """Append one formatted block to ``trace.log``. Failures stay in the logger."""
    path = settings.trace_log_path
    body = text if text.endswith("\n") else f"{text}\n"
    if not body.endswith("\n\n"):
        body = f"{body}\n"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _LOCK:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(body)
    except Exception:
        logger.exception("Could not append trace to %s", path)


def format_messages(thread_id: str, messages: list[Any], *, node: str) -> str:
    """Render one ReAct turn: user text, tool calls, tool results, and the answer."""
    visible = [
        message
        for message in messages
        if isinstance(message, BaseMessage) and message.type != "system"
    ]
    tool_results = sum(isinstance(message, ToolMessage) for message in visible)
    lines = [
        _header(thread_id, status="ok", node=node, extra=f"tool_results={tool_results}"),
    ]
    for message in visible:
        lines.append(_format_message(message))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def format_failure(
    thread_id: str,
    question: str,
    exc: BaseException,
    *,
    node: str = "",
    phase: str = "",
) -> str:
    """Render a turn that stopped before a final answer."""
    lines = [
        _header(thread_id, status="error", node=node, phase=phase),
        "USER",
        question,
        "",
        f"ERROR {type(exc).__name__}",
        str(exc),
        "",
    ]
    return "\n".join(lines)


def format_job(
    thread_id: str,
    *,
    question: str,
    values: dict[str, Any] | None,
    status: str,
    interrupt: Any = None,
) -> str:
    """Render the parent graph turn: question, contributions, answer, interrupt."""
    values = values or {}
    lines = [_header(thread_id, status=status), "USER", question, ""]
    for item in values.get("contributions") or []:
        if not isinstance(item, dict):
            continue
        agent = item.get("agent") or "node"
        kind = item.get("kind") or "note"
        lines.append(f"CONTRIBUTION {agent} {kind}")
        lines.append(str(item.get("content") or "").strip())
        lines.append("")
    answer = (values.get("final_answer") or values.get("draft_body") or "").strip()
    if answer:
        lines.append("ANSWER")
        lines.append(answer)
        lines.append("")
    error = (values.get("last_error") or "").strip()
    if error:
        lines.append("ERROR")
        lines.append(error)
        lines.append("")
    if interrupt is not None:
        lines.append("INTERRUPT")
        lines.append(json.dumps(interrupt, ensure_ascii=False, indent=2, default=str))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def format_resume(
    thread_id: str,
    *,
    approved: bool,
    status: str,
    answer: str,
    error: str = "",
) -> str:
    """Render the HITL continuation without repeating the first turn."""
    lines = [
        _header(thread_id, status=status, phase="resume", extra=f"approved={str(approved).lower()}"),
        "ANSWER",
        (answer or "").strip() or "(empty)",
        "",
    ]
    if error.strip():
        lines.append("ERROR")
        lines.append(error.strip())
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def thread_id_from_config(config: Any) -> str:
    if not isinstance(config, dict):
        return ""
    configurable = config.get("configurable") or {}
    if not isinstance(configurable, dict):
        return ""
    return str(configurable.get("thread_id") or "")


def _header(
    thread_id: str,
    *,
    status: str,
    node: str = "",
    phase: str = "",
    extra: str = "",
) -> str:
    parts = [_now(), f"job={thread_id}", f"status={status}"]
    if phase:
        parts.append(f"phase={phase}")
    if node:
        parts.append(f"node={node}")
    if extra:
        parts.append(extra)
    return "\n".join(["=" * 80, "  ".join(parts), "-" * 80])


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _format_message(message: BaseMessage) -> str:
    if isinstance(message, HumanMessage):
        return f"USER\n{_text(message)}"
    if isinstance(message, ToolMessage):
        name = message.name or "tool"
        return f"TOOL {name}\n{_text(message)}"
    if isinstance(message, AIMessage):
        return _format_assistant(message)
    return f"{message.type.upper()}\n{_text(message)}"


def _format_assistant(message: AIMessage) -> str:
    lines = ["ASSISTANT"]
    calls = list(message.tool_calls or [])
    if calls:
        lines.append("tool_calls:")
        for call in calls:
            name = str(call.get("name", ""))
            args = call.get("args", {})
            lines.append(f"- {name}")
            lines.append(json.dumps(args, ensure_ascii=False, indent=2, default=str))
    text = _text(message)
    if text:
        if calls:
            lines.append("content:")
        lines.append(text)
    invalid = list(message.invalid_tool_calls or [])
    if invalid:
        lines.append("invalid_tool_calls:")
        lines.append(json.dumps(invalid, ensure_ascii=False, indent=2, default=str))
    if not calls and not text and not invalid:
        lines.append("(empty)")
    return "\n".join(lines)


def _text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                value = block.get("text", "")
                if value:
                    parts.append(str(value))
        return "\n".join(part.strip() for part in parts if part and part.strip())
    return str(content).strip()
