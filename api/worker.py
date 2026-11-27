"""Background runners that execute / resume graph jobs and update Redis status."""

from __future__ import annotations

import logging
from typing import Any

from langgraph.types import Command

from api.agents.context import public_error
from api.decorators import task
from api.graph import final_answer_from_state, interrupts_from_state, run_config
from api.jobs import JobStatus
from api.settings import settings
from api.state import initial_state
from api.trace_log import append_trace, format_failure, format_job, format_resume

logger = logging.getLogger(__name__)

_APP_STATE: Any = None


def bind_app_state(state: Any) -> None:
    global _APP_STATE
    _APP_STATE = state


def _require_state() -> Any:
    if _APP_STATE is None:
        raise RuntimeError("Worker app state is not bound. Start the API lifespan first.")
    return _APP_STATE


async def _finalize_or_pause(job_id: str, graph, config: dict) -> tuple[str, Any, dict]:
    """Update Redis from the checkpoint. Returns status, interrupt, and state values."""
    jobs = _require_state().jobs
    snapshot = await graph.aget_state(config)
    values = dict(snapshot.values or {})
    pending = interrupts_from_state(snapshot)
    if pending:
        interrupt = pending[0]
        await jobs.set_status(
            job_id,
            JobStatus.AWAITING_APPROVAL,
            interrupt=interrupt if not isinstance(interrupt, (str, bytes)) else interrupt,
        )
        logger.info("Job %s awaiting human approval", job_id)
        return "awaiting_approval", interrupt, values

    answer = final_answer_from_state(values)
    error = (values.get("last_error") or "").strip()
    if error and not values.get("appreciation_id") and not answer:
        await jobs.set_status(job_id, JobStatus.DONE, result="", error=error, interrupt="")
        logger.info("Job %s done with error", job_id)
        return "error", None, values

    await jobs.set_status(job_id, JobStatus.DONE, result=answer, interrupt="")
    logger.info("Job %s done", job_id)
    return "done", None, values


def _trace_job(job_id: str, question: str, status: str, values: dict, interrupt: Any) -> None:
    append_trace(
        format_job(
            job_id,
            question=question,
            values=values,
            status=status,
            interrupt=interrupt,
        )
    )
    logger.info("Trace appended to %s", settings.trace_log_path)


def _trace_resume(job_id: str, *, approved: bool, status: str, values: dict) -> None:
    append_trace(
        format_resume(
            job_id,
            approved=approved,
            status=status,
            answer=final_answer_from_state(values),
            error=(values.get("last_error") or "") if status == "error" else "",
        )
    )
    logger.info("Trace appended to %s", settings.trace_log_path)


async def _trace_failure(
    job_id: str,
    graph,
    config: dict,
    question: str,
    exc: BaseException,
    *,
    phase: str = "",
) -> None:
    partial = ""
    if phase != "resume":
        try:
            snapshot = await graph.aget_state(config)
            values = snapshot.values or {}
            if values.get("contributions") or values.get("messages"):
                partial = format_job(
                    job_id,
                    question=question,
                    values=values,
                    status="error",
                )
        except Exception:
            logger.exception("Could not read the checkpoint after a failed turn")
    failure = format_failure(job_id, question, exc, phase=phase)
    append_trace(f"{partial}\n{failure}" if partial else failure)
    logger.info("Trace appended to %s", settings.trace_log_path)


@task
async def run_job(job_id: str) -> None:
    state = _require_state()
    jobs = state.jobs
    graph = state.graph
    question = ""
    config = run_config(job_id)
    try:
        record = await jobs.get(job_id)
        if record is None:
            logger.error("Job %s missing from Redis", job_id)
            return
        question = record.get("question") or ""
        await jobs.set_status(job_id, JobStatus.RUNNING)
        await graph.ainvoke(initial_state(question), config)
        status, interrupt, values = await _finalize_or_pause(job_id, graph, config)
        _trace_job(job_id, question, status, values, interrupt)
    except Exception as exc:
        logger.exception("Job %s failed", job_id)
        await _trace_failure(job_id, graph, config, question, exc)
        await jobs.set_status(job_id, JobStatus.FAILED, error=public_error(exc))


@task
async def resume_job(job_id: str, *, approved: bool = True) -> None:
    state = _require_state()
    jobs = state.jobs
    graph = state.graph
    question = ""
    config = run_config(job_id)
    try:
        record = await jobs.get(job_id)
        question = (record or {}).get("question") or ""
        await jobs.set_status(job_id, JobStatus.RUNNING, interrupt="")
        await graph.ainvoke(Command(resume={"approved": approved}), config)
        status, _interrupt, values = await _finalize_or_pause(job_id, graph, config)
        _trace_resume(job_id, approved=approved, status=status, values=values)
    except Exception as exc:
        logger.exception("Job %s resume failed", job_id)
        await _trace_failure(job_id, graph, config, question, exc, phase="resume")
        await jobs.set_status(job_id, JobStatus.FAILED, error=public_error(exc))
