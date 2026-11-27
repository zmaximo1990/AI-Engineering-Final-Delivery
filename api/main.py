"""FastAPI entrypoint: enqueue tasks, poll status, approve HITL pauses."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, HTTPException, Query, Request
from redis.asyncio import Redis

from api.bootstrap import bootstrap
from api.checkpointer import open_checkpointer
from api.db import dispose_engine, ping_postgres
from api.graph import compile_graph
from api.jobs import JobStatus, JobStore
from api.observability import setup_observability
from api.rag.vectorstore import ping_chroma
from api.schemas import (
    ApproveBody,
    HealthResponse,
    LLMConfig,
    LLMProvider,
    TaskCreate,
    TaskCreated,
    TaskView,
)
from api.settings import settings
from api.worker import bind_app_state, resume_job, run_job

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    tracer = setup_observability()
    redis = Redis.from_url(settings.redis_url, decode_responses=False)
    jobs = JobStore(redis)
    provider = LLMProvider(settings.default_provider)
    config = LLMConfig(provider=provider)

    try:
        logger.info("Bootstrapping domain")
        await bootstrap()
        logger.info("Domain bootstrapped")
    except Exception:
        logger.exception("Bootstrap failed; API will still start")

    async with open_checkpointer() as checkpointer:
        graph = compile_graph(config, checkpointer)
        app.state.redis = redis
        app.state.jobs = jobs
        app.state.graph = graph
        app.state.tracer = tracer
        bind_app_state(app.state)
        logger.info(
            "API ready provider=%s observability=%s",
            provider.value,
            settings.observability_provider,
        )
        try:
            yield
        finally:
            bind_app_state(None)
            tracer.shutdown()
            await redis.aclose()
            await dispose_engine()


app = FastAPI(title="PDA Mentor API", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    jobs: JobStore = request.app.state.jobs
    try:
        redis_ok = await jobs.ping()
    except Exception:
        redis_ok = False
    postgres_ok = await ping_postgres()
    chroma_ok = ping_chroma()
    ok = redis_ok and postgres_ok and chroma_ok
    return HealthResponse(
        status="ok" if ok else "degraded",
        postgres=postgres_ok,
        redis=redis_ok,
        chroma=chroma_ok,
        observability=settings.observability_provider,
    )


@app.post("/tasks", response_model=TaskCreated, status_code=201)
async def create_task(body: TaskCreate, request: Request) -> TaskCreated:
    jobs: JobStore = request.app.state.jobs
    job_id = str(uuid4())
    await jobs.create(job_id, body.question.strip())
    run_job(job_id)
    return TaskCreated(job_id=job_id, status=JobStatus.PENDING.value)


@app.get("/tasks", response_model=list[TaskView])
async def list_tasks(
    request: Request,
    status: JobStatus | None = None,
    limit: int = Query(default=100, ge=1, le=500),
) -> list[TaskView]:
    """List Redis jobs (newest first). Optional ``status`` filter."""
    jobs: JobStore = request.app.state.jobs
    rows = await jobs.list(
        status=status.value if status is not None else None,
        limit=limit,
    )
    return [TaskView(**row) for row in rows]


@app.get("/tasks/{job_id}", response_model=TaskView)
async def get_task(job_id: str, request: Request) -> TaskView:
    jobs: JobStore = request.app.state.jobs
    record = await jobs.get(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="job not found")
    return TaskView(**record)


@app.post("/tasks/{job_id}/approve", response_model=TaskView)
async def approve_task(
    job_id: str,
    request: Request,
    body: ApproveBody | None = None,
) -> TaskView:
    jobs: JobStore = request.app.state.jobs
    record = await jobs.get(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="job not found")
    if record.get("status") != JobStatus.AWAITING_APPROVAL.value:
        raise HTTPException(
            status_code=409,
            detail=f"job status is {record.get('status')}, expected AWAITING_APPROVAL",
        )
    approved = True if body is None else body.approved
    resume_job(job_id, approved=approved)
    record = await jobs.get(job_id) or record
    return TaskView(**record)
