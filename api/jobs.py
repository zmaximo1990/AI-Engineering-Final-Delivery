"""Job status persistence in Redis (separate from LangGraph checkpoints)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from redis.asyncio import Redis

from api.settings import settings


class JobStatus(str, Enum):
    """Status of a job."""
    
    PENDING = "PENDING"
    """The job is pending to run."""
    RUNNING = "RUNNING"
    """The job is running."""
    AWAITING_APPROVAL = "AWAITING_APPROVAL"
    """The job is awaiting approval for Human Review (HITL)."""
    DONE = "DONE"
    """The job is done (success or failure)."""
    FAILED = "FAILED"
    """The job failed (error or exception caught)."""


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def job_key(job_id: str) -> str:
    return f"job:{job_id}"


class JobStore:
    """CRUD helpers for ``job:{id}`` hashes."""

    def __init__(self, redis: Redis) -> None:
        self._redis = redis

    async def create(self, job_id: str, question: str) -> dict[str, Any]:
        payload = {
            "job_id": job_id,
            "status": JobStatus.PENDING.value,
            "question": question,
            "result": "",
            "error": "",
            "interrupt": "",
            "created_at": _now(),
            "updated_at": _now(),
        }
        key = job_key(job_id)
        await self._redis.hset(key, mapping=payload)
        await self._redis.expire(key, settings.job_ttl_seconds)
        return payload

    async def get(self, job_id: str) -> dict[str, Any] | None:
        data = await self._redis.hgetall(job_key(job_id))
        if not data:
            return None
        return {
            (k.decode() if isinstance(k, bytes) else k): (
                v.decode() if isinstance(v, bytes) else v
            )
            for k, v in data.items()
        }

    async def list(self, *, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        """Return jobs still present in Redis, newest ``created_at`` first."""
        limit = max(1, min(limit, 500))
        keys: list[Any] = []
        async for key in self._redis.scan_iter(match="job:*", count=100):
            keys.append(key)

        rows: list[dict[str, Any]] = []
        for key in keys:
            data = await self._redis.hgetall(key)
            if not data:
                continue
            record = {
                (k.decode() if isinstance(k, bytes) else k): (
                    v.decode() if isinstance(v, bytes) else v
                )
                for k, v in data.items()
            }
            if status and record.get("status") != status:
                continue
            rows.append(record)

        rows.sort(key=lambda row: row.get("created_at") or "", reverse=True)
        return rows[:limit]

    async def set_status(
        self,
        job_id: str,
        status: JobStatus,
        *,
        result: str | None = None,
        error: str | None = None,
        interrupt: dict[str, Any] | str | None = None,
    ) -> None:
        key = job_key(job_id)
        mapping: dict[str, str] = {
            "status": status.value,
            "updated_at": _now(),
        }
        if result is not None:
            mapping["result"] = result
        if error is not None:
            mapping["error"] = error
        if interrupt is not None:
            mapping["interrupt"] = (
                interrupt if isinstance(interrupt, str) else json.dumps(interrupt, ensure_ascii=False)
            )
        await self._redis.hset(key, mapping=mapping)
        await self._redis.expire(key, settings.job_ttl_seconds)

    async def ping(self) -> bool:
        return bool(await self._redis.ping())
