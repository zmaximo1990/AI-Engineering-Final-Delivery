"""LangGraph checkpointer backed by Postgres (AsyncPostgresSaver)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langgraph.checkpoint.base import BaseCheckpointSaver

from api.settings import settings


@asynccontextmanager
async def open_checkpointer() -> AsyncIterator[BaseCheckpointSaver]:
    """Open AsyncPostgresSaver against the domain Postgres database."""
    try:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    except ImportError:  # pragma: no cover
        from langgraph.checkpoint.postgres import AsyncPostgresSaver  # type: ignore

    async with AsyncPostgresSaver.from_conn_string(settings.checkpoint_database_url) as saver:
        setup = getattr(saver, "asetup", None) or getattr(saver, "setup")
        result = setup()
        if hasattr(result, "__await__"):
            await result
        yield saver
