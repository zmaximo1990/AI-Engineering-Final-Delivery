"""LangGraph checkpointer backed by Postgres (AsyncPostgresSaver)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langgraph.checkpoint.base import BaseCheckpointSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from api.settings import settings


@asynccontextmanager
async def open_checkpointer() -> AsyncIterator[BaseCheckpointSaver]:
    """Open AsyncPostgresSaver on a pool that replaces dead Postgres sockets.

    ``from_conn_string`` holds one connection for the whole process. After
    Postgres crashes and recovers, that socket stays dead and the next
    ``aget_tuple`` fails. ``check_connection`` runs on checkout and the pool
    opens a new connection when the probe fails.
    """
    try:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    except ImportError:  # pragma: no cover
        from langgraph.checkpoint.postgres import AsyncPostgresSaver  # type: ignore

    pool = AsyncConnectionPool(
        conninfo=settings.checkpoint_database_url,
        min_size=1,
        max_size=10,
        open=False,
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
        },
        check=AsyncConnectionPool.check_connection,
        max_idle=60,
    )
    async with pool:
        saver = AsyncPostgresSaver(pool)
        setup = getattr(saver, "asetup", None) or getattr(saver, "setup")
        result = setup()
        if hasattr(result, "__await__"):
            await result
        yield saver
