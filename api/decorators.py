"""Background task dispatch helpers (same event loop as FastAPI)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Coroutine
from functools import wraps
from typing import Any, ParamSpec, TypeVar

logger = logging.getLogger(__name__)

P = ParamSpec("P")
R = TypeVar("R")


def task(fn: Callable[P, Coroutine[Any, Any, R]]) -> Callable[P, asyncio.Task[R]]:
    """Schedule ``fn`` on the running event loop via ``asyncio.create_task``.

    No Celery: jobs run in the API process event loop.
    """

    @wraps(fn)
    def enqueue(*args: P.args, **kwargs: P.kwargs) -> asyncio.Task[R]:
        scheduled = asyncio.create_task(fn(*args, **kwargs))

        def _log_done(done: asyncio.Task[R]) -> None:
            try:
                done.result()
            except asyncio.CancelledError:
                logger.info("Background task cancelled: %s", fn.__name__)
            except Exception:
                logger.exception("Background task failed: %s", fn.__name__)

        scheduled.add_done_callback(_log_done)
        return scheduled

    return enqueue
