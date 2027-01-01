"""A request-scoped absolute deadline that bounds every outbound read made for the request.

Graph and SDMX clients narrow each read with `bounded_deadline`. The `ContextVar` reaches pool
threads only through `submit_with_context` or `run_in_executor_with_context`. A read shared by
several requests runs detached from any one's deadline (`detached_context`). httpx times each socket
read, so a trickling response can outlive the deadline by one read timeout.
"""

from __future__ import annotations

import asyncio
import contextvars
import time
from collections.abc import AsyncGenerator, Callable, Generator
from concurrent.futures import Executor, Future
from contextlib import asynccontextmanager, contextmanager

from dfo_data_tools.platform.runtime.executor import hold_submitted

_deadline: contextvars.ContextVar[float | None] = contextvars.ContextVar(
    "dfo_request_deadline", default=None
)


@contextmanager
def request_deadline(deadline: float) -> Generator[None]:
    """`deadline` is an absolute `time.monotonic()` value."""
    token = _deadline.set(deadline)
    try:
        yield
    finally:
        _deadline.reset(token)


@asynccontextmanager
async def until_deadline(deadline: float) -> AsyncGenerator[None]:
    """Also cancels the block at `deadline`, raising `TimeoutError`."""
    with request_deadline(deadline):
        async with asyncio.timeout(deadline - time.monotonic()):
            yield


def bounded_deadline(deadline: float | None) -> float | None:
    ambient = _deadline.get()
    if ambient is None:
        return deadline
    if deadline is None:
        return ambient
    return min(deadline, ambient)


def detached_context(*, deadline: float | None = None) -> contextvars.Context:
    """A copy of the caller's context with the deadline set to `deadline`, or cleared when `None`."""
    context = contextvars.copy_context()
    context.run(_deadline.set, deadline)
    return context


def submit_detached[**P, R](
    executor: Executor, fn: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs
) -> Future[R]:
    """For a shared read that outlives its starting request and passes its deadline explicitly."""
    context = detached_context()

    def run() -> R:
        return context.run(fn, *args, **kwargs)

    future = executor.submit(run)
    hold_submitted(executor, future)
    return future
