"""Bound pipeline awaits to one monotonic deadline and finish task cancellation."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Coroutine, Iterable
from concurrent.futures import Future
from typing import Any

# A model call with less time left than this is not sent. The house move's questions took 0.29 s at
# the median and 0.52 s at the 90th percentile.
MIN_CALL_S = 0.5


def call_ceiling(ceiling: float, deadline: float | None) -> float | None:
    """The seconds a model call may take, or None when it should not be sent."""
    if deadline is None:
        return ceiling
    left = deadline - time.monotonic()
    if left < MIN_CALL_S:
        return None
    return min(ceiling, left)


async def await_bounded[T](coro: Coroutine[Any, Any, T], *, deadline: float) -> T:
    """Await `coro` until the monotonic deadline.

    Cancelling a `to_thread` or executor await only detaches it, leaving the worker running.

    Raises:
        TimeoutError: the deadline passed; routes map it to HTTP 504.
    """
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        coro.close()  # never awaited -- close it to avoid a "coroutine was never awaited" warning
        raise TimeoutError("pipeline deadline already elapsed")
    return await asyncio.wait_for(coro, timeout=remaining)


async def await_read[T](read: Callable[[], T], *, deadline: float) -> T:
    """Run `read` on a worker thread until `deadline`, keeping a result it has finished.

    A busy loop under uvloop fires the due timer before the finished read's callbacks, so
    `asyncio.wait_for` would drop a finished result; the thread records its outcome itself. A read
    not yet begun at the deadline never starts.
    """
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError
    outcome: Future[T] = Future()

    def run() -> None:
        try:
            result = read()
        except Exception as exc:
            outcome.set_exception(exc)
        else:
            outcome.set_result(result)

    task = asyncio.ensure_future(asyncio.to_thread(run))
    try:
        await asyncio.wait({task}, timeout=remaining)
        if outcome.done():
            return outcome.result()
        if task.done():
            task.result()
        raise TimeoutError
    finally:
        task.cancel()


async def gather_cancelling_siblings[T](coros: Iterable[Coroutine[Any, Any, T]]) -> list[T]:
    """Run `coros` as tasks and return results in order.

    On failure or cancellation, cancel and await every sibling first, since `asyncio.gather` leaves
    them running.
    """
    tasks = [asyncio.create_task(coro) for coro in coros]
    try:
        return await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        # A failed task holds its error, whose traceback refers to this frame.
        task = None
        tasks.clear()
