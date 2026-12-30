"""Bound pipeline awaits to one monotonic deadline and finish task cancellation."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Coroutine, Iterable
from concurrent.futures import Future
from typing import Any, Protocol

# The least time left before the caller's deadline a model call is sent in
# (`call_ceiling`). The house move's questions to the decision model took 0.29 s at the
# median, 0.52 s at the 90th percentile and 0.72 s at most over the 651-case corpus.
MIN_CALL_S = 0.5


def call_ceiling(ceiling: float, deadline: float | None) -> float | None:
    """The seconds a model call may take: `ceiling`, or the time left before `deadline`
    (`time.monotonic`) where that is less; None when less than `MIN_CALL_S` is left, so the
    call is not sent."""
    if deadline is None:
        return ceiling
    left = deadline - time.monotonic()
    if left < MIN_CALL_S:
        return None
    return min(ceiling, left)


async def await_bounded[T](coro: Coroutine[Any, Any, T], *, deadline: float) -> T:
    """Await `coro` until the shared monotonic deadline.

    If the deadline has passed, close the coroutine and raise `asyncio.TimeoutError`
    before awaiting it. Cancellation propagates to native async work. Cancelling a
    `to_thread` or executor await only detaches it, leaving worker work running.
    The pipeline transports map this timeout to HTTP 504.
    """
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        coro.close()  # never awaited -- close it to avoid a "coroutine was never awaited" warning
        raise TimeoutError("pipeline deadline already elapsed")
    return await asyncio.wait_for(coro, timeout=remaining)


async def await_read[T](read: Callable[[], T], *, deadline: float) -> T:
    """Run `read` on a worker thread, as `asyncio.to_thread` does, and await it until
    `deadline`, keeping a result it has finished.

    Other work can hold the event loop past the deadline. The timer is then due beside the
    callbacks of the finished read, and uvloop, which the service runs on, takes the timer
    first, so neither `asyncio.wait_for` nor the read's task knows yet that it finished. The
    thread therefore records its own outcome, which is asked once the wait ends.

    A read still running at the deadline raises `TimeoutError`. Its thread runs on until its
    own deadline, its result dropped. A read not yet begun at the deadline never starts. An
    exception outside `Exception` is no outcome: it ends the task as it ends a `to_thread`.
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


async def cancel_and_await(task: asyncio.Task | None) -> None:
    """Cancel and await a live task. Do nothing for `None` or a finished task."""
    if task is not None and not task.done():
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def gather_cancelling_siblings[T](coros: Iterable[Coroutine[Any, Any, T]]) -> list[T]:
    """Run `coros` as tasks and return their results in order.

    When one raises, or the caller is cancelled, cancel every unfinished sibling and await
    them all before the exception leaves, so no sibling starts work after the caller has
    the failure. `asyncio.gather` over bare coroutines leaves the siblings running.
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


class _CarriesTrailingTasks(Protocol):
    """Structural protocol for a region's trailing task handles."""

    @property
    def slot_options_task(self) -> asyncio.Task | None: ...

    @property
    def observations_task(self) -> asyncio.Task | None: ...

    @property
    def place_options_task(self) -> asyncio.Task | None: ...


async def cancel_trailing_tasks(regions: Iterable[_CarriesTrailingTasks]) -> None:
    """Cancel all trailing tasks before awaiting any, so caller cancellation
    cannot leave later tasks running during unwind.
    """
    owned = list(regions)
    for region in owned:
        for task in (region.slot_options_task, region.observations_task, region.place_options_task):
            if task is not None and not task.done():
                task.cancel()
    for region in owned:
        await cancel_and_await(region.slot_options_task)
        await cancel_and_await(region.observations_task)
        await cancel_and_await(region.place_options_task)
