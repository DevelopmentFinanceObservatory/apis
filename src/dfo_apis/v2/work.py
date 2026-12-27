"""The v2 problem and worker dispatch for instance concurrency admission."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager
from functools import partial, wraps

from starlette.concurrency import run_in_threadpool

from dfo_apis.datasets.admission.classes import WorkClass, class_for_work, current_classes
from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import OpenWaits

PAGE_WAIT_SECONDS = 5.0
"""The longest a page read waits for a seat before it is refused, as long as a build waits for its
own. A page read ends in well under a second, so a burst, such as the requests an instance is
given while it starts, is served in turn."""


def class_full(work: WorkClass) -> ProblemError:
    """The retryable problem when this instance has no more seats in a class."""
    return ProblemError("capacity_exhausted", detail=f"All {work} seats are busy.", retry_after=1)


async def blocking[T](
    job: Callable[..., T],
    /,
    *args,
    work: WorkClass = WorkClass.page,
    tier: Tier | None = None,
    **kwargs,
) -> T:
    """Run blocking work in the enabled class's executor or the shared module-mode pool. A page
    read waits up to `PAGE_WAIT_SECONDS` for a seat."""
    if (admission := current_classes()) is None:
        return await asyncio.to_thread(job, *args, **kwargs)
    return await admission.executors[work].run(
        partial(job, *args, **kwargs),
        refuse=lambda: class_full(work),
        wait_seconds=PAGE_WAIT_SECONDS if work is WorkClass.page else 0.0,
        caller=class_for_work(work, tier),
    )


def page_handler[**P, T](fn: Callable[P, T]) -> Callable[P, Awaitable[T]]:
    """Run a synchronous read on the page executor when classes are enabled."""

    @wraps(fn)
    async def page(*args: P.args, **kwargs: P.kwargs) -> T:
        if current_classes() is None:
            return await run_in_threadpool(fn, *args, **kwargs)
        return await blocking(partial(fn, *args, **kwargs))

    return page


@contextmanager
def wait_slot(waits: OpenWaits, caller: V2Caller) -> Generator[bool]:
    """Use legacy best-effort waits or the explicitly bounded wait class."""
    admission = current_classes()
    if admission is None:
        with waits.holding(caller.key) as acquired:
            yield acquired
        return
    with admission.waiting(caller.key, caller.tier) as acquired:
        if not acquired:
            raise class_full(WorkClass.wait)
        yield acquired
