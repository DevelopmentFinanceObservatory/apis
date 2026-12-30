"""The v2 problem and worker dispatch for instance concurrency admission."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from contextlib import AbstractContextManager
from functools import partial, wraps

from dfo_apis.datasets.admission.classes import WorkClass, class_for_work, current_classes
from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.problems import ProblemError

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
    """Run blocking work in the executor of its class. A page read waits up to
    `PAGE_WAIT_SECONDS` for a seat."""
    return (
        await current_classes()
        .executors[work]
        .run(
            partial(job, *args, **kwargs),
            refuse=lambda: class_full(work),
            wait_seconds=PAGE_WAIT_SECONDS if work is WorkClass.page else 0.0,
            caller=class_for_work(work, tier),
        )
    )


def page_handler[**P, T](fn: Callable[P, T]) -> Callable[P, Awaitable[T]]:
    """Run a synchronous read on the page executor."""

    @wraps(fn)
    async def page(*args: P.args, **kwargs: P.kwargs) -> T:
        return await blocking(partial(fn, *args, **kwargs))

    return page


def wait_slot(caller: V2Caller) -> AbstractContextManager[bool]:
    """The caller's open wait, a seat of the wait class, yielding whether one was free."""
    return current_classes().waiting(caller.key, caller.tier)
