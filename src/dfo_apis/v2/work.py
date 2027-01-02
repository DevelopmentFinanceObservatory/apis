"""The v2 problem and worker dispatch for instance concurrency admission."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from contextlib import AbstractContextManager
from functools import partial, wraps

from dfo_apis.datasets.admission.classes import WorkClass, class_for_work, current_classes
from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.problems import ProblemError

PAGE_WAIT_SECONDS = 5.0
"""As long as a build waits. A page read is well under a second, so a burst, as on instance start,
is served in turn.
"""


def class_full(work: WorkClass) -> ProblemError:
    return ProblemError("capacity_exhausted", detail=f"All {work} seats are busy.", retry_after=1)


async def blocking[T](
    job: Callable[..., T],
    /,
    *args,
    work: WorkClass = WorkClass.page,
    tier: Tier | None = None,
    **kwargs,
) -> T:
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
    @wraps(fn)
    async def page(*args: P.args, **kwargs: P.kwargs) -> T:
        return await blocking(partial(fn, *args, **kwargs))

    return page


def wait_slot(caller: V2Caller) -> AbstractContextManager[bool]:
    return current_classes().waiting(caller.key, caller.tier)
