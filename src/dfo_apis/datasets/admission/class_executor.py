"""An executor, its admission semaphore, and its shutdown drain.

Imports stay few so that any surface's doors can use it.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from concurrent.futures import BrokenExecutor, Future
from dataclasses import dataclass

from dfo_apis.datasets.admission.background_admission import HeadroomSemaphore
from dfo_apis.datasets.admission.ledger import CallerClass, admitting_as, caller_class
from dfo_apis.datasets.runtime.shutdown import ShutdownBudget
from dfo_data_tools.platform.runtime.executor import ContextCarryingExecutor
from dfo_data_tools.platform.telemetry.timings import PhaseTimings

logger = logging.getLogger(__name__)

_ADMISSION_POLL_SECONDS = 0.02


@dataclass(frozen=True)
class Seat:
    executor: ClassExecutor
    caller: CallerClass

    def release(self) -> None:
        self.executor.semaphore.release()


@dataclass(frozen=True)
class ClassExecutor:
    """An executor and same-sized admission semaphore.

    Every job runs under a copy of its submitter's context, so it reads the request's bound graph
    release and origin catalogue.
    """

    executor: ContextCarryingExecutor
    semaphore: HeadroomSemaphore
    pool_size: int
    name: str
    # Threads an outside caller leaves free, so Studio finds one.
    studio_reserve: int = 0
    background: ClassExecutor | None = None
    no_wait: bool = False

    def take_seat(self, caller: CallerClass, *, headroom: int = 0) -> Seat | None:
        """Take a thread without waiting, while more than `headroom` stay free. Outside callers also
        leave `studio_reserve`, and background callers use the `background` executor when there
        is one.
        """
        if self.background is not None and caller is CallerClass.background:
            return self.background.take_seat(caller)
        if caller is CallerClass.outside:
            headroom = max(headroom, self.studio_reserve)
        if not self.semaphore.acquire_leaving(headroom):
            return None
        return Seat(executor=self, caller=caller)

    @property
    def busy(self) -> int:
        return self.pool_size - self.semaphore.free

    def has_thread(self, caller: CallerClass) -> bool:
        if self.background is not None and caller is CallerClass.background:
            return self.background.has_thread(caller)
        kept = self.studio_reserve if caller is CallerClass.outside else 0
        return self.semaphore.has_leaving(kept)

    async def run[T](
        self,
        job: Callable[[], T],
        /,
        *,
        refuse: Callable[[], Exception],
        timings: PhaseTimings | None = None,
        wait_seconds: float = 0.0,
        headroom: int | Callable[[], int] = 0,
        keep_waiting: Callable[[], bool] | None = None,
        caller: CallerClass | None = None,
        on_done: Callable[[], None] | None = None,
    ) -> T:
        """Run `job` on the executor under the caller's context behind bounded admission.

        The wait polls on the event loop, so no thread blocks and a cancelled wait has no permit.
        The permit is released when the job ends, not when its caller stops waiting, and `on_done`
        is called then too, so the caller's reservation lasts as long as the job. A background job
        on an executor with a `background` one never waits. `refuse` builds the exception raised
        when no permit comes free in `wait_seconds`, when `keep_waiting` turns false or when the
        executor has shut down. `headroom` is the permits left free, asked at every poll when
        callable.
        """
        entered = time.perf_counter()
        caller = caller_class() if caller is None else caller
        if self.no_wait or (caller is CallerClass.background and self.background is not None):
            wait_seconds = 0.0
        admitted_by = time.monotonic() + wait_seconds
        leave = (lambda: headroom) if isinstance(headroom, int) else headroom
        try:
            while (seat := self.take_seat(caller, headroom=leave())) is None:
                if time.monotonic() >= admitted_by or (
                    keep_waiting is not None and not keep_waiting()
                ):
                    raise refuse()
                await asyncio.sleep(_ADMISSION_POLL_SECONDS)
        except BaseException:
            if on_done is not None:
                on_done()
            raise
        return await self.run_seated(
            seat, job, refuse=refuse, timings=timings, entered=entered, on_done=on_done
        )

    async def run_seated[T](
        self,
        seat: Seat,
        job: Callable[[], T],
        /,
        *,
        refuse: Callable[[], Exception],
        timings: PhaseTimings | None = None,
        entered: float | None = None,
        on_done: Callable[[], None] | None = None,
    ) -> T:
        """`run` under a `seat` the caller took, which this call owns: it is released when the job
        ends, or at once when the job is never submitted.
        """

        entered = time.perf_counter() if entered is None else entered
        timed = _TimedJob(job, timings, entered=entered) if timings is not None else None
        future = seat.executor.submit_seated(
            seat, timed if timed is not None else job, refuse=refuse, on_done=on_done
        )
        try:
            return await asyncio.wrap_future(future)
        finally:
            if timed is not None:
                timed.record_handoff()

    def submit_seated[T](
        self,
        seat: Seat,
        job: Callable[[], T],
        /,
        *,
        refuse: Callable[[], Exception],
        on_done: Callable[[], None] | None = None,
    ) -> Future[T]:
        def release() -> None:
            try:
                seat.release()
            finally:
                if on_done is not None:
                    on_done()

        try:
            with admitting_as(seat.caller):
                future = seat.executor.executor.submit(job)
            future.add_done_callback(lambda _future: release())
        except BrokenExecutor:
            release()
            logger.error(
                "%s executor pool is permanently broken; every future submitted to it will "
                "fail the same way",
                seat.executor.name,
                exc_info=True,
            )
            raise
        except RuntimeError:
            release()
            raise refuse() from None
        except BaseException:
            release()
            raise
        return future

    def drain(self, budget: ShutdownBudget) -> None:
        """Wait until every permit is free or the shutdown budget expires. Run off the event loop."""
        acquired = 0
        for _ in range(self.pool_size):
            remaining = budget.remaining()
            if remaining <= 0 or not self.semaphore.acquire(timeout=remaining):
                break
            acquired += 1
        for _ in range(acquired):
            self.semaphore.release()
        if acquired < self.pool_size:
            logger.warning(
                "%s executor's shutdown drain timed out with %d/%d backpressure permit(s) "
                "still held; closing dependencies anyway",
                self.name,
                self.pool_size - acquired,
                self.pool_size,
            )


class _TimedJob[T]:
    """A job still running when its caller stops waiting records no `handoff`."""

    def __init__(self, job: Callable[[], T], timings: PhaseTimings, *, entered: float) -> None:
        self._job = job
        self._timings = timings
        self._submitted_at = entered
        self._finished_at: float | None = None

    def __call__(self) -> T:
        self._timings.record("queue", (time.perf_counter() - self._submitted_at) * 1000)
        try:
            return self._job()
        finally:
            self._finished_at = time.perf_counter()

    def record_handoff(self) -> None:
        if self._finished_at is not None:
            self._timings.record("handoff", (time.perf_counter() - self._finished_at) * 1000)


def build_class_executor(
    pool_size: int,
    name: str,
    *,
    surface: str = "datasets",
    studio_reserve: int = 0,
    background: ClassExecutor | None = None,
    no_wait: bool = False,
) -> ClassExecutor:
    """Separate executors keep blocked datastore work from starving other surfaces."""
    door_name = f"{surface}-{name}"
    return ClassExecutor(
        executor=ContextCarryingExecutor(max_workers=pool_size, thread_name_prefix=door_name),
        semaphore=HeadroomSemaphore(pool_size),
        pool_size=pool_size,
        name=door_name,
        studio_reserve=studio_reserve,
        background=background,
        no_wait=no_wait,
    )


__all__ = ["ClassExecutor", "Seat", "build_class_executor"]
