"""An executor, its admission semaphore, and its shutdown drain.

The Datasets surface owns two (`dfo_apis.datasets.execution.deps`), one for reads and one for materialising
work, and every Datasets door submits to one of them. Presentation's doors one each. The
module imports only the standard library, `dfo_data_tools.platform`, `dfo_apis.datasets.admission.background_admission`,
`dfo_apis.datasets.admission.ledger` and `dfo_apis.datasets.runtime.shutdown`, so any surface's doors can use it.

The work executor seats its jobs by caller class (`ClassSeats`): Studio may take every thread,
outside and background callers together at most `outside` of them, and background callers at
most `background`, only without waiting. A caller whose class has no free seat is refused at
once or waits according to the door's policy. Studio can use any thread outside callers
leave available.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import BrokenExecutor, Future
from dataclasses import dataclass, field

from dfo_apis.datasets.admission.background_admission import HeadroomSemaphore
from dfo_apis.datasets.admission.ledger import CallerClass, admitting_as, caller_class
from dfo_apis.datasets.runtime.shutdown import ShutdownBudget
from dfo_data_tools.platform.runtime.executor import ContextCarryingExecutor
from dfo_data_tools.platform.telemetry.timings import PhaseTimings

logger = logging.getLogger(__name__)

# How often a request waiting for a permit (`ClassExecutor.run`'s `wait_seconds`) tries again.
_ADMISSION_POLL_SECONDS = 0.02


@dataclass
class ClassSeats:
    """Seats of an executor by caller class: outside and background callers together have at
    most `outside`, and background callers at most `background`. Studio is bound only by the
    executor's size."""

    outside: int
    background: int
    _held: dict[CallerClass, int] = field(default_factory=lambda: dict.fromkeys(CallerClass, 0))
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def take(self, caller: CallerClass) -> bool:
        """Take a seat for `caller` if its class has one free, and return whether it did."""
        with self._lock:
            if caller is not CallerClass.studio:
                non_studio = self._held[CallerClass.outside] + self._held[CallerClass.background]
                if non_studio >= self.outside:
                    return False
                if caller is CallerClass.background and (
                    self._held[CallerClass.background] >= self.background
                ):
                    return False
            self._held[caller] += 1
            return True

    def give(self, caller: CallerClass) -> None:
        with self._lock:
            if self._held[caller] <= 0:
                raise ValueError(f"no {caller} seat is held")
            self._held[caller] -= 1

    def held(self) -> dict[CallerClass, int]:
        with self._lock:
            return dict(self._held)


@dataclass(frozen=True)
class Seat:
    """A job's semaphore permit and, where admission uses classes, its class seat
    (`ClassExecutor.take_seat`)."""

    executor: ClassExecutor
    caller: CallerClass

    def release(self) -> None:
        """Give back the class seat and the semaphore unit. The unit goes back even when giving
        the class seat raises, so an accounting error does not cost any thread."""
        try:
            if self.executor.seats is not None:
                self.executor.seats.give(self.caller)
        finally:
            self.executor.semaphore.release()


@dataclass(frozen=True)
class ClassExecutor:
    """An executor and same-sized admission semaphore.

    `name` is the surface-qualified executor name (`datasets-read`). It prefixes the
    worker thread names and appears in the shutdown drain log line. The executor runs every
    job under a copy of its submitter's context, so a door that submits to it directly still
    reads the request's bound graph release and origin catalogue.
    """

    executor: ContextCarryingExecutor
    semaphore: HeadroomSemaphore
    pool_size: int
    name: str
    # Seats by caller class, `None` on an executor any caller may fill.
    seats: ClassSeats | None = None
    studio_reserve: int = 0
    background: ClassExecutor | None = None
    no_wait: bool = False

    def take_seat(self, caller: CallerClass, *, headroom: int = 0) -> Seat | None:
        """Take a thread for `caller` without waiting: one of its class's seats, when the
        executor seats by class, and a semaphore unit while more than `headroom` stay free.
        Returns the seat, or `None` when either is full."""
        if self.background is not None and caller is CallerClass.background:
            return self.background.take_seat(caller)
        if caller is CallerClass.outside:
            headroom = max(headroom, self.studio_reserve)
        if self.seats is not None and not self.seats.take(caller):
            return None
        if not self.semaphore.acquire_leaving(headroom):
            if self.seats is not None:
                self.seats.give(caller)
            return None
        return Seat(executor=self, caller=caller)

    def has_thread(self, caller: CallerClass) -> bool:
        """Whether a thread is free to `caller` now, taking none. A class's seats (`seats`) are
        not read, so `take_seat` may still refuse on an executor that has them."""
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

        The job is seated as the request's caller class (`ledger.caller_class`), which is bound
        in the job's context (`ledger.admitting_as`), so its ledger reservations charge the same
        class. On an executor that seats by class, a background job tries once, whatever
        `wait_seconds` says.

        `refuse` builds the door's backpressure exception, raised when no permit it may take
        comes free within `wait_seconds` and when the executor has shut down. The wait polls
        the semaphore every `_ADMISSION_POLL_SECONDS` on the event loop, so no thread blocks on
        it and a cancelled wait has no permit. The default `0` takes a free permit or refuses.
        A done callback on the executor future releases the permit, so cancelling a queued
        future frees it and a running job keeps it until the job returns. On `BrokenExecutor`,
        which signals a permanently failed pool, the permit is released, the failure is logged,
        and the error propagates.

        `keep_waiting`, when given, is asked at every poll of the wait, and a false answer ends
        the wait with `refuse()`, as a caller whose bound graph release was swapped out drops
        it (`admission.bound_release_served`).

        `headroom` is the permits that must stay free after this job takes one
        (`HeadroomSemaphore.acquire_leaving`). A background mint leaves one for other callers.
        A callable is asked at every poll, so a waiting job can leave room for others that
        arrive while it waits.

        `timings`, when given, records `queue` from this call to the job's start, the wait for
        a permit included, and `handoff` from the job's finish to this coroutine resuming on
        the event loop.

        `on_done`, when given, is called once: when the job ends, from the executor future's
        done callback, or at once when the job is never submitted. A caller that stops
        waiting, for example at its deadline, leaves `on_done` to the job's end. This keeps
        any reservation the caller made for the job active until it finishes.
        """
        entered = time.perf_counter()
        caller = caller_class() if caller is None else caller
        if self.no_wait or (
            caller is CallerClass.background and (self.seats is not None or self.background)
        ):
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
        """Run `job` on the executor under `seat`, which the caller took (`take_seat`) and which
        this call owns from its start. It is released when the job ends, or at once when the
        job is never submitted, and `on_done` is called then too. The job runs as the seat's
        caller class. `refuse`, `timings`, `on_done` and the release on `BrokenExecutor` are as
        `run` describes. `entered` is where the `queue` phase starts, the call itself by
        default.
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
        """Submit work with a reserved seat and return it only when the future ends."""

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
        """Wait until every permit is free or the shutdown budget expires.

        Run off the event loop. Acquired permits are released immediately, so
        the drain leaves the semaphore's capacity unchanged. Log the permits
        still in use when the budget expires. The caller closes its dependencies
        anyway.
        """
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
    """A job that records its `queue` phase, from `entered` to its start, and its `handoff`
    phase on demand. A job still running when its caller stops waiting records no `handoff`."""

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
    seats: ClassSeats | None = None,
    studio_reserve: int = 0,
    background: ClassExecutor | None = None,
    no_wait: bool = False,
) -> ClassExecutor:
    """Build an executor and same-sized bounded semaphore, seated by class with `seats`.

    Separate executors keep blocked datastore work from starving other
    surfaces. The bounded semaphore raises on double release.
    """
    door_name = f"{surface}-{name}"
    return ClassExecutor(
        executor=ContextCarryingExecutor(max_workers=pool_size, thread_name_prefix=door_name),
        semaphore=HeadroomSemaphore(pool_size),
        pool_size=pool_size,
        name=door_name,
        seats=seats,
        studio_reserve=studio_reserve,
        background=background,
        no_wait=no_wait,
    )


__all__ = ["ClassExecutor", "ClassSeats", "Seat", "build_class_executor"]
