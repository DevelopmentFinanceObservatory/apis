"""Creates the Cloud Tasks task of a head check on a pool thread, beside the request.

A stored read past its head's recheck window records the check's row in the request
(`head_check.request_head_check`) and hands the task create to the surface's `TaskCreatePool`,
so the create runs while the read resolves, reads and builds the rest of its answer. The pool
has `TASK_CREATE_WORKERS` threads and at most `TASK_CREATE_CAPACITY` creates queued or
running. A create offered to a full pool, or to one shut down, is refused and leaves the row
undispatched. The pool starts no thread until its first create. A door that lists a file whose
move facts are unread hands it the queue of the file's refill too
(`move_facts_refill.offer_served_refills`), which the door joins for at most
`move_facts_refill.REFILL_OFFER_JOIN_SECONDS` and a later read queues again if it is refused
or outlives the join.

Cloud Run throttles an instance's CPU once no request is in flight, so a create still running
after its response left could freeze until the next request and outlive its deadline. A door
that serves such reads therefore opens `joining_creates` around its work: each create a read
offers inside it is recorded (`OfferedCreates`), and the door waits for them on the event loop
before its response leaves, at most until the latest create's deadline, under the
`head_check_join` phase. A read with no door around it (`offered_creates()` is `None`), or one
an executor job still runs after its door's join started (`OfferedCreates.closed`), creates
inline, as `InlineTaskCreates` does.

A create that fails, times out, never runs, or outlives the join leaves the row `pending` with
no recorded dispatch, which is what a failed inline create left. A later read past
`ENQUEUE_RECOVERY_SECONDS` claims the retry (`claim_dispatch_retry`) and offers the create
again, under the same task name, so Cloud Tasks runs the check once. Shutdown refuses new
creates, drops queued ones, and waits for running ones for what remains of the surface's drain
budget, and at least `TASK_CREATE_DRAIN_RESERVE_SECONDS`, so the task client and the store are
not closed under a create. The recovery retries a dropped create.

Each create runs in an empty context, so it adds nothing to the timings of the request that
offered it, whose join is timed in its place, and has no request deadline.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import threading
import time
from collections.abc import AsyncGenerator, Callable, Generator, Hashable
from concurrent.futures import Future
from contextlib import asynccontextmanager, contextmanager
from typing import Any, Protocol

from dfo_apis.datasets.runtime.shutdown import ShutdownBudget
from dfo_data_tools.platform.runtime.executor import ContextCarryingExecutor
from dfo_data_tools.platform.telemetry.timings import PhaseTimings

logger = logging.getLogger(__name__)

# Creates run at once. Each waits at most `HEAD_CHECK_ENQUEUE_TIMEOUT_SECONDS` (one second), so
# two threads clear a full pool in at most `TASK_CREATE_CAPACITY / 2` seconds.
TASK_CREATE_WORKERS = 2

# Creates queued or running at once. One read per due head offers a create, so a burst of reads
# across this many distinct heads fills it.
TASK_CREATE_CAPACITY = 32

# The least a shutdown waits for running creates, even when the executors' drains spent the
# surface's budget: one create's one-second deadline with room to record its dispatch.
TASK_CREATE_DRAIN_RESERVE_SECONDS = 1.5

# The phase a door's wait for its offered creates is timed under.
JOIN_PHASE = "head_check_join"


class TaskCreates(Protocol):
    """Where a read hands the task create of a head check it recorded."""

    def offer[T](self, create: Callable[[], T]) -> Future[T] | None:
        """Run `create`, now or later, and return its future, or `None` when it is refused."""
        ...


class InlineTaskCreates:
    """Runs each create in the caller's thread and returns its settled future. The default of
    a `DefinitionDeps` built outside the surface's lifespan, such as a worker run's or a
    test's. What `create` raises propagates to the caller."""

    def offer[T](self, create: Callable[[], T]) -> Future[T]:
        future: Future[T] = Future()
        future.set_result(create())
        return future


class OfferedCreates:
    """The creates one request offered, each with the monotonic deadline its join waits to.
    It closes once its join starts or its block ends, so a create an executor job offers
    after that, outliving its door after a timeout or a client disconnect, is not recorded
    (`add`) and the job's caller knows no join waits for it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._offered: list[tuple[Future[Any], float]] = []
        self._claimed: set[Hashable] = set()
        self._closed = False

    @property
    def closed(self) -> bool:
        """Whether the join has started or the block has ended, so nothing added is joined."""
        with self._lock:
            return self._closed

    def add(self, future: Future[Any], *, timeout: float) -> bool:
        """Record `future`, which the join waits for at most `timeout` seconds from now, and
        return `True`. Return `False`, recording nothing, once the scope is closed."""
        with self._lock:
            if self._closed:
                return False
            self._offered.append((future, time.monotonic() + timeout))
            return True

    def claim(self, key: Hashable) -> bool:
        """Whether this is the request's first claim of `key`, so work keyed by it is offered
        once a request whichever read offers it first."""
        with self._lock:
            if key in self._claimed:
                return False
            self._claimed.add(key)
            return True

    def close(self) -> None:
        """Record nothing more (`add`)."""
        with self._lock:
            self._closed = True

    async def join(self, timings: PhaseTimings) -> None:
        """Wait on the event loop for every recorded create still running, until the latest of
        their deadlines, timing the wait under `JOIN_PHASE`. A request that offered none
        records nothing. Creates still running at the deadline are logged once and left to
        the recovery. It closes the scope first, so a create offered after it starts is not
        recorded."""
        with self._lock:
            self._closed = True
            offered = list(self._offered)
        if not offered:
            return
        started = time.perf_counter()
        running = [future for future, _deadline in offered if not future.done()]
        if running:
            timeout = max(0.0, max(deadline for _future, deadline in offered) - time.monotonic())
            waiting = [asyncio.wrap_future(future) for future in running]
            for wrapped in waiting:
                wrapped.add_done_callback(_retrieve)
            _done, pending = await asyncio.wait(waiting, timeout=timeout)
            if pending:
                logger.warning(
                    "%d task create(s) still running when the request's join ended; a "
                    "later read retries any that fail",
                    len(pending),
                )
        timings.record(JOIN_PHASE, (time.perf_counter() - started) * 1000)


_offered: contextvars.ContextVar[OfferedCreates | None] = contextvars.ContextVar(
    "datasets_offered_task_creates", default=None
)


def offered_creates() -> OfferedCreates | None:
    """The creates of the request this runs in, or `None` outside `offering_creates`. An
    executor job still running after its door's join started finds them `closed`."""
    return _offered.get()


@contextmanager
def offering_creates() -> Generator[OfferedCreates]:
    """Record the creates offered inside the block, and in the executor jobs it submits, which
    run under a copy of its context."""
    offered = OfferedCreates()
    token = _offered.set(offered)
    try:
        yield offered
    finally:
        offered.close()
        _offered.reset(token)


@asynccontextmanager
async def joining_creates(timings: PhaseTimings) -> AsyncGenerator[None]:
    """Record the creates offered inside the block (`offering_creates`) and join them when it
    ends (`OfferedCreates.join`), so a door's response leaves after them."""
    with offering_creates() as offered:
        try:
            yield
        finally:
            await offered.join(timings)


class TaskCreatePool:
    """A bounded pool that runs each create on its thread."""

    def __init__(
        self,
        *,
        workers: int = TASK_CREATE_WORKERS,
        capacity: int = TASK_CREATE_CAPACITY,
        name: str = "datasets-task-create",
    ) -> None:
        self._executor = ContextCarryingExecutor(max_workers=workers, thread_name_prefix=name)
        self._capacity = capacity
        self._name = name
        self._held = 0
        self._closed = False
        self._idle = threading.Condition()

    def offer[T](self, create: Callable[[], T]) -> Future[T] | None:
        """Queue `create` and return its future, or return `None` when the pool already has
        `capacity` creates, has shut down or cannot start a thread for it. A refused create
        never runs."""
        with self._idle:
            if self._closed or self._held >= self._capacity:
                return None
            self._held += 1

        try:
            # The executor runs the create under the context it is submitted in.
            future = contextvars.Context().run(self._executor.submit, create)
        except RuntimeError:
            # Shut down between the check and the submit, or no thread can start.
            self._release()
            return None
        # Fires when the create returns and when shutdown drops it unrun.
        future.add_done_callback(self._settled)
        return future

    def wait_idle(self, timeout: float) -> bool:
        """Wait until no create is queued or running, at most `timeout` seconds, and return
        whether the pool is idle."""
        with self._idle:
            return self._idle.wait_for(lambda: self._held == 0, timeout=timeout)

    def shutdown(
        self, budget: ShutdownBudget, *, reserve: float = TASK_CREATE_DRAIN_RESERVE_SECONDS
    ) -> None:
        """Refuse new creates, drop queued ones and wait for running ones for what remains of
        `budget`, and at least `reserve` seconds. Run off the event loop."""
        with self._idle:
            self._closed = True
        self._executor.shutdown(wait=False, cancel_futures=True)
        if not self.wait_idle(max(budget.remaining(), reserve)):
            logger.warning(
                "%s pool's shutdown drain timed out with %d task create(s) running; their "
                "rows wait for a later read to retry them",
                self._name,
                self._held,
            )

    def _settled(self, future: Future[Any]) -> None:
        """Free the create's place and log what it raised."""
        self._release()
        if future.cancelled():
            return
        if (exc := future.exception()) is not None:
            logger.warning("%s: a task create raised", self._name, exc_info=exc)

    def _release(self) -> None:
        with self._idle:
            self._held -= 1
            self._idle.notify_all()


def _retrieve(future: asyncio.Future[Any]) -> None:
    """Mark the outcome of a joined create as read, so asyncio logs nothing for it; the pool
    logs what a create raised."""
    if not future.cancelled():
        future.exception()


__all__ = [
    "JOIN_PHASE",
    "TASK_CREATE_CAPACITY",
    "TASK_CREATE_DRAIN_RESERVE_SECONDS",
    "TASK_CREATE_WORKERS",
    "InlineTaskCreates",
    "OfferedCreates",
    "TaskCreatePool",
    "TaskCreates",
    "joining_creates",
    "offered_creates",
    "offering_creates",
]
