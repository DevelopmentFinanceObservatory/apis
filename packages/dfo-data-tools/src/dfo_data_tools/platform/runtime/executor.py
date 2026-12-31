"""The process-wide thread pool installed as the event loop's default executor, and
helpers that include the caller's context into any pool.

Work that counts the threads it starts binds a holder with `holding_threads`. Every thread
future submitted under it, from the block or from tasks and threads that inherit its context,
goes to the holder: through the default executor (`SaturationTrackingExecutor`), a
`ContextCarryingExecutor`, `submit_with_context`, `submit_detached` and
`run_in_executor_with_context`. A bare `submit` to another pool is not tracked, so the answer
path submits through these: graph reads and their hedges (`read_policy.ReadPolicy.run`), the
place-check probes (`place_scope.check_lists`) and same-shape reads, whose private loop runs
on a `ContextCarryingExecutor`. A thread started outside any pool passes its future to
`hold_thread`, as the SDMX hedge sends do (`sdmx.hedge`). So does a task that can outlive the
request that starts it.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import threading
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any, override

logger = logging.getLogger(__name__)

# Each worker's initialiser records the executor that started it. The app compares
# that owner by identity, since a replacement pool can reuse the `dfo-io` thread name
# and every SaturationTrackingExecutor stamps its workers the same way.
_worker_owner = threading.local()

type ThreadHolder = Callable[[Future[Any] | asyncio.Future[Any]], None]

_holder: contextvars.ContextVar[ThreadHolder | None] = contextvars.ContextVar(
    "dfo_thread_holder", default=None
)


@contextmanager
def holding_threads(hold: ThreadHolder) -> Generator[None]:
    """Pass every thread future submitted inside the block to `hold` (module docstring).
    `hold` may be called from any thread."""
    token = _holder.set(hold)
    try:
        yield
    finally:
        _holder.reset(token)


def hold_thread(future: Future[Any] | asyncio.Future[Any]) -> None:
    """Pass `future` to the bound holder, if any."""
    hold = _holder.get()
    if hold is not None:
        hold(future)


def hold_submitted(executor: Executor, future: Future[Any]) -> None:
    """Pass `future`, submitted to `executor`, to the bound holder, unless `executor`
    tracks the futures it makes itself."""
    if not _holds_its_threads(executor):
        hold_thread(future)


def _holds_its_threads(executor: Executor) -> bool:
    return isinstance(executor, SaturationTrackingExecutor | ContextCarryingExecutor)


def current_thread_is_owned_by(executor: Executor) -> bool:
    """True on a worker thread that `executor` itself started, regardless of the
    thread's name."""
    return getattr(_worker_owner, "executor", None) is executor


class _RunsOrRefuses(ThreadPoolExecutor):
    """Thread pool whose `submit` raises only for work that will not run.

    `ThreadPoolExecutor.submit` queues the work before it starts a thread for it, so when no
    thread can start, it raises and leaves the work to any worker the pool has. Here the work
    is cancelled before the error leaves, unless a worker already has it.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._start = threading.local()

    @override
    def submit(self, fn, /, *args: Any, **kwargs: Any):  # type: ignore[override]
        self._start.error = None
        future = super().submit(fn, *args, **kwargs)
        error, self._start.error = self._start.error, None
        try:
            if error is not None and future.cancel():
                raise error
            return future
        finally:
            del error  # Its traceback refers to this frame.

    @override
    def _adjust_thread_count(self) -> None:
        try:
            super()._adjust_thread_count()
        except Exception as exc:
            self._start.error = exc


class SaturationTrackingExecutor(_RunsOrRefuses):
    """Thread pool that logs a WARNING when its workers are all busy, so further work queues.

    The platform installs one as the loop's default executor (`dfo-io`), which every
    `asyncio.to_thread()` call across mounted surfaces submits to. The Graph surface
    runs its DCP reads on another (`graph-dcp`). A queued cancellation cancels the
    future and releases its slot. A running thread cannot be interrupted and has its
    slot until the function returns. Each log line names the pool by `thread_name_prefix`.
    A subclass that refuses work past its pool size sets `saturation_consequence` to say so.
    """

    # What the saturation warning says happens to the next submit.
    saturation_consequence = "new work will queue"

    def __init__(self, *, max_workers: int, thread_name_prefix: str, **kwargs: Any) -> None:
        super().__init__(
            max_workers=max_workers,
            thread_name_prefix=thread_name_prefix,
            initializer=self._mark_worker,
            **kwargs,
        )
        self._name = thread_name_prefix
        self._pool_size = max_workers
        self._lock = threading.Lock()
        self._in_flight = 0
        self._saturated = False

    def submit(self, fn, /, *args: Any, **kwargs: Any):  # type: ignore[override]
        with self._lock:
            self._in_flight += 1
            newly_saturated = self._in_flight >= self._pool_size and not self._saturated
            self._saturated = self._in_flight >= self._pool_size
        if newly_saturated:
            logger.warning(
                "thread pool %s saturated (%d/%d workers busy); %s",
                self._name,
                self._in_flight,
                self._pool_size,
                self.saturation_consequence,
            )

        try:
            future = super().submit(fn, *args, **kwargs)
        except BaseException:
            # A refused submit never runs, so it must not have a slot.
            self._release_slot(None)
            raise
        # The raw future's callback releases slots on completion and when queued cancellation
        # skips `fn`.
        future.add_done_callback(self._release_slot)
        hold_thread(future)
        return future

    def _mark_worker(self) -> None:
        _worker_owner.executor = self

    def _release_slot(self, _future: Future | None) -> None:
        with self._lock:
            self._in_flight -= 1
            cleared = self._saturated and self._in_flight < self._pool_size
            if cleared:
                self._saturated = False
        if cleared:
            logger.info(
                "thread pool %s no longer saturated (%d/%d workers busy)",
                self._name,
                self._in_flight,
                self._pool_size,
            )


class ContextCarryingExecutor(_RunsOrRefuses):
    """Thread pool whose every `submit` runs under a copy of the submitter's context.

    For pools that only ever run a request's work, so request-scoped state such as the
    bound graph release and origin catalogue reaches every job however it is submitted. A pool
    that runs work shared across requests passes the context it means instead
    (`request_deadline.submit_detached`).
    """

    @override
    def submit(self, fn, /, *args: Any, **kwargs: Any):  # type: ignore[override]
        future = super().submit(contextvars.copy_context().run, fn, *args, **kwargs)
        hold_thread(future)
        return future


def submit_with_context[**P, R](
    executor: Executor, fn: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs
) -> Future[R]:
    """Submit `fn` to run under a copy of the caller's context.

    Context variables do not cross `Executor.submit` or `loop.run_in_executor`, so
    request-scoped state such as the bound origin catalogue is lost on a pool thread.
    """
    context = contextvars.copy_context()

    def run() -> R:
        return context.run(fn, *args, **kwargs)

    future = executor.submit(run)
    hold_submitted(executor, future)
    return future


async def run_in_executor_with_context[*Ts, R](
    executor: Executor | None, fn: Callable[[*Ts], R], /, *args: *Ts
) -> R:
    """Await `fn(*args)` on `executor`, or on the loop's default executor when `None`,
    under a copy of the caller's context, as `asyncio.to_thread` does for the default."""
    if executor is not None and not _holds_its_threads(executor):
        return await asyncio.wrap_future(submit_with_context(executor, fn, *args))
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(executor, contextvars.copy_context().run, fn, *args)


def map_in_threads[T, R](
    fn: Callable[[T], R], items: Sequence[T], *, max_workers: int, thread_name_prefix: str
) -> list[R]:
    """`fn(item)` for each item, in `items` order, run on up to `max_workers` new daemon
    threads, each call under a copy of the caller's context.

    For synchronous code that waits on many independent reads, such as startup. Workers
    start items in `items` order, so every item before a failed one has started by the time
    it fails. On the first failure no further item starts and the started ones finish. Then
    the exception of the earliest failed item is raised, the one a loop over `items` would
    have raised. The workers are daemon threads, so interpreter exit does not wait for the
    items a caller abandoned, and an exception that interrupts the caller's wait, such as
    `KeyboardInterrupt`, stops them starting further items.
    """
    if not items:
        return []
    context = contextvars.copy_context()
    results: dict[int, R] = {}
    errors: dict[int, BaseException] = {}
    lock = threading.Lock()
    next_index = 0
    stopped = False

    def take() -> int | None:
        nonlocal next_index
        with lock:
            if stopped or next_index >= len(items):
                return None
            index, next_index = next_index, next_index + 1
            return index

    def work() -> None:
        nonlocal stopped
        while (index := take()) is not None:
            try:
                results[index] = context.copy().run(fn, items[index])
            except BaseException as exc:
                errors[index] = exc
                with lock:
                    stopped = True

    workers = [
        threading.Thread(target=work, name=f"{thread_name_prefix}_{n}", daemon=True)
        for n in range(min(max_workers, len(items)))
    ]
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
    finally:
        with lock:
            stopped = True
    if errors:
        try:
            raise errors[min(errors)]
        finally:
            # Each error holds a frame that reads `errors` through its traceback, so a reference
            # back would keep the results in memory until a garbage collection.
            errors.clear()
    return [results[index] for index in range(len(items))]
