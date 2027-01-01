"""The process-wide default executor, and helpers that carry the caller's context into any pool.

Work that counts the threads it starts binds a holder with `holding_threads`. A bare `submit` to an
untracked pool is not held, so use these helpers, and pass a thread started outside a pool, or a
task that can outlive its request, to `hold_thread`.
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

# Owners are compared by identity, since a replacement pool can reuse the `dfo-io` thread name.
_worker_owner = threading.local()

type ThreadHolder = Callable[[Future[Any] | asyncio.Future[Any]], None]

_holder: contextvars.ContextVar[ThreadHolder | None] = contextvars.ContextVar(
    "dfo_thread_holder", default=None
)


@contextmanager
def holding_threads(hold: ThreadHolder) -> Generator[None]:
    """`hold` may be called from any thread."""
    token = _holder.set(hold)
    try:
        yield
    finally:
        _holder.reset(token)


def hold_thread(future: Future[Any] | asyncio.Future[Any]) -> None:
    hold = _holder.get()
    if hold is not None:
        hold(future)


def hold_submitted(executor: Executor, future: Future[Any]) -> None:
    """Skipped when `executor` tracks the futures itself."""
    if not _holds_its_threads(executor):
        hold_thread(future)


def _holds_its_threads(executor: Executor) -> bool:
    return isinstance(executor, SaturationTrackingExecutor | ContextCarryingExecutor)


def current_thread_is_owned_by(executor: Executor) -> bool:
    return getattr(_worker_owner, "executor", None) is executor


class _RunsOrRefuses(ThreadPoolExecutor):
    """`ThreadPoolExecutor.submit` queues before starting a thread, so a raising submit can leave
    work that still runs. This cancels it unless a worker has it.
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
    """Thread pool that warns when every worker is busy.

    A running thread cannot be interrupted and keeps its slot until the function returns. A subclass
    that refuses work past its size sets `saturation_consequence`.
    """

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
            # A refused submit never runs, so it must not keep a slot.
            self._release_slot(None)
            raise
        # On the raw future, so a queued cancellation that skips `fn` still releases the slot.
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
    """For pools where each job is one request's work, since a job takes its submitter's context. A
    pool sharing work across requests uses `submit_detached`.
    """

    @override
    def submit(self, fn, /, *args: Any, **kwargs: Any):  # type: ignore[override]
        future = super().submit(contextvars.copy_context().run, fn, *args, **kwargs)
        hold_thread(future)
        return future


def submit_with_context[**P, R](
    executor: Executor, fn: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs
) -> Future[R]:
    """Context variables, such as the bound origin catalogue, do not cross `Executor.submit`."""
    context = contextvars.copy_context()

    def run() -> R:
        return context.run(fn, *args, **kwargs)

    future = executor.submit(run)
    hold_submitted(executor, future)
    return future


async def run_in_executor_with_context[*Ts, R](
    executor: Executor | None, fn: Callable[[*Ts], R], /, *args: *Ts
) -> R:
    """`None` is the loop's default executor."""
    if executor is not None and not _holds_its_threads(executor):
        return await asyncio.wrap_future(submit_with_context(executor, fn, *args))
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(executor, contextvars.copy_context().run, fn, *args)


def map_in_threads[T, R](
    fn: Callable[[T], R], items: Sequence[T], *, max_workers: int, thread_name_prefix: str
) -> list[R]:
    """`fn(item)` for each item, in order, on up to `max_workers` daemon threads with the caller's
    context.

    After a failure no further item starts, and the earliest failed item's exception is raised, as a
    loop would. Daemon threads let interpreter exit abandon the rest.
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
            # Each error's traceback reaches `errors`, a cycle that would keep the results in
            # memory.
            errors.clear()
    return [results[index] for index in range(len(items))]
