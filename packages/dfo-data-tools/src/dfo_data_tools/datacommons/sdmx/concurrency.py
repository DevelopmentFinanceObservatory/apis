from __future__ import annotations

import threading
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from typing import Any

from dfo_data_tools.datacommons.sdmx.deadline import DeadlineGuard, ReadStoppedError
from dfo_data_tools.datacommons.sdmx.errors import SdmxCapExceededError
from dfo_data_tools.datacommons.sdmx.request_tally import carrying_tally
from dfo_data_tools.datacommons.sdmx.response import rescale_worker_byte_cap_error
from dfo_data_tools.datacommons.sdmx.slots import claiming, current_claim
from dfo_data_tools.platform.telemetry.timings import carrying_timings

# Poll so coordinators notice completed siblings while waiting for a contended slot.
SLOT_POLL_INTERVAL = 0.02


def _on_chunk_future_done(future: Future[Any], *, plan_index: int, guard: DeadlineGuard) -> None:
    """Record a genuine failure and abort at once, even if an earlier chunk is blocked.

    Retrieving the exception also prevents unobserved-future warnings.
    """

    try:
        exc = future.exception()
    except CancelledError:
        return
    if exc is None or isinstance(exc, ReadStoppedError):
        return
    # Make failure registration atomic with slot-backed worker admission.
    with guard._admission_lock:
        with guard._failures_lock:
            guard.failures.setdefault(plan_index, exc)
        guard.failure_landed.set()
        guard.abort()


class ActiveRequests:
    """The requests a client has admitted, and the close that waits for them."""

    def __init__(self, close_client: Callable[[], None]) -> None:
        self._close_client = close_client
        self._lifecycle_lock = threading.Lock()
        self._close_started = False
        self._client_closed = False
        self._active_requests = 0

    def close(self) -> None:
        with self._lifecycle_lock:
            self._close_started = True
            close_now = self._active_requests == 0 and not self._client_closed
            if close_now:
                self._client_closed = True
        if close_now:
            self._close_client()

    def begin(self) -> None:
        with self._lifecycle_lock:
            if self._close_started:
                raise RuntimeError("SdmxClient is closed")
            self._active_requests += 1

    def retain(self) -> None:
        with self._lifecycle_lock:
            self._active_requests += 1

    def end(self) -> None:
        with self._lifecycle_lock:
            self._active_requests -= 1
            close_now = (
                self._close_started and self._active_requests == 0 and not self._client_closed
            )
            if close_now:
                self._client_closed = True
        if close_now:
            self._close_client()


class TotalSlot:
    """One acquired total-concurrency slot, freed when the last lease on it is released.

    It is freed under the claim of the context that acquired it, whichever thread releases it.
    """

    def __init__(self, semaphore: threading.BoundedSemaphore) -> None:
        self._semaphore = semaphore
        self._claim = current_claim()
        self._leases = 0
        self._lock = threading.Lock()

    def lease(self) -> TotalSlotLease:
        with self._lock:
            self._leases += 1
        return TotalSlotLease(self)

    def _release(self, lease: TotalSlotLease) -> None:
        with self._lock:
            if lease.released:
                return
            lease.released = True
            self._leases -= 1
            freed = self._leases == 0
        if freed:
            with claiming(self._claim):
                self._semaphore.release()


class TotalSlotLease:
    """A second release does nothing, so a holder cannot free a slot another still uses."""

    def __init__(self, slot: TotalSlot) -> None:
        self._slot = slot
        self.released = False

    def retain(self) -> TotalSlotLease:
        return self._slot.lease()

    def release(self) -> None:
        self._slot._release(self)


def acquire_total_slot(
    semaphore: threading.BoundedSemaphore,
    guard: DeadlineGuard | None,
    *,
    wake_when: Callable[[], bool] | None = None,
) -> bool:
    """Acquire the slot every GET uses.

    Returns `False`, with no slot, on abort or when `wake_when` is true.

    Raises:
        TimeoutError: the guard's deadline passed.
    """
    if guard is None:
        semaphore.acquire()
        return True
    while True:
        guard.check()  # raises TimeoutError once the deadline itself lands
        if guard.stopped.is_set():
            return False
        if wake_when is not None and wake_when():
            return False
        if semaphore.acquire(timeout=min(SLOT_POLL_INTERVAL, guard.remaining())):
            try:
                guard.check()
            except BaseException:
                semaphore.release()
                raise
            if guard.stopped.is_set():
                semaphore.release()
                return False
            if wake_when is not None and wake_when():
                semaphore.release()
                return False
            return True


@contextmanager
def slot_lease(
    semaphore: threading.BoundedSemaphore,
    guard: DeadlineGuard | None,
    slot: TotalSlotLease | None,
) -> Generator[TotalSlotLease]:
    """The coordinator's `slot`, or one acquired here and released on exit.

    Raises:
        ReadStoppedError: the read stopped while waiting for the slot.
    """
    if slot is not None:
        yield slot
        return
    if not acquire_total_slot(semaphore, guard):
        raise ReadStoppedError()
    lease = TotalSlot(semaphore).lease()
    try:
        yield lease
    finally:
        lease.release()


class ConcurrentChunkRead:
    """Worker and slot lifecycle shared by the two concurrent chunked reads."""

    def __init__(
        self,
        requests: ActiveRequests,
        semaphore: threading.BoundedSemaphore,
        guard: DeadlineGuard,
        *,
        max_workers: int,
    ) -> None:
        self._requests = requests
        self._semaphore = semaphore
        self.guard = guard
        self._max_workers = max_workers
        self.pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="sdmx-chunk")
        self._futures: set[Future[Any]] = set()
        self._finished = False
        self._lifecycle_ended = False
        self._failure_settled = threading.Event()
        self._lock = threading.Lock()
        # Keep the client open until workers stalled before response headers settle.
        self._requests.retain()

    def submit(
        self,
        worker: Callable[[TotalSlotLease], Any],
        *,
        plan_index: int,
        wake_when: Callable[[], bool] | None,
    ) -> Future[Any] | None:
        """Submit a worker that already has a slot, while the read is active."""
        lease = TotalSlot(self._semaphore).lease()
        with self.guard._admission_lock:
            if self.guard.stopped.is_set() or (wake_when is not None and wake_when()):
                lease.release()
                return None
            future = self.pool.submit(
                self._run_worker, carrying_tally(carrying_timings(partial(worker, lease)))
            )
            with self._lock:
                self._futures.add(future)
            # Close admission before the released permit can wake another coordinator.
            future.add_done_callback(
                lambda done: _on_chunk_future_done(done, plan_index=plan_index, guard=self.guard)
            )
            future.add_done_callback(lambda done: self._settle(done, lease))
            return future

    def _run_worker(self, worker: Callable[[], Any]) -> Any:
        self.guard.preflight()
        return worker()

    def _settle(self, future: Future[Any], lease: TotalSlotLease) -> None:
        lease.release()
        # Publish the released lease before `result()` reports a sibling failure.
        if self.guard.failure_landed.is_set():
            self._failure_settled.set()
        with self._lock:
            self._futures.discard(future)
            finished = self._finished
            should_end = finished and not self._futures and not self._lifecycle_ended
            if should_end:
                self._lifecycle_ended = True
        if finished:
            self._drop_failures()
        if should_end:
            self.guard.cancel()
            self._requests.end()

    def _drop_failures(self) -> None:
        """Drop recorded failures, whose tracebacks reference this read and would keep its rows
        alive.
        """
        with self.guard._failures_lock:
            self.guard.failures.clear()

    def result(self, future: Future[Any]) -> Any:
        """Wait for the plan-head result without hiding another chunk's failure."""
        try:
            while True:
                try:
                    return future.result(timeout=SLOT_POLL_INTERVAL)
                except TimeoutError:
                    if future.done():
                        return future.result()
                    with self.guard._failures_lock:
                        if self.guard.failures:
                            self._failure_settled.wait()
                            raise self.guard.failures[min(self.guard.failures)] from None
        finally:
            # A worker's error references this frame through its traceback.
            del future

    def run[T](
        self,
        chunks: Sequence[tuple[str, ...]],
        *,
        fetch: Callable[[tuple[str, ...], TotalSlotLease], T],
        land: Callable[[T, int], int],
    ) -> None:
        """Read `chunks` on the pool and `land` each result in plan order.

        The earliest genuine failure is reported. The caller wraps the call in `finish`.
        """
        guard = self.guard
        bytes_so_far = 0
        pending: list[Future[T]] = []
        try:
            for i in range(min(self._max_workers, len(chunks))):
                # The coordinator acquires each slot before submit. `wake_when`
                # lets a completed sibling pre-empt a contended acquire.
                if not acquire_total_slot(
                    self._semaphore, guard, wake_when=lambda: any(f.done() for f in pending)
                ):
                    break
                future = self.submit(
                    lambda slot, chunk=chunks[i]: fetch(chunk, slot),
                    plan_index=i,
                    wake_when=lambda: any(f.done() for f in pending),
                )
                if future is None:
                    break
                pending.append(future)
            next_chunk = len(pending)
            for _chunk in chunks:
                # Pop in plan order so completion timing cannot reorder output.
                future = pending.pop(0)
                try:
                    result = self.result(future)
                except SdmxCapExceededError as exc:
                    if exc.cap_kind != "bytes":
                        raise
                    raise rescale_worker_byte_cap_error(exc, bytes_so_far=bytes_so_far) from exc
                except ReadStoppedError:
                    # This worker stopped after a sibling failed; report the earliest genuine
                    # failure.
                    with guard._failures_lock:
                        idx = min(guard.failures) if guard.failures else None
                    if idx is not None:
                        exc = guard.failures[idx]
                        if isinstance(exc, SdmxCapExceededError) and exc.cap_kind == "bytes":
                            exc = rescale_worker_byte_cap_error(exc, bytes_so_far=bytes_so_far)
                        raise exc from None
                    raise
                # Check each landed chunk before submitting another, to bound over-read.
                bytes_so_far = land(result, bytes_so_far)
                if next_chunk < len(chunks):
                    if not acquire_total_slot(
                        self._semaphore,
                        guard,
                        wake_when=lambda: any(f.done() for f in pending),
                    ):
                        continue
                    future = self.submit(
                        lambda slot, chunk=chunks[next_chunk]: fetch(chunk, slot),
                        plan_index=next_chunk,
                        wake_when=lambda: any(f.done() for f in pending),
                    )
                    if future is None:
                        continue
                    pending.append(future)
                    next_chunk += 1
        finally:
            # A failed chunk's error references this frame, so a reference back would keep the
            # landed rows in memory until a garbage collection.
            future = exc = None
            pending.clear()

    def finish(self, *, aborted: bool) -> None:
        if aborted:
            self.guard.abort()
            self.pool.shutdown(wait=False, cancel_futures=True)
        else:
            self.pool.shutdown(wait=True)
        with self._lock:
            self._finished = True
            should_end = not self._futures and not self._lifecycle_ended
            if should_end:
                self._lifecycle_ended = True
        self._drop_failures()
        if should_end:
            self.guard.cancel()
            self._requests.end()
