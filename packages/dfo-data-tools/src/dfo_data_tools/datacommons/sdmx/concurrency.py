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

# Poll every 20 ms so coordinators notice completed siblings while waiting
# for a contended slot, including when `total_concurrency < chunk_concurrency`.
SLOT_POLL_INTERVAL = 0.02


def _on_chunk_future_done(future: Future[Any], *, plan_index: int, guard: DeadlineGuard) -> None:
    """Record a genuine future failure and abort immediately, even if an earlier chunk is blocked.

    Successes, cancellations, and `ReadStoppedError` markers leave the
    registry unchanged. Retrieving each exception also prevents unobserved-
    future warnings after an aborted read returns.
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
    """The requests a client has admitted, and the `httpx.Client` close that waits for them.

    `close` rejects new work and calls `close_client` once every active request has settled.
    """

    def __init__(self, close_client: Callable[[], None]) -> None:
        self._close_client = close_client
        self._lifecycle_lock = threading.Lock()
        self._close_started = False
        self._client_closed = False
        self._active_requests = 0

    def close(self) -> None:
        """Reject new work and close once active requests have settled."""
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
        """Extend an operation already admitted before close() started."""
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
    """One acquired total-concurrency slot, shared by the read that acquired it and each send
    that read launches on its thread. Each holder takes a lease, and the slot is freed when
    the last lease is released. It is built in the context that acquired the slot, and frees
    the slot under that context's claim (`slots.claiming`), whichever thread releases the last
    lease, so `ClaimedSlots` counts the release against the claim that took it."""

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
    """One holder's lease on a `TotalSlot`. Releasing it a second time does nothing, so a
    holder cannot free a slot another holder still uses."""

    def __init__(self, slot: TotalSlot) -> None:
        self._slot = slot
        self.released = False

    def retain(self) -> TotalSlotLease:
        """A new lease on the same slot, for a holder such as a send that may outlast its read."""
        return self._slot.lease()

    def release(self) -> None:
        self._slot._release(self)


def acquire_total_slot(
    semaphore: threading.BoundedSemaphore,
    guard: DeadlineGuard | None,
    *,
    wake_when: Callable[[], bool] | None = None,
) -> bool:
    """Acquire the slot every GET uses. Expiry raises `TimeoutError`.

    Without a guard, wait until a slot is free. With a guard, poll for
    slots and recheck expiry and abort between waits. `wake_when` lets a
    coordinator pop a completed sibling while a slot is contended. Return
    `True` with a slot acquired. Return `False` on abort or wake.
    Recheck conditions after acquisition and release the slot if they
    changed during the wait.
    """
    if guard is None:
        semaphore.acquire()
        return True
    while True:
        guard.check()  # raises TimeoutError once the deadline itself lands
        if guard.stopped.is_set():
            # Return `False` so the coordinator can report the sibling failure.
            return False
        if wake_when is not None and wake_when():
            return False
        if semaphore.acquire(timeout=min(SLOT_POLL_INTERVAL, guard.remaining())):
            # Recheck expiry and abort after acquisition, releasing the slot on either.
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
    """`slot`, a coordinator's lease released when its worker settles, or else a lease on a
    slot acquired here (`acquire_total_slot`) and released on exit. A read stopped while
    waiting for the slot raises `ReadStoppedError`."""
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
    """Shared worker/slot lifecycle and coordinator loop (`run`) for the two concurrent chunked
    reads."""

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
        """Submit an already-slot-backed worker while the read is active. The worker receives
        the slot's lease, so a send it launches can have the slot past the worker until the
        send settles or loses a decided race (`HedgedSender.send`)."""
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
            # Record any genuine failure so it aborts the read immediately.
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
        """Forget the recorded failures of a finished read. Each one's traceback holds this
        read, so the reference back would keep the landed rows until a garbage collection."""
        with self.guard._failures_lock:
            self.guard.failures.clear()

    def result(self, future: Future[Any]) -> Any:
        """Wait for the plan-head result without hiding another chunk's failure.

        Successful results merge in plan order. Completion callbacks record
        failures immediately, so the coordinator can report a later chunk's
        error while an earlier worker is stuck before response headers.
        """
        try:
            while True:
                try:
                    return future.result(timeout=SLOT_POLL_INTERVAL)
                except TimeoutError:
                    if future.done():
                        # Return the result or worker error from the completed future.
                        return future.result()
                    with self.guard._failures_lock:
                        if self.guard.failures:
                            self._failure_settled.wait()
                            raise self.guard.failures[min(self.guard.failures)] from None
        finally:
            # A worker's error holds this frame through its traceback (`run`).
            del future

    def run[T](
        self,
        chunks: Sequence[tuple[str, ...]],
        *,
        fetch: Callable[[tuple[str, ...], TotalSlotLease], T],
        land: Callable[[T, int], int],
    ) -> None:
        """Read `chunks` on the pool and land each result in plan order.

        `fetch(chunk, slot)` reads one chunk on a worker with the slot the loop acquired for
        it. `land(result, bytes_so_far)` merges the result and applies the read's caps, in the
        read's own order, and returns the bytes landed so far. The loop acquires each slot before it submits the chunk, pops
        results in plan order, reports the earliest genuine failure when a worker was stopped
        by a sibling's, and adds the bytes already landed to a worker's byte-cap error. The
        caller wraps the call in `finish`.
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
                    # Pop a completed sibling after a wake or abort.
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
                    # Add bytes from earlier chunks to this worker's byte-cap count.
                    raise rescale_worker_byte_cap_error(exc, bytes_so_far=bytes_so_far) from exc
                except ReadStoppedError:
                    # This worker stopped after a sibling failed. Report the earliest
                    # genuine failure recorded by chunk-plan index.
                    with guard._failures_lock:
                        idx = min(guard.failures) if guard.failures else None
                    if idx is not None:
                        exc = guard.failures[idx]
                        if isinstance(exc, SdmxCapExceededError) and exc.cap_kind == "bytes":
                            exc = rescale_worker_byte_cap_error(exc, bytes_so_far=bytes_so_far)
                        raise exc from None
                    raise
                # Check each landed chunk before submitting another to bound over-read.
                bytes_so_far = land(result, bytes_so_far)
                if next_chunk < len(chunks):
                    if not acquire_total_slot(
                        self._semaphore,
                        guard,
                        wake_when=lambda: any(f.done() for f in pending),
                    ):
                        # Pop the completed sibling before submitting another chunk.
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
            # A failed chunk's error holds this frame through its traceback, so a reference back
            # would keep the landed rows in memory until a garbage collection.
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
        # A worker still running drops its own failure when it settles (`_settle`).
        self._drop_failures()
        if should_end:
            self.guard.cancel()
            self._requests.end()
