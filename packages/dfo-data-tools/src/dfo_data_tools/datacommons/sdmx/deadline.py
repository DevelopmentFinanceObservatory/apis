from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator
from concurrent.futures import Future
from contextlib import suppress

import httpx
import pyarrow as pa

from dfo_data_tools.datacommons.sdmx.errors import SdmxTransportError
from dfo_data_tools.datacommons.sdmx.results import SdmxObservation

_DEADLINE_EXCEEDED_DETAIL = "the SDMX read exceeded its absolute caller deadline"


class ReadStoppedError(SdmxTransportError):
    """A request stopped by a sibling's failure or cap. It never reaches a caller."""

    def __init__(self) -> None:
        super().__init__("the chunked read was aborted before this chunk's request was served")


class DeadlineGuard:
    """One deadline and abort signal shared by a read's open responses.

    httpx times each transport operation alone, so this bounds the whole read and closes armed
    responses. The deadline is the earlier of the caller's and the bound request deadline.
    `window_seconds` counts from when the first GET has a slot.
    """

    def __init__(
        self, deadline: float | None = None, *, window_seconds: float | None = None
    ) -> None:
        self.deadline = deadline
        self.window_seconds = window_seconds
        self._window_opened = False
        self.expired = threading.Event()
        self.stopped = threading.Event()
        # Settles when the read stops or expires, so a wait on its sends can wake at once.
        self.ended: Future[None] = Future()
        self._lock = threading.Lock()
        # Serialise worker admission with failure registration, so no later worker starts a GET.
        self._admission_lock = threading.RLock()
        self._active = True
        self._responses: set[httpx.Response] = set()
        # Failures by plan index decide which error is reported.
        self.failures: dict[int, BaseException] = {}
        self._failures_lock = threading.Lock()
        self.failure_landed = threading.Event()
        if deadline is not None:
            self._timer = threading.Timer(self.remaining(), self._expire)
            self._timer.daemon = True
            self._timer.start()
        else:
            self._timer = None

    def open_window(self) -> None:
        with self._lock:
            if self.window_seconds is None or self._window_opened or not self._active:
                return
            self._window_opened = True
            window_end = time.monotonic() + self.window_seconds
            if self.deadline is not None and self.deadline <= window_end:
                return
            self.deadline = window_end
            if self._timer is not None:
                self._timer.cancel()
            self._timer = threading.Timer(self.window_seconds, self._expire)
            self._timer.daemon = True
            self._timer.start()

    def remaining(self) -> float:
        if self.deadline is None:
            return float("inf")
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            self._expire()
            raise TimeoutError(_DEADLINE_EXCEEDED_DETAIL)
        return remaining

    def arm(self, response: httpx.Response) -> None:
        with self._lock:
            stopped = self.stopped.is_set()
            expired = self.expired.is_set()
            active = self._active
            if active:
                self._responses.add(response)
        if not active:
            # Close a response that arrives after guard teardown, before reading its body.
            self._abort(response)
            raise ReadStoppedError()
        if expired:
            self._abort(response)
            raise TimeoutError(_DEADLINE_EXCEEDED_DETAIL)
        if stopped:
            # `abort()` already took its response snapshot. Close this late arrival locally.
            self._abort(response)
            raise ReadStoppedError()

    def disarm(self, response: httpx.Response) -> None:
        with self._lock:
            self._responses.discard(response)

    def check(self) -> None:
        if self.deadline is not None and (
            self.expired.is_set() or time.monotonic() >= self.deadline
        ):
            self._expire()
            raise TimeoutError(_DEADLINE_EXCEEDED_DETAIL)

    def raise_if_expired(self, exc: BaseException) -> None:
        if self.deadline is not None and (
            self.expired.is_set() or time.monotonic() >= self.deadline
        ):
            self._expire()
            raise TimeoutError(_DEADLINE_EXCEEDED_DETAIL) from exc

    def abort(self) -> None:
        """Stop the read, release slot waiters and close armed responses. Idempotent."""
        with self._admission_lock, self._lock:
            if not self._active:
                return
            self.stopped.set()
            self._end()
            responses = list(self._responses)
        for response in responses:
            self._abort(response)

    def preflight(self) -> None:
        with self._admission_lock:
            self.check()
            if self.stopped.is_set() or not self._active:
                raise ReadStoppedError()

    def cancel(self) -> None:
        with self._lock:
            self._active = False
            self._responses.clear()
        if self._timer is not None:
            self._timer.cancel()

    def _expire(self) -> None:
        with self._lock:
            if not self._active:
                return
            self.expired.set()
            self._end()
            responses = list(self._responses)
        for response in responses:
            self._abort(response)

    def _end(self) -> None:
        """Settle `ended`, once. The caller has `_lock`."""
        if not self.ended.done():
            self.ended.set_result(None)

    @staticmethod
    def _abort(response: httpx.Response) -> None:
        # Socket shutdown interrupts blocked reads. `response.close()` releases the connection.
        network_stream = response.extensions.get("network_stream")
        get_extra_info = getattr(network_stream, "get_extra_info", None)
        if get_extra_info is not None:
            try:
                active_socket = get_extra_info("socket")
                if active_socket is not None:
                    shutdown = getattr(active_socket, "shutdown", None)
                    if shutdown is not None:
                        shutdown(socket.SHUT_RDWR)
            except (OSError, RuntimeError):
                pass
        with suppress(OSError, RuntimeError, ValueError):
            response.close()


def rows_before_deadline(
    rows: Iterator[SdmxObservation], guard: DeadlineGuard
) -> Iterator[SdmxObservation]:
    while True:
        guard.check()
        try:
            row = next(rows)
        except StopIteration:
            guard.check()
            return
        except BaseException as exc:
            guard.raise_if_expired(exc)
            raise
        guard.check()
        yield row


def batches_before_deadline(
    batches: Iterator[pa.RecordBatch], guard: DeadlineGuard
) -> Iterator[pa.RecordBatch]:
    while True:
        guard.check()
        try:
            batch = next(batches)
        except StopIteration:
            guard.check()
            return
        except BaseException as exc:
            guard.raise_if_expired(exc)
            raise
        guard.check()
        yield batch
