"""Count and time the SDMX requests one caller's work sends.

The tally follows the copied context and the client's chunk workers; a bare `Executor.submit` drops
it. Times run to response headers and are summed, so they can exceed wall time.
"""

from __future__ import annotations

import contextvars
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Lock

_tally: contextvars.ContextVar[RequestTally | None] = contextvars.ContextVar(
    "sdmx_request_tally", default=None
)


@dataclass
class RequestTally:
    _lock: Lock = field(default_factory=Lock, repr=False, compare=False)
    _requests: int = 0
    _ms: float = 0.0

    def sent(self) -> None:
        with self._lock:
            self._requests += 1

    def answered(self, ms: float) -> None:
        with self._lock:
            self._ms += ms

    def totals(self) -> tuple[int, float]:
        with self._lock:
            return self._requests, self._ms


@contextmanager
def tallying_requests() -> Generator[RequestTally]:
    tally = RequestTally()
    with _bound(tally):
        yield tally


def carrying_tally[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    """Bind the calling thread's tally in `fn`, for a pool that does not copy the context."""
    tally = _tally.get()
    if tally is None:
        return fn

    def run(*args: P.args, **kwargs: P.kwargs) -> R:
        with _bound(tally):
            return fn(*args, **kwargs)

    return run


def note_sent() -> RequestTally | None:
    tally = _tally.get()
    if tally is not None:
        tally.sent()
    return tally


@contextmanager
def _bound(tally: RequestTally) -> Generator[None]:
    token = _tally.set(tally)
    try:
        yield
    finally:
        _tally.reset(token)


__all__ = ["RequestTally", "carrying_tally", "note_sent", "tallying_requests"]
