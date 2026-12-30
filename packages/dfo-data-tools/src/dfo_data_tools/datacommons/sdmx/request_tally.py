"""Count and time the SDMX requests one caller's work sends.

A caller binds a `RequestTally` with `tallying_requests`. `SdmxClient`'s request and response
hooks find it in the sending thread's context (`note_sent`). A read reaches it
on any thread the caller's context was copied to, and on the client's own chunk workers, which
`carrying_tally` binds it on. A bare `Executor.submit` drops it.

Each request counts once when it is sent, retries and hedge duplicates included. Its time runs
from sending it to its response headers, so it leaves out the wait for a request slot, reading
the body and parsing it. Times are summed: requests running at once each add their time, and
the sum can exceed the wall time. A request that ends in a transport error counts with no time,
and so does one still waiting for its headers when the tally is read, such as a duplicate that
lost its race.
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
    """SDMX requests and their summed milliseconds to response headers, written from any
    thread."""

    _lock: Lock = field(default_factory=Lock, repr=False, compare=False)
    _requests: int = 0
    _ms: float = 0.0

    def sent(self) -> None:
        """Count one request sent."""
        with self._lock:
            self._requests += 1

    def answered(self, ms: float) -> None:
        """Add `ms`, one request's time to its response headers."""
        with self._lock:
            self._ms += ms

    def totals(self) -> tuple[int, float]:
        """The requests sent so far and their summed milliseconds."""
        with self._lock:
            return self._requests, self._ms


@contextmanager
def tallying_requests() -> Generator[RequestTally]:
    """Bind a fresh tally for the block and every task and thread its context reaches."""
    tally = RequestTally()
    with _bound(tally):
        yield tally


def carrying_tally[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    """`fn`, run with the calling thread's tally bound, for a pool that does not copy the
    caller's context. `fn` itself when none is bound."""
    tally = _tally.get()
    if tally is None:
        return fn

    def run(*args: P.args, **kwargs: P.kwargs) -> R:
        with _bound(tally):
            return fn(*args, **kwargs)

    return run


def note_sent() -> RequestTally | None:
    """Count a request about to be sent on the bound tally, and return the tally its answer
    adds to, None when none is bound."""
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
