"""GET slots with a reserve for claimed GETs that a caller waits on.

A claim says whether a caller waits on a read now, judged when each GET asks for a slot. With
`value` slots and `reserve`:

- an ordinary GET takes a slot while fewer than `value` are taken.
- a claim nobody waits on takes one slot, ever, and such claims never fill the last `reserve`.
- a waited-on claim may use `reserve` slots beyond `value`, above those of unwaited claims.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar

_CLAIM_POLL_SECONDS = 0.02
"""A caller's wait can start or end without a slot release, so poll."""


class ClaimRefusedError(Exception):
    """A claim nobody waits on asked for a second slot."""


class GetClaim:
    """The claim of one read's GETs. The owner sets `waited`, and it is read with no lock of theirs."""

    def __init__(self, *, waited: bool = False) -> None:
        self.waited = waited
        self.taken = 0


_claim: ContextVar[GetClaim | None] = ContextVar("sdmx_get_claim", default=None)


@contextmanager
def claiming(claim: GetClaim | None) -> Generator[None]:
    token = _claim.set(claim)
    try:
        yield
    finally:
        _claim.reset(token)


def current_claim() -> GetClaim | None:
    return _claim.get()


class ClaimedSlots(threading.BoundedSemaphore):
    """A semaphore of `value` GET slots plus `reserve`, released under the claim that acquired it."""

    _cond: threading.Condition

    def __init__(self, value: int, *, reserve: int) -> None:
        if not 0 <= reserve < value:
            raise ValueError(f"reserve must be at least 0 and below {value}, got {reserve}")
        super().__init__(value)
        self.value = value
        self.reserve = reserve
        self._held: dict[GetClaim | None, int] = {}

    def acquire(self, blocking: bool = True, timeout: float | None = None) -> bool:
        """Take a slot for the current claim.

        Raises:
            ClaimRefusedError: a claim nobody waits on has already taken a slot.
        """
        if not blocking and timeout is not None:
            raise ValueError("can't specify timeout for non-blocking acquire")
        claim = current_claim()
        end = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while not self._admits(claim):
                if not blocking:
                    return False
                wait = None if end is None else end - time.monotonic()
                if wait is not None and wait <= 0:
                    return False
                if claim is not None:
                    wait = _CLAIM_POLL_SECONDS if wait is None else min(wait, _CLAIM_POLL_SECONDS)
                self._cond.wait(wait)
            self._held[claim] = self._held.get(claim, 0) + 1
            if claim is not None:
                claim.taken += 1
            return True

    __enter__ = acquire

    def release(self, n: int = 1) -> None:
        claim = current_claim()
        with self._cond:
            held = self._held.get(claim, 0)
            if n < 1 or held < n:
                raise ValueError("Semaphore released too many times")
            if held == n:
                del self._held[claim]
            else:
                self._held[claim] = held - n
            self._cond.notify_all()

    def held(self) -> int:
        with self._cond:
            return sum(self._held.values())

    def _admits(self, claim: GetClaim | None) -> bool:
        """The caller has `_cond`."""
        held = sum(self._held.values())
        if claim is None:
            return held < self.value
        unwaited = sum(
            count
            for holder, count in self._held.items()
            if holder is not None and not holder.waited
        )
        if claim.waited:
            return held < min(self.value + self.reserve, max(self.value, unwaited + self.reserve))
        if claim.taken:
            raise ClaimRefusedError("no caller waits on this read, so it starts no further GET")
        return held < self.value and unwaited < self.value - self.reserve


__all__ = ["ClaimRefusedError", "ClaimedSlots", "GetClaim", "claiming", "current_claim"]
