"""GET slots that keep a reserve for claimed GETs a caller waits on.

A GET may run under a claim (`claiming`), which says whether some caller waits on its read now.
`ClaimedSlots` admits each GET when it asks for its slot, judging every claim by its caller's
wait at that moment, so a read whose callers have left counts as waited on by no one while it
has its slot. A GET under no claim is an ordinary GET.

With `value` slots and `reserve`:

- an ordinary GET takes a slot while fewer than `value` are stored.
- a claimed `GET` without a waiting caller takes a slot while fewer than `value` are stored and fewer than
  `value - reserve` are stored by claims no caller waits on, and only if its claim has taken no
  slot before, so a read whose callers have left starts no further GET after acquiring one slot;
- a claimed GET a caller waits on takes a slot while fewer than `value` are stored, or fewer than
  `reserve` beyond those occupied by claims no caller waits on, up to `value + reserve`.

So a claimed GET with a waiting caller can use the `reserve` slots above those occupied by
claims with no waiting caller, until those claims occupy `value` slots.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar

_CLAIM_POLL_SECONDS = 0.02
"""How often a claimed GET waiting for a slot judges its claim again, since a caller's wait
starts and ends without a slot's release."""


class ClaimRefusedError(Exception):
    """A claimed `GET` without a waiting caller asked for a slot after its claim had taken one."""


class GetClaim:
    """The claim of one read's GETs. `waited` says whether a caller waits on the read now. The
    read's owner sets it as callers join and leave, and `ClaimedSlots` reads it with no lock
    of the owner's."""

    def __init__(self, *, waited: bool = False) -> None:
        self.waited = waited
        self.taken = 0
        """Slots this claim has taken. Guarded by the `ClaimedSlots` that admits it."""


_claim: ContextVar[GetClaim | None] = ContextVar("sdmx_get_claim", default=None)


@contextmanager
def claiming(claim: GetClaim | None) -> Generator[None]:
    """Run the GETs of the block under `claim`."""
    token = _claim.set(claim)
    try:
        yield
    finally:
        _claim.reset(token)


def current_claim() -> GetClaim | None:
    """The claim the current context's GETs run under, if any."""
    return _claim.get()


class ClaimedSlots(threading.BoundedSemaphore):
    """A bounded semaphore of `value` GET slots with `reserve` more for claimed GETs a caller
    waits on, as the module describes. `acquire` and `release` read the current claim
    (`current_claim`), so a slot is released under the claim that acquired it."""

    # Set by `threading.Semaphore.__init__`.
    _cond: threading.Condition

    def __init__(self, value: int, *, reserve: int) -> None:
        if not 0 <= reserve < value:
            raise ValueError(f"reserve must be at least 0 and below {value}, got {reserve}")
        super().__init__(value)
        self.value = value
        self.reserve = reserve
        self._held: dict[GetClaim | None, int] = {}

    def acquire(self, blocking: bool = True, timeout: float | None = None) -> bool:
        """Take a slot for the current claim, waiting up to `timeout` seconds when `blocking`.
        Raises `ClaimRefusedError` for a claim no caller waits on that has taken a slot."""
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
        """Free `n` slots the current claim applies."""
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
        """Return the number of occupied slots."""
        with self._cond:
            return sum(self._held.values())

    def _admits(self, claim: GetClaim | None) -> bool:
        """Whether a GET under `claim` may take a slot now. The caller has `_cond`."""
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
