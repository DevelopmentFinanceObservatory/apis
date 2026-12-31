"""Background admission: a semaphore that gives a unit only while others stay free.

Work of the background class (`ledger.CallerClass.background`, given by
`classes.class_for_work`) is admitted without waiting, and only while it leaves a place for the
callers that wait on theirs. Where a foreground caller would wait or be refused, it is refused at
once with `MintBackgroundDeclined` and nothing queues. Its work seat
(`class_executor.ClassExecutor.run`) comes only from the background executor
(`classes.build_class_executors`). Its ledger bytes (`admission.bounded_materialise_slot`) are
reserved for the whole fetch, only within the background cap and while no ask is queued
(`ledger.ByteLedger.try_reserve`). A release replaced under it refuses.
"""

from __future__ import annotations

import threading


class HeadroomSemaphore(threading.BoundedSemaphore):
    """A bounded semaphore that can also take a unit only while others stay free."""

    # Set by `threading.Semaphore.__init__`, which guards `_value` with it.
    _cond: threading.Condition

    def acquire_leaving(self, headroom: int) -> bool:
        """Take one unit without waiting if more than `headroom` units are free, and return
        whether it was taken. A `headroom` of zero is a non-blocking `acquire`."""
        with self._cond:
            if self._value <= headroom:
                return False
            self._value -= 1
            return True

    @property
    def free(self) -> int:
        """The units free now."""
        with self._cond:
            return self._value

    def has_leaving(self, headroom: int) -> bool:
        """Whether `acquire_leaving` would take a unit now. It takes none."""
        with self._cond:
            return self._value > headroom


__all__ = [
    "HeadroomSemaphore",
]
