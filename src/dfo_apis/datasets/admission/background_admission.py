"""Background admission: a semaphore that gives a unit only while others stay free, so background
work never waits and leaves a place for foreground callers.
"""

from __future__ import annotations

import threading


class HeadroomSemaphore(threading.BoundedSemaphore):
    # Set by `threading.Semaphore.__init__`, and guards `_value`.
    _cond: threading.Condition

    def acquire_leaving(self, headroom: int) -> bool:
        with self._cond:
            if self._value <= headroom:
                return False
            self._value -= 1
            return True

    @property
    def free(self) -> int:
        with self._cond:
            return self._value

    def has_leaving(self, headroom: int) -> bool:
        with self._cond:
            return self._value > headroom


__all__ = [
    "HeadroomSemaphore",
]
