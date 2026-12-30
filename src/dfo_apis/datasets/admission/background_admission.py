"""Background mint admission.

A mint posted with `X-DFO-Mint-Admission: background` (`BACKGROUND_HEADER`) warms data no
caller waits on yet, so it is admitted as the background caller class
(`ledger.CallerClass.background`), only without waiting and only while it leaves a place for
the callers that do. Where a foreground mint would wait or be refused, it is refused at once with
`MintBackgroundDeclined` and nothing queues. Its work seat (`class_executor.ClassExecutor.run`)
comes only from the background executor (`classes.build_class_executors`). Its ledger
bytes (`admission.bounded_materialise_slot`) are reserved for the whole fetch, only within the
background cap and while no ask is queued (`ledger.ByteLedger.try_reserve`). A release replaced
under it refuses.

Once admitted, it runs as a foreground mint does. A head that already links the rendering
answers it with no ledger bytes.

The door binds the background class to the request's context (`ledger.admitting_as`), which the
executor passes into the mint's thread, and each limit reads it (`ledger.caller_class`). A
request without the header binds none and takes every limit as a foreground mint does.
"""

from __future__ import annotations

import threading

from dfo_data_tools.platform.wire.caller import MINT_ADMISSION_BACKGROUND, MINT_ADMISSION_HEADER

# The delivery line reads the same header (`dfo_data_tools.platform.wire.caller.delivery_identity`).
BACKGROUND_HEADER = MINT_ADMISSION_HEADER
BACKGROUND_VALUE = MINT_ADMISSION_BACKGROUND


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
    "BACKGROUND_HEADER",
    "BACKGROUND_VALUE",
    "HeadroomSemaphore",
]
