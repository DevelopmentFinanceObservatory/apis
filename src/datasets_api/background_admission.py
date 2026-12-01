"""Background mint admission.

A mint posted with `X-DFO-Mint-Admission: background` (`BACKGROUND_HEADER`) warms data no
caller waits on yet, so it is admitted as the background caller class
(`ledger.CallerClass.background`), only without waiting and only while it leaves a place for
the callers that do. Where a foreground mint would wait or be refused, it is refused at once with
`MintBackgroundDeclined` and nothing queues:

- its work seat (`door_executor.DoorExecutor.run`) is taken only within the background seats of
  the work executor (`door_executor.ClassSeats`), and its ledger bytes
  (`admission.bounded_materialise_slot`), held for the whole fetch, only within the background
  cap and while no ask is queued (`ledger.ByteLedger.try_reserve`). A release replaced under it
  refuses;
- a rebuild of the subject another caller is running (`admission.RebuildFlights.turn`) refuses
  it, since that rebuild already warms the subject and waiting would hold a work seat, and so
  does a render of the rendering it asks for another caller is running, the turn of its own
  rebuild having ended (`current.head_rendering`);
- an over-budget mint records a new operation only while `BACKGROUND_HEADROOM` places of the
  operation backlog stay free after (`OperationStore.create_or_get`). The operation runs on the
  worker as any other, since its id is shared by every caller of the same rendering.

Once admitted, it runs as a foreground mint does. It takes the groupby fold permit
(`render._fold_permit`) as a foreground mint does, waiting up to its deadline, since by then it
holds a fetched frame that callers who joined its rebuild wait on. A head that already links the
rendering answers it with no ledger bytes.

The door binds the background class to the request's context (`ledger.admitting_as`), which the
work executor carries into the mint's thread, and each limit reads it (`ledger.caller_class`,
`admission_headroom`). A request without the header binds none and takes every limit as a
foreground mint does.
"""

from __future__ import annotations

import threading

from datasets_api.ledger import CallerClass, caller_class
from dfo_platform.caller import MINT_ADMISSION_BACKGROUND, MINT_ADMISSION_HEADER

# The delivery line reads the same header (`dfo_platform.caller.delivery_identity`).
BACKGROUND_HEADER = MINT_ADMISSION_HEADER
BACKGROUND_VALUE = MINT_ADMISSION_BACKGROUND

# The operation backlog places a background mint leaves free for others.
BACKGROUND_HEADROOM = 1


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


def admission_headroom() -> int:
    """The operation backlog places the current request must leave free: `BACKGROUND_HEADROOM`
    for the background class (`ledger.caller_class`), else zero. A rebuild turn
    (`admission.RebuildFlights.turn`) reads a nonzero answer as a caller that never waits."""
    return BACKGROUND_HEADROOM if caller_class() is CallerClass.background else 0


__all__ = [
    "BACKGROUND_HEADER",
    "BACKGROUND_HEADROOM",
    "BACKGROUND_VALUE",
    "HeadroomSemaphore",
    "admission_headroom",
]
