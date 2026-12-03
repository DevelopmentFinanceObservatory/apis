"""The collector's frozen generation, which holds the objects the app's startup loads.

A full generation-2 collection walks every tracked object, about 1.6 million after the
startup loads, and stalls the event loop for 250 to 320 ms on whichever request crosses
the threshold. The loaded catalogues live until a service replaces them, so a collection
gains nothing from walking them. `freeze_heap` moves them out of the collector's
generations once the surface lifespans have loaded them.

A frozen object in a reference cycle is never collected. A service that replaces a large
object graph at runtime calls `refreeze_heap` on the thread that swapped it, once it holds
no reference to the replaced graph, so the cycles of the replaced graph are collected and
the new graph is frozen in its place. The call does nothing while no app has frozen the
heap.

The app freezes the heap at startup unless `FREEZE_HEAP_ENV` is ``false``
(`heap_freeze_enabled`). The freeze's collection walks the whole process heap, so a process
that starts many apps over a large heap, as a test worker does, sets it off: there each
startup's collection took 0.6 to 0.8 s.
"""

from __future__ import annotations

import gc
import os
import threading
from typing import Final

FREEZE_HEAP_ENV: Final = "DFO_FREEZE_HEAP"
"""The environment variable that turns the app's startup freeze off when ``false``."""

_lock = threading.Lock()
_frozen = False


def heap_freeze_enabled() -> bool:
    """Whether the app freezes the heap at startup: true unless `FREEZE_HEAP_ENV` is
    ``false``."""
    return os.environ.get(FREEZE_HEAP_ENV, "true").strip().lower() != "false"


def freeze_heap() -> None:
    """Collect the startup garbage, then freeze every surviving object.

    The collector stays enabled during the loads. `gc.freeze` needs no pairing with
    `gc.disable`, which the Python docs advise for a process that forks."""
    global _frozen
    with _lock:
        gc.collect()
        gc.freeze()
        _frozen = True


def refreeze_heap() -> None:
    """Return the frozen objects to the collector, collect, and freeze the survivors, when
    the heap is frozen (`freeze_heap`). A full collection over the whole heap holds the GIL
    for a few hundred milliseconds, so call it off the request path."""
    with _lock:
        if not _frozen:
            return
        gc.unfreeze()
        gc.collect()
        gc.freeze()


def unfreeze_heap() -> None:
    """Return every frozen object to the collector."""
    global _frozen
    with _lock:
        gc.unfreeze()
        _frozen = False
