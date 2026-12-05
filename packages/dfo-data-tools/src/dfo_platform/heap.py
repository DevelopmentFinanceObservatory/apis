"""The collector's frozen generation, which has the objects the app's startup loads.

A full generation-2 collection walks every tracked object, about 1.6 million after the
startup loads, and stalls the event loop for 250 to 320 ms on whichever request crosses
the threshold. The loaded catalogues live until a service replaces them, so a collection
gains nothing from walking them. `freeze_heap` moves them out of the collector's
generations once the surface lifespans have loaded them.

A frozen object in a reference cycle is never collected. A refreeze returns the frozen
objects to the collector, runs a full collection, and freezes the survivors. It runs on a
service's thread, never on a request path:

- after each swap and its swap callbacks, on the thread that swapped, once it has no
  reference to the replaced build (`refreeze_heap`), so the replaced build's cycles and
  the caches the callbacks dropped are freed.
- on a service's recheck tick once `REFREEZE_SECONDS` have passed since the last freeze,
  or once a swap on a request path or a cache clear has marked it due (`mark_refreeze_due`,
  `refreeze_if_due`).

Every object reachable at a refreeze is frozen, including the few that requests in flight reference. A frozen object that is not in a cycle is freed by reference counting as usual.
Cyclic garbage among the frozen objects, such as a cyclic cache entry evicted after a
freeze or a cycle a request referenced during one, lives until the next refreeze: at most
`REFREEZE_SECONDS` after it, plus the wait for the next recheck tick.

The app freezes the heap at startup unless `FREEZE_HEAP_ENV` is ``false``, ``0``, ``no`` or
``off`` (`heap_freeze_enabled`). The freeze's collection walks the whole process heap, so a
process that starts many apps over a large heap, as a test worker does, sets it off: there
each startup's collection took 0.6 to 0.8 s. Each lifespan that froze releases its freeze at
shutdown, and the last one out returns the frozen objects to the collector.

`_lock` is reentrant, so a finaliser that runs during a collection may call back in.
`mark_refreeze_due` does not take any lock, so a request path never waits on a collection.
"""

from __future__ import annotations

import gc
import os
import threading
import time
from typing import Final

FREEZE_HEAP_ENV: Final = "DFO_FREEZE_HEAP"
"""The environment variable that turns the app's startup freeze off."""

_OFF_VALUES: Final = frozenset({"false", "0", "no", "off"})

REFREEZE_SECONDS: Final = 3600.0
"""The longest time between refreezes, give or take a recheck interval."""

_lock = threading.RLock()
_clock = time.monotonic
# Lifespans that froze the heap and have not released their freeze.
_freezers = 0
# `_clock()` at the last freeze.
_last_freeze = 0.0
# A swap on a request path or a cache clear left a refreeze for the next recheck tick.
_due = False


def heap_freeze_enabled() -> bool:
    """Whether the app freezes the heap at startup: true unless `FREEZE_HEAP_ENV` is
    ``false``, ``0``, ``no`` or ``off``, in any case."""
    return os.environ.get(FREEZE_HEAP_ENV, "true").strip().lower() not in _OFF_VALUES


def freeze_heap() -> None:
    """Collect the startup garbage, then freeze every surviving object. Each call needs a
    matching `unfreeze_heap`.

    The collector stays enabled during the loads. `gc.freeze` does not need any pairing with
    `gc.disable`, which the Python docs advise for a process that forks."""
    global _freezers
    with _lock:
        _freezers += 1
        _refreeze()


def unfreeze_heap() -> None:
    """Release one `freeze_heap`. The last release returns every frozen object to the
    collector."""
    global _freezers, _due
    with _lock:
        if not _freezers:
            return
        _freezers -= 1
        if not _freezers:
            gc.unfreeze()
            _due = False


def refreeze_heap() -> None:
    """Unfreeze, collect and freeze, while the heap is frozen. Call it on the thread that
    swapped a build, after the swap callbacks, once that thread has no reference to the
    replaced build. The collection has the GIL for a few hundred milliseconds, so keep it
    off request paths."""
    with _lock:
        if _freezers:
            _refreeze()


def mark_refreeze_due() -> None:
    """Leave a refreeze for the next recheck tick (`refreeze_if_due`), for a swap on a
    request path or a cleared cache. Does not take any lock, so a request path may call it."""
    global _due
    _due = True


def refreeze_if_due() -> None:
    """Refreeze while the heap is frozen if one is marked due or `REFREEZE_SECONDS` have
    passed since the last freeze. A service's recheck thread calls it on each tick."""
    with _lock:
        if _freezers and (_due or _clock() - _last_freeze >= REFREEZE_SECONDS):
            _refreeze()


def _refreeze() -> None:
    """The caller has `_lock`. Clears the due mark first, so a mark set during the
    collection waits for the next tick."""
    global _last_freeze, _due
    _due = False
    gc.unfreeze()
    gc.collect()
    gc.freeze()
    _last_freeze = _clock()
