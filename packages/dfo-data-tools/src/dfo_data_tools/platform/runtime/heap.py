"""The collector's frozen generation, which has the objects the app's startup loads.

A full generation-2 collection walks every tracked object, about 1.6 million after the
startup loads, and stalls the event loop for 250 to 320 ms on whichever request crosses
the threshold. The loaded catalogues live until a service replaces them, so a collection
gains nothing from walking them. `freeze_heap` moves them out of the collector's
generations once the surface lifespans have loaded them. `collection_paused` keeps the collector off
while a start's loads run, since they create objects that stay and almost no cyclic garbage.

A frozen object in a reference cycle is never collected. A refreeze returns the frozen
objects to the collector, runs a full collection, and freezes the survivors. It runs on a
service's thread, never on a request path:

- after each swap and its swap callbacks, on the thread that swapped, once it has no
  reference to the replaced build (`refreeze_heap`), so the replaced build's cycles and
  the caches the callbacks dropped are freed. The release service repeats it on its next
  recheck, for a release that a request in flight held through the swap.
- on a service's recheck tick once `REFREEZE_SECONDS` have passed since the last freeze,
  or once a swap on a request path or a cache clear has marked it due (`mark_refreeze_due`,
  `refreeze_if_due`).

What requests cache after a freeze stays with the collector until the next refreeze, several
hundred thousand objects in a process that has answered a few dozen searches, and a full
collection of those stalls the event loop too. While the heap is frozen, one runs only after
more than `YOUNGER_BEFORE_FULL` collections of the middle generation, and once the objects
that outlived those number a quarter of what the last full collection left. Cyclic garbage
that has outlived them waits longer, and each full collection has more to walk.

Every object reachable at a refreeze is frozen, including the few that requests in flight reference. A frozen object that is not in a cycle is freed by reference counting as usual.
Cyclic garbage among the frozen objects, such as a cyclic cache entry evicted after a
freeze or a cycle a request referenced during one, lives until the next refreeze: at most
`REFREEZE_SECONDS` after it, plus the wait for the next recheck tick.

The app freezes the heap at startup unless `FREEZE_HEAP_ENV` is ``false``, ``0``, ``no`` or
``off`` (`heap_freeze_enabled`). The freeze's collection walks the whole process heap, so a
process that starts many apps over a large heap, as a test worker does, sets it off: there
each startup's collection took 0.6 to 0.8 s. With it off the thresholds stay as they were.
Each lifespan that froze releases its freeze at shutdown, and the last one out returns the
frozen objects to the collector.

`_lock` is reentrant, so a finaliser that runs during a collection may call back in.
`mark_refreeze_due` does not take any lock, so a request path never waits on a collection.
"""

from __future__ import annotations

import gc
import os
import threading
import time
import traceback
from collections.abc import Generator
from contextlib import contextmanager
from typing import Final

FREEZE_HEAP_ENV: Final = "DFO_FREEZE_HEAP"
"""The environment variable that turns the app's startup freeze off."""

_OFF_VALUES: Final = frozenset({"false", "0", "no", "off"})

REFREEZE_SECONDS: Final = 3600.0
"""The longest time between refreezes, give or take a recheck interval."""

YOUNGER_BEFORE_FULL: Final = 100
"""The least third threshold of the collector while the heap is frozen, which Python sets to
10. A higher one makes full collections rarer and lets more cyclic garbage gather between
them."""

_lock = threading.RLock()
clock = time.monotonic
# Lifespans that froze the heap and have not released their freeze.
freezers = 0
# `clock()` at the last freeze.
last_freeze = 0.0
# A swap on a request path or a cache clear left a refreeze for the next recheck tick.
due = False
# The collector's thresholds before the first freeze, for the last release to give back.
_thresholds = gc.get_threshold()
# Open `collection_paused` blocks, and whether the collector was on when the first opened.
_pauses = 0
_resume = False


def heap_freeze_enabled() -> bool:
    """Whether the app freezes the heap at startup: true unless `FREEZE_HEAP_ENV` is
    ``false``, ``0``, ``no`` or ``off``, in any case."""
    return os.environ.get(FREEZE_HEAP_ENV, "true").strip().lower() not in _OFF_VALUES


@contextmanager
def collection_paused() -> Generator[None]:
    """Keep the automatic collector off for the block, in every thread. The last open block
    to end turns it on again, however it ends, if it was on when the first one began."""
    global _pauses, _resume
    with _lock:
        if not _pauses:
            _resume = gc.isenabled()
            gc.disable()
        _pauses += 1
    try:
        yield
    finally:
        with _lock:
            _pauses -= 1
            if not _pauses and _resume:
                gc.enable()


def freeze_heap() -> None:
    """Collect the startup garbage, then freeze every surviving object, and make full
    collections rarer until the last release. Each call needs a matching `unfreeze_heap`.

    The collector is on again by then (`collection_paused`). `gc.freeze` does not need any
    pairing with `gc.disable`, which the Python docs advise for a process that forks."""
    global freezers, _thresholds
    with _lock:
        _refreeze()
        if not freezers:
            _thresholds = gc.get_threshold()
            gc.set_threshold(*_thresholds[:2], max(_thresholds[2], YOUNGER_BEFORE_FULL))
        freezers += 1


def unfreeze_heap() -> None:
    """Release one `freeze_heap`. The last release returns every frozen object to the
    collector, and the collector to the thresholds it had."""
    global freezers, due
    with _lock:
        if not freezers:
            return
        freezers -= 1
        if not freezers:
            gc.unfreeze()
            gc.set_threshold(*_thresholds)
            due = False


def refreeze_heap() -> None:
    """Unfreeze, collect and freeze, while the heap is frozen. Call it on the thread that
    swapped a build, after the swap callbacks, once that thread has no reference to the
    replaced build. The collection has the GIL for a few hundred milliseconds, so keep it
    off request paths."""
    with _lock:
        if freezers:
            _refreeze()


def mark_refreeze_due() -> None:
    """Leave a refreeze for the next recheck tick (`refreeze_if_due`), for a swap on a
    request path or a cleared cache. Does not take any lock, so a request path may call it."""
    global due
    due = True


def refreeze_if_due() -> None:
    """Refreeze while the heap is frozen if one is marked due or `REFREEZE_SECONDS` have
    passed since the last freeze. A service's recheck thread calls it on each tick."""
    with _lock:
        if freezers and (due or clock() - last_freeze >= REFREEZE_SECONDS):
            _refreeze()


def _refreeze() -> None:
    """The caller has `_lock`. Clears the due mark first, so a mark set during the
    collection waits for the next tick."""
    global last_freeze, due
    due = False
    gc.unfreeze()
    gc.collect()
    gc.freeze()
    last_freeze = clock()


def clear_frames(exc: BaseException) -> None:
    """Clear the locals of every finished frame in the tracebacks of `exc` and the exceptions
    it chains, keeping the tracebacks' lines for the log."""
    seen: set[int] = set()
    pending: list[BaseException | None] = [exc]
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        if current.__traceback__ is not None:
            traceback.clear_frames(current.__traceback__)
        pending.extend((current.__cause__, current.__context__))
