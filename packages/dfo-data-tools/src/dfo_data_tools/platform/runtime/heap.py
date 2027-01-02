"""Freezes the objects the app's startup loads, so full collections do not walk them and stall
requests.

A frozen object in a reference cycle is never collected, so a refreeze unfreezes, collects and
freezes again: after each swap, once the swapping thread has no reference to the replaced build, and
on a recheck tick when due or `REFREEZE_SECONDS` old. It runs on a service's thread, never on a
request path. Between refreezes, cyclic garbage among frozen objects stays.

`_lock` is reentrant, so a finaliser run during a collection may call back in.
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
_OFF_VALUES: Final = frozenset({"false", "0", "no", "off"})

REFREEZE_SECONDS: Final = 3600.0
YOUNGER_BEFORE_FULL: Final = 100
"""The collector's third threshold while frozen, against Python's 10, making full collections rarer.
"""

_lock = threading.RLock()
clock = time.monotonic
# Lifespans that have frozen the heap and not released.
freezers = 0
last_freeze = 0.0
due = False
# The thresholds to restore on the last release.
_thresholds = gc.get_threshold()
_pauses = 0
_resume = False


def heap_freeze_enabled() -> bool:
    return os.environ.get(FREEZE_HEAP_ENV, "true").strip().lower() not in _OFF_VALUES


@contextmanager
def collection_paused() -> Generator[None]:
    """Keep the automatic collector off in every thread until the last open block ends."""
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
    """Collect, then freeze the survivors. Each call needs a matching `unfreeze_heap`."""
    global freezers, _thresholds
    with _lock:
        _refreeze()
        if not freezers:
            _thresholds = gc.get_threshold()
            gc.set_threshold(*_thresholds[:2], max(_thresholds[2], YOUNGER_BEFORE_FULL))
        freezers += 1


def unfreeze_heap() -> None:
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
    """Call after the swap callbacks, once the thread has no reference to the replaced build. It
    keeps the GIL for a while, so keep it off request paths.
    """
    with _lock:
        if freezers:
            _refreeze()


def mark_refreeze_due() -> None:
    """Takes no lock, so a request path never waits on a collection."""
    global due
    due = True


def refreeze_if_due() -> None:
    with _lock:
        if freezers and (due or clock() - last_freeze >= REFREEZE_SECONDS):
            _refreeze()


def _refreeze() -> None:
    """The caller has `_lock`. The due mark is cleared first, so one set during the collection
    survives.
    """
    global last_freeze, due
    due = False
    gc.unfreeze()
    gc.collect()
    gc.freeze()
    last_freeze = clock()


def clear_frames(exc: BaseException) -> None:
    """Keeps the traceback lines for the log."""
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
