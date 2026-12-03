"""The collector's frozen generation, which holds the objects the app's startup loads, and
the count of requests in flight that decides when the heap may be frozen.

A full generation-2 collection walks every tracked object, about 1.6 million after the
startup loads, and stalls the event loop for 250 to 320 ms on whichever request crosses
the threshold. The loaded catalogues live until a service replaces them, so a collection
gains nothing from walking them. `freeze_heap` moves them out of the collector's
generations once the surface lifespans have loaded them.

A frozen object in a reference cycle is never collected. Each refreeze returns the frozen
objects to the collector, runs a full collection, and freezes the survivors:

- A service that replaces a large object graph calls `refreeze_heap` on the thread that
  swapped it, after its swap callbacks have run and once it holds no reference to the
  replaced graph, so the replaced graph's cycles and the caches the callbacks dropped are
  freed. A swap on a request path calls `defer_refreeze` instead, which leaves the
  refreeze pending, since the collection holds the GIL for a few hundred milliseconds.
- A pending refreeze, or one due because `REFREEZE_SECONDS` have passed since the last,
  runs on a `heap-refreeze` thread started when the last request in flight ends
  (`request_finished`), or on a service's recheck thread (`refreeze_if_due`), whichever
  finds no request in flight first. The period bounds how long a cyclic object that a
  cache filled by requests evicts after a freeze stays in memory: until the first moment
  with no request in flight once `REFREEZE_SECONDS` have passed since the last refreeze.

None of these calls does anything while no app has frozen the heap.

Invariant: no object reachable only from a request is ever frozen. A refreeze freezes only
when no request was in flight as its collection began and none has started since: under
`_lock` it reads the count and the epoch `request_started` advances, collects without the
lock, and under `_lock` again freezes only if the epoch has not moved. So the collection
freed every cycle a finished request left behind, and no request ran beside it. An object
a request stored in a long-lived structure is reachable from that structure, so it may be
frozen. The startup freeze follows the same rule. The platform app counts each HTTP request
from entry until its ASGI call returns (`dfo_platform.app.InFlightMiddleware`).

The collection runs outside `_lock`, so `request_started` and `request_finished` never wait
on one, and a finaliser that runs during the collection may call them. `_collect_lock`
serialises the collections. A refreeze that a request interrupts leaves the heap unfrozen
and the refreeze pending, and the next attempt on an idle moment waits `_RETRY_SECONDS`,
so steady traffic costs at most one full collection per interval.

The app freezes the heap at startup unless `FREEZE_HEAP_ENV` is ``false``, ``0``, ``no`` or
``off`` (`heap_freeze_enabled`). The freeze's collection walks the whole process heap, so a
process that starts many apps over a large heap, as a test worker does, sets it off: there
each startup's collection took 0.6 to 0.8 s.
"""

from __future__ import annotations

import gc
import logging
import os
import threading
import time
from typing import Final

logger = logging.getLogger(__name__)

FREEZE_HEAP_ENV: Final = "DFO_FREEZE_HEAP"
"""The environment variable that turns the app's startup freeze off."""

_OFF_VALUES: Final = frozenset({"false", "0", "no", "off"})

REFREEZE_SECONDS: Final = 3600.0
"""The longest time between refreezes while the process has idle moments."""

_RETRY_SECONDS: Final = 30.0
"""The wait before another attempt on an idle moment, after a request interrupted one."""

_lock = threading.Lock()
# Serialises the unfreeze, collect and freeze cycles. A request path never takes it.
_collect_lock = threading.Lock()
_clock = time.monotonic
# An app froze the heap at startup and has not released it.
_frozen = False
# HTTP requests that `request_started` counted in and `request_finished` has not counted out.
_in_flight = 0
# Advanced by every `request_started`, so a refreeze sees a request that began and ended
# during its collection.
_epoch = 0
# A refreeze waits for an idle moment.
_pending = False
# A `heap-refreeze` thread has started and not finished.
_scheduled = False
# `_clock()` at the last freeze.
_last_freeze = 0.0
# The earliest `_clock()` at which a refreeze may run on an idle moment.
_retry_after = 0.0


def heap_freeze_enabled() -> bool:
    """Whether the app freezes the heap at startup: true unless `FREEZE_HEAP_ENV` is
    ``false``, ``0``, ``no`` or ``off``, in any case."""
    return os.environ.get(FREEZE_HEAP_ENV, "true").strip().lower() not in _OFF_VALUES


def freeze_heap() -> None:
    """Collect the startup garbage, then freeze every surviving object, or leave both
    pending while a request is in flight.

    The collector stays enabled during the loads. `gc.freeze` needs no pairing with
    `gc.disable`, which the Python docs advise for a process that forks."""
    global _frozen, _pending
    with _lock:
        _frozen = True
        _pending = True
    _refreeze(swap=False)


def refreeze_heap() -> None:
    """Return the frozen objects to the collector and collect, then freeze the survivors
    when no request was in flight during the collection, or leave the freeze pending. Call
    it on the thread that swapped a build, after the swap callbacks, once that thread holds
    no reference to the replaced build. Does nothing while the heap is not frozen."""
    global _pending
    with _lock:
        if not _frozen:
            return
        _pending = True
    _refreeze(swap=True)


def defer_refreeze() -> None:
    """Leave the refreeze `refreeze_heap` runs pending, for a swap on a request path. Does
    nothing while the heap is not frozen."""
    global _pending
    with _lock:
        if _frozen:
            _pending = True


def refreeze_if_due() -> None:
    """Run a pending or periodic refreeze when no request is in flight. A service's recheck
    thread calls it on each tick. Keep it off the event loop thread."""
    with _lock:
        due = _due()
    if due:
        _refreeze(swap=False)


def unfreeze_heap() -> None:
    """Return every frozen object to the collector and drop any pending refreeze."""
    global _frozen, _pending
    with _collect_lock, _lock:
        gc.unfreeze()
        _frozen = False
        _pending = False


def request_started() -> None:
    """Count a request in, and advance the epoch a refreeze checks."""
    global _in_flight, _epoch
    with _lock:
        _in_flight += 1
        _epoch += 1


def request_finished() -> None:
    """Count a request out. The last request out starts a `heap-refreeze` thread when a
    refreeze is due (`refreeze_if_due`), so the collection runs off the event loop."""
    global _in_flight, _scheduled
    with _lock:
        _in_flight -= 1
        start = not _scheduled and _due()
        if start:
            _scheduled = True
    if not start:
        return
    try:
        threading.Thread(target=_run_scheduled, daemon=True, name="heap-refreeze").start()
    except Exception:
        with _lock:
            _scheduled = False
        logger.exception("heap: could not start the refreeze thread; the refreeze stays due")


def requests_in_flight() -> int:
    """The HTTP requests counted in and not yet counted out."""
    return _in_flight


def _due() -> bool:
    """Whether a refreeze should run now on an idle moment. The caller holds `_lock`."""
    if not _frozen or _in_flight:
        return False
    now = _clock()
    if now < _retry_after:
        return False
    return _pending or now - _last_freeze >= REFREEZE_SECONDS


def _run_scheduled() -> None:
    """Run the due refreeze, again if the last request ended while it ran, since that
    request's `request_finished` saw this thread scheduled and started none."""
    global _scheduled
    try:
        while _refreeze(swap=False):
            with _lock:
                if not _due():
                    break
    finally:
        with _lock:
            _scheduled = False


def _refreeze(*, swap: bool) -> bool:
    """Unfreeze, collect, and freeze if no request was in flight as the collection began
    and none started during it. A swap collects even with requests in flight, so the
    replaced build is freed; any other caller waits for an idle moment. Returns whether it
    collected. Leaves the refreeze pending when it does not freeze."""
    global _pending, _last_freeze, _retry_after
    if not _collect_lock.acquire(blocking=swap):
        # Another thread is collecting and decides the freeze.
        return False
    try:
        with _lock:
            if not _frozen:
                return False
            idle = not _in_flight
            if not idle and not swap:
                return False
            epoch = _epoch
        gc.unfreeze()
        gc.collect()
        with _lock:
            now = _clock()
            if idle and _epoch == epoch:
                gc.freeze()
                _pending = False
                _last_freeze = now
                _retry_after = now
            else:
                _pending = True
                if idle:
                    _retry_after = now + _RETRY_SECONDS
        return True
    finally:
        _collect_lock.release()
