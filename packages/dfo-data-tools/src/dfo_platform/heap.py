"""The collector's frozen generation, which holds the objects the app's startup loads, and
the count of requests in flight that decides when the heap may be frozen.

A full generation-2 collection walks every tracked object, about 1.6 million after the
startup loads, and stalls the event loop for 250 to 320 ms on whichever request crosses
the threshold. The loaded catalogues live until a service replaces them, so a collection
gains nothing from walking them. `freeze_heap` moves them out of the collector's
generations once the surface lifespans have loaded them.

A frozen object in a reference cycle is never collected. A service that replaces a large
object graph at runtime calls `refreeze_heap` on the thread that swapped it, once it holds
no reference to the replaced graph. The call returns the frozen objects to the collector
and collects, so the replaced graph's cycles are freed, and freezes the survivors only
when no request is in flight. Otherwise the heap stays unfrozen and the refreeze is
pending. A swap on a request path calls `defer_refreeze` instead, which leaves the whole
collection pending, since the collection holds the GIL for a few hundred milliseconds. A
pending refreeze runs on a `heap-refreeze` thread started when the last request in flight
ends (`request_finished`), or on a service's recheck thread (`refreeze_if_pending`),
whichever finds no request in flight first. None of these calls does anything while no
app has frozen the heap.

Invariant: no object reachable only from a request is ever frozen. Every freeze runs
under `_lock` with no request in flight, straight after a full collection under the same
hold of the lock, and `request_started` takes the lock to count a request in. So no
request starts between the count check, the collection and the freeze, and the
collection has freed every cycle a finished request left behind. An object a request
stored in a long-lived structure is reachable from that structure, so it may be frozen.
The startup freeze follows the same rule. The platform app counts each HTTP request from
entry until its ASGI call returns (`dfo_platform.app.InFlightMiddleware`).

A request that arrives during a collection under the lock waits on `_lock` for it. The
collection holds the GIL for nearly all of that time, so the event loop could not have
run the request sooner.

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
# An app froze the heap at startup and has not released it.
_frozen = False
# HTTP requests that `request_started` counted in and `request_finished` has not counted out.
_in_flight = 0
# A collection and freeze wait for no request to be in flight.
_pending = False
# A `heap-refreeze` thread has started and not finished.
_scheduled = False


def heap_freeze_enabled() -> bool:
    """Whether the app freezes the heap at startup: true unless `FREEZE_HEAP_ENV` is
    ``false``."""
    return os.environ.get(FREEZE_HEAP_ENV, "true").strip().lower() != "false"


def freeze_heap() -> None:
    """Collect the startup garbage, then freeze every surviving object, or leave both
    pending while a request is in flight.

    The collector stays enabled during the loads. `gc.freeze` needs no pairing with
    `gc.disable`, which the Python docs advise for a process that forks."""
    global _frozen, _pending
    with _lock:
        _frozen = True
        if _in_flight:
            _pending = True
            return
        _collect_and_freeze()


def refreeze_heap() -> None:
    """Return the frozen objects to the collector and collect, then freeze the survivors
    when no request is in flight, or leave the freeze pending. Call it on the thread that
    swapped a build, once that thread holds no reference to the replaced build. Does
    nothing while the heap is not frozen (`freeze_heap`)."""
    global _pending
    with _lock:
        if not _frozen:
            return
        gc.unfreeze()
        gc.collect()
        if _in_flight:
            _pending = True
            return
        gc.freeze()
        _pending = False


def defer_refreeze() -> None:
    """Leave the collection and freeze `refreeze_heap` runs pending, for a swap on a
    request path. Does nothing while the heap is not frozen."""
    global _pending
    with _lock:
        if _frozen:
            _pending = True


def refreeze_if_pending() -> None:
    """Run a pending collection and freeze when no request is in flight. A service's
    recheck thread calls it on each tick. Keep it off the event loop thread."""
    with _lock:
        if _pending and not _in_flight:
            _collect_and_freeze()


def unfreeze_heap() -> None:
    """Return every frozen object to the collector and drop any pending refreeze."""
    global _frozen, _pending
    with _lock:
        gc.unfreeze()
        _frozen = False
        _pending = False


def request_started() -> None:
    """Count a request in. Under `_lock`, so no freeze runs between the count and a check."""
    global _in_flight
    with _lock:
        _in_flight += 1


def request_finished() -> None:
    """Count a request out. The last request out starts a `heap-refreeze` thread when a
    refreeze is pending, so the collection runs off the event loop."""
    global _in_flight, _scheduled
    with _lock:
        _in_flight -= 1
        start = _pending and not _in_flight and not _scheduled
        if start:
            _scheduled = True
    if start:
        threading.Thread(target=_run_scheduled, daemon=True, name="heap-refreeze").start()


def requests_in_flight() -> int:
    """The HTTP requests counted in and not yet counted out."""
    return _in_flight


def _run_scheduled() -> None:
    """Run the pending refreeze, again if the last request ended while it ran, since that
    request's `request_finished` saw this thread scheduled and started none."""
    global _scheduled
    try:
        while True:
            refreeze_if_pending()
            with _lock:
                if not _pending or _in_flight:
                    _scheduled = False
                    return
    except BaseException:
        with _lock:
            _scheduled = False
        raise


def _collect_and_freeze() -> None:
    """Collect and freeze. The caller holds `_lock` and has seen no request in flight."""
    global _pending
    gc.unfreeze()
    gc.collect()
    gc.freeze()
    _pending = False
