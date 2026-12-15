"""Whether any v2 state exists: the gate on every read and release of existing v2 state.

A setting such as `DFO_V2_KEEPING` gates the creation of new v2 state. Reads and releases of
v2 state that already exists are gated by `v2_state_exists` instead, so a v2 frame stays
readable and a v2 `hold` row stays releasable after a setting is switched off, and a v1 path issues
no other v2 query before any v2 state exists.

`v2_state_exists(store)` answers from a latch per dataset store (`V2StateLatch`) over "a
`datasets.v2_version` row exists" (`any_v2_version`). Once a read finds a row the latch
answers true for good. The daily delete of unused definitions can remove every version row.
A process started after that reads false, which is right, since no `hold` row or frame of a v2
version is left to read or release.
While it answers false it reads again once `RECHECK_SECONDS` have passed since its last read,
so a process sees the first version another process publishes within that interval. A read
that raises records nothing and raises to the caller, which refuses as its store failures do.
Production builds one dataset store per surface, so each latch is per process and surface.
"""

from __future__ import annotations

import threading
import time
import weakref
from collections.abc import Callable
from functools import partial

from dfo_apis.stores.database.store import DatasetStore

__all__ = ["RECHECK_SECONDS", "V2StateLatch", "any_v2_version", "bind_latch", "v2_state_exists"]

# How long a latch whose last read was false answers false before it reads again.
RECHECK_SECONDS = 10.0


def any_v2_version(store: DatasetStore) -> bool:
    """Whether `datasets.v2_version` has any row, read in one transaction."""
    with store.transaction() as tx:
        row = tx.fetch_one("SELECT EXISTS (SELECT 1 FROM datasets.v2_version) AS found")
    return row is not None and bool(row["found"])


class V2StateLatch:
    """Whether `read` has answered true. A true answer is kept for good. A false
    one is kept for `recheck_seconds` of `clock`. Safe to call from several threads: at most one
    read runs at a time."""

    def __init__(
        self,
        read: Callable[[], bool],
        *,
        recheck_seconds: float = RECHECK_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._read = read
        self._recheck_seconds = recheck_seconds
        self._clock = clock
        self._seen = False
        self._read_at: float | None = None
        self._lock = threading.Lock()

    def __call__(self) -> bool:
        if self._seen:
            return True
        with self._lock:
            if self._seen:
                return True
            now = self._clock()
            if self._read_at is not None and now - self._read_at < self._recheck_seconds:
                return False
            found = self._read()
            self._read_at = now
            self._seen = found
            return found


_LATCHES: weakref.WeakKeyDictionary[DatasetStore, V2StateLatch] = weakref.WeakKeyDictionary()
_LATCHES_LOCK = threading.Lock()


def v2_state_exists(store: DatasetStore) -> bool:
    """Whether any `datasets.v2_version` row exists, by `store`'s latch, which the first call
    builds over `any_v2_version` unless `bind_latch` bound one.

    Raises:
        Exception: Whatever the latch's read raised, as a store read raises it.
    """
    with _LATCHES_LOCK:
        latch = _LATCHES.get(store)
        if latch is None:
            latch = _LATCHES[store] = V2StateLatch(partial(any_v2_version, store))
    return latch()


def bind_latch(store: DatasetStore, latch: V2StateLatch) -> V2StateLatch:
    """Make `latch` the one `v2_state_exists(store)` answers from, as a test binds a latch
    over a reader it controls. Return it."""
    with _LATCHES_LOCK:
        _LATCHES[store] = latch
    return latch
