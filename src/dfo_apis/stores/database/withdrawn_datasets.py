"""The withdrawn datasets and withheld source rows, as one cached set per process.

The set is kept `KEPT_S`, so answers follow a takedown within that time. A failed read leaves the
last set in use until `USABLE_S`; past that `current` returns None, since which datasets are
withdrawn cannot be told. `deploy/takedown.md` lists the alerts.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import threading
import time
from collections.abc import Callable

from dfo_apis.stores.database.definition_rows import bound_statement
from dfo_apis.stores.database.errors import PoolTimeoutError
from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.database.v2_versions import WithdrawnDataset, read_withdrawn_datasets
from dfo_apis.stores.database.withheld_rows import WithheldRows, standing
from dfo_data_tools.platform.telemetry.cloud_logging import log_event

logger = logging.getLogger(__name__)

KEPT_S = 30.0
"""Counted from the start of the read."""

USABLE_S = 600.0
"""Counted from the start of the read."""

STALE_S = 120.0
RETRY_S = 5.0
READ_BUDGET_S = 0.5
COLD_BUDGET_S = 2.0
"""For a read with no usable set or after a failed one, since a cold dial is slow."""

_FIRST_READ_BUDGET_S = 10.0

type Named = Callable[[tuple[WithdrawnDataset, ...]], frozenset[str]]
"""Gives what an answer looks its datasets up in, under the call's graph release."""


class WithdrawnDatasets:
    """One per app, used on its event loop."""

    def __init__(self, *, named: Named, clock: Callable[[], float] = time.monotonic) -> None:
        self._named = named
        self._clock = clock
        self._store: LiveDatasetStore | None = None
        self._borrowing = threading.Lock()
        self._closed = False
        self._held: tuple[WithdrawnDataset, ...] = ()
        self._rows: frozenset[WithheldRows] = frozenset()
        self._read_at: float | None = None
        self._retry_at = 0.0
        self._failing_since: float | None = None
        self._reading: asyncio.Task[None] | None = None
        self._reading_since = 0.0

    def prime(self) -> None:
        self._start(_FIRST_READ_BUDGET_S)

    def begin(self) -> None:
        now = self._clock()
        if self._usable(now, KEPT_S) or (self._usable(now, USABLE_S) and now < self._retry_at):
            return
        warm = self._usable(now, USABLE_S) and self._failing_since is None
        self._start(READ_BUDGET_S if warm else COLD_BUDGET_S)

    async def current(self) -> frozenset[str] | None:
        """What withdrawn datasets are looked up by, or None when it cannot be told.

        A cancelled caller leaves the read running.
        """
        if not self._usable(self._clock(), KEPT_S):
            self.begin()
            if self._reading is not None and not self._reading.done():
                await asyncio.wait({self._reading}, timeout=self._wait_s())
        if not self._usable(self._clock(), USABLE_S):
            return None
        if not (held := self._held):
            return frozenset()
        try:
            # The first call after a takedown or a release works them out, so run it in a thread.
            return await asyncio.to_thread(self._named, held)
        except Exception as exc:
            log_event(logger, logging.ERROR, "withdrawn_datasets_unnamed", error=type(exc).__name__)
            return None

    def rows(self) -> frozenset[WithheldRows]:
        """Call `current` first, which refreshes and says whether the last read is too old."""
        return self._rows

    async def aclose(self) -> None:
        if self._reading is not None and not self._reading.done():
            await asyncio.wait({self._reading}, timeout=COLD_BUDGET_S)
        with self._borrowing:
            self._closed = True
            borrowed, self._store = self._store, None
        if borrowed is not None:
            await asyncio.to_thread(close_shared_pool)

    def _usable(self, now: float, limit: float) -> bool:
        return self._read_at is not None and now - self._read_at < limit

    def _wait_s(self) -> float:
        now = self._clock()
        if self._usable(now, USABLE_S):
            return max(0.0, self._reading_since + READ_BUDGET_S - now)
        return COLD_BUDGET_S

    def _start(self, budget_s: float) -> None:
        if self._reading is not None and not self._reading.done():
            return
        self._reading_since = self._clock()
        # An empty context: the read is shared, so it takes no request's deadline, trace or clock.
        self._reading = asyncio.get_running_loop().create_task(
            self._refresh(self._reading_since, budget_s), context=contextvars.Context()
        )

    async def _refresh(self, started: float, budget_s: float) -> None:
        try:
            held, rows = await asyncio.to_thread(self._read, time.monotonic() + budget_s)
        except Exception as exc:
            now = self._clock()
            self._retry_at = now + RETRY_S
            if self._failing_since is None:
                self._failing_since = now
            # The class name only: a driver error can quote the statement.
            logger.warning("withdrawn_datasets_read_failed error=%s", type(exc).__name__)
            if now - self._failing_since >= STALE_S:
                log_event(
                    logger,
                    logging.ERROR,
                    "withdrawn_datasets_stale",
                    failing_s=int(now - self._failing_since),
                    figures_shown=self._usable(now, USABLE_S),
                )
            return
        self._held, self._rows = held, rows
        self._read_at, self._failing_since = started, None

    def _read(
        self, deadline: float
    ) -> tuple[tuple[WithdrawnDataset, ...], frozenset[WithheldRows]]:
        with self._borrowing:
            if self._closed:
                raise PoolTimeoutError("the reader is closed")
            if self._store is None:
                self._store = LiveDatasetStore(connections=shared_pool())
            store = self._store
        with store.transaction(deadline=deadline, bound_io=True) as tx:
            bound_statement(tx, deadline)
            return read_withdrawn_datasets(tx), standing(tx)
