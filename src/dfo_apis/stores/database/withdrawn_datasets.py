"""The datasets whose current stored version is withdrawn, as one set per process, and the source
rows an operator named as wrong (`withheld_rows`), read and kept with it.

Every Search answer looks its datasets up in the set, which `WithdrawnDatasets` reads whole
(`v2_versions.read_withdrawn_datasets`) and keeps for `KEPT_S`, so an answer follows a takedown
within that time. The caller gives what an answer looks up in a set (`Named`): its ids and the
names of the contents behind them, which depend on the graph release the answer is served from. One read runs at a time and every answer waiting for it shares it. A read is
bound with its pool borrow, its dial and its socket reads: by `READ_BUDGET_S` while the last set
can serve in its place, and by `COLD_BUDGET_S` otherwise, since an instance quiet for `USABLE_S`
has no set and no open connection. An answer waits as long as the bound of the case it is in.

A failed read leaves the last set in use until it is `USABLE_S` old, and the next read waits
`RETRY_S` and takes up to `COLD_BUDGET_S`, so a dial slower than `READ_BUDGET_S` still brings a
new set. With no set, or an older one, `current` returns `None`: the caller cannot tell which
datasets are withdrawn, and each call reads again. Reads that fail for `STALE_S` log
the event `withdrawn_datasets_stale` before the set runs out. `deploy/takedown.md` gives the alerts
to set up for it and for the other events that say Search cannot tell what is withdrawn.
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
"""How long a set serves without a new read, from the start of the read that gave it."""

USABLE_S = 600.0
"""How long the last set serves while reads fail, from the start of the read that gave it."""

STALE_S = 120.0
"""How long reads fail before each failed one logs `withdrawn_datasets_stale`."""

RETRY_S = 5.0
"""The least time from a failed read to the next while the last set still serves."""

READ_BUDGET_S = 0.5
"""The bound on a read while the last set can serve, and on how long an answer waits for it."""

COLD_BUDGET_S = 2.0
"""The bound on a read with no set to fall back on, or after a failed one, and on how long an
answer with no set waits for it."""

_FIRST_READ_BUDGET_S = 10.0
"""The bound on the read `prime` starts, which dials the first connection of the pool."""


type Named = Callable[[tuple[WithdrawnDataset, ...]], frozenset[str]]
"""Gives what an answer looks its datasets up in, under the release bound to the call
(`search.families.dataset_content.withdrawn_names`)."""


class WithdrawnDatasets:
    """The set, one per app and used on its event loop. It borrows the shared Datasets pool on
    its first read and returns it on `aclose`."""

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
        """Start the first read, bounded for a cold dial, at the app's start."""
        self._start(_FIRST_READ_BUDGET_S)

    def begin(self) -> None:
        """Start a read when the set is due for one and none runs, without waiting for it."""
        now = self._clock()
        if self._usable(now, KEPT_S) or (self._usable(now, USABLE_S) and now < self._retry_at):
            return
        warm = self._usable(now, USABLE_S) and self._failing_since is None
        self._start(READ_BUDGET_S if warm else COLD_BUDGET_S)

    async def current(self) -> frozenset[str] | None:
        """What the withdrawn datasets are looked up by (`Named`), or `None` when no set young
        enough to use was read, or when it cannot be told. A cancelled caller leaves the read
        running."""
        if not self._usable(self._clock(), KEPT_S):
            self.begin()
            if self._reading is not None and not self._reading.done():
                await asyncio.wait({self._reading}, timeout=self._wait_s())
        if not self._usable(self._clock(), USABLE_S):
            return None
        if not (held := self._held):
            return frozenset()
        try:
            # In a thread, since the first call after a takedown or a release works them out.
            return await asyncio.to_thread(self._named, held)
        except Exception as exc:
            log_event(logger, logging.ERROR, "withdrawn_datasets_unnamed", error=type(exc).__name__)
            return None

    def rows(self) -> frozenset[WithheldRows]:
        """The withdrawn source rows of the last read. A caller asks for `current` first, which
        reads when a read is due and is `None` when the last one is too old."""
        return self._rows

    async def aclose(self) -> None:
        """Wait for a running read, up to `COLD_BUDGET_S`, then return the pool. A read still
        running then opens no pool of its own."""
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
        """How long a caller waits for the running read: `COLD_BUDGET_S` with no set, and with
        one that can serve in its place `READ_BUDGET_S`, less the time the read has run."""
        now = self._clock()
        if self._usable(now, USABLE_S):
            return max(0.0, self._reading_since + READ_BUDGET_S - now)
        return COLD_BUDGET_S

    def _start(self, budget_s: float) -> None:
        if self._reading is not None and not self._reading.done():
            return
        self._reading_since = self._clock()
        # An empty context: the read belongs to every waiting request, so it runs under no
        # request's deadline, trace or phase clock.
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
            # The class name alone: a driver error's message can quote the statement.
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
