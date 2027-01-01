"""The series whose place list passed the cap of a default place scope, shared by every process.

A lookup is best effort: late or failed means nothing is listed, and a failed write is dropped. The
daily job rereads a row after `RECHECK_AFTER`, and rows past `IGNORED_AFTER` are ignored, so a
stopped job leaves no series on its countries for good.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from collections.abc import Callable, Collection, Generator, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from typing import NamedTuple, cast

from dfo_apis.stores.database.definition_rows import bound_statement
from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import LiveDatasetStore, Transaction
from dfo_data_tools.materialise.reads.place_scope import SeriesList, use_passed_caps

logger = logging.getLogger(__name__)

RECHECK_AFTER = timedelta(days=30)
IGNORED_AFTER = timedelta(days=60)
LOOKUP_SECONDS = 0.1
RETRY_S = 5.0
"""Back-off after a lookup that failed or ran late."""

DATABASE_SECONDS = 2.0
"""Longer than `LOOKUP_SECONDS`, so a lookup that has to dial leaves the connection in the pool."""


def listed_series(tx: Transaction, series: Collection[SeriesList]) -> frozenset[SeriesList]:
    rows = tx.fetch_all(
        "SELECT stat_var, backend FROM datasets.capped_place_list "
        "WHERE stat_var = ANY(%s) AND backend = ANY(%s) AND last_seen > now() - %s::interval",
        (
            sorted({item.stat_var for item in series}),
            sorted({item.backend for item in series}),
            IGNORED_AFTER,
        ),
    )
    return frozenset(map(_series, rows)).intersection(series)


def record_passed_cap(tx: Transaction, series: SeriesList) -> None:
    """Add or renew. `now()` is the transaction's start, so the row keeps the later time."""
    tx.execute(
        "INSERT INTO datasets.capped_place_list AS c (stat_var, backend) VALUES (%s, %s) "
        "ON CONFLICT (stat_var, backend) DO UPDATE SET "
        "last_seen = greatest(c.last_seen, excluded.last_seen), failed_at = NULL",
        (series.stat_var, series.backend),
    )


def record_failed_read(tx: Transaction, series: SeriesList) -> None:
    tx.execute(
        "UPDATE datasets.capped_place_list SET failed_at = now() "
        "WHERE stat_var = %s AND backend = %s",
        (series.stat_var, series.backend),
    )


def clear_failed_read(tx: Transaction, series: SeriesList) -> None:
    tx.execute(
        "UPDATE datasets.capped_place_list SET failed_at = NULL "
        "WHERE stat_var = %s AND backend = %s",
        (series.stat_var, series.backend),
    )


class DueSeries(NamedTuple):
    series: SeriesList
    failed_before: bool


def due_series(
    tx: Transaction, *, backends: Collection[str], now: datetime, limit: int
) -> list[DueSeries]:
    """Series due a reread, longest unread first, then failed ones. Rows past `IGNORED_AFTER` are
    not due.
    """
    rows = tx.fetch_all(
        "SELECT stat_var, backend, failed_at IS NOT NULL AS failed_before "
        "FROM datasets.capped_place_list "
        "WHERE backend = ANY(%s) AND last_seen <= %s AND last_seen > %s "
        "ORDER BY failed_at NULLS FIRST, last_seen, stat_var, backend LIMIT %s",
        (sorted(backends), now - RECHECK_AFTER, now - IGNORED_AFTER, limit),
    )
    return [DueSeries(_series(row), cast("dict[str, bool]", row)["failed_before"]) for row in rows]


def delete_series(tx: Transaction, series: Sequence[SeriesList], *, now: datetime) -> int:
    """Delete rows still due at `now`; one renewed since stays."""
    rows = tx.fetch_all(
        "DELETE FROM datasets.capped_place_list c "
        "USING unnest(%s::text[], %s::text[]) AS n(stat_var, backend) "
        "WHERE c.stat_var = n.stat_var AND c.backend = n.backend AND c.last_seen <= %s "
        "RETURNING 1",
        (
            [item.stat_var for item in series],
            [item.backend for item in series],
            now - RECHECK_AFTER,
        ),
    )
    return len(rows)


def _series(row: object) -> SeriesList:
    columns = cast("dict[str, str]", row)
    return SeriesList(stat_var=columns["stat_var"], backend=columns["backend"])


class CappedPlaceLists:
    """One per app. It borrows the shared pool on first use and returns it on `close`."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        # One thread each, so a burst of writes delays no lookup.
        self._lookups = ThreadPoolExecutor(max_workers=1, thread_name_prefix="capped-lists-read")
        self._writes = ThreadPoolExecutor(max_workers=1, thread_name_prefix="capped-lists-write")
        self._borrowing = threading.Lock()
        self._store: LiveDatasetStore | None = None
        self._retry_at = 0.0

    def listed(self, series: Collection[SeriesList]) -> frozenset[SeriesList]:
        if self._clock() < self._retry_at:
            return frozenset()
        try:
            lookup = self._lookups.submit(self._transaction, lambda tx: listed_series(tx, series))
        except RuntimeError:  # closed
            return frozenset()
        try:
            return lookup.result(timeout=LOOKUP_SECONDS)
        except Exception as exc:
            lookup.cancel()
            self._retry_at = self._clock() + RETRY_S
            # The class name alone: a driver error's message can quote the statement.
            logger.warning("capped_place_lists_read_failed error=%s", type(exc).__name__)
            return frozenset()

    def record(self, series: SeriesList) -> None:
        with contextlib.suppress(RuntimeError):  # closed
            self._writes.submit(self._write, series)

    def close(self) -> None:
        for executor in (self._lookups, self._writes):
            executor.shutdown(wait=True, cancel_futures=True)
        borrowed, self._store = self._store, None
        if borrowed is not None:
            close_shared_pool()

    def _write(self, series: SeriesList) -> None:
        try:
            self._transaction(lambda tx: record_passed_cap(tx, series))
        except Exception as exc:
            logger.warning("capped_place_lists_write_failed error=%s", type(exc).__name__)

    def _transaction[T](self, run: Callable[[Transaction], T]) -> T:
        with self._borrowing:
            if self._store is None:
                self._store = LiveDatasetStore(connections=shared_pool())
            store = self._store
        deadline = time.monotonic() + DATABASE_SECONDS
        # A write whose commit the deadline cuts may be stored or not; either is a valid row.
        with store.transaction(deadline=deadline, bound_io=True) as tx:
            bound_statement(tx, deadline)
            return run(tx)


@contextlib.contextmanager
def open_capped_place_lists() -> Generator[None]:
    lists = CappedPlaceLists()
    try:
        with use_passed_caps(lists):
            yield
    finally:
        lists.close()
