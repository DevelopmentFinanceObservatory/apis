"""The rows of `datasets.capped_place_list` against a migrated Postgres clone, as the runtime
role: what a lookup counts, what a second read is due, and what a delete leaves."""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import pytest

from dfo_apis.maintenance.capped_place_lists import recheck_place_lists
from dfo_apis.stores.database.capped_place_lists import (
    IGNORED_AFTER,
    RECHECK_AFTER,
    DueSeries,
    clear_failed_read,
    delete_series,
    due_series,
    listed_series,
    record_failed_read,
    record_passed_cap,
)
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore, Transaction
from dfo_data_tools.datacommons.sdmx.errors import SdmxCapExceededError, SdmxHttpError
from dfo_data_tools.materialise.reads.place_scope import SeriesList
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    live_database,  # noqa: F401 (fixture)
)

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

_OURS, _UN = "https://ours.example/", "https://un.example/"


@pytest.fixture
def pool():
    role = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")
    pool = ConnectionPool(connect=connect_live_as(role) if role else connect_live, size=2)
    try:
        yield pool
    finally:
        pool.close_all()


@pytest.fixture
def store(pool: ConnectionPool) -> LiveDatasetStore:
    return LiveDatasetStore(connections=pool)


def _due(tx: Transaction, now: datetime, *, limit: int) -> list[SeriesList]:
    return [due.series for due in due_series(tx, backends=[_OURS, _UN], now=now, limit=limit)]


def test_a_row_counts_is_reread_and_leaves_by_its_age(store: LiveDatasetStore) -> None:
    now = datetime.now(UTC)
    ages = {
        SeriesList("fresh", _OURS): timedelta(),
        SeriesList("month", _OURS): RECHECK_AFTER + timedelta(hours=1),
        SeriesList("older", _OURS): RECHECK_AFTER + timedelta(days=9),
        SeriesList("lapsed", _OURS): IGNORED_AFTER + timedelta(hours=1),
        SeriesList("month", _UN): RECHECK_AFTER + timedelta(hours=1),
    }
    fresh, month, older, lapsed, un_month = ages
    with store.transaction() as tx:
        for series, age in ages.items():
            record_passed_cap(tx, series)
            tx.execute(
                "UPDATE datasets.capped_place_list SET first_seen = %s, last_seen = %s "
                "WHERE stat_var = %s AND backend = %s",
                (now - age, now - age, series.stat_var, series.backend),
            )

    with store.transaction() as tx:
        # The backends are asked for each series named, so a series of one is not listed for all.
        asked = {fresh, older, lapsed, un_month, SeriesList("fresh", _UN)}
        assert listed_series(tx, asked) == {fresh, older, un_month}
        assert due_series(tx, backends=[_OURS], now=now, limit=9) == [
            DueSeries(older, failed_before=False),
            DueSeries(month, failed_before=False),
        ]
        assert _due(tx, now, limit=1) == [older]
        # A row whose read failed goes behind the others, however old, and is due all the same.
        record_failed_read(tx, older)
        assert _due(tx, now, limit=9) == [month, un_month, older]
        clear_failed_read(tx, older)
        assert _due(tx, now, limit=9) == [older, month, un_month]
        record_failed_read(tx, month)

    with store.transaction() as tx:
        # A read renewed one row after the pass listed it as due.
        record_passed_cap(tx, month)
        # The renewal takes the mark off.
        marked = "SELECT 1 FROM datasets.capped_place_list WHERE failed_at IS NOT NULL"
        assert tx.fetch_all(marked) == []
        assert delete_series(tx, [older, month], now=now) == 1
        assert not due_series(tx, backends=[_OURS], now=now, limit=9)
        record_passed_cap(tx, lapsed)
        assert listed_series(tx, ages) == {fresh, month, lapsed, un_month}
        row = tx.fetch_one(
            "SELECT first_seen, last_seen FROM datasets.capped_place_list WHERE stat_var = 'lapsed'"
        )
    assert row is not None
    assert (row["first_seen"], row["last_seen"] > now) == (now - ages[lapsed], True)  # ty: ignore


def test_two_first_writes_at_once_both_succeed(
    pool: ConnectionPool, store: LiveDatasetStore
) -> None:
    other_process = LiveDatasetStore(connections=pool)
    series = SeriesList("shared", _OURS)
    with store.transaction() as first:
        # `now()` is fixed here, before the second writer's transaction starts.
        first.fetch_one("SELECT now()")
        with other_process.transaction() as second:
            record_passed_cap(second, series)
        record_passed_cap(first, series)

    with store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT last_seen = first_seen AS kept FROM datasets.capped_place_list "
            "WHERE stat_var = 'shared'"
        )
    assert row == {"kept": True}


def test_series_whose_reads_always_fail_hold_back_a_deletion_for_one_day(
    store: LiveDatasetStore,
) -> None:
    now = datetime.now(UTC)
    # The three failing rows are the oldest, so the first pass reads them first.
    names = ["down_1", "down_2", "down_3", "short", "long"]
    with store.transaction() as tx:
        for days, name in enumerate(reversed(names), start=1):
            record_passed_cap(tx, SeriesList(name, _OURS))
            tx.execute(
                "UPDATE datasets.capped_place_list SET first_seen = %s, last_seen = %s "
                "WHERE stat_var = %s",
                (*[now - RECHECK_AFTER - timedelta(days=days)] * 2, name),
            )

    class _Reader:
        def availability_values(self, *, variables: list[str], **_: object) -> list[str]:
            if variables[0].startswith("down"):
                raise SdmxHttpError("down", upstream_status=500)
            if variables == ["long"]:
                raise SdmxCapExceededError("long", cap_kind="values", cap=1, observed=2)
            return ["country/KEN"]

    readers = cast(Any, {_OURS: _Reader()})
    first = recheck_place_lists(store=store, readers=readers, now=lambda: now)
    second = recheck_place_lists(store=store, readers=readers, now=lambda: now)

    assert (first.failed, first.renewed, first.deleted) == (3, 0, 0)
    assert (second.failed, second.renewed, second.deleted) == (3, 1, 1)
