"""The rows of `datasets.capped_place_list` against a migrated Postgres clone, as the runtime
role: what a lookup counts, what a second read is due, and what a delete leaves."""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta

import pytest

from dfo_apis.stores.database.capped_place_lists import (
    IGNORED_AFTER,
    RECHECK_AFTER,
    delete_series,
    due_series,
    listed_series,
    record_passed_cap,
)
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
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
def store():
    role = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")
    pool = ConnectionPool(connect=connect_live_as(role) if role else connect_live, size=1)
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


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
        assert due_series(tx, backends=[_OURS], now=now, limit=9) == [older, month]
        assert due_series(tx, backends=[_OURS, _UN], now=now, limit=1) == [older]

    with store.transaction() as tx:
        # A read renewed one row after the pass listed it as due.
        record_passed_cap(tx, month)
        assert delete_series(tx, [older, month], now=now) == 1
        record_passed_cap(tx, lapsed)
        assert listed_series(tx, ages) == {fresh, month, lapsed, un_month}
        row = tx.fetch_one(
            "SELECT first_seen, last_seen FROM datasets.capped_place_list WHERE stat_var = 'lapsed'"
        )
    assert row is not None
    assert (row["first_seen"], row["last_seen"] > now) == (now - ages[lapsed], True)  # ty: ignore
