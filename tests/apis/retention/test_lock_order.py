"""The harness's lock-order check (`stepping.TransactionRecord.out_of_order`) over the
statements the store's own functions send, with no database: an order the writers take
passes, and a version or dataset row taken out of order, whether a `FOR` clause or a plain
write takes it, or a `hold` row locked with no version row before it, is reported."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import timedelta

import pytest

from dfo_apis.stores.database import v2_versions
from tests.apis.retention.stepping import RecordedTransaction, TransactionRecord


class _Row(dict):
    """A result row: the ids the functions read, and `None` for every other column."""

    def __missing__(self, key: str) -> None:
        return None


class _Answering:
    """A transaction that answers every statement with one row of version `v` of dataset
    `d`."""

    def execute(self, sql: str, params: Sequence[object] = ()) -> None:
        return None

    def fetch_one(self, sql: str, params: Sequence[object] = ()) -> _Row:
        return _Row(id="v", dataset_id="d", version_id="v")

    def fetch_all(self, sql: str, params: Sequence[object] = ()) -> list[_Row]:
        return [self.fetch_one(sql, params)]


type Writer = Callable[[RecordedTransaction], object]

_LIFETIME = timedelta(days=1)


def _lock_versions(tx: RecordedTransaction) -> object:
    return v2_versions.lock_versions(tx, ["v"])


def _release_hold(tx: RecordedTransaction) -> object:
    return v2_versions.release_hold(tx, version_id="v", holder_kind="share", holder_id="s")


def _insert_hold(tx: RecordedTransaction) -> object:
    return v2_versions.insert_hold(tx, version_id="v", holder_kind="share", holder_id="s")


def _release_unkept_holds(tx: RecordedTransaction) -> object:
    return v2_versions.release_unkept_holds(tx, "v")


def _end_keeps(tx: RecordedTransaction) -> object:
    return v2_versions.end_keeps(tx, ["v"], lifetime=_LIFETIME)


def _mark_stale_where_latest(tx: RecordedTransaction) -> object:
    return v2_versions.mark_stale_where_latest(tx, ["v"])


def _touch_dataset(tx: RecordedTransaction) -> object:
    return v2_versions.touch_dataset(tx, "d", throttle=timedelta(0))


def _locks(writers: Sequence[Writer]) -> TransactionRecord:
    record = TransactionRecord()
    tx = RecordedTransaction(_Answering(), record)
    for writer in writers:
        writer(tx)
    return record


@pytest.mark.parametrize(
    "writers",
    [
        # `keeping.keep`: the version row, then its new `hold` row.
        (_lock_versions, _insert_hold),
        # `keeping.release` and `share_holds.release_share_slots`: hold rows, then the dataset.
        (_lock_versions, _release_hold, _end_keeps),
        # Takedown: the dataset rows, then the closure's hold rows.
        (_lock_versions, _mark_stale_where_latest, _release_unkept_holds),
    ],
    ids=["keep", "release", "takedown"],
)
def test_the_orders_the_writers_take_pass(writers: Sequence[Writer]):
    record = _locks(writers)

    assert record.out_of_order() is None, record.locks


@pytest.mark.parametrize(
    ("writers", "late"),
    [
        ((_mark_stale_where_latest, _lock_versions), "version"),
        # A plain `UPDATE` locks the dataset row with no `FOR` clause.
        ((_touch_dataset, _lock_versions), "version"),
        # Hold rows with no version row locked first, alone or before another row.
        ((_release_unkept_holds,), "hold"),
        ((_insert_hold,), "hold"),
        ((_release_unkept_holds, _end_keeps), "version"),
        ((_release_unkept_holds, _touch_dataset), "hold"),
    ],
    ids=[
        "explicit-dataset-first",
        "written-dataset-first",
        "hold-with-no-version",
        "hold-inserted-with-no-version",
        "hold-with-no-version-then-version",
        "hold-with-no-version-then-dataset",
    ],
)
def test_a_row_taken_out_of_order_is_reported(writers: Sequence[Writer], late: str):
    record = _locks(writers)

    wrong = record.out_of_order()

    assert wrong is not None and wrong.startswith(f"{late} "), record.locks
