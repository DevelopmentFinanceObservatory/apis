"""Rows of `datasets.withdrawal_purge` (`1012_v2_withdrawal_purge.sql`): the proof that a
withdrawn version's objects are gone.

A withdrawal with no purge row is `withdrawing` and one with a row is `purged`. A row is
written once a listing of the version's `{cv}/` prefix in both buckets, begun at `listed_at`
on the database clock, at or after `withdrawn_at + writer_deadline`, came back empty. The
table's check refuses an earlier listing.

Every function runs inside a caller's `Transaction`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import cast

from dfo_apis.stores.database.store import Transaction


@dataclass(frozen=True)
class Unpurged:
    """A withdrawal with no purge row: the version and when it was withdrawn."""

    version_id: str
    withdrawn_at: datetime


def unpurged(tx: Transaction, version_ids: Sequence[str] | None = None) -> list[Unpurged]:
    """The withdrawals of `version_ids`, of every withdrawn version when `None`, that have no
    purge row, by `cv_`."""
    rows = tx.fetch_all(
        "SELECT w.version_id, w.withdrawn_at FROM datasets.withdrawal w "
        "WHERE (%s::text[] IS NULL OR w.version_id = ANY(%s::text[])) "
        "AND NOT EXISTS (SELECT 1 FROM datasets.withdrawal_purge p "
        "WHERE p.version_id = w.version_id) ORDER BY w.version_id",
        (
            None if version_ids is None else list(version_ids),
            None if version_ids is None else list(version_ids),
        ),
    )
    return [
        Unpurged(cast(str, row["version_id"]), cast(datetime, row["withdrawn_at"])) for row in rows
    ]


def insert_purge(
    tx: Transaction,
    *,
    version_id: str,
    withdrawn_at: datetime,
    writer_deadline: timedelta,
    listed_at: datetime,
    verified_by: str,
) -> bool:
    """Record that a listing of the version's prefix begun at `listed_at` came back empty.
    Return whether this call wrote the row. An existing row stays as it was."""
    row = tx.fetch_one(
        "INSERT INTO datasets.withdrawal_purge (version_id, withdrawn_at, writer_deadline, "
        "listed_at, verified_by) VALUES (%s, %s, %s, %s, %s) "
        "ON CONFLICT (version_id) DO NOTHING RETURNING version_id",
        (version_id, withdrawn_at, writer_deadline, listed_at, verified_by),
    )
    return row is not None


def database_clock(tx: Transaction) -> datetime:
    """The database clock now (`clock_timestamp()`), the instant a listing begins."""
    row = tx.fetch_one("SELECT clock_timestamp() AS now")
    assert row is not None
    return cast(datetime, row["now"])


__all__ = ["Unpurged", "database_clock", "insert_purge", "unpurged"]
