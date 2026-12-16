"""Rows of `datasets.withdrawal_purge` (`1012_v2_withdrawal_purge.sql`, altered by
`1017_v2_version_write.sql`): the proof that a withdrawn version's objects are tombstones, and
the reads that find a withdrawal a takedown left incomplete.

A withdrawal with no purge row is `withdrawing` and one with a row is `purged`. A row records
that every name registered for the version (`write_grants.registered_writes`) and every name a
listing of its prefixes found, in both buckets, was a tombstone, by a listing begun at
`listed_at` on the database clock. The table's check refuses a listing begun before
`withdrawn_at`.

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


def purged_within(tx: Transaction, within: timedelta) -> list[str]:
    """The versions whose purge listing began less than `within` ago on the database clock, by
    `cv_`."""
    rows = tx.fetch_all(
        "SELECT version_id FROM datasets.withdrawal_purge "
        "WHERE listed_at > clock_timestamp() - %s::interval ORDER BY version_id",
        (within,),
    )
    return [cast(str, row["version_id"]) for row in rows]


def withdrawn_before(tx: Transaction, version_ids: Sequence[str], age: timedelta) -> list[str]:
    """Those of `version_ids` withdrawn more than `age` ago on the database clock, by `cv_`."""
    rows = tx.fetch_all(
        "SELECT version_id FROM datasets.withdrawal WHERE version_id = ANY(%s::text[]) "
        "AND withdrawn_at < clock_timestamp() - %s::interval ORDER BY version_id",
        (list(version_ids), age),
    )
    return [cast(str, row["version_id"]) for row in rows]


@dataclass(frozen=True)
class WithdrawnInput:
    """A version with a row and no withdrawal whose `inputs` name a withdrawn version: the
    first such input by `cv_`."""

    version_id: str
    input_id: str


def withdrawn_inputs(tx: Transaction) -> list[WithdrawnInput]:
    """Every version with a row and no withdrawal that was derived from a withdrawn version,
    by `cv_`. A complete takedown leaves none: each is one its walk did not reach."""
    rows = tx.fetch_all(
        "SELECT v.id AS version_id, min(w.version_id) AS input_id "
        "FROM datasets.v2_version v "
        "CROSS JOIN LATERAL jsonb_each_text(v.inputs) i "
        "JOIN datasets.withdrawal w ON w.version_id = i.value "
        "WHERE NOT EXISTS (SELECT 1 FROM datasets.withdrawal o WHERE o.version_id = v.id) "
        "GROUP BY v.id ORDER BY v.id"
    )
    return [
        WithdrawnInput(cast(str, row["version_id"]), cast(str, row["input_id"])) for row in rows
    ]


def insert_purge(
    tx: Transaction,
    *,
    version_id: str,
    withdrawn_at: datetime,
    listed_at: datetime,
    verified_by: str,
) -> bool:
    """Record that every name of the version was a tombstone, by a listing begun at
    `listed_at`. Return whether this call wrote the row. An existing row stays as it was."""
    row = tx.fetch_one(
        "INSERT INTO datasets.withdrawal_purge (version_id, withdrawn_at, listed_at, verified_by) "
        "VALUES (%s, %s, %s, %s) ON CONFLICT (version_id) DO NOTHING RETURNING version_id",
        (version_id, withdrawn_at, listed_at, verified_by),
    )
    return row is not None


def database_clock(tx: Transaction) -> datetime:
    """The database clock now (`clock_timestamp()`), the instant a listing begins."""
    row = tx.fetch_one("SELECT clock_timestamp() AS now")
    assert row is not None
    return cast(datetime, row["now"])


__all__ = [
    "Unpurged",
    "WithdrawnInput",
    "database_clock",
    "insert_purge",
    "purged_within",
    "unpurged",
    "withdrawn_before",
    "withdrawn_inputs",
]
