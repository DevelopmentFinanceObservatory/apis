"""Takedowns still searching stored versions for the withdrawn rows.

`start` runs with the takedown and `finish` after a whole search, so a run that stops leaves a row.
"""

from __future__ import annotations

from collections.abc import Collection
from datetime import datetime
from typing import Any, NamedTuple, cast

from dfo_apis.stores.database.store import Transaction


class UnfinishedSearch(NamedTuple):
    root: str
    reason: str
    set_by: str
    replaced_by: str | None
    source_corrected: bool
    since: datetime


def start(
    tx: Transaction,
    root: str,
    *,
    reason: str,
    set_by: str,
    replaced_by: str | None,
    source_corrected: bool,
    anew: bool,
) -> datetime:
    """Returns the start time for `finish`. `anew` restarts `since`."""
    row = tx.fetch_one(
        "INSERT INTO datasets.takedown_search AS s (root, reason, set_by, replaced_by, "
        "source_corrected) VALUES (%s, %s, %s, %s, %s) ON CONFLICT (root) DO UPDATE SET reason = EXCLUDED.reason, "
        "set_by = EXCLUDED.set_by, replaced_by = EXCLUDED.replaced_by, source_corrected = EXCLUDED.source_corrected, "
        "started_at = EXCLUDED.started_at, "
        "since = CASE WHEN %s THEN EXCLUDED.since ELSE s.since END RETURNING s.started_at",
        (root, reason, set_by, replaced_by, source_corrected, anew),
    )
    assert row is not None
    return cast(datetime, row["started_at"])


def finish(tx: Transaction, root: str, *, started_at: datetime | None) -> None:
    """A run that began after `started_at` keeps its row. None for a repeat after a lift."""
    tx.execute(
        "DELETE FROM datasets.takedown_search WHERE root = %s "
        "AND (%s::timestamptz IS NULL OR started_at = %s::timestamptz)",
        (root, started_at, started_at),
    )


def unfinished(tx: Transaction) -> list[UnfinishedSearch]:
    return _read(
        tx,
        "s.source_corrected OR EXISTS (SELECT 1 FROM datasets.dataset_block b "
        "WHERE b.lifted_at IS NULL AND s.root IN (b.version_id, b.dataset_id || '@' || b.version_id))",
        (),
    )


def unfinished_of(tx: Transaction, roots: Collection[str]) -> list[UnfinishedSearch]:
    return _read(tx, "s.root = ANY(%s)", (sorted(roots),))


def _read(tx: Transaction, where: str, params: tuple[object, ...]) -> list[UnfinishedSearch]:
    rows = tx.fetch_all(
        "SELECT s.root, s.reason, s.set_by, s.replaced_by, s.source_corrected, s.since "
        f"FROM datasets.takedown_search s WHERE {where} ORDER BY s.since, s.root",
        params,
    )
    return [UnfinishedSearch(**cast("dict[str, Any]", dict(row))) for row in rows]


__all__ = ["UnfinishedSearch", "finish", "start", "unfinished", "unfinished_of"]
