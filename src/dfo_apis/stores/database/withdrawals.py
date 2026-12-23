"""Rows of `datasets.withdrawal_purge` (`1012_v2_withdrawal_purge.sql`, altered by
`1017_v2_version_write.sql`): the proof that a withdrawn version's objects are tombstones.

A withdrawal with no purge row is `withdrawing` and one with a row is `purged`. A row records
that every name registered for the version (`write_grants.registered_writes`) and every name a
listing of its prefixes found, in both buckets, was a tombstone, by a listing begun at
`listed_at` on the database clock. The table's check refuses a listing begun before
`withdrawn_at`.

`withdrawal_of_rows` finds the withdrawal that covers a set of rows. The id of a base version is a
digest of its dataset and its rows (`version_id.base_version_id`), so it needs no version row,
which the rows refused in advance never had. `api_objects` names the stored objects of v1 versions,
which a takedown revokes and whose files it leaves in place.

Every function runs inside a caller's `Transaction`.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import cast

from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.dataset_blocks import DatasetIds
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.version_id import base_version_id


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


# The protection `verify-compatible` asks an image for before a rollback to it: its `/api` writes
# refuse the rows of a withdrawn version (`version_store._withdrawal_of_rows`).
HONOURS = "withdrawn_rows_in_api"


def base_version_ids(datasets: Collection[str], rows_sha256: str) -> list[str]:
    """The id of the base version with the rows `rows_sha256` under each of `datasets`, the ids of
    one dataset. An analysis that the id map binds to it (`ops_`) has no base version."""
    return [
        base_version_id(dataset_id=each, rows_sha256=rows_sha256)
        for each in sorted(datasets)
        if each.startswith("spec_")
    ]


def withdrawal_of_rows(
    tx: Transaction, ids: DatasetIds, rows_sha256: str, *, rows: int | None
) -> v2_versions.Withdrawal | None:
    """The withdrawal that refuses a base version with the digest `rows_sha256` and `rows` rows to
    the dataset with `ids`: that of the same rows under any id its definition can have
    (`DatasetIds.possible`), or, when neither `rows` nor a stored version says that there is a row,
    under an id of its own (`DatasetIds.own`). Every empty frame has the same digest, whichever
    source it is of."""
    found = v2_versions.withdrawals_of(tx, base_version_ids(ids.possible, rows_sha256))
    own = {*base_version_ids(ids.own, rows_sha256)}
    for each in found:
        if each.version_id in own:
            return each
    if found and (rows or _has_a_row(tx, rows_sha256)):
        return found[0]
    return None


def _has_a_row(tx: Transaction, rows_sha256: str) -> bool:
    """Whether a stored v2 version with the digest `rows_sha256` is recorded to have a row."""
    row = tx.fetch_one(
        "SELECT 1 FROM datasets.v2_version WHERE facts ->> 'rows_sha256' = %s "
        "AND facts @? '$.coverage.rows ? (@ > 0)' LIMIT 1",
        (rows_sha256,),
    )
    return row is not None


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


def api_objects(
    tx: Transaction, pairs: Collection[tuple[str, str]], *, digests: Collection[str] = ()
) -> dict[str, bool]:
    """The stored objects that the v1 (dataset, version) `pairs` link, and those of `digests`, by
    `gs://` address in order. Each comes with whether a version outside `pairs` that is not
    revoked needs it too: it links the object, or a live `artifact_reference` row of it does, as
    for the export of a computed frame, which has no link."""
    if not pairs:
        return {}
    datasets, versions = zip(*sorted(pairs), strict=True)
    rows = tx.fetch_all(
        "WITH taken AS (SELECT * FROM unnest(%s::text[], %s::text[]) AS n(dataset, version)), "
        "linked AS (SELECT DISTINCT va.artifact_digest FROM datasets.version_artifact va "
        "JOIN taken ON va.subject_id = taken.dataset "
        "AND va.content_version = taken.version "
        "UNION SELECT digest FROM unnest(%s::text[]) AS d(digest)), "
        "needed AS (SELECT artifact_digest, subject_id, content_version "
        "FROM datasets.version_artifact "
        "UNION ALL SELECT artifact_digest, subject_id, content_version "
        "FROM datasets.artifact_reference WHERE removed_at IS NULL) "
        "SELECT DISTINCT 'gs://' || al.bucket || '/' || al.object_name AS object, "
        "EXISTS (SELECT 1 FROM needed o "
        "WHERE o.artifact_digest = al.artifact_digest "
        "AND NOT EXISTS (SELECT 1 FROM taken WHERE taken.dataset = o.subject_id "
        "AND taken.version = o.content_version) "
        "AND NOT EXISTS (SELECT 1 FROM datasets.version_revocation x "
        "WHERE x.subject_id = o.subject_id AND x.content_version = o.content_version)) "
        "AS elsewhere FROM linked JOIN datasets.artifact_location al "
        "ON al.artifact_digest = linked.artifact_digest ORDER BY object",
        (list(datasets), list(versions), sorted(digests)),
    )
    return {cast(str, row["object"]): bool(row["elsewhere"]) for row in rows}


def database_clock(tx: Transaction) -> datetime:
    """The database clock now (`clock_timestamp()`), the instant a listing begins."""
    row = tx.fetch_one("SELECT clock_timestamp() AS now")
    assert row is not None
    return cast(datetime, row["now"])


__all__ = [
    "Unpurged",
    "api_objects",
    "base_version_ids",
    "database_clock",
    "insert_purge",
    "purged_within",
    "unpurged",
    "withdrawal_of_rows",
    "withdrawn_before",
]
