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

from dfo_frame_grammar import mint_content_version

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


def has_figures(coverage: str, trace: str) -> str:
    """The SQL condition that what is stored of a version says that it has a row and that its rows
    name their provenance, given the SQL of its `coverage` and its `trace`. It is false when either
    is not known. Equal digests of base versions prove equal figures of one source only then: every
    empty frame with the same columns has one digest."""
    return (
        f"(COALESCE({coverage} @? '$.rows ? (@ > 0)', false) AND COALESCE({trace} @? "
        """'$.facets[*] ? (@.axis == "provenance" && @.ref != null)', false))"""
    )


def withdrawal_of_rows(
    tx: Transaction, ids: DatasetIds, rows_sha256: str
) -> v2_versions.Withdrawal | None:
    """The withdrawal that refuses a base version with the digest `rows_sha256` to the dataset with
    `ids`: that of the same rows under any id its definition can have (`DatasetIds.possible`), or
    under one of its own (`DatasetIds.own`) when no stored version with the digest `has_figures`.

    The stored versions it looks at are every v2 one with the digest, every v1 record with the
    digest and the id v1 mints from it, and every revoked v1 record with the digest, whatever its
    id. A takedown revokes the record it closes, so one with an id that an older rule minted is
    found once it is closed."""
    found = v2_versions.withdrawals_of(tx, base_version_ids(ids.possible, rows_sha256))
    own = {*base_version_ids(ids.own, rows_sha256)}
    for each in found:
        if each.version_id in own:
            return each
    if not found:
        return None
    row = tx.fetch_one(
        "SELECT EXISTS (SELECT 1 FROM datasets.version_record r WHERE r.frame_sha256 = %s "
        f"AND {has_figures('r.coverage', 'r.trace')} AND (r.content_version = %s "
        "OR EXISTS (SELECT 1 FROM datasets.version_revocation x WHERE x.subject_id = r.subject_id "
        "AND x.content_version = r.content_version))) "
        "OR EXISTS (SELECT 1 FROM datasets.v2_version WHERE facts ->> 'rows_sha256' = %s "
        f"AND {has_figures("(facts -> 'coverage')", "(manifest -> 'trace')")}) AS known",
        (rows_sha256, mint_content_version(frame_sha256=rows_sha256), rows_sha256),
    )
    return found[0] if row is not None and row["known"] else None


def block_of_rows(tx: Transaction, rows_sha256: str, *, read_at: datetime | None) -> str | None:
    """The version taken down that refuses a build with the digest `rows_sha256` to every dataset,
    or `None`: one that `has_figures`, has the digest, and whose block refuses a build that began
    reading at `read_at` (`dataset_blocks.refusing_block`). A definition that leaves a facet
    unstated reads the same rows as the one that states it, and no id or name links the two."""
    row = tx.fetch_one(
        "SELECT v.id FROM datasets.v2_version v JOIN datasets.dataset_block b ON b.version_id = v.id "
        "WHERE v.facts ->> 'rows_sha256' = %s "
        f"AND {has_figures("(v.facts -> 'coverage')", "(v.manifest -> 'trace')")} "
        "AND (b.lifted_at IS NULL OR b.lifted_at >= %s::timestamptz) "
        "ORDER BY b.set_at DESC, v.id LIMIT 1",
        (rows_sha256, read_at),
    )
    return None if row is None else cast(str, row["id"])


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
    `listed_at`. Return whether this call wrote the row. An existing row stays as it was, and a
    withdrawal that a build ended meanwhile gets none."""
    row = tx.fetch_one(
        "INSERT INTO datasets.withdrawal_purge (version_id, withdrawn_at, listed_at, verified_by) "
        "SELECT version_id, withdrawn_at, %s, %s FROM datasets.withdrawal "
        "WHERE version_id = %s AND withdrawn_at = %s "
        "ON CONFLICT (version_id) DO NOTHING RETURNING version_id",
        (listed_at, verified_by, version_id, withdrawn_at),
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
    "has_figures",
    "insert_purge",
    "purged_within",
    "unpurged",
    "withdrawal_of_rows",
    "withdrawn_before",
]
