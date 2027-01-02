"""The proof that a withdrawn version's objects are tombstones.

A withdrawal with no purge row is `withdrawing`, one with a row is `purged`.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import cast

from dfo_apis.stores.database.store import Transaction


@dataclass(frozen=True)
class Unpurged:
    version_id: str
    withdrawn_at: datetime


def unpurged(tx: Transaction, version_ids: Sequence[str] | None = None) -> list[Unpurged]:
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


# `verify-compatible` asks for this before a rollback: no `/api` write of the image stores a
# withdrawn version's rows.
HONOURS = "withdrawn_rows_in_api"


def has_figures(coverage: str, trace: str) -> str:
    """SQL: whether the stored version has a row and its rows name their provenance.

    Only then do equal digests prove equal figures of one source, since empty frames share a digest.
    """
    return (
        f"(COALESCE({coverage} @? '$.rows ? (@ > 0)', false) AND COALESCE({trace} @? "
        """'$.facets[*] ? (@.axis == "provenance" && @.ref != null)', false))"""
    )


def block_of_rows(tx: Transaction, rows_sha256: str, *, read_at: datetime | None) -> str | None:
    """The taken-down version that refuses these rows to every dataset, or None.

    An unstated facet reads the same rows as a stated one, with no id linking them.
    """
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
    rows = tx.fetch_all(
        "SELECT version_id FROM datasets.withdrawal_purge "
        "WHERE listed_at > clock_timestamp() - %s::interval ORDER BY version_id",
        (within,),
    )
    return [cast(str, row["version_id"]) for row in rows]


def withdrawn_before(tx: Transaction, version_ids: Sequence[str], age: timedelta) -> list[str]:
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
    """Returns whether this call wrote the row. A withdrawal a build has ended gets none."""
    row = tx.fetch_one(
        "INSERT INTO datasets.withdrawal_purge (version_id, withdrawn_at, listed_at, verified_by) "
        "SELECT version_id, withdrawn_at, %s, %s FROM datasets.withdrawal "
        "WHERE version_id = %s AND withdrawn_at = %s "
        "ON CONFLICT (version_id) DO NOTHING RETURNING version_id",
        (listed_at, verified_by, version_id, withdrawn_at),
    )
    return row is not None


def api_objects(tx: Transaction, pairs: Collection[tuple[str, str]]) -> dict[str, bool]:
    """Each stored object of the v1 pairs, with whether an unrevoked version outside `pairs` needs
    it, by link or by a live `artifact_reference` row.
    """
    if not pairs:
        return {}
    datasets, versions = zip(*sorted(pairs), strict=True)
    rows = tx.fetch_all(
        "WITH taken AS (SELECT * FROM unnest(%s::text[], %s::text[]) AS n(dataset, version)), "
        "linked AS (SELECT DISTINCT va.artifact_digest FROM datasets.version_artifact va "
        "JOIN taken ON va.subject_id = taken.dataset "
        "AND va.content_version = taken.version), "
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
        (list(datasets), list(versions)),
    )
    return {cast(str, row["object"]): bool(row["elsewhere"]) for row in rows}


def database_clock(tx: Transaction) -> datetime:
    row = tx.fetch_one("SELECT clock_timestamp() AS now")
    assert row is not None
    return cast(datetime, row["now"])


__all__ = [
    "Unpurged",
    "api_objects",
    "database_clock",
    "has_figures",
    "insert_purge",
    "purged_within",
    "unpurged",
    "withdrawn_before",
]
