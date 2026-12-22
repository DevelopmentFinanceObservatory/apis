"""Rows of `datasets.pinned_version_map` (`1011_v2_pinned_version_map.sql`): legacy version
references, keyed by the v1 pair.

A v1 content version hashes the frame alone, so two v1 datasets with the same rows share one
old `cv_`. A v2 `cv_` hashes the dataset and the rows, so each of them maps to a kept
version of its dataset. Every read here takes the old `cv_` with a dataset: no redirect, release or
revocation joins on a bare old `cv_`. `datasets-maintenance admin migrate-pins` and
`admin backfill-cited-frames` write the rows (`pin_migration.map_pair`,
`keeping.store_in_place`).

Every function runs inside a caller's `Transaction`.
"""

from __future__ import annotations

from collections.abc import Sequence, Set
from dataclasses import dataclass
from typing import Any, NamedTuple, cast

from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.v2_versions import MappingSupport

type VersionReference = str | tuple[str, str]
"""How stored content names a version: a v2 `cv_`, or a dataset with a version, the form a v1
version needs."""

_COLUMNS = "old_dataset, old_version, dataset_id, new_version, support"


@dataclass(frozen=True)
class PinnedMapping:
    """The v1 pair (`old_dataset`, `old_version`) mapped to the kept version `new_version` of
    the v2 dataset `dataset_id`."""

    old_dataset: str
    old_version: str
    dataset_id: str
    new_version: str
    support: MappingSupport


def insert_pinned_mapping(tx: Transaction, mapping: PinnedMapping) -> bool:
    """Write the mapping. Return whether this call wrote it. A v1 pair maps to one version, and
    an existing row stays as it was."""
    row = tx.fetch_one(
        f"INSERT INTO datasets.pinned_version_map ({_COLUMNS}) VALUES (%s, %s, %s, %s, %s) "
        "ON CONFLICT (old_dataset, old_version) DO NOTHING RETURNING old_dataset",
        (
            mapping.old_dataset,
            mapping.old_version,
            mapping.dataset_id,
            mapping.new_version,
            mapping.support,
        ),
    )
    return row is not None


def get_pinned_mapping(tx: Transaction, old_dataset: str, old_version: str) -> PinnedMapping | None:
    """The mapping of the v1 pair, or `None`."""
    row = tx.fetch_one(
        f"SELECT {_COLUMNS} FROM datasets.pinned_version_map "
        "WHERE old_dataset = %s AND old_version = %s",
        (old_dataset, old_version),
    )
    return None if row is None else PinnedMapping(**cast("dict[str, Any]", row))


def pinned_version_under(
    tx: Transaction, dataset_id: str, old_version: str
) -> PinnedMapping | None:
    """The mapping a `/v2` path naming `old_version` under `dataset_id` follows: the row with
    `dataset_id` as its old dataset, else a row with it as the v2 dataset, since a moved
    dataset's path names the new dataset beside the old `cv_`. Every row of one v2 dataset and
    one old `cv_` names the same version, so the answer is one version or `None`."""
    row = tx.fetch_one(
        f"SELECT {_COLUMNS} FROM datasets.pinned_version_map "
        "WHERE old_version = %s AND (old_dataset = %s OR dataset_id = %s) "
        "ORDER BY old_dataset = %s DESC, old_dataset LIMIT 1",
        (old_version, dataset_id, dataset_id, dataset_id),
    )
    return None if row is None else PinnedMapping(**cast("dict[str, Any]", row))


def equivalent_frame_versions(
    tx: Transaction, frames: Sequence[tuple[str, str]]
) -> dict[tuple[str, str], tuple[str, str]]:
    """Resolve v1 or canonical frame pairs to the recorded v2 dataset and version, withdrawn
    versions included."""
    if not frames:
        return {}
    datasets, versions = zip(*frames, strict=True)
    rows = tx.fetch_all(
        """
        SELECT frame.dataset, frame.version, v.dataset_id, v.id AS version_id
        FROM unnest(%s::text[], %s::text[]) AS frame(dataset, version)
        LEFT JOIN datasets.pinned_version_map m
            ON m.old_dataset = frame.dataset AND m.old_version = frame.version
        JOIN datasets.v2_version v ON v.id = COALESCE(m.new_version, frame.version)
            AND v.dataset_id = COALESCE(m.dataset_id, frame.dataset)
        """,
        (list(datasets), list(versions)),
    )
    return {
        (cast(str, row["dataset"]), cast(str, row["version"])): (
            cast(str, row["dataset_id"]),
            cast(str, row["version_id"]),
        )
        for row in rows
    }


class PinnedPair(NamedTuple):
    """A v1 version record the map maps to the v2 version `version_id`."""

    subject_id: str
    content_version: str
    version_id: str


def revoke_pinned_pairs(tx: Transaction, version_id: str, *, reason: str) -> list[PinnedPair]:
    """Write the v1 revocation (`datasets.version_revocation`) of every v1 pair the map maps to
    `version_id`, and return the pairs this call revoked. A pair revoked before keeps its row.
    Another v1 dataset's record of the same old `cv_` stays unrevoked."""
    rows = tx.fetch_all(
        "INSERT INTO datasets.version_revocation (subject_id, content_version, reason, "
        "revoked_at) SELECT r.subject_id, r.content_version, %s, now() "
        "FROM datasets.version_record r JOIN datasets.pinned_version_map m "
        "ON m.old_dataset = r.subject_id AND m.old_version = r.content_version "
        "WHERE m.new_version = %s "
        "ON CONFLICT (subject_id, content_version) DO NOTHING "
        "RETURNING subject_id, content_version",
        (reason, version_id),
    )
    return sorted(
        PinnedPair(cast(str, row["subject_id"]), cast(str, row["content_version"]), version_id)
        for row in rows
    )


def legacy_content_versions(tx: Transaction, version_ids: Sequence[str]) -> list[str]:
    """The website cache tags of v1 versions mapped to a withdrawn v2 version."""
    if not version_ids:
        return []
    rows = tx.fetch_all(
        "SELECT DISTINCT old_version FROM datasets.pinned_version_map "
        "WHERE new_version = ANY(%s) ORDER BY old_version",
        (list(version_ids),),
    )
    return [cast(str, row["old_version"]) for row in rows]


def version_references(tx: Transaction, version_ids: Sequence[str]) -> set[VersionReference]:
    """Every reference that names one of the v2 `version_ids`: the `cv_` itself, each v1
    pair the map maps to it, under the old dataset and under the v2 dataset
    (`pinned_version_under`), and each v1 version that groups or cuts such a pair
    (`version_record.base_content_version`), whose own pair has no row in the map. A pair is also
    named under every posted id bound to its dataset (`datasets.spec_alias`)."""
    return set().union(*references_by_version(tx, version_ids).values())


def references_by_version(
    tx: Transaction, version_ids: Sequence[str]
) -> dict[str, set[VersionReference]]:
    """The references of each of the v2 `version_ids`, as `version_references` reads them."""
    found: dict[str, set[VersionReference]] = {version: {version} for version in version_ids}
    if not found:
        return found
    rows = tx.fetch_all(
        """
        WITH mapped AS (
            SELECT new_version, old_dataset, dataset_id, old_version
            FROM datasets.pinned_version_map WHERE new_version = ANY(%s)
        ), pair AS (
            SELECT new_version, old_dataset AS dataset, old_version AS version FROM mapped
            UNION SELECT new_version, dataset_id, old_version FROM mapped
            UNION SELECT m.new_version, r.subject_id, r.content_version
            FROM mapped m JOIN datasets.version_record r
                ON r.subject_id = m.old_dataset AND r.base_content_version = m.old_version
        )
        SELECT new_version, dataset, version FROM pair
        UNION SELECT p.new_version, a.posted_spec_id, p.version
        FROM pair p JOIN datasets.spec_alias a ON a.served_spec_id = p.dataset
        """,
        (list(version_ids),),
    )
    for row in rows:
        found[cast(str, row["new_version"])].add(
            (cast(str, row["dataset"]), cast(str, row["version"]))
        )
    return found


def withdrawn_references(
    tx: Transaction, references: Set[VersionReference]
) -> set[VersionReference]:
    """The `references` that name a withdrawn version. A `cv_` is withdrawn when it has a
    `withdrawal` row. A v1 pair is when the pair, or the version it groups or cuts, is revoked
    (`datasets.version_revocation`) or is mapped to a withdrawn version. As for a v1 read, a
    pair under a posted id is also looked up under each served id bound to it."""
    versions = sorted(ref for ref in references if isinstance(ref, str))
    pairs = sorted(ref for ref in references if not isinstance(ref, str))
    found: set[VersionReference] = set()
    if versions:
        rows = tx.fetch_all(
            "SELECT version_id FROM datasets.withdrawal WHERE version_id = ANY(%s)", (versions,)
        )
        found.update(cast(str, row["version_id"]) for row in rows)
    if pairs:
        datasets, old_versions = zip(*pairs, strict=True)
        rows = tx.fetch_all(
            """
            WITH frame AS (
                SELECT dataset, version FROM unnest(%s::text[], %s::text[]) AS f(dataset, version)
            ), subject AS (
                SELECT dataset, version, dataset AS id FROM frame
                UNION SELECT f.dataset, f.version, a.served_spec_id
                FROM frame f JOIN datasets.spec_alias a ON a.posted_spec_id = f.dataset
            ), held AS (
                SELECT dataset, version, id, version AS held_version FROM subject
                UNION SELECT s.dataset, s.version, s.id, r.base_content_version
                FROM subject s JOIN subject o USING (dataset, version)
                JOIN datasets.version_record r
                    ON r.subject_id = o.id AND r.content_version = o.version
                WHERE r.base_content_version IS NOT NULL
            )
            SELECT DISTINCT dataset, version FROM held h
            WHERE EXISTS (
                SELECT 1 FROM datasets.version_revocation x
                WHERE x.subject_id = h.id AND x.content_version = h.held_version
            ) OR EXISTS (
                SELECT 1 FROM datasets.pinned_version_map m
                JOIN datasets.withdrawal w ON w.version_id = m.new_version
                WHERE m.old_version = h.held_version
                AND (m.old_dataset = h.id OR m.dataset_id = h.id)
            )
            """,
            (list(datasets), list(old_versions)),
        )
        found.update((cast(str, row["dataset"]), cast(str, row["version"])) for row in rows)
    return found


def revoked_unwithdrawn(tx: Transaction) -> list[PinnedPair]:
    """Every revoked v1 pair the map maps to a v2 version with no withdrawal, by version: v1
    does not serve the pair, and v2 serves its kept version."""
    rows = tx.fetch_all(
        "SELECT r.subject_id, r.content_version, m.new_version FROM datasets.version_revocation r "
        "JOIN datasets.pinned_version_map m "
        "ON m.old_dataset = r.subject_id AND m.old_version = r.content_version "
        "WHERE NOT EXISTS (SELECT 1 FROM datasets.withdrawal w WHERE w.version_id = m.new_version) "
        "ORDER BY m.new_version, r.subject_id, r.content_version"
    )
    return [
        PinnedPair(
            cast(str, row["subject_id"]),
            cast(str, row["content_version"]),
            cast(str, row["new_version"]),
        )
        for row in rows
    ]


__all__ = [
    "PinnedMapping",
    "PinnedPair",
    "get_pinned_mapping",
    "insert_pinned_mapping",
    "legacy_content_versions",
    "pinned_version_under",
    "revoke_pinned_pairs",
    "revoked_unwithdrawn",
]
