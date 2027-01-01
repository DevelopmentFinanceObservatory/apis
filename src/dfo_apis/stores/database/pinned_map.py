"""Legacy version references, keyed by the v1 (dataset, `cv_`) pair.

A v1 `cv_` hashes the rows alone, so two datasets can share one: no redirect, release or revocation
joins on a bare old `cv_`. Every function runs inside a caller's `Transaction`.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence, Set
from dataclasses import dataclass
from typing import Any, NamedTuple, cast

from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.v2_versions import MappingSupport

type VersionReference = str | tuple[str, str]
"""A v1 version needs its dataset; a v2 `cv_` does not."""

_COLUMNS = "old_dataset, old_version, dataset_id, new_version, support"


@dataclass(frozen=True)
class PinnedMapping:
    old_dataset: str
    old_version: str
    dataset_id: str
    new_version: str
    support: MappingSupport


def insert_pinned_mapping(tx: Transaction, mapping: PinnedMapping) -> bool:
    """Returns whether this call wrote it; an existing row stays."""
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
    row = tx.fetch_one(
        f"SELECT {_COLUMNS} FROM datasets.pinned_version_map "
        "WHERE old_dataset = %s AND old_version = %s",
        (old_dataset, old_version),
    )
    return None if row is None else PinnedMapping(**cast("dict[str, Any]", row))


def pinned_version_under(
    tx: Transaction, dataset_id: str, old_version: str
) -> PinnedMapping | None:
    """The mapping a `/v2` path naming `old_version` under `dataset_id` follows.

    `dataset_id` may be the old dataset or, after a move, the v2 one.
    """
    row = tx.fetch_one(
        f"SELECT {_COLUMNS} FROM datasets.pinned_version_map "
        "WHERE old_version = %s AND (old_dataset = %s OR dataset_id = %s) "
        "ORDER BY old_dataset = %s DESC, old_dataset LIMIT 1",
        (old_version, dataset_id, dataset_id, dataset_id),
    )
    return None if row is None else PinnedMapping(**cast("dict[str, Any]", row))


def pinned_versions_under(
    tx: Transaction, pairs: Collection[tuple[str, str]]
) -> dict[tuple[str, str], PinnedMapping]:
    if not pairs:
        return {}
    datasets, versions = zip(*sorted(set(pairs)), strict=True)
    rows = tx.fetch_all(
        "SELECT DISTINCT ON (asked.dataset, asked.version) asked.dataset AS asked_dataset, "
        f"{_COLUMNS} FROM unnest(%s::text[], %s::text[]) AS asked(dataset, version) "
        "JOIN datasets.pinned_version_map m ON m.old_version = asked.version "
        "AND (m.old_dataset = asked.dataset OR m.dataset_id = asked.dataset) "
        "ORDER BY asked.dataset, asked.version, m.old_dataset = asked.dataset DESC, m.old_dataset",
        (list(datasets), list(versions)),
    )
    return {
        (cast(str, fields.pop("asked_dataset")), cast(str, fields["old_version"])): PinnedMapping(
            **fields
        )
        for fields in (cast("dict[str, Any]", dict(row)) for row in rows)
    }


def equivalent_frame_versions(
    tx: Transaction, frames: Sequence[tuple[str, str]]
) -> dict[tuple[str, str], tuple[str, str]]:
    """Includes withdrawn versions."""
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
    subject_id: str
    content_version: str
    version_id: str


def pairs_of_versions(tx: Transaction, versions: Set[str]) -> set[tuple[str, str]]:
    rows = tx.fetch_all(
        "SELECT old_dataset, old_version FROM datasets.pinned_version_map "
        "WHERE new_version = ANY(%s)",
        (sorted(versions),),
    )
    return {(cast(str, row["old_dataset"]), cast(str, row["old_version"])) for row in rows}


def versions_of_pairs(tx: Transaction, pairs: Set[tuple[str, str]]) -> set[str]:
    rows = tx.fetch_all(
        f"SELECT m.new_version FROM datasets.pinned_version_map m JOIN {_PAIRS} "
        "ON m.old_dataset = n.dataset AND m.old_version = n.version",
        _columns(pairs),
    )
    return {cast(str, row["new_version"]) for row in rows}


def names_of(tx: Transaction, versions: Set[VersionReference]) -> set[VersionReference]:
    """`versions` with every other v1 pair that names one of them, under posted ids too."""
    v2 = sorted(each for each in versions if isinstance(each, str))
    bound = tx.fetch_all(
        "SELECT old_version, ARRAY[old_dataset, dataset_id] AS datasets "
        "FROM datasets.pinned_version_map WHERE new_version = ANY(%s)",
        (v2,),
    )
    pairs = {each for each in versions if not isinstance(each, str)}
    pairs |= {
        (dataset, cast(str, row["old_version"]))
        for row in bound
        for dataset in cast("list[str]", row["datasets"])
    }
    rows = tx.fetch_all(
        f"SELECT a.posted_spec_id, n.version FROM datasets.spec_alias a JOIN {_PAIRS} "
        "ON a.served_spec_id = n.dataset",
        _columns(pairs),
    )
    posted = {(cast(str, row["posted_spec_id"]), cast(str, row["version"])) for row in rows}
    return {*versions, *pairs, *posted}


def groupings_of(tx: Transaction, pairs: Set[tuple[str, str]]) -> set[tuple[str, str]]:
    rows = tx.fetch_all(
        f"SELECT r.subject_id, r.content_version FROM datasets.version_record r JOIN {_PAIRS} "
        "ON r.subject_id = n.dataset AND r.base_content_version = n.version",
        _columns(pairs),
    )
    return {(cast(str, row["subject_id"]), cast(str, row["content_version"])) for row in rows}


def is_recorded(tx: Transaction, pair: tuple[str, str]) -> bool:
    row = tx.fetch_one(
        "SELECT 1 AS known FROM datasets.version_record "
        "WHERE subject_id = %s AND content_version = %s "
        "UNION ALL SELECT 1 FROM datasets.version_revocation "
        "WHERE subject_id = %s AND content_version = %s LIMIT 1",
        (*pair, *pair),
    )
    return row is not None


_PAIRS = "unnest(%s::text[], %s::text[]) AS n(dataset, version)"


def _columns(pairs: Set[tuple[str, str]]) -> tuple[list[str], list[str]]:
    named = sorted(pairs)
    return [dataset for dataset, _ in named], [version for _, version in named]


def revoke_pinned_pairs(tx: Transaction, version_id: str, *, reason: str) -> list[PinnedPair]:
    """Revoke every v1 pair mapped to `version_id`, returning those newly revoked.

    Another dataset's record of the same old `cv_` stays.
    """
    rows = tx.fetch_all(
        "SELECT old_dataset, old_version FROM datasets.pinned_version_map WHERE new_version = %s",
        (version_id,),
    )
    pairs = [(cast(str, row["old_dataset"]), cast(str, row["old_version"])) for row in rows]
    new = revoke_pairs(tx, [(*pair, reason) for pair in pairs])
    return sorted(PinnedPair(*pair, version_id) for pair in new)


def revoke_pairs(tx: Transaction, pairs: Sequence[tuple[str, str, str]]) -> set[tuple[str, str]]:
    """Pairs with no record are skipped. Returns those newly revoked."""
    if not pairs:
        return set()
    datasets, versions, reasons = zip(*pairs, strict=True)
    rows = tx.fetch_all(
        "INSERT INTO datasets.version_revocation (subject_id, content_version, reason, "
        "revoked_at) SELECT DISTINCT ON (r.subject_id, r.content_version) "
        "r.subject_id, r.content_version, n.reason, now() "
        "FROM unnest(%s::text[], %s::text[], %s::text[]) AS n(dataset, version, reason) "
        "JOIN datasets.version_record r "
        "ON r.subject_id = n.dataset AND r.content_version = n.version "
        "ORDER BY r.subject_id, r.content_version, n.reason "
        "ON CONFLICT (subject_id, content_version) DO NOTHING "
        "RETURNING subject_id, content_version",
        (list(datasets), list(versions), list(reasons)),
    )
    return {(cast(str, row["subject_id"]), cast(str, row["content_version"])) for row in rows}


def withdrawn_references(
    tx: Transaction, references: Set[VersionReference], *, exclude_withdrawal: str | None = None
) -> set[VersionReference]:
    """The `references` that name a withdrawn version, posted ids included.

    `exclude_withdrawal` ignores that withdrawal and revocations caused solely by it, to classify a
    replacement.
    """
    versions = sorted(
        ref for ref in references if isinstance(ref, str) and ref != exclude_withdrawal
    )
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
            CROSS JOIN (SELECT %s::text AS excluded) AS replacement
            WHERE EXISTS (
                SELECT 1 FROM datasets.version_revocation x
                WHERE x.subject_id = h.id AND x.content_version = h.held_version
                AND (excluded IS NULL OR NOT COALESCE((
                    SELECT bool_and(c.root = excluded)
                    FROM datasets.takedown_cause c
                    WHERE c.closed = x.subject_id || '@' || x.content_version
                    AND c.set_at >= x.revoked_at
                ), false))
            ) OR EXISTS (
                SELECT 1 FROM datasets.pinned_version_map m
                JOIN datasets.withdrawal w ON w.version_id = m.new_version
                WHERE m.old_version = h.held_version
                AND (m.old_dataset = h.id OR m.dataset_id = h.id)
                AND w.version_id IS DISTINCT FROM excluded
            )
            """,
            (list(datasets), list(old_versions), exclude_withdrawal),
        )
        found.update((cast(str, row["dataset"]), cast(str, row["version"])) for row in rows)
    return found


def revoked_pairs(tx: Transaction, pairs: Set[tuple[str, str]]) -> set[tuple[str, str]]:
    if not pairs:
        return set()
    datasets, versions = zip(*sorted(pairs), strict=True)
    rows = tx.fetch_all(
        "SELECT x.subject_id, x.content_version FROM datasets.version_revocation x "
        "JOIN unnest(%s::text[], %s::text[]) AS n(dataset, version) "
        "ON x.subject_id = n.dataset AND x.content_version = n.version",
        (list(datasets), list(versions)),
    )
    return {(cast(str, row["subject_id"]), cast(str, row["content_version"])) for row in rows}


def revoked_unwithdrawn(tx: Transaction) -> list[PinnedPair]:
    """Revoked v1 pairs mapped to a v2 version with no withdrawal, which v2 still serves.

    A pair revoked before a build issued the version again is left out, as the operator named the
    version alone.
    """
    rows = tx.fetch_all(
        "SELECT r.subject_id, r.content_version, m.new_version FROM datasets.version_revocation r "
        "JOIN datasets.pinned_version_map m "
        "ON m.old_dataset = r.subject_id AND m.old_version = r.content_version "
        "WHERE NOT EXISTS (SELECT 1 FROM datasets.withdrawal w WHERE w.version_id = m.new_version) "
        "AND NOT EXISTS (SELECT 1 FROM datasets.withdrawal_ended e WHERE e.closed = m.new_version "
        "AND e.ended_at >= r.revoked_at) "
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
    "groupings_of",
    "insert_pinned_mapping",
    "is_recorded",
    "names_of",
    "pairs_of_versions",
    "pinned_version_under",
    "pinned_versions_under",
    "revoke_pairs",
    "revoke_pinned_pairs",
    "revoked_pairs",
    "revoked_unwithdrawn",
    "versions_of_pairs",
]
