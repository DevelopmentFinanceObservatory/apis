"""The stored versions that may hold the same data as a version taken down.

A takedown withdraws one version and those derived from it. `find_same_data` reads which other
versions, neither withdrawn nor revoked, may hold the same values:

- every other version of the same dataset, under its v2 id or a v1 id mapped to it
- every version of any dataset whose recorded rows digest equals one of the versions taken
  down: `rows_sha256` in a v2 version's facts, `frame_sha256` on a v1 version record
- every version derived from one of those

It compares what is recorded and reads no file. A version with no recorded digest is found by
its dataset alone.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass, field
from typing import Literal, cast

from dfo_apis.stores.database import pinned_map
from dfo_apis.stores.database.pinned_map import VersionReference
from dfo_apis.stores.database.store import Transaction

type Why = Literal["same_dataset", "equal_rows", "derived", "named_by_share"]


@dataclass(frozen=True)
class OtherVersion:
    """A version that may hold the same data, and `why`. `same_rows` is whether its rows digest
    equals one of the versions taken down, `None` where a digest is missing. A version
    `named_by_share` has no stored row: a share's payload or slot names it beside the dataset.
    `references` are the forms stored content names it by."""

    version: str
    dataset: str
    why: Why
    same_rows: bool | None = None
    references: Set[VersionReference] = field(default_factory=frozenset)


@dataclass(frozen=True)
class SameData:
    """`others`, newest first within v2 and then within v1. `datasets` are the ids, v2 and v1, of
    the datasets searched. `taken` are the references of the versions taken down. `unsearched`
    are those of them with no record of their dataset, and `without_digest` those with no rows
    digest, for which equal rows under another dataset cannot be found."""

    others: list[OtherVersion]
    datasets: Set[str]
    taken: Set[VersionReference]
    unsearched: list[str]
    without_digest: list[str]


def find_same_data(tx: Transaction, versions: Sequence[str]) -> SameData:
    """The versions that may hold the data of the v2 `versions`, by the module docstring."""
    taken = list(versions)
    of_version = {
        cast(str, row["id"]): (cast(str, row["dataset_id"]), cast("str | None", row["rows"]))
        for row in tx.fetch_all(
            "SELECT id, dataset_id, facts ->> 'rows_sha256' AS rows FROM datasets.v2_version "
            "WHERE id = ANY(%s)",
            (taken,),
        )
    }
    digests = {rows for _, rows in of_version.values() if rows}
    v2_datasets = {dataset for dataset, _ in of_version.values()}
    # The map keeps the dataset of a mapped version whose row is gone.
    mapped = tx.fetch_all(
        "SELECT DISTINCT new_version, dataset_id FROM datasets.pinned_version_map "
        "WHERE new_version = ANY(%s)",
        (taken,),
    )
    v2_datasets |= {cast(str, row["dataset_id"]) for row in mapped}
    placed = of_version.keys() | {cast(str, row["new_version"]) for row in mapped}
    without_digest = [each for each in taken if not of_version.get(each, ("", None))[1]]

    def same_rows(rows: str | None) -> bool | None:
        if rows in digests:
            return True
        return None if rows is None or without_digest else False

    v1_datasets = _v1_datasets(tx, v2_datasets)
    stored = tx.fetch_all(
        "SELECT v.id, v.dataset_id, v.facts ->> 'rows_sha256' AS rows FROM datasets.v2_version v "
        "WHERE (v.dataset_id = ANY(%s) OR v.facts ->> 'rows_sha256' = ANY(%s)) "
        "AND v.id <> ALL(%s) "
        "AND NOT EXISTS (SELECT 1 FROM datasets.withdrawal w WHERE w.version_id = v.id) "
        "ORDER BY v.built_at DESC, v.id",
        (list(v2_datasets), list(digests), taken),
    )
    seeds = [cast(str, row["id"]) for row in stored]
    derived = _derived_from(tx, seeds, excluded=[*taken, *seeds])
    references = pinned_map.references_by_version(
        tx, [*taken, *seeds, *(cast(str, row["id"]) for row in derived)]
    )
    others = [
        OtherVersion(
            version=(version := cast(str, row["id"])),
            dataset=(dataset := cast(str, row["dataset_id"])),
            why="derived"
            if index >= len(stored)
            else "same_dataset"
            if dataset in v2_datasets
            else "equal_rows",
            same_rows=same_rows(cast("str | None", row["rows"])),
            references=references[version],
        )
        for index, row in enumerate([*stored, *derived])
    ]
    known = set().union(*references.values())
    records = _v1_versions(tx, v1_datasets, digests)
    pairs = {(dataset, version) for dataset, version, _ in records}
    refused = pinned_map.withdrawn_references(tx, pairs)
    posted = _posted_ids(tx, {dataset for dataset, _ in pairs})
    others += [
        OtherVersion(
            version=version,
            dataset=dataset,
            why="same_dataset" if dataset in v1_datasets else "equal_rows",
            same_rows=same_rows(rows),
            references={(each, version) for each in (dataset, *posted.get(dataset, ()))},
        )
        for dataset, version, rows in records
        if (dataset, version) not in known | refused
    ]
    return SameData(
        others=others,
        datasets=v2_datasets | v1_datasets,
        taken=set().union(*(references[version] for version in taken)),
        unsearched=[each for each in taken if each not in placed],
        without_digest=without_digest,
    )


def _v1_datasets(tx: Transaction, datasets: Set[str]) -> set[str]:
    """The v1 ids mapped to the v2 `datasets`, and every id posted for one of them."""
    rows = tx.fetch_all(
        """
        WITH old AS (
            SELECT old_id AS id FROM datasets.id_map WHERE kind = 'spec_v1' AND new_id = ANY(%s)
            UNION SELECT old_dataset FROM datasets.pinned_version_map WHERE dataset_id = ANY(%s)
        )
        SELECT id FROM old
        UNION SELECT a.posted_spec_id FROM old JOIN datasets.spec_alias a
            ON a.served_spec_id = old.id
        """,
        (list(datasets), list(datasets)),
    )
    return {cast(str, row["id"]) for row in rows}


def _derived_from(
    tx: Transaction, versions: Sequence[str], *, excluded: Sequence[str]
) -> list[Mapping[str, object]]:
    """The rows of the versions derived from `versions` at any depth that are not withdrawn."""
    return tx.fetch_all(
        """
        WITH RECURSIVE edge AS MATERIALIZED (
            SELECT v.id, i.value AS input
            FROM datasets.v2_version v CROSS JOIN LATERAL jsonb_each_text(v.inputs) i
        ), closure(id) AS (
            SELECT unnest(%s::text[])
            UNION SELECT edge.id FROM closure JOIN edge ON edge.input = closure.id
        )
        SELECT v.id, v.dataset_id, v.facts ->> 'rows_sha256' AS rows
        FROM closure JOIN datasets.v2_version v ON v.id = closure.id
        WHERE v.id <> ALL(%s)
            AND NOT EXISTS (SELECT 1 FROM datasets.withdrawal w WHERE w.version_id = v.id)
        ORDER BY v.built_at DESC, v.id
        """,
        (list(versions), list(excluded)),
    )


def _v1_versions(
    tx: Transaction, datasets: Set[str], digests: Set[str]
) -> list[tuple[str, str, str | None]]:
    """The dataset, version and frame digest of each v1 version record of `datasets` or with a
    frame digest in `digests`, newest first."""
    rows = tx.fetch_all(
        "SELECT subject_id, content_version, frame_sha256 FROM datasets.version_record "
        "WHERE subject_id = ANY(%s) OR frame_sha256 = ANY(%s) "
        "ORDER BY recorded_at DESC, subject_id, content_version",
        (list(datasets), list(digests)),
    )
    return [
        (
            cast(str, row["subject_id"]),
            cast(str, row["content_version"]),
            cast("str | None", row["frame_sha256"]),
        )
        for row in rows
    ]


def _posted_ids(tx: Transaction, datasets: Set[str]) -> dict[str, set[str]]:
    rows = tx.fetch_all(
        "SELECT posted_spec_id, served_spec_id FROM datasets.spec_alias "
        "WHERE served_spec_id = ANY(%s)",
        (list(datasets),),
    )
    posted: dict[str, set[str]] = {}
    for row in rows:
        posted.setdefault(cast(str, row["served_spec_id"]), set()).add(
            cast(str, row["posted_spec_id"])
        )
    return posted


__all__ = ["OtherVersion", "SameData", "find_same_data"]
