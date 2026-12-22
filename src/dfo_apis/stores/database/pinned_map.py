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

from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple, cast

from dfo_frame_grammar import mint_content_version

from dfo_apis.stores.database import dataset_blocks
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.v2_versions import MappingSupport
from dfo_apis.stores.database.version_id import base_version_id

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


def revoke_api_versions(
    tx: Transaction, reasons: Mapping[str, str], *, found: Mapping[str, ApiVersions]
) -> list[PinnedPair]:
    """Write the v1 revocation of every pair of `found` (`api_versions`), with the reason
    `reasons` gives for the v2 version it belongs to, and return the pairs this call revoked. A pair
    revoked before keeps its row."""
    pairs = sorted(
        PinnedPair(dataset, version, withdrawn)
        for withdrawn, versions in found.items()
        for dataset, version in versions.pairs
    )
    new = revoke_pairs(tx, [(*pair[:2], reasons[pair.version_id]) for pair in pairs])
    return [pair for pair in pairs if pair[:2] in new]


def revoke_pairs(tx: Transaction, pairs: Sequence[tuple[str, str, str]]) -> set[tuple[str, str]]:
    """Write the v1 revocation of each (dataset, version, reason) of `pairs` that has a record,
    and return the pairs this call revoked. A pair revoked before keeps its row."""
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


type Unjudged = Literal["digest", "base", "version"]
"""Why a v1 record was not compared with the rows withdrawn. `digest`: it has no digest of its rows,
and its id, which an older rule can have minted, does not settle it. `base`: the version it groups
or cuts has none, or no record. `version`: the digest of the rows withdrawn is not known."""


@dataclass(frozen=True)
class ApiVersions:
    """The v1 `pairs` that hold the rows of one v2 version in the same dataset, and each stored
    version that groups or cuts one, at any depth. `ids` are the dataset's ids, under any of which
    stored content can name them. `mapped` are those of the pairs that the map maps to the version,
    with what groups or cuts one. `unjudged` are the other records of the dataset that could not be
    compared with the version, each with why (`Unjudged`). `v2_versions` are the ids a v2 build of
    its rows gets, one under each id of the dataset (`_v2_versions`), the version's own among them.
    It is empty for a derived version and when the digest of the rows is not known."""

    ids: Set[str]
    pairs: Set[tuple[str, str]]
    mapped: Set[tuple[str, str]]
    unjudged: Mapping[tuple[str, str], Unjudged]
    v2_versions: Sequence[str]

    def references(self, pairs: Set[tuple[str, str]]) -> set[VersionReference]:
        """The forms stored content names `pairs` by, one under each id of the dataset."""
        return _under_each_id(self.ids, pairs)


@dataclass(frozen=True)
class ApiFamily:
    """What a takedown of one v1 version reaches (`api_family`). `root` is the pair named, or the
    one it groups or cuts, and `rows_sha256` the digest of its rows, `None` for a record made
    before records had one. `bases` are the pairs of the dataset with those rows, and `pairs`
    these and each stored version that groups or cuts one, at any depth. `ids` are the dataset's
    ids. `standing` are the v2 versions of the dataset with equal rows, or that the map maps a pair
    to, that are not withdrawn. `unjudged` is `ApiVersions.unjudged`."""

    root: tuple[str, str]
    rows_sha256: str | None
    ids: Set[str]
    bases: Set[tuple[str, str]]
    pairs: Set[tuple[str, str]]
    standing: Sequence[str]
    unjudged: Mapping[tuple[str, str], Unjudged]

    @property
    def references(self) -> set[VersionReference]:
        """The forms stored content names the pairs by, one under each id of the dataset."""
        return _under_each_id(self.ids, self.pairs)

    @property
    def v2_versions(self) -> list[str]:
        """The ids a v2 build of the rows gets (`_v2_versions`)."""
        return _v2_versions(self.ids, self.rows_sha256)


def _v2_versions(ids: Set[str], rows_sha256: str | None) -> list[str]:
    """The id a v2 build of the rows gets under each of the dataset's `ids`. Empty when the digest
    of the rows is not known."""
    if rows_sha256 is None:
        return []
    return sorted(base_version_id(dataset_id=each, rows_sha256=rows_sha256) for each in ids)


def _under_each_id(ids: Set[str], pairs: Set[tuple[str, str]]) -> set[VersionReference]:
    return {(each, version) for each in ids for _, version in pairs}


type _Records = Mapping[str, Sequence[Mapping[str, object]]]


def _records(tx: Transaction, dataset_ids: Set[str]) -> _Records:
    """The v1 version records of each of `dataset_ids` that has one."""
    records: dict[str, list[Mapping[str, object]]] = {}
    for row in tx.fetch_all(
        "SELECT subject_id, content_version, frame_sha256, base_content_version "
        "FROM datasets.version_record WHERE subject_id = ANY(%s)",
        (sorted(dataset_ids),),
    ):
        records.setdefault(cast(str, row["subject_id"]), []).append(row)
    return records


def _with_cuts(stored: Sequence[Mapping[str, object]], held: Set[str]) -> set[str]:
    """The versions `held` of one dataset and each of its `stored` records that groups or cuts
    one, at any depth."""
    found = set(held)
    while cuts := {
        cast(str, row["content_version"])
        for row in stored
        if row["base_content_version"] in found and row["content_version"] not in found
    }:
        found |= cuts
    return found


def _unjudged(
    records: _Records, pairs: Set[tuple[str, str]], *, rows_known: bool
) -> dict[tuple[str, str], Unjudged]:
    """The `records` outside `pairs` that were not compared with the rows withdrawn, whose digest
    is `rows_known` or not."""
    found: dict[tuple[str, str], Unjudged] = {}
    for dataset, stored in records.items():
        by_version = {cast(str, row["content_version"]): row for row in stored}
        for version, row in by_version.items():
            if (dataset, version) in pairs:
                continue
            top: Mapping[str, object] | None = row
            while top is not None and top["base_content_version"] is not None:
                top = by_version.get(cast(str, top["base_content_version"]))
            if not rows_known:
                found[dataset, version] = "version"
            elif top is None or top["frame_sha256"] is None:
                found[dataset, version] = "digest" if top is row else "base"
    return found


def versions_unsearched(tx: Transaction, found: Mapping[str, ApiVersions]) -> dict[str, str]:
    """What a takedown of the v2 versions of `found` could not compare with the rows it withdraws:
    each v1 record still served, as `DATASET@VERSION`, with why (`Unjudged`), and each v2 version
    whose dataset no row names (`dataset`), so that no record was looked for. It is empty when
    every record was compared."""
    missed: dict[str, str] = {version: "dataset" for version, api in found.items() if not api.ids}
    taken = set().union(*(api.pairs for api in found.values()))
    unjudged = {pair: why for api in found.values() for pair, why in api.unjudged.items()}
    return missed | standing_unjudged(tx, unjudged, taken=taken)


def standing_unjudged(
    tx: Transaction,
    unjudged: Mapping[tuple[str, str], Unjudged],
    *,
    taken: Set[tuple[str, str]] = frozenset(),
) -> dict[str, str]:
    """Those of `unjudged` that are not revoked and not `taken`, by `DATASET@VERSION`."""
    left = unjudged.keys() - taken
    left -= revoked_pairs(tx, left)
    return {"@".join(pair): unjudged[pair] for pair in sorted(left)}


def api_versions(tx: Transaction, version_ids: Sequence[str]) -> dict[str, ApiVersions]:
    """The `ApiVersions` of each of the v2 `version_ids`. A v1 record holds the rows of a v2 version
    when the map maps it to that version, when its frame digest is the version's, or, as for a
    record made before records had a digest, when its id is the one v1 mints from those rows. For a
    version whose row is gone, the record's digest has to make that version's id
    (`version_id.base_version_id`), which finds every version of a dataset that is not derived. A
    version of another dataset with equal rows is not among them."""
    named = list(version_ids)
    datasets: dict[str, set[str]] = {version: set() for version in named}
    rows_of: dict[str, str] = {}
    mapped: dict[str, set[tuple[str, str]]] = {version: set() for version in named}
    if not named:
        return {}
    for row in tx.fetch_all(
        "SELECT id AS version, dataset_id, facts ->> 'rows_sha256' AS rows "
        "FROM datasets.v2_version WHERE id = ANY(%s) "
        "UNION SELECT version_id, dataset_id, NULL FROM datasets.dataset_block "
        "WHERE version_id = ANY(%s)",
        (named, named),
    ):
        version = cast(str, row["version"])
        datasets[version].add(cast(str, row["dataset_id"]))
        if row["rows"] is not None:
            rows_of[version] = cast(str, row["rows"])
    for row in tx.fetch_all(
        "SELECT new_version, old_dataset, old_version, dataset_id "
        "FROM datasets.pinned_version_map WHERE new_version = ANY(%s)",
        (named,),
    ):
        version, old = cast(str, row["new_version"]), cast(str, row["old_dataset"])
        datasets[version] |= {old, cast(str, row["dataset_id"])}
        mapped[version].add((old, cast(str, row["old_version"])))
    ids_of = dataset_blocks.ids_of(tx, set().union(*datasets.values()))
    ids = {version: set().union(*(ids_of[each] for each in datasets[version])) for version in named}
    records = _records(tx, set().union(*ids.values()))

    def holds(row: Mapping[str, object], version: str) -> bool:
        frame, rows = cast("str | None", row["frame_sha256"]), rows_of.get(version)
        if rows is not None:
            minted = mint_content_version(frame_sha256=rows)
            return frame == rows or row["content_version"] == minted
        return frame is not None and any(
            base_version_id(dataset_id=each, rows_sha256=frame) == version for each in ids[version]
        )

    found: dict[str, ApiVersions] = {}
    for version in named:
        pairs, from_map = set(mapped[version]), set(mapped[version])
        for dataset in ids[version]:
            stored = records.get(dataset, [])
            held = {cast(str, row["content_version"]) for row in stored if holds(row, version)}
            old_ids = {old for each, old in mapped[version] if each == dataset}
            pairs |= {(dataset, each) for each in _with_cuts(stored, held | old_ids)}
            from_map |= {(dataset, each) for each in _with_cuts(stored, old_ids)}
        own = {dataset: records[dataset] for dataset in ids[version] if dataset in records}
        rows = rows_of.get(version) or next(
            (
                cast(str, row["frame_sha256"])
                for stored in own.values()
                for row in stored
                if row["frame_sha256"] is not None and holds(row, version)
            ),
            None,
        )
        built = _v2_versions(ids[version], rows)
        found[version] = ApiVersions(
            ids=ids[version],
            pairs=pairs,
            mapped=from_map,
            unjudged=_unjudged(own, pairs, rows_known=rows is not None),
            v2_versions=built if version in built else [],
        )
    return found


def under_other_ids(
    tx: Transaction, found: Mapping[str, ApiVersions]
) -> tuple[list[str], list[str]]:
    """The versions v2 makes of the rows of `found` under another id of the dataset: the ids that
    no version has, and the versions that stand. One that stands has files, and versions derived
    from it, so it needs a takedown of its own."""
    named = {version for api in found.values() for version in api.v2_versions} - found.keys()
    if not named:
        return [], []
    rows = tx.fetch_all(
        "SELECT v.id, EXISTS (SELECT 1 FROM datasets.withdrawal w WHERE w.version_id = v.id) "
        "AS withdrawn FROM datasets.v2_version v WHERE v.id = ANY(%s)",
        (sorted(named),),
    )
    withdrawn = {cast(str, row["id"]): row["withdrawn"] for row in rows}
    standing = sorted(version for version, gone in withdrawn.items() if not gone)
    return sorted(named - withdrawn.keys()), standing


def api_family(tx: Transaction, dataset_id: str, version: str) -> ApiFamily | None:
    """What a takedown of the v1 `version` of `dataset_id`, named by any of the dataset's ids,
    reaches, or `None` when none of them has a record of it. A record has the rows of another of
    its dataset when its frame digest or its id is the other's, since v1 mints the id from the
    rows."""
    ids = dataset_blocks.ids_of(tx, [dataset_id])[dataset_id]
    records = _records(tx, ids)
    stored = {
        (dataset, cast(str, row["content_version"])): row
        for dataset, rows in records.items()
        for row in rows
    }
    named = [pair for pair in stored if pair[1] == version]
    if not named:
        return None
    root = min(named, key=lambda pair: (pair[0] != dataset_id, pair))
    while (base := stored[root]["base_content_version"]) is not None:
        if (root[0], base) not in stored:
            break
        root = (root[0], cast(str, base))
    rows = cast("str | None", stored[root]["frame_sha256"])
    bases = {
        pair
        for pair, row in stored.items()
        if pair[1] == root[1] or (rows is not None and row["frame_sha256"] == rows)
    }
    pairs = {
        (dataset, each)
        for dataset in records
        for each in _with_cuts(records[dataset], {old for owner, old in bases if owner == dataset})
    }
    old_datasets, old_versions = zip(*sorted(bases), strict=True)
    equal = tx.fetch_all(
        "WITH mapped AS (SELECT m.new_version FROM datasets.pinned_version_map m "
        "JOIN unnest(%s::text[], %s::text[]) AS n(dataset, version) "
        "ON m.old_dataset = n.dataset AND m.old_version = n.version) "
        "SELECT v.id, v.facts ->> 'rows_sha256' AS rows, "
        "v.id IN (SELECT new_version FROM mapped) AS mapped FROM datasets.v2_version v "
        "WHERE (v.dataset_id = ANY(%s) OR v.id IN (SELECT new_version FROM mapped)) "
        "AND NOT EXISTS (SELECT 1 FROM datasets.withdrawal w WHERE w.version_id = v.id)",
        (list(old_datasets), list(old_versions), sorted(ids)),
    )
    return ApiFamily(
        root=root,
        rows_sha256=rows,
        ids=ids,
        bases=bases,
        pairs=pairs,
        standing=sorted(
            cast(str, row["id"])
            for row in equal
            if row["mapped"]
            or (
                row["rows"] is not None
                and mint_content_version(frame_sha256=cast(str, row["rows"])) == root[1]
            )
        ),
        unjudged=_unjudged(records, pairs, rows_known=rows is not None),
    )


def legacy_content_versions(tx: Transaction, version_ids: Sequence[str]) -> list[str]:
    """The website cache tags of the v1 versions that hold the rows of the v2 `version_ids`
    (`api_versions`)."""
    found = api_versions(tx, version_ids)
    return sorted({version for each in found.values() for _, version in each.pairs})


def version_references(tx: Transaction, version_ids: Sequence[str]) -> set[VersionReference]:
    """Every reference that names one of the v2 `version_ids`: the `cv_` itself, and each v1 pair
    that holds its rows (`api_versions`), under every id of its dataset."""
    return set().union(*references_by_version(tx, version_ids).values())


def references_by_version(
    tx: Transaction, version_ids: Sequence[str]
) -> dict[str, set[VersionReference]]:
    """The references of each of the v2 `version_ids`, as `version_references` reads them."""
    return {
        version: {version, *api.references(api.pairs)}
        for version, api in api_versions(tx, version_ids).items()
    }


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


def revoked_pairs(tx: Transaction, pairs: Set[tuple[str, str]]) -> set[tuple[str, str]]:
    """Those of the v1 `pairs` that have a revocation of their own."""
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
    "ApiFamily",
    "ApiVersions",
    "PinnedMapping",
    "PinnedPair",
    "api_family",
    "api_versions",
    "get_pinned_mapping",
    "insert_pinned_mapping",
    "legacy_content_versions",
    "pinned_version_under",
    "revoke_api_versions",
    "revoke_pairs",
    "revoke_pinned_pairs",
    "revoked_pairs",
    "revoked_unwithdrawn",
    "standing_unjudged",
    "versions_unsearched",
]
