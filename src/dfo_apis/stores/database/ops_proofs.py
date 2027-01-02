"""Proofs that a legacy derived recipe computes a v2 dataset, and the `ops` id mappings on them.

A row is keyed by normal form, which recipes share, and keeps the first proof. A mapping is written
only through `insert_proven_mapping`, from a proof row. Every function runs inside a caller's
`Transaction`.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence, Set
from dataclasses import dataclass
from typing import Any, Literal, cast

from dfo_apis.stores.database.pinned_map import VersionReference, withdrawn_references
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.v2_versions import delete_held_id, lock_old_id

_COLUMNS = "normal_form_hash, dataset_id, release, out_digest, input_versions"


@dataclass(frozen=True)
class OpsProof:
    """The recipes of normal form `normal_form_hash`, run over `input_versions` under graph
    `release`, gave `out_digest`.
    """

    normal_form_hash: str
    dataset_id: str
    release: str
    out_digest: str
    input_versions: Mapping[str, str]


@dataclass(frozen=True)
class StoredRecipe:
    subject_id: str
    content_version: str
    normal_form_hash: str
    body: Mapping[str, Any]


def insert_proof(tx: Transaction, proof: OpsProof) -> bool:
    """Returns whether this call wrote it; an existing proof stays."""
    row = tx.fetch_one(
        f"INSERT INTO datasets.ops_proof ({_COLUMNS}) VALUES (%s, %s, %s, %s, %s) "
        "ON CONFLICT (normal_form_hash) DO NOTHING RETURNING normal_form_hash",
        (
            proof.normal_form_hash,
            proof.dataset_id,
            proof.release,
            proof.out_digest,
            dict(proof.input_versions),
        ),
    )
    return row is not None


def get_proof(tx: Transaction, normal_form_hash: str) -> OpsProof | None:
    row = tx.fetch_one(
        f"SELECT {_COLUMNS} FROM datasets.ops_proof WHERE normal_form_hash = %s",
        (normal_form_hash,),
    )
    return None if row is None else OpsProof(**cast("dict[str, Any]", row))


def recipes_of(
    tx: Transaction, subject_ids: Sequence[str], *, lock: bool = False
) -> list[StoredRecipe]:
    """`lock` takes `FOR SHARE`, so no recipe rewrite commits between the read and a write resting
    on it.
    """
    rows = tx.fetch_all(
        "SELECT subject_id, content_version, normal_form_hash, recipe AS body "
        "FROM datasets.frame_recipe WHERE subject_id = ANY(%s) "
        "ORDER BY subject_id, content_version" + (" FOR SHARE" if lock else ""),
        (list(subject_ids),),
    )
    return [StoredRecipe(**cast("dict[str, Any]", row)) for row in rows]


def trace_frames(
    tx: Transaction, frames: Set[tuple[str, str]], versions: Set[VersionReference]
) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    """The frames computed from any of `versions`, and those whose inputs the store cannot name.

    A sum or cut also counts as the version it was made from, which can have the withdrawn rows.
    """
    inputs = _read_inputs(tx, frames)
    computed = {
        frame
        for frame, read in inputs.items()
        if any(
            (dataset, version) in versions or version in versions
            for dataset, base, named in read
            for version in (base, named)
        )
    }
    read = {
        frame: {frame, *((dataset, base) for dataset, base, _ in found)}
        for frame, found in inputs.items()
    }
    analyses = {pair for pairs in read.values() for pair in pairs if pair[1].startswith("ocv_")}
    unnamed = frames_without_inputs(tx, analyses)
    return computed, {frame for frame, pairs in read.items() if pairs & unnamed} - computed


def recipe_roots_of(
    tx: Transaction, frames: Set[tuple[str, str]]
) -> dict[tuple[str, str], set[tuple[str, str]]]:
    """For each analysis frame, every version it was computed from, at any depth.

    A record names an input by version alone, which datasets with equal rows share, so any doubt
    gives every dataset with that version. A sum or cut gives its source version in its place.
    """
    return {
        frame: {(dataset, base) for dataset, base, _ in read}
        for frame, read in _read_inputs(tx, frames).items()
    }


def _read_inputs(
    tx: Transaction, frames: Set[tuple[str, str]]
) -> dict[tuple[str, str], set[tuple[str, str, str]]]:
    roots: dict[tuple[str, str], set[tuple[str, str, str]]] = {frame: set() for frame in frames}
    if not frames:
        return roots
    datasets, versions = zip(*sorted(frames), strict=True)
    rows = tx.fetch_all(
        """
        WITH RECURSIVE root(frame_dataset, frame_version, dataset, version, named) AS (
            SELECT dataset, version, dataset, version, version
            FROM unnest(%s::text[], %s::text[]) AS frame(dataset, version)
            UNION
            SELECT frame_dataset, frame_version, read.dataset, read.version, read.named
            FROM root CROSS JOIN LATERAL (
                SELECT source.dataset, coalesce(held.base_content_version, source.version),
                    source.version
                FROM datasets.frame_recipe r
                CROSS JOIN LATERAL jsonb_path_query(r.recipe, '$.roots[*]') AS item
                CROSS JOIN LATERAL (
                    SELECT item -> 'dataset' ->> 'spec_id', item -> 'dataset' ->> 'content_version'
                ) AS source(dataset, version)
                LEFT JOIN LATERAL (
                    SELECT v.base_content_version FROM (
                        SELECT source.dataset
                        UNION SELECT a.served_spec_id FROM datasets.spec_alias a
                        WHERE a.posted_spec_id = source.dataset
                    ) AS subject(id)
                    JOIN datasets.version_record v
                        ON v.subject_id = subject.id AND v.content_version = source.version
                ) AS held ON true
                WHERE r.subject_id = root.dataset AND r.content_version = root.version
                UNION ALL
                SELECT coalesce(held.subject_id, ''),
                    coalesce(held.base_content_version, input.version), input.version
                FROM datasets.version_record v
                CROSS JOIN LATERAL
                    jsonb_array_elements_text(v.input_content_versions) AS input(version)
                LEFT JOIN datasets.version_record held ON held.content_version = input.version
                WHERE v.subject_id = root.dataset AND v.content_version = root.version
                AND NOT EXISTS (
                    SELECT 1 FROM datasets.frame_recipe r
                    WHERE r.subject_id = root.dataset AND r.content_version = root.version
                    AND EXISTS (
                        SELECT 1 FROM jsonb_path_query(r.recipe, '$.roots[*]') AS named
                        WHERE named -> 'dataset' ->> 'content_version' = input.version
                    )
                    AND NOT EXISTS (
                        SELECT 1 FROM jsonb_path_query(r.recipe, '$.roots[*]') AS named
                        WHERE named -> 'dataset' ->> 'spec_id' IS NULL
                        OR named -> 'dataset' ->> 'content_version' IS NULL
                        OR (
                            named -> 'dataset' ->> 'content_version' = input.version
                            AND NOT EXISTS (
                                SELECT 1 FROM datasets.version_record own
                                WHERE own.content_version = input.version
                                AND (
                                    own.subject_id = named -> 'dataset' ->> 'spec_id'
                                    OR own.subject_id IN (
                                        SELECT a.served_spec_id FROM datasets.spec_alias a
                                        WHERE a.posted_spec_id = named -> 'dataset' ->> 'spec_id'
                                    )
                                )
                            )
                        )
                    )
                )
            ) AS read(dataset, version, named)
        )
        SELECT * FROM root WHERE dataset IS NOT NULL AND version IS NOT NULL
        """,
        (
            list(datasets),
            list(versions),
        ),
    )
    for row in rows:
        frame = (cast(str, row["frame_dataset"]), cast(str, row["frame_version"]))
        root = (cast(str, row["dataset"]), cast(str, row["version"]))
        if root != frame:
            roots[frame].add((*root, cast(str, row["named"])))
    return roots


_NAMED_BY_RECIPE = """EXISTS (
    SELECT 1 FROM datasets.frame_recipe r
    WHERE r.subject_id = frame.dataset AND r.content_version = frame.version
    AND jsonb_path_exists(r.recipe, '$.roots[*]')
    AND NOT EXISTS (
        SELECT 1 FROM jsonb_path_query(r.recipe, '$.roots[*]') AS named
        WHERE named -> 'dataset' ->> 'spec_id' IS NULL
        OR named -> 'dataset' ->> 'content_version' IS NULL
    )
)"""


def _frames_without_recipe(tx: Transaction, frames: Set[tuple[str, str]]) -> set[tuple[str, str]]:
    rows = tx.fetch_all(
        "SELECT dataset, version FROM unnest(%s::text[], %s::text[]) AS frame(dataset, version) "
        f"WHERE NOT {_NAMED_BY_RECIPE}",
        ([dataset for dataset, _ in frames], [version for _, version in frames]),
    )
    return {(cast(str, row["dataset"]), cast(str, row["version"])) for row in rows}


def frames_without_inputs(tx: Transaction, frames: Set[tuple[str, str]]) -> set[tuple[str, str]]:
    """Frames whose inputs the store cannot name in full."""
    if not frames:
        return set()
    datasets, versions = zip(*sorted(frames), strict=True)
    rows = tx.fetch_all(
        f"""
        SELECT dataset, version FROM unnest(%s::text[], %s::text[]) AS frame(dataset, version)
        WHERE NOT EXISTS (
            SELECT 1 FROM datasets.version_record v
            WHERE v.subject_id = frame.dataset AND v.content_version = frame.version
            AND jsonb_array_length(v.input_content_versions) > 0
        ) AND NOT {_NAMED_BY_RECIPE}
        """,
        (list(datasets), list(versions)),
    )
    return {(cast(str, row["dataset"]), cast(str, row["version"])) for row in rows}


@dataclass(frozen=True)
class ComputedFrom:
    """`versions` are not all of them unless `in_full`."""

    versions: Sequence[str]
    in_full: bool


def name_inputs(
    tx: Transaction, frames: Set[tuple[str, str]]
) -> dict[tuple[str, str], ComputedFrom]:
    """What each frame was computed from, with the inputs of v2 versions among them.

    `in_full` needs a recipe naming every root: a version record alone can leave an input out.
    """
    roots = recipe_roots_of(tx, frames)
    analyses = {pair for found in roots.values() for pair in found if pair[1].startswith("ocv_")}
    unnamed = _frames_without_recipe(tx, frames | analyses)
    ids = sorted({version for found in roots.values() for _, version in found})
    made_from: dict[str, set[str]] = {}
    unrecorded: set[str] = set()
    for row in tx.fetch_all(
        "WITH RECURSIVE under(root, id) AS ("
        "SELECT id, id FROM datasets.v2_version WHERE id = ANY(%s) "
        "UNION SELECT version_id, version_id FROM datasets.withdrawal WHERE version_id = ANY(%s) "
        "UNION SELECT under.root, i.value FROM under "
        "JOIN datasets.v2_version v ON v.id = under.id "
        "CROSS JOIN LATERAL jsonb_each_text(v.inputs) i) "
        "SELECT under.root, under.id, v.id IS NOT NULL AS recorded "
        "FROM under LEFT JOIN datasets.v2_version v ON v.id = under.id",
        (ids, ids),
    ):
        root = cast(str, row["root"])
        made_from.setdefault(root, set()).add(cast(str, row["id"]))
        if not row["recorded"]:
            unrecorded.add(root)
    named: dict[tuple[str, str], ComputedFrom] = {}
    for frame, found in roots.items():
        versions: set[str] = set()
        for dataset, version in found - analyses:
            versions |= made_from.get(version, {f"{dataset}@{version}" if dataset else version})
        named[frame] = ComputedFrom(
            sorted(versions),
            in_full=not unnamed & {frame, *found}
            and unrecorded.isdisjoint(version for _, version in found),
        )
    return named


def is_recorded(tx: Transaction, frame: tuple[str, str]) -> bool:
    return bool(
        tx.fetch_all(
            "SELECT 1 FROM datasets.version_record "
            "WHERE subject_id = %s AND content_version = %s "
            "UNION ALL SELECT 1 FROM datasets.frame_recipe "
            "WHERE subject_id = %s AND content_version = %s LIMIT 1",
            (*frame, *frame),
        )
    )


def withdrawn_frame(
    tx: Transaction, frames: Sequence[tuple[str, str]]
) -> tuple[tuple[str, str], Literal["revoked", "unknown"]] | None:
    """The first frame that may not be shown: `revoked`, or `unknown` inputs. Revoked comes first."""
    inputs = recipe_roots_of(tx, {frame for frame in frames if frame[1].startswith("ocv_")})
    drawn = {frame: {frame} | inputs.get(frame, set()) for frame in frames}
    return refused_inputs(tx, drawn)


def refused_inputs(
    tx: Transaction, drawn: Mapping[tuple[str, str], set[tuple[str, str]]]
) -> tuple[tuple[str, str], Literal["revoked", "unknown"]] | None:
    references: dict[tuple[str, str], set[VersionReference]] = {
        frame: {*pairs, *(version for _, version in pairs)} for frame, pairs in drawn.items()
    }
    if withdrawn := withdrawn_references(tx, set().union(*references.values())):
        return next(frame for frame, named in references.items() if named & withdrawn), "revoked"
    analyses = {pair for pairs in drawn.values() for pair in pairs if pair[1].startswith("ocv_")}
    if unnamed := frames_without_inputs(tx, analyses):
        return next(frame for frame, pairs in drawn.items() if pairs & unnamed), "unknown"
    return None


def insert_proven_mapping(
    tx: Transaction, *, old_id: str, new_id: str, proven: Collection[str]
) -> bool:
    """Write the `ops` mapping when every recipe of `old_id` is proven to compute `new_id`.

    The caller proved the recipes in this run and rereads them locked in `tx`. `FOR SHARE` does not
    stop a new recipe row, so the statement refuses one outside `proven`. The dataset row is locked
    against the daily delete, and `old_id`'s lock serialises with `held_id` writes: an old id is in
    the map or in `datasets.held_id`, never both. Returns whether this call wrote it.
    """
    lock_old_id(tx, old_id)
    target = tx.fetch_one(
        "SELECT dataset_id FROM datasets.v2_dataset WHERE dataset_id = %s FOR SHARE", (new_id,)
    )
    if target is None:
        return False
    row = tx.fetch_one(
        "INSERT INTO datasets.id_map (old_id, new_id, kind, support) "
        "SELECT DISTINCT r.subject_id, p.dataset_id, 'ops', 'rows_equal' "
        "FROM datasets.ops_proof p "
        "JOIN datasets.frame_recipe r ON r.normal_form_hash = p.normal_form_hash "
        "WHERE r.subject_id = %s AND p.dataset_id = %s "
        "AND NOT EXISTS (SELECT 1 FROM datasets.frame_recipe o "
        "WHERE o.subject_id = r.subject_id AND (NOT o.content_version = ANY(%s) "
        "OR NOT EXISTS (SELECT 1 FROM datasets.ops_proof q "
        "WHERE q.normal_form_hash = o.normal_form_hash AND q.dataset_id = p.dataset_id))) "
        "AND NOT EXISTS (SELECT 1 FROM datasets.identity_quarantine x "
        "WHERE x.subject_id = p.dataset_id) "
        "ON CONFLICT (old_id) DO NOTHING RETURNING old_id",
        (old_id, new_id, sorted(proven)),
    )
    if row is None:
        return False
    delete_held_id(tx, old_id)
    return True


__all__ = [
    "ComputedFrom",
    "OpsProof",
    "StoredRecipe",
    "frames_without_inputs",
    "get_proof",
    "insert_proof",
    "insert_proven_mapping",
    "is_recorded",
    "name_inputs",
    "recipe_roots_of",
    "recipes_of",
    "trace_frames",
    "withdrawn_frame",
]
