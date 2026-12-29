"""Rows of `datasets.ops_proof` (`1014_v2_ops_proof.sql`): the proof that a legacy derived
recipe, by its normal form, computes a version 2 dataset, and the `ops` mappings of
`datasets.id_map` that rest on one.

`datasets-maintenance admin prove-ops` writes the proofs (`analysis.builds.ops_proof`), and
with `--map` writes each `ops` mapping in the run that proved it, only through
`insert_proven_mapping`, which selects it from a proof row. A row is keyed by normal form, which
several stored recipes share, and records the first proof of it: a later run proves its
recipes again and leaves the row as it is. The run reads an `ops_` id's recipes under a lock
(`recipes_of` with `lock`) and writes the mapping only for the recipes it proved. Rows are kept
as written.

Every function runs inside a caller's `Transaction`.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping, Sequence, Set
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal, cast

from dfo_apis.stores.database.pinned_map import VersionReference, withdrawn_references
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.v2_versions import delete_held_id, lock_old_id

type UnstoredRoots = Mapping[tuple[str, str], Sequence[tuple[str, str]]]
"""The dataset and version of every root of a recipe, by the analysis frame it computes, for one
not stored yet. An empty text stands for what a root leaves out."""

_COLUMNS = "normal_form_hash, dataset_id, release, out_digest, input_versions"


@dataclass(frozen=True)
class OpsProof:
    """Proof that the recipes of normal form `normal_form_hash` compute the version 2 dataset
    `dataset_id`: both trees, run over the stored versions `input_versions` (each input of the
    dataset's definition to the `cv_` it read) under the graph release `release`, gave the
    output digest `out_digest`."""

    normal_form_hash: str
    dataset_id: str
    release: str
    out_digest: str
    input_versions: Mapping[str, str]


@dataclass(frozen=True)
class StoredRecipe:
    """A row of `datasets.frame_recipe`: the frame pair, its recipe's normal form, and the
    recipe body."""

    subject_id: str
    content_version: str
    normal_form_hash: str
    body: Mapping[str, Any]


def insert_proof(tx: Transaction, proof: OpsProof) -> bool:
    """Write the proof. Return whether this call wrote it. A normal form has one proof, and an
    existing row stays as it was."""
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
    """The proof of the normal form, or `None`."""
    row = tx.fetch_one(
        f"SELECT {_COLUMNS} FROM datasets.ops_proof WHERE normal_form_hash = %s",
        (normal_form_hash,),
    )
    return None if row is None else OpsProof(**cast("dict[str, Any]", row))


def recipes_of(
    tx: Transaction, subject_ids: Sequence[str], *, lock: bool = False
) -> list[StoredRecipe]:
    """Every stored recipe of the frames of `subject_ids`, by subject and content version.
    With `lock`, each row is locked `FOR SHARE` until the transaction ends, so no rewrite of
    a recipe (`maintenance normalise-recipes`) commits between the read and a write that
    rests on it."""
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
    """Two sets of the analysis `frames`, each an `ops_` id with its `ocv_`. The first has those
    computed, at any depth, from one of `versions`. A sum or cut counts as itself and as the
    version it was made from (`recipe_roots_of` gives the second alone): a takedown looks for
    versions with the withdrawn rows, and a sum can have them when its base does not. The second
    has the others that cannot be judged, since the store cannot name the inputs of the frame, or
    of an analysis it was computed from (`frames_without_inputs`)."""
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
    tx: Transaction, frames: Set[tuple[str, str]], *, unstored: UnstoredRoots = MappingProxyType({})
) -> dict[tuple[str, str], set[tuple[str, str]]]:
    """For each of the analysis `frames`, an `ops_` id with its `ocv_`, every version it was
    computed from, and those its analysis roots were, at any depth. A frame's versions are the
    roots of its recipe and the inputs its version record lists (`input_content_versions`), which
    a frame stored without a recipe has too. The record names an input by its version alone, which
    datasets with equal rows share, so an input gives a pair for each dataset recorded at that
    version, or one with an empty dataset for none. It gives none when the recipe alone says which
    dataset the input is of: the recipe names the dataset and version of every root, and each
    root at that version has a record under the dataset it names or a served id bound to that,
    where a takedown of the dataset revokes it. So an analysis closes with the datasets its recipe
    names, and any doubt closes it with every dataset that has the version. A sum or cut of a version, in either, gives that version in its own place: a render makes
    it again, so revoking it alone withdraws no analysis (conformance C121a). A root named by a
    posted id finds the sum recorded under a served id bound to it (`datasets.spec_alias`).
    `unstored` has the roots of the recipes that come with a frame and are not stored yet, which
    say what an input is of as stored ones do. `frames_without_inputs` says which frames neither
    covers. One statement reads them all."""
    return {
        frame: {(dataset, base) for dataset, base, _ in read}
        for frame, read in _read_inputs(tx, frames, unstored=unstored).items()
    }


def _read_inputs(
    tx: Transaction, frames: Set[tuple[str, str]], *, unstored: UnstoredRoots = MappingProxyType({})
) -> dict[tuple[str, str], set[tuple[str, str, str]]]:
    """The roots of `recipe_roots_of`, each its dataset, its version, and the version the recipe
    or the record names, which is another one when it names a sum or cut."""
    roots: dict[tuple[str, str], set[tuple[str, str, str]]] = {frame: set() for frame in frames}
    if not frames:
        return roots
    datasets, versions = zip(*sorted(frames), strict=True)
    given = sorted(unstored)
    recipes = [
        json.dumps(
            {
                "roots": [
                    {"dataset": {"spec_id": spec_id or None, "content_version": version or None}}
                    for spec_id, version in unstored[frame]
                ]
            }
        )
        for frame in given
    ]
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
                    SELECT 1 FROM (
                        SELECT subject_id, content_version, recipe FROM datasets.frame_recipe
                        UNION ALL
                        SELECT given.dataset, given.version, given.recipe::jsonb
                        FROM unnest(%s::text[], %s::text[], %s::text[])
                            AS given(dataset, version, recipe)
                    ) AS r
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
            [dataset for dataset, _ in given],
            [version for _, version in given],
            recipes,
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
"""Whether a stored recipe of `frame` names the dataset and version of each of its roots."""


def _frames_without_recipe(tx: Transaction, frames: Set[tuple[str, str]]) -> set[tuple[str, str]]:
    """The analysis `frames` for which `_NAMED_BY_RECIPE` is false."""
    rows = tx.fetch_all(
        "SELECT dataset, version FROM unnest(%s::text[], %s::text[]) AS frame(dataset, version) "
        f"WHERE NOT {_NAMED_BY_RECIPE}",
        ([dataset for dataset, _ in frames], [version for _, version in frames]),
    )
    return {(cast(str, row["dataset"]), cast(str, row["version"])) for row in rows}


def frames_without_inputs(tx: Transaction, frames: Set[tuple[str, str]]) -> set[tuple[str, str]]:
    """The analysis `frames` whose inputs the store cannot name in full: the version record is
    missing or lists none, and no stored recipe names the version of each of its roots."""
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
    """The `versions` an analysis frame was computed from, at any depth, each by the name a takedown
    takes: `cv_...` for a version 2 one, `spec_...@cv_...` for one behind `/api`. They are not all
    of them unless `in_full`."""

    versions: Sequence[str]
    in_full: bool


def name_inputs(
    tx: Transaction, frames: Set[tuple[str, str]]
) -> dict[tuple[str, str], ComputedFrom]:
    """What each of the analysis `frames` was computed from (`recipe_roots_of`), with the versions
    that a v2 one among those was made from (`v2_version.inputs`). The analyses among its inputs are
    left out, since what they were computed from is there. It is `in_full` only when a stored recipe
    of the frame, and of each of those, names the dataset and version of every root, and each v2
    version has its row. A version record alone can leave an input out, which nothing tells, so
    `frames_without_inputs`, which accepts one that lists any, does not answer this."""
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
    """Whether the store has a version record or a recipe of the analysis `frame`."""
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
    tx: Transaction,
    frames: Sequence[tuple[str, str]],
    *,
    unstored: UnstoredRoots = MappingProxyType({}),
) -> tuple[tuple[str, str], Literal["revoked", "unknown"]] | None:
    """The first of `frames`, each a dataset or `ops_` id with its version, that may not be shown,
    and why: `revoked` when it is withdrawn, or is an analysis computed at any depth from a
    version that is, `unknown` when the store cannot name what an analysis was computed from. A
    withdrawn frame comes before one of unknown inputs. The withdrawals of every frame are read
    together, and so are the inputs of every analysis (`recipe_roots_of`, which takes `unstored`). A
    card, a slot and a stored analysis
    frame's own addresses are all judged here."""
    inputs = recipe_roots_of(
        tx, {frame for frame in frames if frame[1].startswith("ocv_")}, unstored=unstored
    )
    drawn = {frame: {frame} | inputs.get(frame, set()) for frame in frames}
    return refused_inputs(tx, drawn)


def refused_inputs(
    tx: Transaction, drawn: Mapping[tuple[str, str], set[tuple[str, str]]]
) -> tuple[tuple[str, str], Literal["revoked", "unknown"]] | None:
    """Check frames whose inputs have already been traced, including each frame itself."""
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
    """Write the `ops` mapping from the `ops_` id `old_id` to the dataset `new_id`, with
    support `rows_equal`, when every stored recipe of `old_id`'s frames has its content
    version in `proven` and a proof ties it, by its normal form, to `new_id`, `new_id` is not
    quarantined, and `new_id` has its `v2_dataset` row, which a redirect routes to. Return
    whether this call wrote it.

    The caller proved `old_id`'s recipes in this run, reads them with `recipes_of(lock=True)`
    in `tx` to confirm they are the ones it proved, and passes their content versions as
    `proven` (`ops_proof.write_redirects`). A lock `FOR SHARE` does not stop a new recipe row
    of `old_id` committing before the statement below reads, so the statement refuses any
    recipe outside `proven`. The dataset
    row is locked `FOR SHARE` first, so the daily delete (`v2_versions.delete_definition`, which
    locks it `FOR UPDATE` and keeps a dataset an `id_map` row names) either removed it before,
    and the mapping is refused, or waits and finds the mapping. One statement then reads the proofs
    and writes the row, so no `ops_` id maps without a proof. An existing row stays as it
    was.

    The write takes `old_id`'s lock first (`v2_versions.lock_old_id`), so it serialises with a
    concurrent `datasets.held_id` write of the same id. A written mapping deletes any set-aside
    record of `old_id` (`v2_versions.delete_held_id`), so an old id is in the map or in `datasets.held_id`, not both."""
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
