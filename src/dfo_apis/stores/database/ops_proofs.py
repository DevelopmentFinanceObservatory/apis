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

from collections.abc import Collection, Mapping, Sequence, Set
from dataclasses import dataclass
from typing import Any, cast

from dfo_apis.stores.database.pinned_map import VersionReference
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.v2_versions import delete_held_id, lock_old_id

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
    whose stored recipe reads one of `versions`, or reads another analysis frame that does. The
    second has the others that cannot be judged: such a recipe is not stored, or does not name the
    version of each root."""
    roots: dict[tuple[str, str], set[tuple[str, str]]] = {}
    unread: set[tuple[str, str]] = set()
    pending = set(frames)
    while pending:
        datasets, held = zip(*sorted(pending), strict=True)
        roots.update({frame: set() for frame in pending})
        rows = tx.fetch_all(
            "SELECT r.subject_id, r.content_version, root -> 'dataset' ->> 'spec_id' AS dataset, "
            "root -> 'dataset' ->> 'content_version' AS version "
            "FROM unnest(%s::text[], %s::text[]) AS frame(dataset, version) "
            "JOIN datasets.frame_recipe r "
            "ON r.subject_id = frame.dataset AND r.content_version = frame.version, "
            "jsonb_path_query(r.recipe, '$.roots[*]') AS root",
            (list(datasets), list(held)),
        )
        for row in rows:
            frame = (cast(str, row["subject_id"]), cast(str, row["content_version"]))
            if row["dataset"] is not None and row["version"] is not None:
                roots[frame].add((cast(str, row["dataset"]), cast(str, row["version"])))
            else:
                unread.add(frame)
        unread |= {frame for frame in pending if not roots[frame]}
        read = {root for frame in pending for root in roots[frame]}
        pending = {root for root in read if root[1].startswith("ocv_")} - roots.keys()

    def reading(found: set[tuple[str, str]]) -> set[tuple[str, str]]:
        """`found` and every frame that reads one of them, at any depth."""
        while more := {
            frame for frame, read in roots.items() if frame not in found and read & found
        }:
            found = found | more
        return found

    computed = reading(
        {
            frame
            for frame, read in roots.items()
            if any(root in versions or root[1] in versions for root in read)
        }
    )
    return computed & frames, (reading(unread) - computed) & frames


def recipe_roots_of(
    tx: Transaction, frames: Set[tuple[str, str]]
) -> dict[tuple[str, str], set[tuple[str, str]]]:
    """For each of the analysis `frames`, an `ops_` id with its `ocv_`, every version its recipe
    reads and those the recipes of its analysis roots read, at any depth. A recipe that is not
    stored, or a root that names no version, adds none. One statement reads them all."""
    roots: dict[tuple[str, str], set[tuple[str, str]]] = {frame: set() for frame in frames}
    if not frames:
        return roots
    datasets, versions = zip(*sorted(frames), strict=True)
    rows = tx.fetch_all(
        """
        WITH RECURSIVE root(frame_dataset, frame_version, dataset, version) AS (
            SELECT dataset, version, dataset, version
            FROM unnest(%s::text[], %s::text[]) AS frame(dataset, version)
            UNION
            SELECT frame_dataset, frame_version,
                read -> 'dataset' ->> 'spec_id', read -> 'dataset' ->> 'content_version'
            FROM root JOIN datasets.frame_recipe r
                ON r.subject_id = root.dataset AND r.content_version = root.version,
            jsonb_path_query(r.recipe, '$.roots[*]') AS read
        )
        SELECT * FROM root WHERE dataset IS NOT NULL AND version IS NOT NULL
        """,
        (list(datasets), list(versions)),
    )
    for row in rows:
        frame = (cast(str, row["frame_dataset"]), cast(str, row["frame_version"]))
        root = (cast(str, row["dataset"]), cast(str, row["version"]))
        if root != frame:
            roots[frame].add(root)
    return roots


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
    "OpsProof",
    "StoredRecipe",
    "get_proof",
    "insert_proof",
    "insert_proven_mapping",
    "recipe_roots_of",
    "recipes_of",
]
