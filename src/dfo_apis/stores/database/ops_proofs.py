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
from typing import Any, Literal, cast

from dfo_apis.stores.database.pinned_map import VersionReference, withdrawn_references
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


def recipe_roots_of(tx: Transaction, frame: tuple[str, str]) -> set[tuple[str, str]]:
    """Every version the analysis `frame`, an `ops_` id with its `ocv_`, was computed from, and
    those its analysis roots were, at any depth. A frame's versions are the roots of its recipe
    and the inputs its version record lists (`input_content_versions`), which a frame stored
    without a recipe has too. The record names an input by its version alone, so an input gives
    a pair for each dataset recorded at that version, or one with an empty dataset for none.
    `frames_without_inputs` says which frames neither covers."""
    rows = tx.fetch_all(
        """
        WITH RECURSIVE root(dataset, version) AS (
            SELECT %s::text, %s::text
            UNION
            SELECT read.dataset, read.version
            FROM root CROSS JOIN LATERAL (
                SELECT named -> 'dataset' ->> 'spec_id',
                    named -> 'dataset' ->> 'content_version'
                FROM datasets.frame_recipe r, jsonb_path_query(r.recipe, '$.roots[*]') AS named
                WHERE r.subject_id = root.dataset AND r.content_version = root.version
                UNION ALL
                SELECT coalesce(held.subject_id, ''), input.version
                FROM datasets.version_record v
                CROSS JOIN LATERAL
                    jsonb_array_elements_text(v.input_content_versions) AS input(version)
                LEFT JOIN datasets.version_record held ON held.content_version = input.version
                WHERE v.subject_id = root.dataset AND v.content_version = root.version
            ) AS read(dataset, version)
        )
        SELECT dataset, version FROM root WHERE dataset IS NOT NULL AND version IS NOT NULL
        """,
        frame,
    )
    return {(cast(str, row["dataset"]), cast(str, row["version"])) for row in rows} - {frame}


def frames_without_inputs(tx: Transaction, frames: Set[tuple[str, str]]) -> set[tuple[str, str]]:
    """The analysis `frames` whose inputs the store cannot name in full: the version record is
    missing or lists none, and no stored recipe names the version of each of its roots."""
    if not frames:
        return set()
    datasets, versions = zip(*sorted(frames), strict=True)
    rows = tx.fetch_all(
        """
        SELECT dataset, version FROM unnest(%s::text[], %s::text[]) AS frame(dataset, version)
        WHERE NOT EXISTS (
            SELECT 1 FROM datasets.version_record v
            WHERE v.subject_id = frame.dataset AND v.content_version = frame.version
            AND jsonb_array_length(v.input_content_versions) > 0
        ) AND NOT EXISTS (
            SELECT 1 FROM datasets.frame_recipe r
            WHERE r.subject_id = frame.dataset AND r.content_version = frame.version
            AND jsonb_path_exists(r.recipe, '$.roots[*]')
            AND NOT EXISTS (
                SELECT 1 FROM jsonb_path_query(r.recipe, '$.roots[*]') AS named
                WHERE named -> 'dataset' ->> 'spec_id' IS NULL
                OR named -> 'dataset' ->> 'content_version' IS NULL
            )
        )
        """,
        (list(datasets), list(versions)),
    )
    return {(cast(str, row["dataset"]), cast(str, row["version"])) for row in rows}


def withdrawn_frame(
    tx: Transaction, frames: Sequence[tuple[str, str]]
) -> tuple[tuple[str, str], Literal["revoked", "unknown"]] | None:
    """The first of `frames`, each a dataset or `ops_` id with its version, that may not be shown,
    and why: `revoked` when it is withdrawn, or is an analysis computed at any depth from a
    version that is, `unknown` when the store cannot name what an analysis was computed from. A
    withdrawn frame comes before one of unknown inputs. The withdrawals of every frame are read
    together, and the inputs of each analysis on their own. A card, a slot and a stored analysis
    frame's own addresses are all judged here."""
    drawn: dict[tuple[str, str], set[tuple[str, str]]] = {
        frame: {frame} | (recipe_roots_of(tx, frame) if frame[1].startswith("ocv_") else set())
        for frame in frames
    }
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
    "OpsProof",
    "StoredRecipe",
    "frames_without_inputs",
    "get_proof",
    "insert_proof",
    "insert_proven_mapping",
    "recipe_roots_of",
    "recipes_of",
    "withdrawn_frame",
]
