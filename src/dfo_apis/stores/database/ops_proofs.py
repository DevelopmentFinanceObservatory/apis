"""Rows of `datasets.ops_proof` (`1014_v2_ops_proof.sql`): the proof that a legacy derived
recipe, by its normal form, computes a version 2 dataset, and the `ops` mappings of
`datasets.id_map` that rest on one.

`datasets-maintenance admin prove-ops` writes the proofs (`analysis.builds.ops_proof`), and
`admin load-id-map` writes an `ops` mapping only through `insert_proven_mapping`, which selects
it from a proof. Rows are kept as written.

Every function runs inside a caller's `Transaction`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from dfo_apis.stores.database.store import Transaction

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


def recipes_of(tx: Transaction, subject_ids: Sequence[str]) -> list[StoredRecipe]:
    """Every stored recipe of the frames of `subject_ids`, by subject and content version."""
    rows = tx.fetch_all(
        "SELECT subject_id, content_version, normal_form_hash, recipe AS body "
        "FROM datasets.frame_recipe WHERE subject_id = ANY(%s) "
        "ORDER BY subject_id, content_version",
        (list(subject_ids),),
    )
    return [StoredRecipe(**cast("dict[str, Any]", row)) for row in rows]


def insert_proven_mapping(tx: Transaction, *, old_id: str, new_id: str) -> bool:
    """Write the `ops` mapping from the `ops_` id `old_id` to the dataset `new_id`, with
    support `rows_equal`, when a proof ties every stored recipe of `old_id`'s frames, by its
    normal form, to `new_id` and `new_id` is not quarantined. Return whether this call wrote
    it. One statement reads the proofs and writes the row, so no `ops_` id maps without a
    proof. An existing row stays as it was."""
    row = tx.fetch_one(
        "INSERT INTO datasets.id_map (old_id, new_id, kind, support) "
        "SELECT DISTINCT r.subject_id, p.dataset_id, 'ops', 'rows_equal' "
        "FROM datasets.ops_proof p "
        "JOIN datasets.frame_recipe r ON r.normal_form_hash = p.normal_form_hash "
        "WHERE r.subject_id = %s AND p.dataset_id = %s "
        "AND NOT EXISTS (SELECT 1 FROM datasets.frame_recipe o "
        "WHERE o.subject_id = r.subject_id AND NOT EXISTS (SELECT 1 FROM datasets.ops_proof q "
        "WHERE q.normal_form_hash = o.normal_form_hash AND q.dataset_id = p.dataset_id)) "
        "AND NOT EXISTS (SELECT 1 FROM datasets.identity_quarantine x "
        "WHERE x.subject_id = p.dataset_id) "
        "ON CONFLICT (old_id) DO NOTHING RETURNING old_id",
        (old_id, new_id),
    )
    return row is not None


__all__ = [
    "OpsProof",
    "StoredRecipe",
    "get_proof",
    "insert_proof",
    "insert_proven_mapping",
    "recipes_of",
]
