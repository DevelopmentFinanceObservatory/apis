"""Resolve an exact saved frame to a standing v2 dataset version."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast

from dfo_apis.stores.database import dataset_blocks, ops_proofs, pinned_map, v2_versions
from dfo_apis.stores.database.store import Transaction

_SPEC = re.compile(r"spec_[0-9a-f]{32}\Z")
_CV = re.compile(r"cv_[0-9a-f]{32}\Z")
_OPS = re.compile(r"ops_[0-9a-f]{32}\Z")
_OCV = re.compile(r"ocv_[0-9a-f]{32}\Z")


@dataclass(frozen=True)
class SavedFrame:
    dataset: str
    version: str
    chain: frozenset[str]


@dataclass(frozen=True)
class FrameInput:
    dataset: str
    inputs: Mapping[str, str]
    period: str | None


def recorded_inputs(tx: Transaction, saved: SavedFrame) -> dict[str, FrameInput]:
    """Read the recorded lineage without loading manifests or opening any data file."""
    rows = tx.fetch_all(
        "SELECT id, dataset_id, inputs, resolved_periods ->> 'period' AS period "
        "FROM datasets.v2_version WHERE id = ANY(%s)",
        (sorted(saved.chain),),
    )
    return {
        cast(str, row["id"]): FrameInput(
            cast(str, row["dataset_id"]),
            cast(Mapping[str, str], row["inputs"]),
            cast(str | None, row["period"]),
        )
        for row in rows
    }


def resolve_saved_frame(tx: Transaction, *, dataset_id: str, version_id: str) -> SavedFrame | None:
    """Find one proven exact version, refusing missing, ambiguous or unsafe references.

    This is a read of stored evidence only. A proof of an ops definition by itself says
    nothing about the particular historical frame: its recorded frame digest must equal
    the candidate version's rows digest, and its proof's input versions and release must
    match the candidate. A missing digest cannot establish equivalence.
    """
    pair = (dataset_id, version_id)
    if _SPEC.fullmatch(dataset_id) and _CV.fullmatch(version_id):
        rows = tx.fetch_all(
            """
            SELECT DISTINCT candidate.dataset_id, candidate.version_id
            FROM (
                SELECT v.dataset_id, v.id AS version_id FROM datasets.v2_version v
                WHERE v.dataset_id = %s AND v.id = %s
                UNION ALL
                SELECT v.dataset_id, v.id FROM datasets.pinned_version_map m
                JOIN datasets.v2_version v ON v.dataset_id = m.dataset_id AND v.id = m.new_version
                WHERE m.old_dataset = %s AND m.old_version = %s
            ) candidate LIMIT 2
            """,
            (dataset_id, version_id, dataset_id, version_id),
        )
        if pair in pinned_map.withdrawn_references(tx, {pair}):
            return None
    elif _OPS.fullmatch(dataset_id) and _OCV.fullmatch(version_id):
        if ops_proofs.withdrawn_frame(tx, [pair]) is not None:
            return None
        rows = tx.fetch_all(
            """
            SELECT v.dataset_id, v.id AS version_id
            FROM datasets.frame_recipe r
            JOIN datasets.version_record old ON old.subject_id = r.subject_id
                AND old.content_version = r.content_version
            JOIN datasets.ops_proof p ON p.normal_form_hash = r.normal_form_hash
            JOIN datasets.id_map m ON m.old_id = r.subject_id AND m.new_id = p.dataset_id
                AND m.kind = 'ops' AND m.support = 'rows_equal'
            JOIN datasets.v2_version v ON v.dataset_id = p.dataset_id
                AND v.facts ->> 'rows_sha256' = old.frame_sha256
                AND v.inputs = p.input_versions AND v.release = p.release
            WHERE r.subject_id = %s AND r.content_version = %s
                AND old.frame_sha256 IS NOT NULL
            LIMIT 2
            """,
            pair,
        )
    else:
        return None
    if len(rows) != 1:
        return None
    target = cast(str, rows[0]["dataset_id"]), cast(str, rows[0]["version_id"])
    if dataset_blocks.refusing_block(tx, target[0], also=[dataset_id]) is not None:
        return None
    kept = v2_versions.saved_frames(tx, [target[1]])
    if target[1] not in kept.keepable:
        return None
    chain = sorted(kept.chains[target[1]])
    # Missing input records cannot establish their identity or safety.
    row = tx.fetch_one(
        """
        SELECT count(*) AS count FROM datasets.v2_version v
        WHERE v.id = ANY(%s) AND NOT EXISTS (
            SELECT 1 FROM datasets.identity_quarantine q WHERE q.subject_id = v.dataset_id
        )
        """,
        (chain,),
    )
    if row is None or row["count"] != len(chain):
        return None
    if (
        tx.fetch_one(
            "SELECT 1 FROM datasets.identity_quarantine WHERE subject_id = ANY(%s) LIMIT 1",
            ([dataset_id, target[0]],),
        )
        is not None
    ):
        return None
    # Refuse the exact rows of any withdrawn or revoked stored version, including across datasets.
    if (
        tx.fetch_one(
            """
            SELECT 1 FROM datasets.v2_version candidate
            WHERE candidate.id = ANY(%s) AND candidate.facts ->> 'rows_sha256' IS NOT NULL
                AND (
                    EXISTS (
                        SELECT 1 FROM datasets.v2_version other
                        JOIN datasets.withdrawal w ON w.version_id = other.id
                        WHERE other.facts ->> 'rows_sha256' = candidate.facts ->> 'rows_sha256'
                    ) OR EXISTS (
                        SELECT 1 FROM datasets.version_record old
                        JOIN datasets.version_revocation r ON r.subject_id = old.subject_id
                            AND r.content_version = old.content_version
                        WHERE old.frame_sha256 = candidate.facts ->> 'rows_sha256'
                    )
                )
            LIMIT 1
            """,
            (chain,),
        )
        is not None
    ):
        return None
    return SavedFrame(target[0], target[1], kept.chains[target[1]])
