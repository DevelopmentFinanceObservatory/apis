"""Resolve an exact saved frame to a standing v2 dataset version."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, cast

from dfo_apis.stores.database import ops_proofs, pinned_map, v2_versions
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
    growth_from: Mapping[str, str]


def recorded_inputs(tx: Transaction, saved: SavedFrame) -> dict[str, FrameInput]:
    """Read the recorded lineage without loading manifests or opening any data file."""
    rows = tx.fetch_all(
        "SELECT id, dataset_id, inputs, resolved_periods ->> 'period' AS period, "
        "resolved_periods -> 'from' AS growth_from FROM datasets.v2_version WHERE id = ANY(%s)",
        (sorted(saved.chain),),
    )
    return {
        cast(str, row["id"]): FrameInput(
            cast(str, row["dataset_id"]),
            cast(Mapping[str, str], row["inputs"]),
            cast(str | None, row["period"]),
            cast(Mapping[str, str], row["growth_from"] or {}),
        )
        for row in rows
    }


@dataclass(frozen=True)
class SavedFrameRefusal:
    """The known state preventing an exact reference from being served."""

    code: Literal[
        "version_withdrawn", "version_replaced", "identity_quarantined", "version_expired"
    ]
    target: tuple[str, str] | None = None
    withdrawal: v2_versions.Withdrawal | None = None


_WITHDRAWN = SavedFrameRefusal("version_withdrawn")
_QUARANTINED = SavedFrameRefusal("identity_quarantined")


@dataclass(frozen=True)
class FrameLineage:
    pairs: frozenset[tuple[str, str]]
    v2_versions: frozenset[str]
    unknown: bool


def frame_lineage(
    tx: Transaction, pairs: set[tuple[str, str]], *, unknown: bool = False
) -> FrameLineage:
    """Follow aliases, pinned mappings, and exact v2 inputs in one read.

    A legacy frame need not have a v2 mapping. For a v2 version, every record
    in its input chain must exist before we can serve the data.
    """
    datasets, versions = zip(*sorted(pairs), strict=True)
    rows = tx.fetch_all(
        """
        WITH RECURSIVE named(dataset, version) AS (
            SELECT * FROM unnest(%s::text[], %s::text[])
        ), bound(dataset, version) AS (
            SELECT * FROM named
            UNION
            SELECT a.served_spec_id, n.version FROM named n
            JOIN datasets.spec_alias a ON a.posted_spec_id = n.dataset
            UNION
            SELECT v.dataset_id, v.id FROM named n
            JOIN datasets.v2_version v ON n.dataset = '' AND v.id = n.version
        ), seeds(id) AS (
            SELECT v.id FROM bound b JOIN datasets.v2_version v
              ON v.dataset_id = b.dataset AND v.id = b.version
            UNION
            SELECT v.id FROM bound b JOIN datasets.pinned_version_map m
              ON m.old_dataset = b.dataset AND m.old_version = b.version
            JOIN datasets.v2_version v ON v.dataset_id = m.dataset_id AND v.id = m.new_version
        ), inputs(id) AS (
            SELECT id FROM seeds
            UNION
            SELECT source.value FROM inputs JOIN datasets.v2_version v ON v.id = inputs.id
            CROSS JOIN LATERAL jsonb_each_text(v.inputs) AS source(name, value)
        )
        SELECT inputs.id, v.dataset_id, true AS canonical
        FROM inputs LEFT JOIN datasets.v2_version v ON v.id = inputs.id
        UNION ALL
        SELECT version, dataset, false FROM bound
        """,
        (list(datasets), list(versions)),
    )
    versions_found: set[str] = set()
    related = set(pairs)
    for row in rows:
        dataset, version = row["dataset_id"], row["id"]
        if not isinstance(dataset, str) or not isinstance(version, str):
            unknown = True
            continue
        related.add((dataset, version))
        if row["canonical"]:
            versions_found.add(version)
    return FrameLineage(frozenset(related), frozenset(versions_found), unknown)


def drawing_refusal(
    tx: Transaction, pair: tuple[str, str], *, mapped: str | None = None
) -> Literal["revoked", "unknown", "quarantined"] | None:
    """Check the original drawing and all its inputs before trusting a mapped identity."""
    pairs = {pair}
    if pair[1].startswith("ocv_"):
        pairs.update(ops_proofs.recipe_roots_of(tx, {pair}).get(pair, set()))
    else:
        # A rendering is withdrawn with the version it was made from.
        pairs.update(_spec_target(tx, pair)[1])
    lineage = frame_lineage(tx, pairs)
    subjects = {dataset for dataset, _ in lineage.pairs}
    if mapped is not None:
        subjects.add(mapped)
    if _quarantined(tx, subjects):
        return "quarantined"
    refusal = ops_proofs.refused_inputs(tx, {pair: set(lineage.pairs)})
    if refusal:
        return refusal[1]
    return "unknown" if lineage.unknown else None


def resolve_saved_frame(
    tx: Transaction, *, dataset_id: str, version_id: str
) -> SavedFrame | SavedFrameRefusal | None:
    """Read one proven exact version and check the recorded input chain.

    For a v1 rendering the recorded name identifies the underlying version. The name
    alone does not prove a different aggregation or selection of rows. An ops definition
    proof also needs the recorded frame digest and matching input versions. The release of
    either says nothing more, since a version keeps the one it was first built under.
    """
    pair = (dataset_id, version_id)
    if _SPEC.fullmatch(dataset_id) and _CV.fullmatch(version_id):
        target, references = _spec_target(tx, pair)
        if pinned_map.withdrawn_references(tx, references):
            if target is not None:
                withdrawal = v2_versions.get_withdrawal(tx, target[1])
                if (
                    withdrawal is not None
                    and withdrawal.replaced_by is not None
                    and not pinned_map.withdrawn_references(
                        tx, references, exclude_withdrawal=withdrawal.version_id
                    )
                ):
                    return SavedFrameRefusal(
                        "version_replaced", target=target, withdrawal=withdrawal
                    )
            return _WITHDRAWN
    elif _OPS.fullmatch(dataset_id) and _OCV.fullmatch(version_id):
        if refusal := drawing_refusal(tx, pair):
            if refusal == "revoked":
                return _WITHDRAWN
            return _QUARANTINED if refusal == "quarantined" else None
        target = _ops_target(tx, pair)
    else:
        return None
    if target is None:
        return _QUARANTINED if _quarantined(tx, {dataset_id}) else None
    return _available_frame(tx, target, original=dataset_id)


def _spec_target(
    tx: Transaction, pair: tuple[str, str]
) -> tuple[tuple[str, str] | None, set[tuple[str, str]]]:
    dataset, frame = pair
    names = tx.fetch_all(
        """
        WITH subjects AS (
            SELECT %s::text AS id
            UNION SELECT served_spec_id FROM datasets.spec_alias WHERE posted_spec_id = %s
        )
        SELECT subjects.id, named.content_version, named.rendering
        FROM subjects LEFT JOIN datasets.rendering_name named
          ON named.spec_id = subjects.id AND named.frame_version = %s
        """,
        (dataset, dataset, frame),
    )
    subjects = {cast(str, row["id"]) for row in names}
    versions = {frame}
    sources: set[str] = set()
    invalid = False
    for row in names:
        value = row["content_version"]
        if value is None:
            continue
        if not isinstance(value, str) or not _CV.fullmatch(value):
            invalid = True
            continue
        versions.add(value)
        sources.add(value)
        if not columns_only(row["rendering"]):
            invalid = True
    references = {(subject, version) for subject in subjects for version in versions}
    if invalid:
        return None, references
    if not sources:
        sources.add(frame)
    rows = tx.fetch_all(
        """
        SELECT dataset_id, id AS version_id, id AS source
        FROM datasets.v2_version WHERE dataset_id = ANY(%s) AND id = ANY(%s)
        UNION ALL
        SELECT dataset_id, new_version, old_version FROM datasets.pinned_version_map
        WHERE old_dataset = ANY(%s) AND old_version = ANY(%s)
        """,
        (sorted(subjects), sorted(versions), sorted(subjects), sorted(versions)),
    )
    targets = {(cast(str, row["dataset_id"]), cast(str, row["version_id"])) for row in rows}
    found_sources = {cast(str, row["source"]) for row in rows}
    if len(targets) != 1 or not sources <= found_sources:
        return None, references
    return targets.pop(), references


def columns_only(rendering: object) -> bool:
    """Additional metadata columns leave the underlying data intact."""
    if not isinstance(rendering, Mapping) or rendering.keys() - {"columns"}:
        return False
    columns = rendering.get("columns", [])
    return isinstance(columns, list) and all(isinstance(column, str) for column in columns)


def _ops_target(tx: Transaction, pair: tuple[str, str]) -> tuple[str, str] | None:
    """The version with the rows and the inputs that were proven. Versions that differ only in what
    a sum left out can share both, and the one kept longest is taken, then the first built."""
    row = tx.fetch_one(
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
            AND v.inputs = p.input_versions
        WHERE r.subject_id = %s AND r.content_version = %s
            AND old.frame_sha256 IS NOT NULL
        ORDER BY v.expires_at DESC NULLS FIRST, v.built_at, v.id
        LIMIT 1
        """,
        pair,
    )
    return (cast(str, row["dataset_id"]), cast(str, row["version_id"])) if row else None


def proven_dataset(tx: Transaction, frame: tuple[str, str]) -> str | None:
    """The dataset that a proof (`datasets.ops_proof`) says the recipe of the analysis `frame`
    computes, or `None`. Each refresh of a v1 share stores its analysis under another `ops_` id, of
    one normal form with the first, so the proof is found by the recipe. An id that the id map
    sends to another dataset has none."""
    if not (_OPS.fullmatch(frame[0]) and _OCV.fullmatch(frame[1])):
        return None
    row = tx.fetch_one(
        "SELECT p.dataset_id FROM datasets.frame_recipe r "
        "JOIN datasets.ops_proof p ON p.normal_form_hash = r.normal_form_hash "
        "LEFT JOIN datasets.id_map m ON m.old_id = r.subject_id "
        "WHERE r.subject_id = %s AND r.content_version = %s "
        "AND (m.new_id IS NULL OR m.new_id = p.dataset_id)",
        frame,
    )
    return cast(str, row["dataset_id"]) if row is not None else None


def _available_frame(
    tx: Transaction, target: tuple[str, str], *, original: str
) -> SavedFrame | SavedFrameRefusal | None:
    dataset, version = target
    rows = tx.fetch_all(
        """
        WITH RECURSIVE inputs(id) AS (
            SELECT %s::text
            UNION
            SELECT i.value FROM inputs JOIN datasets.v2_version v ON v.id = inputs.id
            CROSS JOIN LATERAL jsonb_each_text(v.inputs) i
        )
        SELECT i.id, v.dataset_id, v.expires_at <= now() AS expired,
               EXISTS (
                   SELECT 1 FROM datasets.withdrawal w WHERE w.version_id = i.id
               ) OR EXISTS (
                   SELECT 1 FROM datasets.v2_version other
                   JOIN datasets.withdrawal w ON w.version_id = other.id
                   WHERE other.facts ->> 'rows_sha256' = v.facts ->> 'rows_sha256'
               ) OR EXISTS (
                   SELECT 1 FROM datasets.version_record old
                   JOIN datasets.version_revocation r
                     ON r.subject_id = old.subject_id AND r.content_version = old.content_version
                   WHERE old.frame_sha256 = v.facts ->> 'rows_sha256'
               ) OR EXISTS (
                   SELECT 1 FROM datasets.pinned_version_map m
                   JOIN datasets.version_revocation r
                     ON r.subject_id = m.old_dataset AND r.content_version = m.old_version
                   WHERE m.dataset_id = v.dataset_id AND m.new_version = v.id
               ) AS withdrawn
        FROM inputs i LEFT JOIN datasets.v2_version v ON v.id = i.id
        """,
        (version,),
    )
    if any(row["withdrawn"] for row in rows):
        withdrawal = v2_versions.get_withdrawal(tx, version)
        if withdrawal is not None and withdrawal.replaced_by is not None:
            return SavedFrameRefusal("version_replaced", target=target, withdrawal=withdrawal)
        return _WITHDRAWN
    datasets = {original, dataset} | {
        value for row in rows if isinstance(value := row["dataset_id"], str)
    }
    if _quarantined(tx, datasets):
        return _QUARANTINED
    root = next(row for row in rows if row["id"] == version)
    if root["dataset_id"] != dataset or any(row["dataset_id"] is None for row in rows):
        return None
    if root["expired"]:
        return SavedFrameRefusal("version_expired", target=target)
    return SavedFrame(dataset, version, frozenset(cast(str, row["id"]) for row in rows))


def _quarantined(tx: Transaction, datasets: set[str]) -> bool:
    ids = sorted(datasets)
    return (
        tx.fetch_one(
            "SELECT 1 FROM datasets.identity_quarantine WHERE subject_id = ANY(%s) "
            "OR subject_id IN (SELECT served_spec_id FROM datasets.spec_alias "
            "WHERE posted_spec_id = ANY(%s)) LIMIT 1",
            (ids, ids),
        )
        is not None
    )
