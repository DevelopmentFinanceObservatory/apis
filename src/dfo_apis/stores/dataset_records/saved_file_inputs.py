"""Read exact historical artefacts and judge their recorded input closure."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import cast

from dfo_apis.stores.database import dataset_blocks, ops_proofs, pinned_map, saved_frames
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.dataset_records.snapshot import (
    EVERY_FACTS_ROW,
    ArtifactNotFound,
    ServableVersion,
    SnapshotNotFound,
    SnapshotReader,
    SnapshotRevoked,
    StoredArtifactLocation,
    VersionState,
    read_servable_version,
    version_state_in,
    with_inputs_judged,
)

Pair = tuple[str, str]
_CV = re.compile(r"cv_[0-9a-f]{32}\Z")


class FileRefusal(StrEnum):
    UNKNOWN = "version_unknown"
    WITHDRAWN = "version_withdrawn"
    QUARANTINED = "identity_quarantined"


@dataclass(frozen=True)
class SavedFile:
    stored: ServableVersion
    location: StoredArtifactLocation


@dataclass(frozen=True)
class _Inputs:
    pairs: frozenset[Pair]
    v2_versions: frozenset[str]
    unknown: bool


def _arrays(pairs: set[Pair]) -> tuple[list[str], list[str]]:
    datasets, versions = zip(*sorted(pairs), strict=True)
    return list(datasets), list(versions)


def _expand_roots(
    tx: Transaction, *, dataset_id: str, version_id: str, ids: Sequence[str]
) -> _Inputs:
    """Expand original pairs, provable rendering names, aliases, and v2 inputs in batches."""
    pairs: set[Pair] = {(subject, version_id) for subject in ids}
    unknown = False
    if dataset_id.startswith("ops_"):
        roots = ops_proofs.recipe_roots_of(tx, pairs)
        named = {root for inputs in roots.values() for root in inputs}
        if named:
            renderings = tx.fetch_all(
                """
                SELECT named.dataset, named.version, rendering.content_version, rendering.rendering
                FROM unnest(%s::text[], %s::text[]) AS named(dataset, version)
                JOIN datasets.rendering_name rendering
                  ON rendering.spec_id = named.dataset AND rendering.frame_version = named.version
                """,
                _arrays(named),
            )
            aliases: dict[Pair, Pair] = {}
            for row in renderings:
                base = row["content_version"]
                if isinstance(base, str) and _CV.fullmatch(base):
                    original = (cast(str, row["dataset"]), cast(str, row["version"]))
                    underlying = (original[0], base)
                    pairs.add(underlying)
                    if saved_frames.columns_only(row["rendering"]):
                        aliases[original] = underlying
            ambiguous: set[Pair] = set()
            if aliases:
                ordered = sorted(aliases)
                datasets = [pair[0] for pair in ordered]
                frames = [pair[1] for pair in ordered]
                bases = [aliases[pair][1] for pair in ordered]
                targets = tx.fetch_all(
                    """
                    WITH named AS (
                      SELECT * FROM unnest(%s::text[], %s::text[], %s::text[])
                        AS item(dataset, frame, base)
                    )
                    SELECT named.dataset, named.frame, current.dataset_id,
                           current.id AS version_id, current.id AS source
                    FROM named JOIN datasets.v2_version current
                      ON current.dataset_id = named.dataset
                      AND current.id IN (named.frame, named.base)
                    UNION ALL
                    SELECT named.dataset, named.frame, mapping.dataset_id,
                           mapping.new_version AS version_id, mapping.old_version AS source
                    FROM named JOIN datasets.pinned_version_map mapping
                      ON mapping.old_dataset = named.dataset
                      AND mapping.old_version IN (named.frame, named.base)
                    """,
                    (datasets, frames, bases),
                )
                target_sets: dict[Pair, set[Pair]] = {pair: set() for pair in ordered}
                sources: dict[Pair, set[str]] = {pair: set() for pair in ordered}
                for row in targets:
                    pair = (cast(str, row["dataset"]), cast(str, row["frame"]))
                    target_sets[pair].add(
                        (cast(str, row["dataset_id"]), cast(str, row["version_id"]))
                    )
                    sources[pair].add(cast(str, row["source"]))
                ambiguous = {
                    pair
                    for pair in ordered
                    if len(target_sets[pair]) > 1
                    or (target_sets[pair] and aliases[pair][1] not in sources[pair])
                }
            candidates = named | set(aliases.values())
            states = tx.fetch_all(
                """
                SELECT named.dataset, named.version,
                  CASE WHEN named.dataset = '' THEN EXISTS (
                    SELECT 1 FROM datasets.v2_version current WHERE current.id = named.version
                  ) ELSE (
                    EXISTS (
                      SELECT 1 FROM datasets.version_record old
                      WHERE old.content_version = named.version AND (
                        old.subject_id = named.dataset OR old.subject_id IN (
                          SELECT served_spec_id FROM datasets.spec_alias
                          WHERE posted_spec_id = named.dataset
                        )
                      )
                    ) OR EXISTS (
                      SELECT 1 FROM datasets.v2_version current
                      WHERE current.dataset_id = named.dataset AND current.id = named.version
                    ) OR EXISTS (
                      SELECT 1 FROM datasets.pinned_version_map mapping
                      JOIN datasets.v2_version current
                        ON current.dataset_id = mapping.dataset_id AND current.id = mapping.new_version
                      WHERE mapping.old_dataset = named.dataset AND mapping.old_version = named.version
                    )
                  ) END AS known
                FROM unnest(%s::text[], %s::text[]) AS named(dataset, version)
                """,
                _arrays(candidates),
            )
            known = {
                (cast(str, row["dataset"]), cast(str, row["version"]))
                for row in states
                if row["known"]
            }
            valid_names = {
                pair
                for pair in named
                if pair not in ambiguous
                and (pair in known or (pair in aliases and aliases[pair] in known))
            }
            covered_versions = {version for subject, version in valid_names if subject}
            unknown = any(
                pair not in valid_names and (pair[0] or pair[1] not in covered_versions)
                for pair in named
            )
            pairs.update(named)
            unbound = sorted(version for subject, version in named if not subject)
            if unbound:
                rows = tx.fetch_all(
                    "SELECT dataset_id, id FROM datasets.v2_version WHERE id = ANY(%s)", (unbound,)
                )
                pairs.update((cast(str, row["dataset_id"]), cast(str, row["id"])) for row in rows)
    bound_aliases = tx.fetch_all(
        """
        SELECT alias.served_spec_id, named.version
        FROM unnest(%s::text[], %s::text[]) AS named(dataset, version)
        JOIN datasets.spec_alias alias ON alias.posted_spec_id = named.dataset
        """,
        _arrays(pairs),
    )
    pairs.update(
        (cast(str, row["served_spec_id"]), cast(str, row["version"])) for row in bound_aliases
    )
    pairs.update(pinned_map.equivalent_frame_versions(tx, sorted(pairs)).values())
    rows = tx.fetch_all(
        """
        WITH RECURSIVE inputs(id) AS (
            SELECT version.id
            FROM unnest(%s::text[], %s::text[]) AS named(dataset, version)
            JOIN datasets.v2_version version
              ON version.dataset_id = named.dataset AND version.id = named.version
            UNION
            SELECT source.value
            FROM inputs JOIN datasets.v2_version version ON version.id = inputs.id
            CROSS JOIN LATERAL jsonb_each_text(version.inputs) AS source(name, value)
        )
        SELECT inputs.id, version.dataset_id
        FROM inputs LEFT JOIN datasets.v2_version version ON version.id = inputs.id
        """,
        _arrays(pairs),
    )
    v2_versions: set[str] = set()
    for row in rows:
        if not isinstance(row["dataset_id"], str) or not isinstance(row["id"], str):
            unknown = True
            continue
        pairs.add((row["dataset_id"], row["id"]))
        v2_versions.add(row["id"])
    return _Inputs(frozenset(pairs), frozenset(v2_versions), unknown)


def _standing(
    tx: Transaction, *, dataset_id: str, version_id: str, ids: Sequence[str], inputs: _Inputs
) -> FileRefusal | None:
    """Judge quarantine, exact pair and same-data withdrawals before unknown inputs."""
    related = dataset_blocks.built_from(tx, *(subject for subject, _ in inputs.pairs if subject))
    if tx.fetch_one(
        "SELECT 1 FROM datasets.identity_quarantine WHERE subject_id = ANY(%s) LIMIT 1",
        (sorted(related),),
    ):
        return FileRefusal.QUARANTINED
    if dataset_blocks.refusing_block(tx, dataset_id, also=related) is not None:
        return FileRefusal.WITHDRAWN
    if pinned_map.withdrawn_references(tx, set(inputs.pairs) | set(inputs.v2_versions)):
        return FileRefusal.WITHDRAWN
    same_data = tx.fetch_one(
        """
        WITH named AS (
            SELECT * FROM unnest(%s::text[], %s::text[]) AS pair(subject_id, content_version)
        ), requested AS (
            SELECT old.frame_sha256 AS rows_hash
            FROM named JOIN datasets.version_record old
              ON old.subject_id = named.subject_id AND old.content_version = named.content_version
            UNION ALL
            SELECT current.facts ->> 'rows_sha256' AS rows_hash
            FROM named JOIN datasets.v2_version current
              ON current.dataset_id = named.subject_id AND current.id = named.content_version
        )
        SELECT 1 FROM requested WHERE requested.rows_hash IS NOT NULL AND (
          EXISTS (
            SELECT 1 FROM datasets.v2_version same
            JOIN datasets.withdrawal w ON w.version_id = same.id
            WHERE same.facts ->> 'rows_sha256' = requested.rows_hash
          ) OR EXISTS (
            SELECT 1 FROM datasets.version_record same
            JOIN datasets.version_revocation r
              ON r.subject_id = same.subject_id AND r.content_version = same.content_version
            WHERE same.frame_sha256 = requested.rows_hash
          )
        ) LIMIT 1
        """,
        _arrays(set(inputs.pairs)),
    )
    if same_data:
        return FileRefusal.WITHDRAWN
    for subject in ids:
        proof = saved_frames.resolve_saved_frame(tx, dataset_id=subject, version_id=version_id)
        if isinstance(proof, saved_frames.SavedFrameRefusal):
            if proof.code == "version_withdrawn":
                return FileRefusal.WITHDRAWN
            if proof.code == "identity_quarantined":
                return FileRefusal.QUARANTINED
    return FileRefusal.UNKNOWN if inputs.unknown else None


class _TransactionReader:
    def __init__(self, tx: Transaction) -> None:
        self.tx = tx

    def read_version_state(
        self, subject_id: str, content_version: str, *, revoked_under: Sequence[str] = ()
    ) -> VersionState | None:
        state = version_state_in(
            self.tx,
            subject_id=subject_id,
            content_version=content_version,
            revoked_under=revoked_under,
            facts_stamp=EVERY_FACTS_ROW,
        )
        return (
            None
            if state is None
            else with_inputs_judged(
                self.tx, state, subject_id=subject_id, content_version=content_version
            )
        )


def read_saved_file(
    tx: Transaction,
    *,
    dataset_id: str,
    version_id: str,
    digest: str | None,
    ids: Sequence[str],
    now: datetime,
    select: Callable[[ServableVersion], StoredArtifactLocation | None] | None = None,
) -> SavedFile | FileRefusal:
    """Return the linked, servable location or its typed refusal, without signing."""
    inputs = _expand_roots(tx, dataset_id=dataset_id, version_id=version_id, ids=ids)
    refusal = _standing(tx, dataset_id=dataset_id, version_id=version_id, ids=ids, inputs=inputs)
    if refusal is not None:
        return refusal
    reader = cast(SnapshotReader, _TransactionReader(tx))
    for subject in ids:
        try:
            stored = read_servable_version(
                reader,
                subject_id=subject,
                content_version=version_id,
                revoked_under=ids,
                now=now,
                artifact_digest=digest,
            )
        except SnapshotRevoked:
            return FileRefusal.WITHDRAWN
        except (SnapshotNotFound, ArtifactNotFound):
            continue
        location = (
            stored.servable_digest(digest)
            if digest is not None
            else select(stored)
            if select
            else None
        )
        if location is not None:
            return SavedFile(stored, location)
    return FileRefusal.UNKNOWN
