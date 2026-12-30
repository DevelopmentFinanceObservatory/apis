"""The stored versions that hold a source row an operator withdraws (`stores.database.withheld_rows`).

A build compares the rows it read with the withdrawn ones (`frames.withheld`). `find_matches` makes
the same comparison over what is stored, so a takedown reaches the row whatever dataset, year or
unit it is stored under. It reads the versions that have rows of their own:

- a v2 version with no inputs, and one whose input has no row any more
- a v1 version that groups or cuts no other, and one whose base has no record

What is made from one of those is found by its record (`serving.builds.takedown`). A version is
read when the record names a variable of the rows, or does not say which variables it has.

A version whose rows cannot be read proves nothing. It is `unread`, for an operator to settle. Any
other error of the bucket or the database is raised, since the search would not be whole.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Protocol, cast

import pyarrow as pa

from dfo_apis.datasets.frames.withheld import of_sources, refused_rows
from dfo_apis.datasets.store_errors import StoredFrameUnreadable, stored_frame_table
from dfo_apis.datasets.versions.storage.withheld_inputs import BaseVersion, stored_row, v2_base
from dfo_apis.stores.artifacts.errors import ArtifactIntegrityError, ArtifactNotFoundError
from dfo_apis.stores.artifacts.named import NamedReads, ObjectMissing
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.pinned_map import VersionReference
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.database.withheld_rows import WithheldRows
from dfo_apis.stores.dataset_records.trace_sources import source_refs_of
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.materialise.output.formats import (
    CANONICAL_FRAME_MEDIA_TYPE,
    FRAME1_MEDIA_TYPE,
)

FILE_BYTES = 128 * 1024 * 1024
"""The largest v1 file read, which is read whole. A larger one is `unread`."""

READERS = 8
"""How many files are read at once."""

_IDS_PER_QUERY = 200


class Artifacts(Protocol):
    """The reads of `LiveArtifactStore` a search makes."""

    def get(self, *, artifact_digest: str, tier: Tier) -> bytes: ...

    def named_objects(self, tier: Tier) -> NamedReads: ...


@dataclass(frozen=True)
class Matches:
    """The versions that hold a withdrawn row, each with the first one it `found`, and those whose
    rows could not be read, each with why. `compared` is how many were read."""

    found: Mapping[VersionReference, WithheldRows]
    unread: Mapping[VersionReference, str]
    compared: int


@dataclass(frozen=True)
class _Stored:
    """A version to compare. `copies` are the frame files of a v1 one, by digest and tier, each with
    its media type and size, the canonical frame first."""

    reference: VersionReference
    base: BaseVersion
    copies: tuple[tuple[str, str, str, int], ...] = ()


def find_matches(
    store: DatasetStore,
    artifacts: Artifacts,
    rows: Collection[WithheldRows],
    *,
    index: CodeIndex | None,
    without: Collection[VersionReference] = (),
) -> Matches:
    """The versions, none of `without`, that are neither withdrawn nor revoked and hold one of
    `rows`. `index` tells which tables a declared dataset is made of (`composites.can_be_from`)."""
    skipped = set(without)
    reads = {tier: artifacts.named_objects(tier) for tier in Tier}
    with store.transaction() as tx:
        stored = [
            each
            for each in (*_v2_versions(tx, rows), *_v1_versions(tx, rows))
            if each.reference not in skipped
            and of_sources(rows, source_refs_of(each.base.trace), index)
        ]

    def compared(each: _Stored) -> WithheldRows | str | None:
        try:
            if isinstance(each.reference, str):
                return stored_row(each.base, rows, reads=reads, index=index)
            return refused_rows(
                [_v1_table(each, artifacts)], rows, trace=each.base.trace, index=index
            )
        except (KeyError, ValueError, ObjectMissing, StoredFrameUnreadable) as exc:
            return type(exc).__name__

    with ThreadPoolExecutor(READERS) as readers:
        results = list(zip(stored, readers.map(compared, stored), strict=True))
    return Matches(
        found={each.reference: how for each, how in results if isinstance(how, WithheldRows)},
        unread={each.reference: how for each, how in results if isinstance(how, str)},
        compared=sum(not isinstance(how, str) for _, how in results),
    )


def unmatched(
    bases: Iterable[BaseVersion],
    rows: Collection[WithheldRows],
    *,
    reads: Mapping[Tier, NamedReads],
    index: CodeIndex | None,
) -> list[WithheldRows]:
    """Those of `rows` that no stored row of `bases` matches, and none where a base cannot be read,
    since it can hold any."""
    left = list(rows)
    for base in bases:
        try:
            left = [
                each for each in left if stored_row(base, [each], reads=reads, index=index) is None
            ]
        except (KeyError, ValueError, ObjectMissing):
            return []
    return left


def _v1_table(stored: _Stored, artifacts: Artifacts) -> pa.Table:
    """The rows of a v1 version, from the first of its files that a bucket still has."""
    for digest, tier, media_type, size in stored.copies:
        if size > FILE_BYTES:
            continue
        try:
            data = artifacts.get(artifact_digest=digest, tier=Tier(tier))
        except (ArtifactNotFoundError, ArtifactIntegrityError):
            continue
        return stored_frame_table(data, media_type=media_type, digest=digest)
    raise KeyError("no file")


_NAMED_VARIABLES = "'$.resolved_stat_vars[*].ref'"


def _may_have(trace: str, profile: str) -> str:
    """SQL for whether a version with the JSON `trace` and `profile` can have a row for one of a
    list of variables, its one parameter: the trace names one, or it does not name every variable
    of the rows (`BaseVersion.variables`)."""
    return (
        f"(COALESCE({profile} ->> 'stat_vars_within_trace', '') <> 'true' "
        f"OR NOT jsonb_path_exists({trace}, {_NAMED_VARIABLES}) "
        f"OR EXISTS (SELECT 1 FROM jsonb_path_query({trace}, {_NAMED_VARIABLES}) AS ref "
        "WHERE ref #>> '{}' = ANY(%s)))"
    )


def _forms(rows: Collection[WithheldRows]) -> list[str]:
    """The two forms a record names each variable in, with the prefix and without."""
    return [
        form for each in sorted({row.stat_var for row in rows}) for form in (each, f"dcid:{each}")
    ]


def _v2_versions(tx: Transaction, rows: Collection[WithheldRows]) -> list[_Stored]:
    found = tx.fetch_all(
        "SELECT v.id FROM datasets.v2_version v WHERE "
        "(v.inputs = '{}'::jsonb OR EXISTS (SELECT 1 FROM jsonb_each_text(v.inputs) i "
        "LEFT JOIN datasets.v2_version b ON b.id = i.value WHERE b.id IS NULL)) "
        "AND NOT EXISTS (SELECT 1 FROM datasets.withdrawal w WHERE w.version_id = v.id) "
        # An expired version answers nobody, unless one is made from it.
        "AND (v.expires_at IS NULL OR v.expires_at > now() OR EXISTS ("
        "SELECT 1 FROM datasets.v2_version d "
        "WHERE jsonb_path_query_array(d.inputs, '$.*') ? v.id)) "
        f"AND {_may_have("v.manifest -> 'trace'", "v.manifest -> 'output_profile'")} ORDER BY v.id",
        (_forms(rows),),
    )
    ids = [cast(str, row["id"]) for row in found]
    stored: list[_Stored] = []
    for start in range(0, len(ids), _IDS_PER_QUERY):
        versions = v2_versions.get_versions(tx, ids[start : start + _IDS_PER_QUERY])
        stored += [_Stored(each, v2_base(version)) for each, version in versions.items()]
    return stored


def _v1_versions(tx: Transaction, rows: Collection[WithheldRows]) -> list[_Stored]:
    """A version that the map binds to a stored v2 one is left out: the v2 one has its rows, and
    closes it. An analysis is judged by what it was computed from when it is read
    (`ops_proofs.trace_frames`)."""
    found = tx.fetch_all(
        "SELECT r.subject_id, r.content_version, r.trace, r.output_profile, ARRAY("
        "SELECT jsonb_build_array(a.artifact_digest, l.tier, a.media_type, i.size_bytes) "
        "FROM datasets.version_artifact a "
        "JOIN datasets.artifact_location l ON l.artifact_digest = a.artifact_digest "
        "JOIN datasets.artifact_inventory i ON i.artifact_digest = a.artifact_digest "
        "WHERE a.subject_id = r.subject_id AND a.content_version = r.content_version "
        'AND ((a.media_type = %s AND a.rendering = \'{"format": "frame"}\'::jsonb) '
        "OR a.media_type = %s) ORDER BY a.media_type = %s, l.tier) AS copies "
        "FROM datasets.version_record r WHERE starts_with(r.subject_id, 'spec_') "
        "AND NOT EXISTS (SELECT 1 FROM datasets.version_record b "
        "WHERE b.subject_id = r.subject_id AND b.content_version = r.base_content_version) "
        "AND NOT EXISTS (SELECT 1 FROM datasets.version_revocation x "
        "WHERE x.subject_id = r.subject_id "
        "AND x.content_version IN (r.content_version, r.base_content_version)) "
        "AND NOT EXISTS (SELECT 1 FROM datasets.pinned_version_map m "
        "JOIN datasets.v2_version v ON v.id = m.new_version "
        "WHERE m.old_dataset = r.subject_id AND m.old_version = r.content_version) "
        f"AND {_may_have('r.trace', 'r.output_profile')} ORDER BY 1, 2",
        (CANONICAL_FRAME_MEDIA_TYPE, FRAME1_MEDIA_TYPE, FRAME1_MEDIA_TYPE, _forms(rows)),
    )
    return [
        _Stored(
            (cast(str, row["subject_id"]), cast(str, row["content_version"])),
            BaseVersion(
                trace=cast("Mapping[str, object]", row["trace"] or {}),
                profile=cast("Mapping[str, object]", row["output_profile"] or {}),
            ),
            copies=tuple(
                cast("tuple[str, str, str, int]", tuple(copy))
                for copy in cast("list[list[object]]", row["copies"])
            ),
        )
        for row in found
    ]


__all__ = ["Artifacts", "Matches", "find_matches", "unmatched"]
