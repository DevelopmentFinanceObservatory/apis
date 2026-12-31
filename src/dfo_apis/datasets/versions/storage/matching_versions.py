"""The stored versions that have a source row an operator withdraws (`stores.database.withheld_rows`).

A build compares the rows it read with the withdrawn ones (`frames.withheld`). `find_matches` makes
the same comparison over what is stored, so a takedown reaches the row whatever dataset, year or
unit it is stored under. It reads the versions stored with rows:

- a v2 version with no inputs, and one whose input has no row any more
- a v1 version that groups or cuts no other, and one whose base has no record

A sum hides the rows it was made from, so one whose input or base is gone is `unread` unless its rows
match. An expired version is read when public content still shows it.

What is made from one of those is found by its record (`serving.builds.takedown`). A version is
read when the record lists a variable of the rows, or does not say which variables it has.

A version whose rows cannot be read proves nothing. It is `unread`, for an operator to settle. Any
other error of the bucket or the database is raised, since the search would not be whole.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime
from threading import Lock
from typing import Protocol, cast

import pyarrow as pa

from dfo_apis.datasets.frames.withheld import of_sources, refused_rows
from dfo_apis.datasets.store_errors import StoredFrameUnreadable, stored_frame_table
from dfo_apis.datasets.versions.storage.withheld_inputs import BaseVersion, stored_row, v2_base
from dfo_apis.stores.artifacts.errors import ArtifactIntegrityError, ArtifactNotFoundError
from dfo_apis.stores.artifacts.named import NamedReads, ObjectMissing
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import ops_proofs, v2_versions
from dfo_apis.stores.database.pinned_map import VersionReference
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.database.withheld_rows import WithheldRows
from dfo_apis.stores.dataset_records.trace_sources import source_refs_of
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.materialise.output.formats import (
    CANONICAL_FRAME_MEDIA_TYPE,
    FRAME1_MEDIA_TYPE,
)

FILE_BYTES = 32 * 1024 * 1024
"""The largest v1 file read, which is read whole. A larger one is `unread`."""

READERS = 4
"""How many files are read at once."""

LARGE_FILE_BYTES = 8 * 1024 * 1024
"""A v1 file is decoded whole, into many times its size, so one larger than this is read alone."""

_IDS_PER_QUERY = 200


class Artifacts(Protocol):
    """The reads of `LiveArtifactStore` a search makes."""

    def get(self, *, artifact_digest: str, tier: Tier) -> bytes: ...

    def named_objects(self, tier: Tier) -> NamedReads: ...


@dataclass(frozen=True)
class Matches:
    """The versions with a withdrawn row, each with the first one it `found`, and those whose rows
    could not be read, each with why. `compared` is how many were read. `closed` are the v1 versions
    revoked before that have one of the rows, and `closed_unread` those revoked before whose rows
    could not be read. Neither is public."""

    found: Mapping[VersionReference, WithheldRows]
    unread: Mapping[VersionReference, str]
    compared: int
    closed: frozenset[tuple[str, str]] = frozenset()
    closed_unread: Mapping[tuple[str, str], str] = field(default_factory=dict)


class _Unread(Exception):
    """Why the rows of a version cannot be compared."""


def _why(exc: Exception) -> str:
    """Why a version cannot be compared, for an error that its file explains. Any other error is
    raised again: a bucket that does not answer says nothing about the version."""
    if isinstance(exc, _Unread):
        return str(exc)
    # A damaged Parquet file raises a bare OSError, and a failed connection a subclass.
    damaged = isinstance(exc, ValueError | StoredFrameUnreadable | pa.ArrowException)
    if isinstance(exc, MemoryError) or not (
        damaged or type(exc) is OSError or isinstance(exc, KeyError | ObjectMissing)
    ):
        raise exc
    return "its file cannot be read" if damaged or type(exc) is OSError else _NO_FILE


_NO_FILE = "its file is no longer stored"
_NO_INPUT = "what it was made from is no longer stored"


@dataclass(frozen=True)
class _Stored:
    """A version to compare. `made` says that it groups, cuts or computes others, which are gone.
    `copies` are the frame files of a v1 one, by digest and tier, each with
    its media type and size, the canonical frame first."""

    reference: VersionReference
    base: BaseVersion
    copies: tuple[tuple[str, str, str, int], ...] = ()
    made: bool = False
    revoked: bool = False


def find_matches(
    store: DatasetStore,
    artifacts: Artifacts,
    rows: Collection[WithheldRows],
    *,
    index: CodeIndex | None,
    shown: Mapping[str, Collection[str]] | None = None,
    without: Collection[VersionReference] = (),
    until: datetime | None = None,
) -> Matches:
    """The versions, none of `without`, that are neither withdrawn nor revoked and have one of
    `rows`. `index` tells which tables a declared dataset is made of (`composites.can_be_from`).
    `shown` has each version that public content shows, with the ids that show it. An expired one is
    read, and one with no record is `unread`. An analysis, an `ocv_`, stands for the versions it was
    computed from. With `until`, when a block was lifted, a version whose source was read since, or
    that was issued again since, is left out. One imported since has the time its old frame was
    read, so it is compared."""
    skipped = set(without)
    reads = {tier: artifacts.named_objects(tier) for tier in Tier}

    def wanted(each: _Stored) -> bool:
        return each.reference not in skipped and bool(
            of_sources(rows, source_refs_of(each.base.trace), index)
        )

    with store.transaction() as tx:
        shown = _with_inputs(tx, shown or {})
        stored = [
            *filter(wanted, _v2_versions(tx, rows, shown, until)),
            *filter(wanted, _v1_versions(tx, rows, until)),
        ]
        lost = _without_record(tx, shown) - {
            each if isinstance(each, str) else each[1] for each in skipped
        }

    def compared(each: _Stored) -> WithheldRows | str | None:
        try:
            if isinstance(each.reference, str):
                found = stored_row(each.base, rows, reads=reads, index=index)
            else:
                found = refused_rows(
                    [_v1_table(each, artifacts)], rows, trace=each.base.trace, index=index
                )
        except Exception as exc:
            return _why(exc)
        return _NO_INPUT if found is None and each.made else found

    with ThreadPoolExecutor(READERS) as readers:
        results = list(zip(stored, readers.map(compared, stored), strict=True))
    standing = [(each.reference, how) for each, how in results if not each.revoked]
    revoked = [
        (each.reference, how)
        for each, how in results
        if each.revoked and not isinstance(each.reference, str)
    ]
    return Matches(
        found={each: how for each, how in standing if isinstance(how, WithheldRows)},
        unread={each: how for each, how in standing if isinstance(how, str)}
        | {
            each: f"no record of it is stored, and {', '.join(sorted(shown[each]))} shows it"
            for each in sorted(lost)
        },
        compared=sum(not isinstance(how, str) for _, how in standing),
        closed=frozenset(each for each, how in revoked if isinstance(how, WithheldRows)),
        closed_unread={each: how for each, how in revoked if isinstance(how, str)},
    )


def unmatched(
    bases: Iterable[BaseVersion],
    rows: Collection[WithheldRows],
    *,
    reads: Mapping[Tier, NamedReads],
    index: CodeIndex | None,
) -> list[WithheldRows]:
    """Those of `rows` that no stored row of `bases` matches. A base that cannot be read is judged by
    the variables and the sources of its record."""

    def has(base: BaseVersion, row: WithheldRows) -> bool:
        try:
            return stored_row(base, [row], reads=reads, index=index) is not None
        except Exception as exc:
            _why(exc)
        variables = base.variables
        return (variables is None or row.stat_var in variables) and bool(
            of_sources([row], source_refs_of(base.trace), index)
        )

    bases = list(bases)
    return [row for row in rows if not any(has(base, row) for base in bases)]


def row_of(
    version: v2_versions.Version,
    rows: Collection[WithheldRows],
    *,
    reads: Mapping[Tier, NamedReads],
    index: CodeIndex | None,
) -> WithheldRows | None:
    """The first of `rows` that a stored row of the v2 `version` itself matches, whatever it is made
    from. `None` when none does, or when its file cannot be read."""
    try:
        return stored_row(v2_base(version), rows, reads=reads, index=index)
    except Exception as exc:
        _why(exc)
    return None


_ONE_LARGE_FILE = Lock()


def _v1_table(stored: _Stored, artifacts: Artifacts) -> pa.Table:
    """The rows of a v1 version, from the first of its files that a bucket still has."""
    why = _NO_FILE
    for digest, tier, media_type, size in stored.copies:
        if size > FILE_BYTES:
            why = f"its file has more than {FILE_BYTES // 1024**2} MiB"
            continue
        with _ONE_LARGE_FILE if size > LARGE_FILE_BYTES else nullcontext():
            try:
                data = artifacts.get(artifact_digest=digest, tier=Tier(tier))
            except (ArtifactNotFoundError, ArtifactIntegrityError):
                continue
            return stored_frame_table(data, media_type=media_type, digest=digest)
    raise _Unread(why)


_NAMED_VARIABLES = "'$.resolved_stat_vars[*].ref'"


def _may_have(trace: str, profile: str) -> str:
    """SQL for whether a version with the JSON `trace` and `profile` can have a row for one of a
    list of variables, its one parameter: the trace has one, or it does not list every variable
    of the rows (`BaseVersion.variables`). A record with no trace lists none."""
    return (
        f"COALESCE((COALESCE({profile} ->> 'stat_vars_within_trace', '') <> 'true' "
        f"OR NOT jsonb_path_exists({trace}, {_NAMED_VARIABLES}) "
        f"OR EXISTS (SELECT 1 FROM jsonb_path_query({trace}, {_NAMED_VARIABLES}) AS ref "
        "WHERE ref #>> '{}' = ANY(%s))), true)"
    )


def _forms(rows: Collection[WithheldRows]) -> list[str]:
    """The two forms a record can give each variable in, with the prefix and without."""
    return [
        form for each in sorted({row.stat_var for row in rows}) for form in (each, f"dcid:{each}")
    ]


def _with_inputs(
    tx: Transaction, shown: Mapping[str, Collection[str]]
) -> dict[str, Collection[str]]:
    """`shown` with the versions that its analyses were computed from, at any depth, each with the
    ids that show the analysis."""
    analyses = sorted(each for each in shown if each.startswith("ocv_"))
    if not analyses:
        return dict(shown)
    rows = tx.fetch_all(
        "SELECT subject_id, content_version FROM datasets.version_record "
        "WHERE content_version = ANY(%s) UNION SELECT subject_id, content_version "
        "FROM datasets.frame_recipe WHERE content_version = ANY(%s)",
        (analyses, analyses),
    )
    frames = {(cast(str, row["subject_id"]), cast(str, row["content_version"])) for row in rows}
    found: dict[str, Collection[str]] = dict(shown)
    for (_, analysis), roots in ops_proofs.recipe_roots_of(tx, frames).items():
        for _, version in roots:
            found[version] = {*found.get(version, ()), *shown[analysis]}
    return found


def _without_record(tx: Transaction, shown: Collection[str]) -> set[str]:
    """Those of the `cv_` ids `shown` that no store has a version or a withdrawal of."""
    found = tx.fetch_all(
        "SELECT id FROM unnest(%s::text[]) AS given(id) WHERE starts_with(id, 'cv_') "
        "AND NOT EXISTS (SELECT 1 FROM datasets.v2_version v WHERE v.id = given.id) "
        "AND NOT EXISTS (SELECT 1 FROM datasets.withdrawal w WHERE w.version_id = given.id) "
        "AND NOT EXISTS (SELECT 1 FROM datasets.version_revocation x "
        "WHERE x.content_version = given.id) "
        "AND NOT EXISTS (SELECT 1 FROM datasets.version_record r "
        "WHERE r.content_version = given.id)",
        (sorted(shown),),
    )
    return {cast(str, row["id"]) for row in found}


def _issued_since(name: str) -> str:
    """SQL for whether the version `name` was issued again since an instant, its one parameter."""
    return (
        "EXISTS (SELECT 1 FROM datasets.withdrawal_ended e "
        f"WHERE e.closed = {name} AND e.ended_at >= %s::timestamptz)"
    )


def _v2_versions(
    tx: Transaction,
    rows: Collection[WithheldRows],
    shown: Collection[str],
    until: datetime | None,
) -> Iterator[_Stored]:
    """The rows of `_IDS_PER_QUERY` versions are read at a time, since a manifest can be large."""
    found = tx.fetch_all(
        "SELECT v.id FROM datasets.v2_version v WHERE "
        "(v.inputs = '{}'::jsonb OR EXISTS (SELECT 1 FROM jsonb_each_text(v.inputs) i "
        "LEFT JOIN datasets.v2_version b ON b.id = i.value WHERE b.id IS NULL)) "
        "AND NOT EXISTS (SELECT 1 FROM datasets.withdrawal w WHERE w.version_id = v.id) "
        # An expired version answers nobody, unless one is made from it or a share has its values.
        "AND (v.expires_at IS NULL OR v.expires_at > now() OR v.id = ANY(%s) OR EXISTS ("
        "SELECT 1 FROM datasets.v2_version d "
        "WHERE jsonb_path_query_array(d.inputs, '$.*') ? v.id)) "
        f"AND NOT COALESCE(v.read_at >= %s::timestamptz OR {_issued_since('v.id')}, false) "
        f"AND {_may_have("v.manifest -> 'trace'", "v.manifest -> 'output_profile'")} ORDER BY v.id",
        (sorted(shown), until, until, _forms(rows)),
    )
    ids = [cast(str, row["id"]) for row in found]
    for start in range(0, len(ids), _IDS_PER_QUERY):
        versions = v2_versions.get_versions(tx, ids[start : start + _IDS_PER_QUERY])
        for each, version in versions.items():
            yield _Stored(each, v2_base(version), made=bool(version.inputs))


def _v1_versions(
    tx: Transaction, rows: Collection[WithheldRows], until: datetime | None
) -> list[_Stored]:
    """A version that the map binds to a v2 one that is read is left out, a revoked one too: the v2
    one has its rows, and closes it. An analysis is judged by what it was computed from when it is read
    (`ops_proofs.trace_frames`)."""
    found = tx.fetch_all(
        "SELECT * FROM (SELECT r.subject_id, r.content_version, r.trace, r.output_profile, "
        "r.base_content_version IS NOT NULL AS made, EXISTS ("
        "SELECT 1 FROM datasets.version_revocation x WHERE x.subject_id = r.subject_id "
        "AND x.content_version IN (r.content_version, r.base_content_version)) AS revoked, ARRAY("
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
        f"AND {_may_have('r.trace', 'r.output_profile')}) r "
        "WHERE NOT EXISTS (SELECT 1 FROM datasets.pinned_version_map m "
        "JOIN datasets.v2_version v ON v.id = m.new_version "
        "WHERE m.old_dataset = r.subject_id AND m.old_version = r.content_version "
        "AND (v.expires_at IS NULL OR v.expires_at > now()) "
        "AND NOT EXISTS (SELECT 1 FROM datasets.withdrawal w WHERE w.version_id = v.id)) "
        f"AND NOT COALESCE({_issued_since("r.subject_id || '@' || r.content_version")}, false) "
        "ORDER BY 1, 2",
        (CANONICAL_FRAME_MEDIA_TYPE, FRAME1_MEDIA_TYPE, FRAME1_MEDIA_TYPE, _forms(rows), until),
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
            made=bool(row["made"]),
            revoked=bool(row["revoked"]),
        )
        for row in found
    ]


__all__ = ["Artifacts", "Matches", "find_matches", "row_of", "unmatched"]
