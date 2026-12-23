"""The public versions that may show some rows of a version taken down.

`same_data` finds the versions tied to it by dataset, by equal rows or by derivation. A version of
another dataset can hold the same rows beside others, and nothing recorded ties the two. So this
search starts from what is public (`withdrawn_cards.PublicVersions`) and keeps a version
(`find_candidates`) when

- something that shows a version already named shows it too, or
- its record names a statistical variable of the versions taken down, or names none at all.

`compare` then counts the withdrawn rows each candidate's stored frame holds, and those that a
version found by `same_data` holds. Two rows are the same when their variable, places, period,
unit, measurement method, provenance and value are. An old frame can lack the unit or the
measurement method, so no equal row is no proof between a table that has one of these and a table
that has none. A place counts with its column when both
tables have the same place columns, and without it when they differ. A candidate whose rows were
not compared keeps the reason, so none is left out unsaid.

A takedown overwrites the files of what it withdraws, so `read_withdrawn` runs before that, and
after the withdrawal is committed.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence, Set
from dataclasses import dataclass, field, replace
from itertools import batched
from typing import Literal, Protocol, cast

from dfo_frame_grammar.grammar import (
    FACET_IDENTITY_COLUMNS,
    STAT_VAR_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
)

from dfo_apis.datasets.render.renditions import is_canonical_frame_rendering
from dfo_apis.datasets.serving.builds.keeping import file_location
from dfo_apis.datasets.wire.refusals.store_errors import (
    StoredFrameUnreadable,
    stored_frame_row_count,
    stored_frame_rows,
)
from dfo_apis.presentation.shares.withdrawn_cards import PublicVersions
from dfo_apis.stores.artifacts.errors import ArtifactIntegrityError, ArtifactNotFoundError
from dfo_apis.stores.artifacts.named import NamedReads, ObjectMissing
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import pinned_map, v2_versions
from dfo_apis.stores.database.pinned_map import VersionReference
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.dataset_records.snapshot import NO_FACTS, LiveSnapshotReader
from dfo_data_tools.materialise.output.formats import (
    CANONICAL_FRAME_MEDIA_TYPE,
    FRAME1_MEDIA_TYPE,
    RESERVED_FRAME_COLUMNS,
)

FILE_BYTES = 16 * 1024 * 1024
"""The largest stored frame read, on its recorded size."""
FILE_ROWS = 250_000
"""The most rows of one frame read, and of all the versions taken down together."""
COMPARED = 200
"""How many candidates have their rows read in one run."""
COMPARE_SECONDS = 120.0
"""How long the comparison starts new reads for."""
WITHDRAWN_SECONDS = 20.0
"""How long `read_withdrawn` starts new reads for, since the files stay until it ends."""

_IDS_PER_QUERY = 500
_DCID = "dcid:"
_ROW_COLUMNS = (
    STAT_VAR_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    *FACET_IDENTITY_COLUMNS,
    VALUE_COLUMN,
)

type Row = tuple[object, ...]
type Places = tuple[str, ...]
type Described = frozenset[int]
"""Which of `_ROW_COLUMNS` have a cell in at least one row of a frame."""
"""The place columns of a frame, sorted."""
type Verdict = Literal["overlaps", "may_overlap", "none"]


class Artifacts(Protocol):
    """The reads of `LiveArtifactStore` a comparison makes."""

    def get(self, *, artifact_digest: str, tier: Tier) -> bytes: ...

    def named_objects(self, tier: Tier) -> NamedReads: ...


class _Unread(Exception):
    """A version's rows were not read, for `reason`."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass
class WithdrawnRows:
    """The distinct `rows` of the versions taken down, by the place columns of their frame, and
    the `variables` in them as bare dcids. `read` has the versions read in full, and `unread`
    each version whose rows are missing here, with the reason. `described` has what the rows of
    each frame with a row give (`Described`)."""

    rows: dict[Places, set[Row]] = field(default_factory=dict)
    variables: set[str] = field(default_factory=set)
    read: set[str] = field(default_factory=set)
    unread: dict[str, str] = field(default_factory=dict)
    described: set[Described] = field(default_factory=set)
    _placed: dict[Places, set[Row]] = field(default_factory=dict)

    @property
    def count(self) -> int:
        return sum(map(len, self.rows.values()))

    def under_other_columns(self, places: Places) -> set[Row]:
        """The rows of the frames whose place columns are not `places`, `_without_columns`."""
        if places not in self._placed:
            self._placed[places] = {
                _without_columns(row)
                for columns, rows in self.rows.items()
                if columns != places
                for row in rows
            }
        return self._placed[places]


@dataclass(frozen=True)
class Candidate:
    """A public version that may show a withdrawn row. `dataset` is `None` for one with no stored
    record. `held` is whether something that shows a version already named shows it too, and
    `common` whether its record names one of the withdrawn variables, `None` when it names none.
    `names` are the version ids public content uses for it."""

    version: str
    dataset: str | None
    v2: bool
    common: bool | None
    names: frozenset[str] = frozenset()
    held: bool = False

    @property
    def reference(self) -> VersionReference:
        """How stored content names it. A v1 id is the digest of its rows, so two datasets can
        have the same one, and only the pair tells them apart."""
        return self.version if self.v2 or self.dataset is None else (self.dataset, self.version)


@dataclass(frozen=True)
class Candidates:
    """`found`, in the order to compare them, and how many public versions were left out because
    their recorded variables are all `other_variables`."""

    found: list[Candidate]
    other_variables: int


@dataclass(frozen=True)
class Compared:
    """How many withdrawn rows the `candidate` holds, of its own `rows`, both `None` when they
    were not compared. `reason` says why the answer is `may_overlap`."""

    candidate: Candidate
    verdict: Verdict
    shared: int | None = None
    rows: int | None = None
    reason: str | None = None


def read_withdrawn(
    store: DatasetStore, artifacts: Artifacts, versions: Sequence[VersionReference]
) -> WithdrawnRows:
    """The rows of the `versions` a takedown reaches. A v1 one is named by its pair, and recorded
    here by its version id."""
    withdrawn = WithdrawnRows()
    stop = time.monotonic() + WITHDRAWN_SECONDS
    for named in versions:
        version = named if isinstance(named, str) else named[1]
        try:
            if time.monotonic() > stop:
                raise _Unread("time_limit")
            columns, rows = _rows(
                *(
                    _v2_frame(store, artifacts, named)
                    if isinstance(named, str)
                    else _v1_frame(store, artifacts, *named)
                )
            )
            places, key = _row_key(columns)
            described: set[int] = set()
            room = FILE_ROWS - withdrawn.count + len(withdrawn.rows.get(places, ()))
            for row in rows:
                held = withdrawn.rows.setdefault(places, set())
                held.add(row_key := key(row))
                described |= _described(row_key)
                if len(held) > room:
                    raise _Unread("row_limit")
        except Exception as exc:
            withdrawn.unread[version] = _reason(exc)
            continue
        if described:
            withdrawn.described.add(frozenset(described))
        withdrawn.read.add(version)
    withdrawn.variables = {_bare(str(row[0])) for rows in withdrawn.rows.values() for row in rows}
    return withdrawn


def find_candidates(
    store: DatasetStore,
    public: PublicVersions,
    *,
    versions: Sequence[str],
    known: Set[VersionReference],
    also_listed: Iterable[str],
    unrecorded: Mapping[str, Set[str]],
    withdrawn: WithdrawnRows,
) -> Candidates:
    """The public versions to compare with the v2 `versions` taken down. `known` names those and
    every version the report has already named. What shows one of them, or is in `also_listed`,
    makes the other versions it shows candidates whatever their variables. `unrecorded` has the
    ids that show each version named with no stored record: such a version is left out only when
    nothing else shows its id, since another dataset can have the same one."""
    named = {ref if isinstance(ref, str) else ref[1] for ref in known}
    listed = set(also_listed).union(*(public.holders(version) for version in named))
    with store.transaction() as tx:
        recorded = _recorded_variables(tx, versions)
    variables = withdrawn.variables.union(*recorded.values())
    if any(each not in withdrawn.read and each not in recorded for each in versions):
        # The variables of a version with neither are unknown, so no record rules another out.
        variables = set()
    stored: dict[tuple[str | None, str], Candidate] = {}
    for ids in batched(sorted(public.versions), _IDS_PER_QUERY):
        with store.transaction() as tx:
            for each in _stored(tx, ids, variables):
                # Two batches can each have one of the ids that name a version.
                earlier = stored.get((each.dataset, each.version), each)
                stored[each.dataset, each.version] = replace(each, names=each.names | earlier.names)
    found: list[Candidate] = []
    left_out = 0
    for each in stored.values():
        if each.reference in known:
            continue
        shown = unrecorded.get(each.version)
        if each.dataset is None and shown and public.holders(each.version) <= shown:
            continue
        held = any(public.holders(name) & listed for name in each.names)
        candidate = replace(each, held=held, common=each.common if variables else None)
        if held or candidate.common is not False:
            found.append(candidate)
        else:
            left_out += 1
    found.sort(key=lambda each: (not each.held, not each.common, each.version, each.dataset or ""))
    return Candidates(found, left_out)


def compare(
    store: DatasetStore,
    artifacts: Artifacts | None,
    withdrawn: WithdrawnRows,
    candidates: Sequence[Candidate],
) -> list[Compared]:
    """Each of `candidates` with the withdrawn rows its stored frame holds."""
    stop = time.monotonic() + COMPARE_SECONDS
    # A v1 version id is the digest of its rows, so every dataset that has it has the same ones.
    read: dict[str, tuple[int, int, bool]] = {}
    tried = 0
    compared: list[Compared] = []
    for candidate in candidates:
        if artifacts is None or (withdrawn.unread and not withdrawn.rows):
            compared.append(Compared(candidate, "may_overlap", reason="withdrawn_rows_unread"))
            continue
        if candidate.version not in read:
            try:
                if candidate.dataset is None:
                    raise _Unread("no_record")
                if tried >= COMPARED:
                    raise _Unread("version_limit")
                if time.monotonic() > stop:
                    raise _Unread("time_limit")
                tried += 1
                frame = (
                    _v2_frame(store, artifacts, candidate.version)
                    if candidate.v2
                    else _v1_frame(store, artifacts, candidate.dataset, candidate.version)
                )
                read[candidate.version] = _shared(withdrawn, frame)
            except Exception as exc:
                compared.append(Compared(candidate, "may_overlap", reason=_reason(exc)))
                continue
        shared, rows, comparable = read[candidate.version]
        reason = None
        if not shared and withdrawn.unread:
            reason = "withdrawn_rows_unread"
        elif not shared and not comparable:
            reason = "different_columns"
        verdict: Verdict = "overlaps" if shared else "may_overlap" if reason else "none"
        compared.append(Compared(candidate, verdict, shared, rows, reason))
    return compared


def _shared(withdrawn: WithdrawnRows, frame: tuple[bytes, str, str]) -> tuple[int, int, bool]:
    """How many withdrawn rows `frame` holds, how many rows it has, and whether its place columns
    are those of every withdrawn frame and it gives what they give (`Described`), without which no
    equal row is no proof."""
    columns, rows = _rows(*frame)
    places, key = _row_key(columns)
    same_columns = withdrawn.rows.get(places, set())
    others = withdrawn.under_other_columns(places)
    found: set[Row] = set()
    count = 0
    described: set[int] = set()
    for row in rows:
        count += 1
        row_key = key(row)
        described |= _described(row_key)
        if row_key in same_columns or (others and _without_columns(row_key) in others):
            found.add(row_key)
    alike = not count or withdrawn.described <= {frozenset(described)}
    return len(found), count, alike and withdrawn.rows.keys() <= {places}


def _described(key: Row) -> set[int]:
    return {at for at in range(len(_ROW_COLUMNS)) if key[at] is not None}


def _rows(data: bytes, media_type: str, digest: str) -> tuple[tuple[str, ...], Iterable[Row]]:
    rows = stored_frame_row_count(data, media_type=media_type, digest=digest)
    if rows is not None and rows > FILE_ROWS:
        raise _Unread("row_limit")
    return stored_frame_rows(data, media_type=media_type, digest=digest)


def _row_key(columns: Sequence[str]) -> tuple[Places, Callable[[Row], Row]]:
    """The place columns of a frame with `columns`, and how two frames with the same ones compare
    a row: `_ROW_COLUMNS`, the variable first, then the place in each of those columns."""
    index = {column: at for at, column in enumerate(columns)}
    places = tuple(sorted(column for column in columns if column not in RESERVED_FRAME_COLUMNS))
    fixed = [index.get(column) for column in _ROW_COLUMNS]
    placed = [index[column] for column in places]

    def key(row: Row) -> Row:
        named = (None if row[at] is None else str(row[at]) for at in placed)
        return (*(None if at is None else row[at] for at in fixed), *named)

    return places, key


def _without_columns(key: Row) -> Row:
    """How two frames with different place columns compare the row `key`: its places in sorted
    order, since two datasets can give one place under different column names."""
    at = len(_ROW_COLUMNS)
    return (*key[:at], *sorted(cast(str, place) for place in key[at:] if place is not None))


def _v2_frame(store: DatasetStore, artifacts: Artifacts, version_id: str) -> tuple[bytes, str, str]:
    with store.transaction() as tx:
        version = v2_versions.get_version(tx, version_id)
    if version is None:
        raise _Unread("no_record")
    if (recorded := version.files.get("parquet")) is None:
        raise _Unread("no_file")
    if recorded.bytes > FILE_BYTES:
        raise _Unread("size_limit")
    tier, name = file_location(version, "parquet")
    data = artifacts.named_objects(tier).read(name)
    return data, CANONICAL_FRAME_MEDIA_TYPE, f"sha256:{recorded.sha256}"


def _v1_frame(
    store: DatasetStore, artifacts: Artifacts, dataset: str, version: str
) -> tuple[bytes, str, str]:
    """The first copy of the version's stored frame a bucket still has, its canonical frame before
    its frame1 document. A copy past retention counts, since its object can outlive it."""
    reader = LiveSnapshotReader(store=store, facts_stamp=NO_FACTS)
    copies = [
        location
        for location in reader.read_artifact_locations(dataset, version)
        if is_canonical_frame_rendering(location.rendering)
        or location.media_type == FRAME1_MEDIA_TYPE
    ]
    copies.sort(key=lambda location: location.media_type == FRAME1_MEDIA_TYPE)
    fitting = [location for location in copies if location.size_bytes <= FILE_BYTES]
    for location in fitting:
        try:
            data = artifacts.get(artifact_digest=location.artifact_digest, tier=Tier(location.tier))
        except (ArtifactNotFoundError, ArtifactIntegrityError):
            continue
        return data, location.media_type, location.artifact_digest
    raise _Unread("size_limit" if len(fitting) < len(copies) else "no_file")


def _reason(exc: Exception) -> str:
    """Why rows were not read. A driver's message can quote a row, so another error gives its
    type alone."""
    match exc:
        case _Unread():
            return exc.reason
        case ObjectMissing():
            return "no_file"
        case StoredFrameUnreadable():
            return "file_unreadable"
        case _:
            return type(exc).__name__


def _bare(dcid: str) -> str:
    return dcid.removeprefix(_DCID)


_TRACED = "'$.resolved_stat_vars[*].ref'"


def _recorded_variables(tx: Transaction, versions: Sequence[str]) -> dict[str, set[str]]:
    """The variables the record of each of `versions` names, without a version that names none."""
    rows = tx.fetch_all(
        "SELECT DISTINCT v.id, ref #>> '{}' AS ref FROM datasets.v2_version v, "
        f"jsonb_path_query(v.manifest -> 'trace', {_TRACED}) AS ref WHERE v.id = ANY(%s)",
        (list(versions),),
    )
    found: dict[str, set[str]] = {}
    for row in rows:
        found.setdefault(cast(str, row["id"]), set()).add(_bare(cast(str, row["ref"])))
    return found


def made_of(tx: Transaction, names: Collection[str]) -> dict[str, set[str]]:
    """What each of `names` that can have sums is made of: a v2 version (`cv_`) its inputs, and a v1
    one (`DATASET@VERSION`) that is not recorded as a cut the version it groups. A cut has rows of
    its base as they are, so its own rows say all."""
    pairs = [each.split("@") for each in names if "@" in each]
    rows = tx.fetch_all(
        "SELECT v.id AS name, i.value AS part FROM datasets.v2_version v "
        "CROSS JOIN LATERAL jsonb_each_text(v.inputs) i WHERE v.id = ANY(%s) "
        "UNION ALL SELECT r.subject_id || '@' || r.content_version, "
        "r.subject_id || '@' || r.base_content_version FROM datasets.version_record r "
        "JOIN unnest(%s::text[], %s::text[]) AS n(dataset, version) "
        "ON r.subject_id = n.dataset AND r.content_version = n.version "
        "WHERE r.base_content_version IS NOT NULL AND r.frame_summed IS NOT FALSE",
        (
            [each for each in names if "@" not in each],
            [dataset for dataset, _ in pairs],
            [version for _, version in pairs],
        ),
    )
    found: dict[str, set[str]] = {}
    for row in rows:
        found.setdefault(cast(str, row["name"]), set()).add(cast(str, row["part"]))
    return found


def _common(trace: str) -> str:
    """SQL for whether the JSON `trace` names one of a list of variables, null when it names
    none at all."""
    return (
        f"CASE WHEN jsonb_path_exists({trace}, {_TRACED}) THEN EXISTS (SELECT 1 "
        f"FROM jsonb_path_query({trace}, {_TRACED}) AS ref WHERE ref #>> '{{}}' = ANY(%s)) END"
    )


def _stored(tx: Transaction, ids: Sequence[str], variables: Set[str]) -> list[Candidate]:
    """The stored version each public id names, without the withdrawn ones. An old id mapped to a
    stored v2 version names that one."""
    wanted = [form for each in sorted(variables) for form in (each, _DCID + each)]
    mapped = tx.fetch_all(
        "SELECT old_dataset, old_version, new_version FROM datasets.pinned_version_map "
        "WHERE old_version = ANY(%s)",
        (list(ids),),
    )
    names: dict[str, set[str]] = {each: {each} for each in ids}
    for row in mapped:
        names.setdefault(cast(str, row["new_version"]), set()).add(cast(str, row["old_version"]))
    current = tx.fetch_all(
        f"SELECT v.id, v.dataset_id, {_common("v.manifest -> 'trace'")} AS common "
        "FROM datasets.v2_version v WHERE v.id = ANY(%s)",
        (wanted, list(names)),
    )
    held = {cast(str, row["id"]) for row in current}
    withdrawn = pinned_map.withdrawn_references(
        tx, {cast(str, row["new_version"]) for row in mapped}
    )
    moved = {
        (row["old_dataset"], row["old_version"]) for row in mapped if row["new_version"] in held
    }
    records = [
        row
        for row in tx.fetch_all(
            f"SELECT r.subject_id, r.content_version, {_common('r.trace')} AS common "
            "FROM datasets.version_record r WHERE r.content_version = ANY(%s)",
            (wanted, list(ids)),
        )
        if (row["subject_id"], row["content_version"]) not in moved
    ]
    accounted = (
        held
        | {cast(str, row["content_version"]) for row in records}
        | {
            cast(str, row["old_version"])
            for row in mapped
            if row["new_version"] in held | withdrawn
        }
    )
    found: dict[VersionReference, Candidate] = {}
    for row in current:
        version = cast(str, row["id"])
        found[version] = Candidate(
            version,
            cast(str, row["dataset_id"]),
            v2=True,
            common=cast("bool | None", row["common"]),
            names=frozenset(names[version]),
        )
    for row in records:
        dataset, version = cast(str, row["subject_id"]), cast(str, row["content_version"])
        found[dataset, version] = Candidate(
            version,
            dataset,
            v2=False,
            common=cast("bool | None", row["common"]),
            names=frozenset({version}),
        )
    for each in ids:
        if each not in accounted:
            found[each] = Candidate(each, None, v2=False, common=None, names=frozenset({each}))
    refused = pinned_map.withdrawn_references(tx, found.keys())
    return [candidate for reference, candidate in found.items() if reference not in refused]


__all__ = [
    "Artifacts",
    "Candidate",
    "Candidates",
    "Compared",
    "WithdrawnRows",
    "compare",
    "find_candidates",
    "made_of",
    "read_withdrawn",
]
