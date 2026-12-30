"""The public versions that may show some rows of a version taken down.

`same_data` finds the versions tied to it by dataset, by equal rows or by derivation. A version of
another dataset can hold the same rows beside others, and nothing recorded ties the two. So this
search starts from what is public (`withdrawn_cards.PublicVersions`) and keeps a version
(`find_candidates`) when

- something that shows a version already named shows it too, or
- its record names a statistical variable of the versions taken down, or names none at all.

`compare` then counts the withdrawn rows each candidate's stored frame holds, and those that a
version found by `same_data` holds. Two rows are the same when their variable, places, period,
unit, measurement method, provenance and value are. A place counts with its column when both
tables have the same place columns, and without it when they differ.

No equal row is little proof: a sum can hold a withdrawn figure, and a converted, rounded or
rescaled copy shows it as another value. A table with other place columns can hold it under other
places, so only its variables tell the two apart. `compare` says `none` of a base version only by
the one rule of `_doubt`, and of a v2 version made of others only when that rule proves it of every
base version under it (`Origins`). It gives the reason for each other one, so none is left out
unsaid.

A takedown overwrites the files of what it withdraws, so `read_withdrawn` runs before that, and
after the withdrawal is committed.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Mapping, Sequence, Set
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
from dfo_apis.datasets.store_errors import (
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
from dfo_apis.stores.database.same_data import TRACED_VARIABLES, names_variable, variable_forms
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
"""How many versions have their rows read in one run, the candidates and those they are made of."""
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
"""The place columns of a frame, sorted."""
type Verdict = Literal["overlaps", "may_overlap", "none"]

MADE_OF_OTHERS = "made_of_others"
"""The reason of a candidate that is not cleared for what it, or a version taken down, is made of."""
LIMITS = frozenset({"version_limit", "time_limit"})
"""The reasons of a candidate that `compare` did not reach, or whose inputs it did not."""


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
    each version whose rows are missing here, with the reason. `bases` are those of the versions
    that a record says are made of no other, `derived` those it says are, and `subjects` what the
    rows of `bases` are for (`_subject`), by their place columns. `base_variables` are the variables
    of those rows, with `None` for a row that names none."""

    rows: dict[Places, set[Row]] = field(default_factory=dict)
    variables: set[str] = field(default_factory=set)
    read: set[str] = field(default_factory=set)
    unread: dict[str, str] = field(default_factory=dict)
    bases: set[str] = field(default_factory=set)
    derived: set[str] = field(default_factory=set)
    subjects: dict[Places, set[Row]] = field(default_factory=dict)
    base_variables: set[object] = field(default_factory=set)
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
    were not read. `other_values` of its other rows are for the variable, places and period of a
    withdrawn one. `reason` says why the answer is `may_overlap`. For a candidate made of others,
    `uncleared` is the first base version under it that is not proved clean, with why."""

    candidate: Candidate
    verdict: Verdict
    shared: int | None = None
    rows: int | None = None
    reason: str | None = None
    other_values: int | None = None
    uncleared: tuple[str, str] | None = None


@dataclass(frozen=True)
class Origins:
    """Where the figures of the candidates come from. `alone` are the references of the base
    versions, candidates or under one, that no version taken down was made from. `bases` has, for
    each v2 candidate made of others, the versions at the end of its recorded inputs, at any depth.
    `unusable` are those of them that prove nothing, each with why: `no_record`, whose own inputs
    are unknown, or `expired`."""

    alone: Set[VersionReference] = frozenset()
    bases: Mapping[str, Set[str]] = field(default_factory=dict)
    unusable: Mapping[str, str] = field(default_factory=dict)


def read_withdrawn(
    store: DatasetStore, artifacts: Artifacts, versions: Sequence[VersionReference]
) -> WithdrawnRows:
    """The rows of the `versions` a takedown reaches. A v1 one is named by its pair, and recorded
    here by its version id. Base versions come first, so that a limit leaves out the others."""
    withdrawn = WithdrawnRows()
    stop = time.monotonic() + WITHDRAWN_SECONDS
    with store.transaction() as tx:
        base = base_versions(tx, versions)
    for named in sorted(versions, key=lambda each: not base.get(each)):
        version = named if isinstance(named, str) else named[1]
        if named in base:
            (withdrawn.bases if base[named] else withdrawn.derived).add(version)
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
            subjects = withdrawn.subjects.setdefault(places, set()) if base.get(named) else None
            room = FILE_ROWS - withdrawn.count + len(withdrawn.rows.get(places, ()))
            for row in rows:
                held = withdrawn.rows.setdefault(places, set())
                held.add(row_key := key(row))
                if subjects is not None:
                    subjects.add(_subject(row_key))
                    withdrawn.base_variables.add(row_key[0])
                if len(held) > room:
                    raise _Unread("row_limit")
        except Exception as exc:
            withdrawn.unread[version] = _reason(exc)
            continue
        withdrawn.read.add(version)
    withdrawn.variables = {str(row[0]) for rows in withdrawn.rows.values() for row in rows}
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
    *,
    origins: Origins,
    accepted: Set[Candidate] = frozenset(),
) -> list[Compared]:
    """Each of `candidates` with the withdrawn rows its stored frame holds. `origins` says what each
    is made of (`trace_origins`). The rows of an `accepted` one are not read for itself, so a repeat
    of the run gets to those past the limits. The rows of a version are read once, whether it is a
    candidate, a base version under some, or both."""
    if artifacts is None or (withdrawn.unread and not withdrawn.rows):
        return [
            Compared(
                each,
                "may_overlap",
                reason="accepted" if each in accepted else "withdrawn_rows_unread",
            )
            for each in candidates
        ]
    stop = time.monotonic() + COMPARE_SECONDS
    # A v1 version id is the digest of its rows, so every dataset that has it has the same ones.
    read: dict[str, _Shared] = {}
    unread: dict[VersionReference, str] = {}
    tried = 0

    def rows_of(reference: VersionReference) -> _Shared | str:
        """What the rows of a version hold, or why they were not read."""
        nonlocal tried
        version = reference if isinstance(reference, str) else reference[1]
        if version not in read and reference not in unread:
            try:
                if tried >= COMPARED:
                    raise _Unread("version_limit")
                if time.monotonic() > stop:
                    raise _Unread("time_limit")
                tried += 1
                frame = (
                    _v2_frame(store, artifacts, reference)
                    if isinstance(reference, str)
                    else _v1_frame(store, artifacts, *reference)
                )
                read[version] = _shared(withdrawn, frame)
            except Exception as exc:
                unread[reference] = _reason(exc)
        return read[version] if version in read else unread[reference]

    def uncleared(bases: Set[str]) -> tuple[str, str] | None:
        """The first of `bases` that is not proved clean, with why. Those that need no read of
        their own come first, since one is enough."""
        unproved = bases - (origins.alone - origins.unusable.keys())
        for base in sorted(bases, key=lambda each: (each not in unproved, each not in read, each)):
            if (why := origins.unusable.get(base)) is None:
                if base not in origins.alone:
                    why = "withdrawn_made_from_it"
                elif isinstance(found := rows_of(base), str):
                    why = found
                else:
                    why = "some_rows" if found.shared else _doubt(withdrawn, found, alone=True)
            if why is not None:
                return base, why
        return None

    compared: list[Compared] = []
    for candidate in candidates:
        if candidate in accepted:
            compared.append(Compared(candidate, "may_overlap", reason="accepted"))
            continue
        found = "no_record" if candidate.dataset is None else rows_of(candidate.reference)
        if isinstance(found, str):
            compared.append(Compared(candidate, "may_overlap", reason=found))
            continue
        reason = doubtful = None
        bases = origins.bases.get(candidate.version) if candidate.v2 else None
        if found.shared:
            verdict: Verdict = "overlaps"
        else:
            if not bases:
                reason = _doubt(withdrawn, found, alone=candidate.reference in origins.alone)
            elif (reason := _unprovable(withdrawn)) is None:
                doubtful = uncleared(bases)
                if doubtful is not None:
                    reason = doubtful[1] if doubtful[1] in LIMITS else MADE_OF_OTHERS
            verdict = "may_overlap" if reason else "none"
        compared.append(
            Compared(
                candidate, verdict, found.shared, found.rows, reason, found.other_values, doubtful
            )
        )
    return compared


@dataclass(frozen=True)
class _Shared:
    """How many withdrawn rows a frame holds, how many rows it has, whether a row of it or of the
    withdrawn base versions names no variable, whether it has a variable of theirs while one of them
    has other place columns (`_doubt`), and `Compared.other_values`."""

    shared: int
    rows: int
    unnamed: bool
    under_other_columns: bool
    other_values: int


def _unprovable(withdrawn: WithdrawnRows) -> str | None:
    """Why the versions taken down clear no version, `None` when they can. Their figures are those
    of the base versions among them, so there has to be one, and the rows of each have to be read to
    the end. The figures of a derived one come from a base, so its own rows take no part. When its
    base stands (`trace_origins`), that base, and all that is made of it, is not cleared."""
    if withdrawn.unread.keys() - withdrawn.derived:
        return "withdrawn_rows_unread"
    return None if withdrawn.bases else MADE_OF_OTHERS


def _doubt(withdrawn: WithdrawnRows, found: _Shared, *, alone: bool) -> str | None:
    """Why a base version with no withdrawn row can still hold a withdrawn figure, `None` when it is
    proved that it does not. That takes all of these:

    - it is a base version, and no version taken down was made from it (`alone`)
    - the versions taken down can clear one (`_unprovable`)
    - each row of it, and of the base versions taken down, names its variable
    - it has the place columns of each base version taken down, or no row for a variable of theirs.
      Under other columns the places do not compare, so a row for one of their variables can hold the
      withdrawn figure
    - it has no row for the variable, places and period of one of theirs. With one, whatever its
      unit, method, provenance and value, it can hold the withdrawn figure in another form

    A v2 version made of others computes each figure from the rows of its inputs, and its id hashes
    the id of each. So it holds no withdrawn figure when this proves it of every base version under
    it, whatever its own columns, places and variables are (`compare`)."""
    if (reason := _unprovable(withdrawn)) is not None:
        return reason
    if not alone:
        return MADE_OF_OTHERS
    if found.unnamed:
        return "no_variable"
    if found.under_other_columns:
        return "different_columns"
    return "same_series_and_period" if found.other_values else None


def _subject(key: Row) -> Row:
    """What the row `key` is for: its variable, its period, and its place in each column."""
    return (*key[:2], *key[len(_ROW_COLUMNS) :])


def _shared(withdrawn: WithdrawnRows, frame: tuple[bytes, str, str]) -> _Shared:
    columns, rows = _rows(*frame)
    places, key = _row_key(columns)
    same_columns = withdrawn.rows.get(places, set())
    others = withdrawn.under_other_columns(places)
    subjects = withdrawn.subjects.get(places, set())
    variables: set[object] = set()
    found: set[Row] = set()
    count = other_values = 0
    for row in rows:
        count += 1
        row_key = key(row)
        variables.add(row_key[0])
        if row_key in same_columns or (others and _without_columns(row_key) in others):
            found.add(row_key)
        elif _subject(row_key) in subjects:
            other_values += 1
    theirs = withdrawn.base_variables
    return _Shared(
        shared=len(found),
        rows=count,
        unnamed=None in variables | theirs,
        under_other_columns=not (
            variables.isdisjoint(theirs) or withdrawn.subjects.keys() <= {places}
        ),
        other_values=other_values,
    )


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
        named = (None if row[at] is None else _bare(str(row[at])) for at in placed)
        return (*(None if at is None else _cell(row[at]) for at in fixed), *named)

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


def _cell(value: object) -> object:
    return _bare(value) if isinstance(value, str) else value


def _recorded_variables(tx: Transaction, versions: Sequence[str]) -> dict[str, set[str]]:
    """The variables the record of each of `versions` names, without a version that names none."""
    rows = tx.fetch_all(
        "SELECT DISTINCT v.id, ref #>> '{}' AS ref FROM datasets.v2_version v, "
        f"jsonb_path_query(v.manifest -> 'trace', {TRACED_VARIABLES}) AS ref WHERE v.id = ANY(%s)",
        (list(versions),),
    )
    found: dict[str, set[str]] = {}
    for row in rows:
        found.setdefault(cast(str, row["id"]), set()).add(_bare(cast(str, row["ref"])))
    return found


def base_versions(
    tx: Transaction, versions: Iterable[VersionReference]
) -> dict[VersionReference, bool]:
    """Whether each of `versions` is a base version, which has figures of its own: a v2 one with
    no input, or a v1 one that groups or cuts no other, is no analysis and has no recipe. One with
    no record is left out."""
    named = set(versions)
    pairs = [each for each in named if not isinstance(each, str)]
    rows = tx.fetch_all(
        "SELECT NULL AS dataset, v.id AS version, v.inputs = '{}'::jsonb AS base "
        "FROM datasets.v2_version v WHERE v.id = ANY(%s) "
        "UNION ALL SELECT r.subject_id, r.content_version, r.base_content_version IS NULL "
        "AND NOT starts_with(r.subject_id, 'ops_') AND NOT EXISTS (SELECT 1 "
        "FROM datasets.frame_recipe f WHERE f.subject_id = r.subject_id "
        "AND f.content_version = r.content_version) FROM datasets.version_record r "
        "JOIN unnest(%s::text[], %s::text[]) AS n(dataset, version) "
        "ON r.subject_id = n.dataset AND r.content_version = n.version",
        (
            [each for each in named if isinstance(each, str)],
            [dataset for dataset, _ in pairs],
            [version for _, version in pairs],
        ),
    )
    found: dict[VersionReference, bool] = {}
    for row in rows:
        dataset, version = cast("str | None", row["dataset"]), cast(str, row["version"])
        found[version if dataset is None else (dataset, version)] = cast(bool, row["base"])
    return found


def trace_origins(
    tx: Transaction, candidates: Iterable[Candidate], taken: Set[VersionReference]
) -> Origins:
    """What the `candidates` are made of, when the versions in `taken` are taken down.

    A v1 grouping, cut or analysis is in neither `alone` nor `bases`, so no run clears it. The record
    of an analysis names an input by a version id that datasets share, and can leave one out, which
    nothing tells (`ops_proofs.frames_without_inputs` accepts a record that lists any). The inputs
    of a v2 version are written with it and are part of its id."""
    named = {each.reference for each in candidates}
    bases: dict[str, set[str]] = {}
    unusable: dict[str, str] = {}
    for row in tx.fetch_all(
        "WITH RECURSIVE under(root, id) AS ("
        "SELECT v.id, v.id FROM datasets.v2_version v WHERE v.id = ANY(%s) "
        "UNION SELECT under.root, i.value FROM under "
        "JOIN datasets.v2_version v ON v.id = under.id "
        "CROSS JOIN LATERAL jsonb_each_text(v.inputs) i) "
        "SELECT under.root, under.id, v.id IS NOT NULL AS recorded, "
        "coalesce(v.expires_at <= now(), false) AS expired "
        "FROM under LEFT JOIN datasets.v2_version v ON v.id = under.id "
        "WHERE under.id <> under.root AND (v.id IS NULL OR v.inputs = '{}'::jsonb)",
        ([each for each in named if isinstance(each, str)],),
    ):
        base = cast(str, row["id"])
        bases.setdefault(cast(str, row["root"]), set()).add(base)
        if not row["recorded"]:
            unusable[base] = "no_record"
        elif row["expired"]:
            unusable[base] = "expired"
    standing = base_versions(tx, named.union(*bases.values()))
    v2 = sorted(each for each in taken if isinstance(each, str))
    pairs = [each for each in taken if not isinstance(each, str)]
    grouped = tx.fetch_all(
        "SELECT r.subject_id AS dataset, r.base_content_version AS version "
        "FROM datasets.version_record r JOIN unnest(%s::text[], %s::text[]) AS n(dataset, version) "
        "ON r.subject_id = n.dataset AND r.content_version = n.version "
        "WHERE r.base_content_version IS NOT NULL",
        ([dataset for dataset, _ in pairs], [version for _, version in pairs]),
    )
    parts: set[VersionReference] = {*v2_versions.input_closure(tx, v2)}
    parts |= {(cast(str, row["dataset"]), cast(str, row["version"])) for row in grouped}
    alone = {reference for reference, is_base in standing.items() if is_base} - parts
    return Origins(alone, bases, unusable)


def _stored(tx: Transaction, ids: Sequence[str], variables: Set[str]) -> list[Candidate]:
    """The stored version each public id names, without the withdrawn ones. An old id mapped to a
    stored v2 version names that one."""
    wanted = variable_forms(variables)
    mapped = tx.fetch_all(
        "SELECT old_dataset, old_version, new_version FROM datasets.pinned_version_map "
        "WHERE old_version = ANY(%s)",
        (list(ids),),
    )
    names: dict[str, set[str]] = {each: {each} for each in ids}
    for row in mapped:
        names.setdefault(cast(str, row["new_version"]), set()).add(cast(str, row["old_version"]))
    current = tx.fetch_all(
        f"SELECT v.id, v.dataset_id, {names_variable("v.manifest -> 'trace'")} AS common "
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
            f"SELECT r.subject_id, r.content_version, {names_variable('r.trace')} AS common "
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
    "LIMITS",
    "MADE_OF_OTHERS",
    "Artifacts",
    "Candidate",
    "Candidates",
    "Compared",
    "Origins",
    "WithdrawnRows",
    "base_versions",
    "compare",
    "find_candidates",
    "read_withdrawn",
    "trace_origins",
]
