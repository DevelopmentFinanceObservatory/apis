"""The stored versions that have a source row an operator withdraws (`stores.database.withheld_rows`).

A build compares the rows it read with the withdrawn ones (`frames.withheld`). `find_matches` makes
the same comparison over what is stored, so a takedown reaches the row whatever dataset, year or
unit it is stored under. It reads the versions stored with rows:

- a v2 version with no inputs, and one whose input has no row any more
- a v1 version that groups or cuts no other, and one whose base has no record

A sum hides the rows it was made from, so one whose input or base is gone is `unread` unless its rows
match. An expired version is read when public content still shows it, a version is made from it, or a live
hold can keep it.

What is made from one of those is found by its record (`serving.builds.takedown`). A version is
read when the record lists a variable of the rows, or does not say which variables it has.

A version whose rows cannot be read proves nothing. It is `unread`, for an operator to settle. Any
other error of the bucket or the database is raised, since the search would not be whole.

The search takes no lock. The two tables are read in pages of `PAGE` ids, each in a short transaction
of its own, and the files of one page are compared before the next page is read. A search that passes
its time limit raises `SearchCutShort`. What is published while it runs was compared with the rows,
except a v1 version that a command copies to v2. The v1 table is read first, so that such a version is
read there or, once it is bound, in v2.

A v2 version whose inputs are all stored is left out, since it is closed with the one it was made from.
An input can be deleted while the search runs, so after the walk each version left out is looked up
again, and one that has lost an input is compared itself. The inputs of the others are
`Matches.inputs`. The takedown ends only when all of those are stored after it closed the matches
(`takedown.finish_search`), so a deletion later in the run is found too.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Collection, Generator, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from itertools import batched
from threading import Lock
from typing import NamedTuple, Protocol, cast

import pyarrow as pa
from dfo_frame_grammar.grammar import (
    REPORTING_ORGANISATION_COLUMN,
    STATUS_COLUMN,
    VALUE_COLUMN,
)

from dfo_apis.datasets.frames.withheld import of_sources, refused_rows
from dfo_apis.datasets.store_errors import StoredFrameUnreadable, stored_frame_table
from dfo_apis.datasets.versions.storage.withheld_inputs import (
    BaseVersion,
    stored_matches,
    stored_row,
    stored_rows,
    v2_base,
)
from dfo_apis.stores.artifacts.errors import ArtifactIntegrityError, ArtifactNotFoundError
from dfo_apis.stores.artifacts.named import NamedReads, ObjectMissing
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import ops_proofs, v2_versions, withdrawals
from dfo_apis.stores.database.pinned_map import VersionReference
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.database.withheld_rows import WithheldRows
from dfo_apis.stores.dataset_records.trace_sources import source_refs_of
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.materialise.output.formats import (
    CANONICAL_FRAME_MEDIA_TYPE,
    FRAME1_MEDIA_TYPE,
)
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate

FILE_BYTES = 32 * 1024 * 1024
"""The largest v1 file that is read whole. A larger frame1 document is `unread`."""

READERS = 4
"""How many files are read at once."""

LARGE_FILE_BYTES = 8 * 1024 * 1024
"""A v1 file is decoded whole, into many times its size, so one larger than this is read alone."""

PAGE = 200
"""How many ids a statement reads."""

SEARCH_TIME_LIMIT = timedelta(minutes=45)
"""How long a search may take unless its caller gives another limit. The maintenance job ends a run
after an hour, so the search is cut, and says so, before that."""

REPLACEMENT_ROWS = 100_000
"""How many rows of a replacement are held to compare their values. One with more is not compared."""

_SAME_VALUE = 1e-9
"""The relative difference below which two values are one figure, computed twice."""

# How long the statements of one page may take. It is shorter than the 30 s a store waits for a reply.
_PAGE_TIME_LIMIT = timedelta(seconds=25)

# The SQLSTATE of a statement past `statement_timeout`.
_QUERY_CANCELED = "57014"


class SearchCutShort(Exception):
    """The search passed its time limit, so versions were not compared."""


class Answer(NamedTuple):
    """What a version says of rows: the first one that a stored row of it `matched`, or why its rows were
    `not_checked`. With neither, all of its rows were compared and none matches."""

    matched: WithheldRows | None = None
    not_checked: str | None = None


class Artifacts(Protocol):
    """The reads of `LiveArtifactStore` a search makes."""

    def get(self, *, artifact_digest: str, tier: Tier) -> bytes: ...

    def named_objects(self, tier: Tier) -> NamedReads: ...


@dataclass(frozen=True)
class Matches:
    """The versions with a withdrawn row, each with the first one it `found`, and those whose rows
    could not be read, each with why. `compared` is how many were read. `closed` are the v1 versions
    revoked before that have one of the rows, and `closed_unread` those revoked before whose rows
    could not be read. Neither is public. `inputs` are the versions that those left out were made
    from."""

    found: Mapping[VersionReference, WithheldRows]
    unread: Mapping[VersionReference, str]
    compared: int
    closed: frozenset[tuple[str, str]] = frozenset()
    closed_unread: Mapping[tuple[str, str], str] = field(default_factory=dict)
    inputs: frozenset[str] = frozenset()


class _Unread(Exception):
    """Why the rows of a version cannot be compared."""


@contextmanager
def _reading_file() -> Generator[None]:
    """Raises `_Unread` for an error that the file of a version explains. Any other is raised as it is:
    a bucket that does not answer says nothing about the version."""
    try:
        yield
    except ObjectMissing as exc:
        raise _Unread(_NO_FILE) from exc
    # An Arrow error that says nothing of the file.
    except MemoryError:
        raise
    # A file without a column raises a `KeyError`.
    except (ValueError, KeyError, StoredFrameUnreadable, pa.ArrowException) as exc:
        raise _Unread(_DAMAGED) from exc
    except OSError as exc:
        # A damaged Parquet file raises a bare one, and a failed connection a subclass.
        if type(exc) is not OSError:
            raise
        raise _Unread(_DAMAGED) from exc


def _answer(read: Callable[[], WithheldRows | None]) -> Answer:
    """The answer of `read`, which compares stored rows."""
    try:
        with _reading_file():
            return Answer(read())
    except _Unread as exc:
        return Answer(not_checked=str(exc))


def _of_version(
    base: BaseVersion,
    copies: Sequence[_Copy],
    rows: Collection[WithheldRows],
    artifacts: Artifacts,
    reads: Mapping[Tier, NamedReads],
    index: CodeIndex | None,
) -> Answer:
    """What the stored rows of `base`, a v1 version with the files `copies` or a v2 one, say of `rows`.
    No file is read when the record of the version shows that no row can be of its variables and
    sources."""

    def read() -> WithheldRows | None:
        if base.v1 is not None:
            return refused_rows(
                _v1_tables(copies, artifacts, reads),
                rows,
                trace=base.trace,
                index=index,
                variables=base.variables,
            )
        try:
            return stored_row(base, rows, reads=reads, index=index)
        except KeyError as exc:
            if base.file is None:
                raise _Unread(_NO_FILE) from exc
            raise

    return _answer(read)


_NO_FILE = "its file is no longer stored"
_DAMAGED = "its file cannot be read"
_NO_INPUT = "what it was made from is no longer stored"


class _Copy(NamedTuple):
    """One stored frame file of a v1 version."""

    digest: str
    tier: str
    media_type: str
    size: int
    object_name: str


@dataclass(frozen=True)
class _Stored:
    """A version to compare. `made` says that it groups, cuts or computes others, which are gone.
    `copies` are the frame files of a v1 one, the canonical ones first."""

    reference: VersionReference
    base: BaseVersion
    copies: tuple[_Copy, ...] = ()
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
    time_limit: timedelta = SEARCH_TIME_LIMIT,
) -> Matches:
    """The versions, none of `without`, that are neither withdrawn nor revoked and have one of
    `rows`. `index` tells which tables a declared dataset is made of (`composites.can_be_from`).
    `shown` has each version that public content shows, with the ids that show it. An expired one is
    read, and one with no record is `unread`. An analysis, an `ocv_`, stands for the versions it was
    computed from. With `until`, when a block was lifted, a version whose source was read since, or
    that was issued again since, is left out. One imported since has the time its old frame was
    read, so it is compared.

    Raises:
        SearchCutShort: The search took longer than `time_limit`.
    """
    ends = time.monotonic() + time_limit.total_seconds()
    skipped = set(without)
    reads = {tier: artifacts.named_objects(tier) for tier in Tier}
    with _page_transaction(store, ends) as tx:
        # A version that expires while the search runs is public when it begins.
        began = withdrawals.database_clock(tx)
        shown = _with_inputs(tx, shown or {})
        lost = _without_record(tx, shown)

    def compared(each: _Stored) -> Answer:
        _time_left(ends)
        answer = _of_version(each.base, each.copies, rows, artifacts, reads, index)
        return Answer(not_checked=_NO_INPUT) if each.made and answer == Answer() else answer

    found: dict[VersionReference, WithheldRows] = {}
    unread: dict[VersionReference, str] = {}
    closed: set[tuple[str, str]] = set()
    closed_unread: dict[tuple[str, str], str] = {}
    count = 0
    judged = {each if isinstance(each, str) else each[1] for each in skipped}
    left_out: dict[str, Collection[str]] = {}
    with ThreadPoolExecutor(READERS) as readers:

        def compare(stored: Sequence[_Stored]) -> None:
            nonlocal count, judged
            judged |= {
                each if isinstance(each, str) else each[1] for each in (v.reference for v in stored)
            }
            wanted = [
                each
                for each in stored
                if each.reference not in skipped
                and of_sources(rows, source_refs_of(each.base.trace), index)
            ]
            for each, answer in zip(wanted, readers.map(compared, wanted), strict=True):
                name = each.reference
                if each.revoked and not isinstance(name, str):
                    if answer.matched is not None:
                        closed.add(name)
                    elif answer.not_checked is not None:
                        closed_unread[name] = answer.not_checked
                elif answer.not_checked is not None:
                    unread[name] = answer.not_checked
                else:
                    count += 1
                    if answer.matched is not None:
                        found[name] = answer.matched

        for read_page in (_v1_page, _v2_page):
            after: tuple[str, ...] | None = ("", "")
            while after is not None:
                with _page_transaction(store, ends) as tx:
                    page = read_page(tx, after, rows, shown, until, began)
                compare(page.stored)
                left_out |= page.left_out
                after = page.after
        for ids in batched(sorted(left_out), PAGE):
            with _page_transaction(store, ends) as tx:
                orphans = _stored_v2(tx, _without_an_input(tx, ids))
            compare(orphans)
            for each in orphans:
                del left_out[cast(str, each.reference)]
    # A version whose record went while the search ran can have gone before its page was read.
    with _page_transaction(store, ends) as tx:
        lost |= _without_record(tx, shown)
    for each in sorted(lost - judged):
        unread[each] = f"no record of it is stored, and {', '.join(sorted(shown[each]))} shows it"
    inputs = frozenset(each for its in left_out.values() for each in its)
    return Matches(found, unread, count, frozenset(closed), closed_unread, inputs)


def _time_left(ends: float) -> timedelta:
    if (left := ends - time.monotonic()) <= 0:
        raise SearchCutShort("the search passed its time limit")
    return timedelta(seconds=left)


@contextmanager
def _page_transaction(store: DatasetStore, ends: float) -> Generator[Transaction]:
    """A transaction for the statements of one page of a search that `ends` at a `time.monotonic`.

    Raises:
        SearchCutShort: The time of the search or of the page passed.
    """
    limit = min(_PAGE_TIME_LIMIT, _time_left(ends))
    try:
        with store.transaction() as tx:
            yield v2_versions.TimeLimited(tx, limit)
    except Exception as exc:
        if isinstance(exc, v2_versions.TimeLimitPassed) or extract_sqlstate(exc) == _QUERY_CANCELED:
            _time_left(ends)
            raise SearchCutShort("reading one page of the versions passed its time limit") from exc
        raise


def rows_checked(
    store: DatasetStore,
    artifacts: Artifacts,
    bases: Sequence[BaseVersion],
    rows: Collection[WithheldRows],
    *,
    index: CodeIndex | None,
) -> dict[WithheldRows, Answer]:
    """What the stored rows of `bases` say of each of `rows`, read from the files that a search reads.
    One that no row matches is `not_checked` when a base that can have it could not be read."""
    with store.transaction() as tx:
        copies = _copies_of(tx, {each.v1 for each in bases if each.v1 is not None})
    reads = {tier: artifacts.named_objects(tier) for tier in Tier}
    answers: dict[WithheldRows, Answer] = {}
    for row in rows:
        answers[row] = Answer()
        for base in bases:
            its = () if base.v1 is None else copies.get(base.v1, ())
            answer = _of_version(base, its, [row], artifacts, reads, index)
            if answer != Answer():
                answers[row] = answer
            if answer.matched is not None:
                break
    return answers


@dataclass(frozen=True)
class ReplacementRows:
    """What the values of a replacement say of the rows a takedown withdraws. `same` is the first of
    its rows that has the value of the version withdrawn, in words. `not_compared` is why some of its
    rows could not be compared. With neither, it has none of the rows, or has another value in each."""

    same: str | None = None
    not_compared: str | None = None


def replacement_rows(
    version: v2_versions.Version | None,
    better: v2_versions.Version,
    rows: Collection[WithheldRows],
    *,
    reads: Mapping[Tier, NamedReads],
    index: CodeIndex | None,
) -> ReplacementRows:
    """Compare each row of `better` that `rows` withdraw with the row of `version` that has the same
    variable, places, period, unit and facets.

    A `better` whose rows cannot be read has none here: the search names it.
    """
    try:
        with _reading_file():
            theirs: dict[tuple[str, ...], object] = {}
            for figure, value in _figures(better, rows, reads, index):
                theirs[figure] = value
                if len(theirs) > REPLACEMENT_ROWS:
                    return ReplacementRows(
                        not_compared=f"it has more than {REPLACEMENT_ROWS} of them"
                    )
    except _Unread:
        return ReplacementRows()
    if not theirs:
        return ReplacementRows()
    if version is None:
        return ReplacementRows(not_compared=_NO_FILE)
    left = set(theirs)
    try:
        with _reading_file():
            for figure, value in _figures(version, rows, reads, index):
                if figure not in left:
                    continue
                if _same_value(value, theirs[figure]):
                    return ReplacementRows(same=" ".join(figure))
                left.discard(figure)
    except _Unread as exc:
        return ReplacementRows(not_compared=str(exc))
    if left:
        return ReplacementRows(
            not_compared=f"the version withdrawn has no row for {' '.join(min(left))}"
        )
    return ReplacementRows()


_NOT_OF_THE_FIGURE = (VALUE_COLUMN, STATUS_COLUMN, REPORTING_ORGANISATION_COLUMN)


def _figures(
    version: v2_versions.Version,
    rows: Collection[WithheldRows],
    reads: Mapping[Tier, NamedReads],
    index: CodeIndex | None,
) -> Iterator[tuple[tuple[str, ...], object]]:
    """Each stored row of `version` that `rows` withdraw, as what it is a figure of and its value."""
    base = v2_base(version)
    if base.file is None:
        raise _Unread(_NO_FILE)
    for table in stored_matches(base, rows, reads=reads, index=index):
        for row in table.to_pylist():
            value = row[VALUE_COLUMN]
            yield (
                tuple(
                    f"{name}={str(cell).removeprefix('dcid:')}"
                    for name, cell in sorted(row.items())
                    if cell is not None and name not in _NOT_OF_THE_FIGURE
                ),
                value,
            )


def _same_value(one: object, other: object) -> bool:
    if isinstance(one, int | float) and isinstance(other, int | float):
        return one == other or math.isclose(one, other, rel_tol=_SAME_VALUE)
    return one == other


_ONE_LARGE_FILE = Lock()


def _v1_tables(
    copies: Sequence[_Copy], artifacts: Artifacts, reads: Mapping[Tier, NamedReads]
) -> Iterator[pa.Table]:
    """The rows of a v1 version, from the first of its files that a bucket still has. A canonical file
    that is too large to be read whole is read in batches."""
    why = _NO_FILE
    for digest, tier, media_type, size, object_name in copies:
        if size > FILE_BYTES and media_type == CANONICAL_FRAME_MEDIA_TYPE:
            try:
                yield from stored_rows(BaseVersion(file=(Tier(tier), object_name)), reads)
            except ObjectMissing:
                continue
            return
        if size > FILE_BYTES:
            why = f"its file has more than {FILE_BYTES // 1024**2} MiB"
            continue
        with _ONE_LARGE_FILE if size > LARGE_FILE_BYTES else nullcontext():
            try:
                data = artifacts.get(artifact_digest=digest, tier=Tier(tier))
            except (ArtifactNotFoundError, ArtifactIntegrityError):
                continue
            yield stored_frame_table(data, media_type=media_type, digest=digest)
            return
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
    found: dict[str, Collection[str]] = dict(shown)
    for ids in batched(analyses, PAGE):
        rows = tx.fetch_all(
            "SELECT subject_id, content_version FROM datasets.version_record "
            "WHERE content_version = ANY(%s) UNION SELECT subject_id, content_version "
            "FROM datasets.frame_recipe WHERE content_version = ANY(%s)",
            (list(ids), list(ids)),
        )
        frames = {(cast(str, row["subject_id"]), cast(str, row["content_version"])) for row in rows}
        for (_, analysis), roots in ops_proofs.recipe_roots_of(tx, frames).items():
            for _, version in roots:
                found[version] = {*found.get(version, ()), *shown[analysis]}
    return found


def _without_record(tx: Transaction, shown: Collection[str]) -> set[str]:
    """Those of the `cv_` ids `shown` that no store has a version or a withdrawal of."""
    return {
        cast(str, row["id"])
        for ids in batched(sorted(shown), PAGE)
        for row in tx.fetch_all(
            "SELECT id FROM unnest(%s::text[]) AS given(id) WHERE starts_with(id, 'cv_') "
            "AND NOT EXISTS (SELECT 1 FROM datasets.v2_version v WHERE v.id = given.id) "
            "AND NOT EXISTS (SELECT 1 FROM datasets.withdrawal w WHERE w.version_id = given.id) "
            "AND NOT EXISTS (SELECT 1 FROM datasets.version_revocation x "
            "WHERE x.content_version = given.id) "
            "AND NOT EXISTS (SELECT 1 FROM datasets.version_record r "
            "WHERE r.content_version = given.id)",
            (list(ids),),
        )
    }


def _issued_since(name: str) -> str:
    """SQL for whether the version `name` was issued again since an instant, its one parameter."""
    return (
        "EXISTS (SELECT 1 FROM datasets.withdrawal_ended e "
        f"WHERE e.closed = {name} AND e.ended_at >= %s::timestamptz)"
    )


class _Page(NamedTuple):
    """The versions to compare of one page of ids, and its last id, `None` when no page follows. An
    id whose version is not compared is still read, so that no statement looks for a match past the
    page. `left_out` has the inputs of each v2 version that is not compared because all are stored."""

    stored: list[_Stored]
    after: tuple[str, ...] | None
    left_out: Mapping[str, Collection[str]] = {}


# Whether an input of the v2 version `v` has no row.
_LOST_AN_INPUT = (
    "EXISTS (SELECT 1 FROM jsonb_each_text(v.inputs) i "
    "LEFT JOIN datasets.v2_version b ON b.id = i.value WHERE b.id IS NULL)"
)


def _without_an_input(tx: Transaction, ids: Sequence[str]) -> list[str]:
    """Those of the v2 versions `ids` that have lost an input and are not withdrawn."""
    rows = tx.fetch_all(
        f"SELECT v.id FROM datasets.v2_version v WHERE v.id = ANY(%s) AND {_LOST_AN_INPUT} "
        "AND NOT EXISTS (SELECT 1 FROM datasets.withdrawal w WHERE w.version_id = v.id)",
        (list(ids),),
    )
    return [cast(str, row["id"]) for row in rows]


def _stored_v2(tx: Transaction, ids: Sequence[str]) -> list[_Stored]:
    return [
        _Stored(each, v2_base(version), made=bool(version.inputs))
        for each, version in v2_versions.get_versions(tx, ids).items()
    ]


def _v2_page(
    tx: Transaction,
    after: tuple[str, ...],
    rows: Collection[WithheldRows],
    shown: Collection[str],
    until: datetime | None,
    began: datetime,
) -> _Page:
    page = tx.fetch_all(
        "WITH page AS MATERIALIZED (SELECT id, inputs, expires_at, read_at, manifest "
        "FROM datasets.v2_version WHERE id > %s ORDER BY id LIMIT %s) "
        "SELECT v.id, v.inputs, wanted.* FROM page v LEFT JOIN LATERAL ("
        # An expired version answers nobody, unless one is made from it, a share has its values
        # (`shown`), or a keep that has not ended can bring it back.
        "SELECT v.expires_at IS NULL OR v.expires_at > %s::timestamptz OR EXISTS ("
        "SELECT 1 FROM datasets.v2_version d "
        "WHERE jsonb_path_query_array(d.inputs, '$.*') ? v.id) OR EXISTS ("
        "SELECT 1 FROM datasets.hold h WHERE h.version_id = v.id AND h.released_at IS NULL) AS live, "
        f"v.inputs = '{{}}'::jsonb OR {_LOST_AN_INPUT} AS alone "
        "WHERE NOT EXISTS (SELECT 1 FROM datasets.withdrawal w WHERE w.version_id = v.id) "
        f"AND NOT COALESCE(v.read_at >= %s::timestamptz OR {_issued_since('v.id')}, false) "
        f"AND {_may_have("v.manifest -> 'trace'", "v.manifest -> 'output_profile'")}"
        ") wanted ON true ORDER BY v.id",
        (after[0], PAGE, began, until, until, _forms(rows)),
    )
    # `live` is null for a version that cannot have the rows.
    read = [row for row in page if row["live"] or (row["live"] is not None and row["id"] in shown)]
    return _Page(
        _stored_v2(tx, [cast(str, row["id"]) for row in read if row["alone"]]),
        (cast(str, page[-1]["id"]),) if len(page) == PAGE else None,
        {
            cast(str, row["id"]): tuple(cast("Mapping[str, str]", row["inputs"]).values())
            for row in read
            if not row["alone"]
        },
    )


def _copies_of(
    tx: Transaction, pairs: Collection[tuple[str, str]]
) -> dict[tuple[str, str], tuple[_Copy, ...]]:
    """The stored frame files of each v1 version of `pairs`, the canonical ones first."""
    if not pairs:
        return {}
    datasets, versions = zip(*sorted(pairs), strict=True)
    rows = tx.fetch_all(
        "SELECT given.dataset, given.version, ARRAY(SELECT jsonb_build_array("
        "a.artifact_digest, l.tier, a.media_type, i.size_bytes, l.object_name) "
        "FROM datasets.version_artifact a "
        "JOIN datasets.artifact_location l ON l.artifact_digest = a.artifact_digest "
        "JOIN datasets.artifact_inventory i ON i.artifact_digest = a.artifact_digest "
        "WHERE a.subject_id = given.dataset AND a.content_version = given.version "
        'AND ((a.media_type = %s AND a.rendering = \'{"format": "frame"}\'::jsonb) '
        "OR a.media_type = %s) ORDER BY a.media_type = %s, l.tier) AS copies "
        "FROM unnest(%s::text[], %s::text[]) AS given(dataset, version)",
        (
            CANONICAL_FRAME_MEDIA_TYPE,
            FRAME1_MEDIA_TYPE,
            FRAME1_MEDIA_TYPE,
            list(datasets),
            list(versions),
        ),
    )
    return {
        (cast(str, row["dataset"]), cast(str, row["version"])): tuple(
            _Copy(*cast("tuple[str, str, str, int, str]", tuple(copy)))
            for copy in cast("list[list[object]]", row["copies"])
        )
        for row in rows
    }


def _v1_page(
    tx: Transaction,
    after: tuple[str, ...],
    rows: Collection[WithheldRows],
    shown: Collection[str],
    until: datetime | None,
    began: datetime,
) -> _Page:
    """A version that the map binds to a v2 one that is read is left out, a revoked one too: the v2
    one has its rows, and closes it. An analysis is judged by what it was computed from when it is read
    (`ops_proofs.trace_frames`). A v1 version does not expire, so `shown` adds none."""
    page = tx.fetch_all(
        "WITH page AS MATERIALIZED (SELECT subject_id, content_version, base_content_version, "
        "trace, output_profile FROM datasets.version_record "
        "WHERE (subject_id, content_version) > (%s, %s) "
        "ORDER BY subject_id, content_version LIMIT %s) "
        "SELECT r.subject_id, r.content_version, wanted.* FROM page r LEFT JOIN LATERAL ("
        "SELECT r.trace, r.output_profile, r.base_content_version IS NOT NULL AS made, EXISTS ("
        "SELECT 1 FROM datasets.version_revocation x WHERE x.subject_id = r.subject_id "
        "AND x.content_version IN (r.content_version, r.base_content_version)) AS revoked "
        "WHERE starts_with(r.subject_id, 'spec_') "
        "AND NOT EXISTS (SELECT 1 FROM datasets.version_record b "
        "WHERE b.subject_id = r.subject_id AND b.content_version = r.base_content_version) "
        f"AND {_may_have('r.trace', 'r.output_profile')} "
        "AND NOT EXISTS (SELECT 1 FROM datasets.pinned_version_map m "
        "JOIN datasets.v2_version v ON v.id = m.new_version "
        "WHERE m.old_dataset = r.subject_id AND m.old_version = r.content_version "
        "AND (v.expires_at IS NULL OR v.expires_at > %s::timestamptz) "
        "AND NOT EXISTS (SELECT 1 FROM datasets.withdrawal w WHERE w.version_id = v.id)) "
        f"AND NOT COALESCE({_issued_since("r.subject_id || '@' || r.content_version")}, false)"
        ") wanted ON true ORDER BY r.subject_id, r.content_version",
        (
            *after,
            PAGE,
            _forms(rows),
            began,
            until,
        ),
    )
    names = [(cast(str, row["subject_id"]), cast(str, row["content_version"])) for row in page]
    # `made` is null for a version that is left out.
    wanted = {name for name, row in zip(names, page, strict=True) if row["made"] is not None}
    copies = _copies_of(tx, wanted)
    stored = [
        _Stored(
            name,
            BaseVersion(
                trace=cast("Mapping[str, object]", row["trace"] or {}),
                profile=cast("Mapping[str, object]", row["output_profile"] or {}),
                v1=name,
            ),
            copies=copies.get(name, ()),
            made=bool(row["made"]),
            revoked=bool(row["revoked"]),
        )
        for name, row in zip(names, page, strict=True)
        if name in wanted
    ]
    return _Page(stored, names[-1] if len(page) == PAGE else None)


__all__ = [
    "SEARCH_TIME_LIMIT",
    "Answer",
    "Artifacts",
    "Matches",
    "ReplacementRows",
    "SearchCutShort",
    "find_matches",
    "replacement_rows",
    "rows_checked",
]
