"""Rewrite the stored member sentences of `coverage_below_scope` into counts and fields.

A group mint once named the members its facet election did not count in one sentence,
`"No observations were served for dcid:a, dcid:b and 3 more, which hold none at the observation
period the other members serve"` (`dfo_apis.stores.dataset_records.warning_formats.MEMBER_SENTENCE`). A mint now
classifies them (`group_facets.classify_uncounted`) into those off cadence, those out of the
requested years and those with no facet of the elected group, gives each category a separate
count and sentence (`finish.member_sentences`), and names them in `off_cadence_members`,
`out_of_window_members` and `unserved_members` beside `member_count` (`finish.member_fields`).
This task rewrites each stored warning with the old sentence that way, in the `warnings`
column and in the `warnings` of `immutable_body`, which encodes the same facts for an image
that reads bodies (`manifest.version_body`). This image reads the column alone
(`manifest.stored_manifest`). It selects a row whose column or body has the old sentence and
rewrites each of the two from its stored value, so a body that differs from its column is
rewritten as it stands. It rewrites no other format: `datasets-maintenance rewrite-warnings`
(`dfo_apis.stores.dataset_records.warning_formats.rewrite_old_formats`) rewrites the rest.

For one version row, the old sentence names the first five members it left out, in the
trace's dcid order, and counts K in all. The members with no observation are those the
trace records with an `observation_count` of 0. The task probes every member's facets as the
mint did (`facets.probe_collection_candidates`, under the definition's read scope), each
request with the dataset the trace's provenance selection elected when the code index
resolves the definition (`facets.dataset_candidates`), and rebuilds the mint's selections
from `trace.facets` and `trace.continuations` as every trace reader reads them
(`continued_series.continued_series_of_trace`) and its window, an open end closed at the year
the row was recorded. Each zero-count member is classified as the mint classifies it
(`group_facets.classify_uncounted`). The K members left out are the named ones and, for the
rest, the zero-count members after the last named one in dcid order, those with a jointly
matching facet first, since the old sentence named only such members. Each of the K is off
cadence, out of the window, or, when it has no facet of the elected dataset at all, out of
the window, which a member the graph does not contain is (`gone`). Every zero-count member the
classifier calls unserved is named under `unserved_members`, as a mint names each, whether or
not it is one of the K. An out-of-window member is dropped when the group reads its absence
as zero in every year of the trace's applied window (`generation.absent_zero_members`), as a
mint drops it. A warning whose
member sentences all drop keeps its other sentences (`emptied`), and is dropped when a mint
would not write it (`finish.writes_coverage_below_scope`, `dropped`).

Each copy is read independently. A copy with a warning that is no object or a
`coverage_below_scope` warning that is no `WarningModel` cannot be read, so it is left as stored
and its row is refused for good (`malformed_warning`) with one failed line naming each such
copy; the other copy is still rewritten when it has the old sentence, and the row then counts
as rewritten too. A row is refused for good (`permanent`) when it cannot be rewritten from what
it stores: a copy that cannot be read, no definition or trace, a named member the trace indicates served
observations, fewer zero-count members after the last named one than K counts, a composite, an identity
the adapter refuses,
a probe over its pair ceiling or refusing its requests, a graph or SDMX read a later read would
repeat (`_clears_on_resend`: a 4xx outside `dfo_data_tools.datacommons.sdmx.hedge.TRANSIENT_CLIENT_ERRORS`, an SDMX
request refused before it was sent, as `SdmxUnsupportedFilterError`, a repeated `nextToken`, a
read still reporting one at its page cap, or dcids the graph omits again when asked for them
alone), a dataset the code index disagrees with, or a continuation the trace cannot state. The
last is a method selection the mint's group election continued (`group_facets.group_election`)
with a method the trace does not name, since the trace identifies one only when it served a row, so
the selection cannot be rebuilt. A permanent refusal follows from the stored row, the graph's
answer and this image, so every run refuses it again, and its failed line includes a `reason`
code an operator filters by. Any other graph or SDMX read failure, in transport, by timeout or
with a 5xx, a 3xx, an unreadable 2xx or a status among `TRANSIENT_CLIENT_ERRORS`, a UN read
recorded as failed beside ours (`dfo_data_tools.indexes.binding.catalogue.UnBlockedPlaces.failures`), or a member whose
default place scope is not settled leaves the row for the next run (`transient`). The places
the UN front door refuses do not: it refused them at the mint too. An update the store fails as
an outage does (`clears_on_retry`) stops the run, and the rows not yet tried count as
`remaining`. A failed read of the next page of rows stops the run too: it emits the summary,
counting the rows not tried as `remaining`, and raises. Any other exception is a defect in this
task (`failed`).

The run exits 1 when a later run could still rewrite a row, because its read did not
complete (`transient`), the row changed under the update (`conflicts`), or the deadline or a
store outage stopped the run before it (`remaining`), or when a row failed with a defect
(`failed`), each with an `ERROR` line naming the row but the rows not tried. A refusal
exits 0 with a `WARNING` line naming the row and its count in the summary, so a scheduled
run does not fail on every run over rows that will never change.

Rows come by subject a page at a time (`SelectedRows`), and a probe, or its failure, is kept
until the subject changes, keyed by its members, the mint's window and the provenance the
selections dispatch, so the versions of one definition probe once. Each row is written in a
separate transaction, and the update checks each copy it writes, the column or the body's
`warnings`, against what it read there, so a row changed meanwhile is left (`conflicts`). Once the
run is done, its summary counts the version rows still with a warning in any old format
(`legacy_warning_refs`, `warning_formats.count_old_format_rows`), which does not set any exit code.
The summary is emitted once the transaction counting `legacy_warning_refs` has committed. A
count that fails or runs past `warning_formats.count_timeout` leaves the count null, puts the
summary at `ERROR` with the failure in `count_error`, and does not set any exit code either: the rows
are already written, and the next run counts again.

With `dry_run` it does all but the update, writes one `datasets_warning_backfill_row` line per
row with K and its split, and classifies the rows already in the new format, with member
fields and no old sentence, the same way, comparing its split with the stored one
(`new_format`), each filled only with the kinds a mint counts in those fields. That measures
how far the graph has moved since those rows were written. A row in the new format does not set an
    exit code unless it fails with a defect, and one that disagrees or fails to read is logged at
`WARNING`. A row this task rewrote is in the new format, so a
dry run after a real one counts it under `new_format_rows`. The real run's `rewritten` counts
the rows it rewrote.
"""

from __future__ import annotations

import itertools
import json
import re
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from functools import cached_property, partial
from typing import Literal, cast

from dfo_spec_kit.identity import IdentityError
from pydantic import ValidationError

from dfo_apis.datasets.identities.adapter import (
    composite_components,
    definition_read_scope,
    identity_requested_window,
    to_materialisation_request,
)
from dfo_apis.datasets.identities.shape import StatVarShape
from dfo_apis.datasets.serving.operations.store import Clock
from dfo_apis.datasets.versions.manifests.coverage import warning_model
from dfo_apis.datasets.wire.codes.materialise import CompositeUnservable, CurrencyRoleUndeclared
from dfo_apis.datasets.wire.models.manifest import WarningModel
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.stores.dataset_records.warning_formats import (
    MEMBER_SENTENCE,
    MEMBER_SENTENCE_CODE,
    count_old_format_rows,
)
from dfo_data_tools.datacommons.graph.errors import (
    GraphNotAdvancingError,
    GraphOmittedDcidsError,
    GraphReadError,
)
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.sdmx.errors import (
    SdmxClientError,
    SdmxHttpError,
    SdmxResponseError,
    SdmxTransportError,
)
from dfo_data_tools.datacommons.sdmx.hedge import TRANSIENT_CLIENT_ERRORS
from dfo_data_tools.indexes.binding.catalogue import recording_un_blocked_places
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.views.additivity import stat_var_five_tuples
from dfo_data_tools.indexes.code_index.views.members import absent_reads_zero_in
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.materialise.facets.candidates import (
    ElectedDataset,
    MemberProbe,
    dataset_candidates,
    read_as_datasets,
)
from dfo_data_tools.materialise.facets.facets import (
    continuing_candidates,
    facet_axis_value,
    probe_collection_candidates,
)
from dfo_data_tools.materialise.facets.group_facets import (
    UncountedKind,
    classify_uncounted,
    group_breadth,
    group_election,
)
from dfo_data_tools.materialise.facets.selection import (
    FacetElection,
    FacetSelection,
    continues_selection,
)
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.reads.place_scope import AvailabilityReader, PlaceScopeReadError
from dfo_data_tools.materialise.run.finish import (
    COUNTRIES_FALLBACK_SENTENCE,
    MAX_COUNTED_REFS,
    member_fields,
    member_sentences,
    writes_coverage_below_scope,
)
from dfo_data_tools.materialise.run.generation import absent_zero_members, dispatched_provenances
from dfo_data_tools.materialise.run.request import MaterialisationRequest
from dfo_data_tools.materialise.vocabulary.codes import MATERIALISE_CODE_CATALOGUE, MemberFields
from dfo_data_tools.materialise.vocabulary.continued_series import continued_series_of_trace
from dfo_data_tools.materialise.vocabulary.errors import (
    CollectionProbeCeilingExceededError,
    DatasetDisagreementError,
    DestinationUnclassifiedError,
    FacetNotAvailableError,
    MaterialisationUsageError,
)
from dfo_data_tools.materialise.vocabulary.trace import stated_five_tuples
from dfo_data_tools.materialise.vocabulary.window import AppliedWindow, RequestedWindow
from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.telemetry.job_output import failure_text, failure_trace

# The most seconds one row's probe may read for.
PROBE_DEADLINE_SECONDS = 300.0

_MEMBER = re.compile(MEMBER_SENTENCE)
_SPLIT_KEYS = ("off_cadence_members", "out_of_window_members")
_MEMBER_KEYS = (*_SPLIT_KEYS, "unserved_members")
_METHOD_AXIS = "measurementMethod"
_DETAIL = MATERIALISE_CODE_CATALOGUE[MEMBER_SENTENCE_CODE][1]


@dataclass(frozen=True)
class WarningRow:
    """One version row with a warning to rewrite or, for a dry run, one in the new format,
    as stored: its `definition` and `trace` are read when the row is handled."""

    subject_id: str
    content_version: str
    recorded_at: datetime
    definition: object
    trace: object
    # The `warnings` column, `None` when it is NULL.
    warnings: object
    # The `warnings` of `immutable_body`, `None` when the body has none.
    body_warnings: object


# The version rows `select_rows` reads at a time.
PAGE_ROWS = 100

# The rows with a `coverage_below_scope` warning with the old member sentence in the column
# or in the body's `warnings`, and with the third parameter those with one in the new
# format, with member fields, in the column.
_SELECTED = (
    "FROM datasets.version_record WHERE EXISTS (SELECT 1 FROM ("
    "SELECT value, true FROM jsonb_array_elements("
    "CASE WHEN jsonb_typeof(warnings) = 'array' THEN warnings ELSE '[]'::jsonb END) "
    "UNION ALL SELECT value, false FROM jsonb_array_elements("
    "CASE WHEN jsonb_typeof(immutable_body -> 'warnings') = 'array' "
    "THEN immutable_body -> 'warnings' ELSE '[]'::jsonb END)"
    ") AS w (warning, in_column) "
    "WHERE w.warning ->> 'code' = %s AND (w.warning ->> 'message' ~ %s OR (%s AND w.in_column "
    "AND (w.warning -> 'off_cadence_members' IS NOT NULL "
    "OR w.warning -> 'out_of_window_members' IS NOT NULL))))"
)


@dataclass(frozen=True)
class SelectedRows:
    """The version rows `select_rows` selects, `count` of them when it counted, read in
    primary key order one page of at most `page_rows` at a time, each page in a transaction of
    its after the last row of the one before it (a keyset), so a run has one page
    whatever the row count and each page reads on through the primary key index. A row a run
    rewrites drops out of the selection, and the keyset never reads before the last row read."""

    store: DatasetStore
    new_format: bool
    page_rows: int
    count: int

    def __len__(self) -> int:
        return self.count

    def __iter__(self) -> Iterator[WarningRow]:
        after: tuple[str, str] | None = None
        while True:
            page = self._page(after)
            yield from page
            if len(page) < self.page_rows:
                return
            last = page[-1]
            after = (last.subject_id, last.content_version)

    def _page(self, after: tuple[str, str] | None) -> list[WarningRow]:
        keyset = "" if after is None else " AND (subject_id, content_version) > (%s, %s)"
        with self.store.transaction() as tx:
            rows = tx.fetch_all(
                "SELECT subject_id, content_version, recorded_at, definition, trace, warnings, "
                f"immutable_body -> 'warnings' AS body_warnings {_SELECTED}{keyset} "
                "ORDER BY subject_id, content_version LIMIT %s",
                (
                    MEMBER_SENTENCE_CODE,
                    MEMBER_SENTENCE,
                    self.new_format,
                    *(after or ()),
                    self.page_rows,
                ),
            )
        return [
            WarningRow(
                subject_id=str(row["subject_id"]),
                content_version=str(row["content_version"]),
                recorded_at=cast(datetime, row["recorded_at"]),
                definition=row["definition"],
                trace=row["trace"],
                warnings=row["warnings"],
                body_warnings=row["body_warnings"],
            )
            for row in rows
        ]


def select_rows(
    store: DatasetStore, *, new_format: bool, page_rows: int = PAGE_ROWS
) -> SelectedRows:
    """The version rows with a `coverage_below_scope` warning with the old member sentence,
    in the column or the body, and with `new_format` those with one in the new format, with
    member fields, in the column, in primary
    key order, so by subject, and a run keeps the probes of one subject at a time
    (`Readers.probes`).
    Only their count is read here. The rows are read a page at a time (`SelectedRows`)."""
    with store.transaction() as tx:
        counted = tx.fetch_one(
            f"SELECT count(*) AS count {_SELECTED}",
            (MEMBER_SENTENCE_CODE, MEMBER_SENTENCE, new_format),
        )
    return SelectedRows(
        store=store,
        new_format=new_format,
        page_rows=page_rows,
        count=int(cast(int, counted["count"])) if counted is not None else 0,
    )


class _Refused(Exception):
    """The row cannot be rewritten from what it stores. A later run refuses it too. `reason`
    is the code an operator filters the refusal by."""

    message_quotes_no_row = True

    def __init__(self, message: str, *, reason: str) -> None:
        super().__init__(message)
        self.reason = reason


class _Unread(Exception):
    """The graph read the rewrite needs did not complete. A later run can get past it."""

    message_quotes_no_row = True


class _Outage(Exception):
    """The store failed an update in a way a later run can get past. The run stops."""

    message_quotes_no_row = True


@dataclass(frozen=True)
class _Member:
    """One member's probe, its candidates as the mint's election read them, and those its
    elected dataset publishes.

    Each candidate of a member provenance of a declared dataset includes the dataset's id
    (`facets.read_as_datasets`), as at the mint, so it matches the trace's provenance
    selection, whose ref is that id."""

    probe: MemberProbe
    candidates: tuple[Facet, ...]
    electable: tuple[Facet, ...]


@dataclass
class _Probed:
    """One probe's members, keyed by ref in `stat_vars` order, under `window`, and the
    group's elections over them, by selections."""

    members: Mapping[str, _Member]
    stat_vars: tuple[str, ...]
    window: RequestedWindow
    elections: dict[tuple[tuple[str, FacetSelection], ...], FacetElection] = field(
        default_factory=dict
    )

    @cached_property
    def breadth(self) -> Mapping[str, int] | None:
        """The observation-group counts ranking the group's election (`group_facets.group_breadth`)."""
        return group_breadth(
            [self.members[ref].probe for ref in self.stat_vars], window=self.window
        )

    def election(self, selections: Mapping[str, FacetSelection]) -> FacetElection:
        """The group's election under `selections` (`group_facets.group_election`), ranked by
        `breadth`, built once per selections."""
        key = tuple(sorted(selections.items(), key=lambda item: item[0]))
        if key not in self.elections:
            self.elections[key] = group_election(
                [self.members[ref].candidates for ref in self.stat_vars],
                selections,
                stat_vars=self.stat_vars,
                window=self.window,
                breadth=self.breadth,
            )
        return self.elections[key]


@dataclass(frozen=True)
class Split:
    """The members a warning leaves out, as a mint classifies them, and how many of the K the
    graph has no facet of."""

    off_cadence: tuple[str, ...]
    out_of_window: tuple[str, ...]
    unserved_members: tuple[str, ...]
    gone: int

    @property
    def empty(self) -> bool:
        """Whether no member sentence is left, as when every member left out drops."""
        return not (self.off_cadence or self.out_of_window or self.unserved_members)

    def sentences(self, *, member_count: int) -> tuple[str, ...]:
        return member_sentences(
            off_cadence=self.off_cadence,
            out_of_window=self.out_of_window,
            unserved_members=self.unserved_members,
            member_count=member_count,
        )

    def fields(self, *, member_count: int) -> MemberFields:
        return member_fields(
            off_cadence=self.off_cadence,
            out_of_window=self.out_of_window,
            unserved_members=self.unserved_members,
            member_count=member_count,
        )


@dataclass
class Readers:
    """What a run reads the graph through, the probes it has kept, failed ones included, and
    how many it made."""

    graph: GraphReader
    availability: AvailabilityReader
    code_index: CodeIndex
    coverage: CoverageIndex | None
    # The current subject's probes, by `_probed`'s key.
    probes: dict[tuple[object, ...], _Probed | Exception] = field(default_factory=dict)
    probe_calls: int = 0


@dataclass
class _Counts:
    rewritten: int = 0
    transient: int = 0
    permanent: int = 0
    conflicts: int = 0
    remaining: int = 0
    gone: int = 0
    emptied: int = 0
    dropped: int = 0
    new_format_rows: int = 0
    new_format_agreed: int = 0
    new_format_failed: int = 0
    failed: int = 0


def run_backfill_warnings(
    rows: SelectedRows | Sequence[WarningRow],
    *,
    store: DatasetStore,
    readers: Readers,
    dry_run: bool,
    deadline: datetime,
    now: Clock,
    clears_on_retry: Callable[[BaseException], bool],
) -> int:
    """Rewrite the member sentences of `rows` (`select_rows`), starting none once `deadline`
    has passed, emit one `datasets_warnings_backfilled` line, and return the number of rows
    that set the exit code: those that failed transiently (`transient`), lost the compare
    (`conflicts`), were not tried before the deadline or an outage (`remaining`), or failed
    with a defect (`failed`).

    Each row that fails gets one `datasets_warning_backfill_failed` line with its refusal
    `reason` (null for any other failure) and whether it was `refused`, `transient` or a
    `conflict`, which is transient too: at `ERROR` for a defect, a store outage, a conflict
    and a row to rewrite whose read did not complete, and at `WARNING` for a refusal and a
    new-format row whose read did not complete. An update the store fails and
    `clears_on_retry` calls an outage stops the run. Other failures affect only that row."""
    counts = _Counts()
    subject = None
    outage = False
    selected = iter(rows)
    for position in itertools.count():
        try:
            row = next(selected, None)
        except Exception:
            # The next page's read failed, so the rows from here are left for a later run. The
            # raised read says the rest is unknown, so a count gone stale reports none.
            counts.remaining = max(len(rows) - position, 0)
            _emit_backfilled(counts, dry_run=dry_run, probes=readers.probe_calls, left=None)
            raise
        if row is None:
            break
        if now() >= deadline:
            counts.remaining = _left(rows, position)
            break
        if row.subject_id != subject:
            # Rows come by subject, so no later row reads an earlier subject's probes.
            readers.probes.clear()
            subject = row.subject_id
        # A row whose copy cannot be read is refused as one to rewrite, once, and its other
        # copy is still rewritten when it has the old sentence.
        task = True
        outage = False
        unreadable: list[_Refused] = []
        try:
            copies, unreadable = _read_copies(row)
            if unreadable:
                counts.permanent += 1
                _emit_unreadable(row, unreadable)
            rewrites = any(
                _member_sentence(warning) for read in copies.values() for warning, _ in read
            )
            task = rewrites or bool(unreadable)
            if rewrites:
                _backfill_row(
                    row,
                    copies,
                    store=store,
                    readers=readers,
                    dry_run=dry_run,
                    counts=counts,
                    clears_on_retry=clears_on_retry,
                )
            elif not unreadable:
                counts.new_format_rows += 1
                counts.new_format_agreed += _new_format_row(
                    row, copies.get(_COLUMN, []), readers=readers
                )
        except Exception as exc:
            # One row that fails is left as it is. The run continues with the others unless
            # the store is out.
            outage = isinstance(exc, _Outage)
            transient = outage or isinstance(exc, _Unread)
            defect = not (transient or isinstance(exc, _Refused))
            if outage:
                counts.remaining = _left(rows, position)
            elif defect:
                counts.failed += 1
            elif not task:
                counts.new_format_failed += 1
            elif transient:
                counts.transient += 1
            elif not unreadable:
                # A row refused for an unreadable copy is counted in `permanent` once.
                counts.permanent += 1
            emit(
                "datasets_warning_backfill_failed",
                # A refusal and a new-format row's failed read leave the exit code alone.
                severity="ERROR" if defect or (task and transient) else "WARNING",
                subject_id=row.subject_id,
                content_version=row.content_version,
                new_format=not task,
                reason=exc.reason if isinstance(exc, _Refused) else None,
                refused=not (transient or defect),
                transient=transient,
                conflict=False,
                error=failure_text(exc),
                traceback=failure_trace(exc),
            )
        if outage:
            break
    # The store only failed, so the rows still in an old format go uncounted.
    return _emit_counted(
        counts, store=None if outage else store, dry_run=dry_run, probes=readers.probe_calls
    )


def _emit_counted(
    counts: _Counts, *, store: DatasetStore | None, dry_run: bool, probes: int
) -> int:
    """`_emit_backfilled` with the version rows of `store` still with a warning in any old
    format, null when `store` is `None` or the count raises. The line is emitted once the
    count's transaction has committed. A count or commit that raises is emitted at `ERROR`
    with a null count and the failure in `count_error`, and the exit code is the run's alone:
    the rows are written, so a failed report does not fail the task."""
    left: int | None = None
    try:
        if store is not None:
            with store.transaction() as tx:
                counted = count_old_format_rows(tx, bounds=store.bounds)
            left = counted
    except Exception as exc:
        return _emit_backfilled(
            counts,
            dry_run=dry_run,
            probes=probes,
            left=None,
            count_error=failure_text(exc),
        )
    return _emit_backfilled(counts, dry_run=dry_run, probes=probes, left=left)


def _left(rows: SelectedRows | Sequence[WarningRow], position: int) -> int:
    """The rows of `rows` from `position` on, at least the one in hand there: a page read after
    the count can have rows the count missed."""
    return max(len(rows) - position, 1)


def emit_nothing_backfilled(store: DatasetStore, *, dry_run: bool) -> None:
    """The `datasets_warnings_backfilled` line of a run that did not find any row."""
    _emit_counted(_Counts(), store=store, dry_run=dry_run, probes=0)


def _emit_backfilled(
    counts: _Counts,
    *,
    dry_run: bool,
    probes: int,
    left: int | None,
    count_error: str | None = None,
) -> int:
    """Emit `counts`, the probes made, whether the run was dry and the version rows still
    with an old format (`left`, `None` when the run stopped before counting them or the
    count failed), at `ERROR` when a row is left for a later run or failed unexpectedly or the
    count failed (`count_error`), at `WARNING` when a row was refused, a new-format row failed
    or disagreed or a row has an old format, and return how many rows set the exit code."""
    unfinished = counts.transient + counts.conflicts + counts.remaining + counts.failed
    measured = counts.permanent or counts.new_format_failed or left
    disagreed = counts.new_format_agreed < counts.new_format_rows - counts.new_format_failed
    emit(
        "datasets_warnings_backfilled",
        severity="ERROR"
        if unfinished or count_error is not None
        else "WARNING"
        if measured or disagreed
        else "INFO",
        dry_run=dry_run,
        probes=probes,
        legacy_warning_refs=left,
        count_error=count_error,
        **asdict(counts),
    )
    return unfinished


# A stored warning, written back as it is, beside the `WarningModel` its fields are read from.
type _Read = tuple[Mapping[str, object], WarningModel | None]


# The two copies of a row's warnings: the `warnings` column and the `warnings` of its body.
_COLUMN = "column"
_BODY = "body"


def _read_copies(row: WarningRow) -> tuple[dict[str, list[_Read]], list[_Refused]]:
    """Each copy of `row`'s warnings that is a list, by `_COLUMN` and `_BODY`, read independently
    by `_read_warnings`: the copies it reads, and the refusal of each it cannot, which the
    run leaves as stored."""
    copies: dict[str, list[_Read]] = {}
    unreadable: list[_Refused] = []
    for copy, stored in ((_COLUMN, row.warnings), (_BODY, row.body_warnings)):
        if not isinstance(stored, list):
            continue
        try:
            copies[copy] = _read_warnings(cast("list[object]", stored), copy=copy)
        except _Refused as exc:
            unreadable.append(exc)
    return copies, unreadable


def _emit_unreadable(row: WarningRow, unreadable: Sequence[_Refused]) -> None:
    """The one `datasets_warning_backfill_failed` line refusing `row` for its copies that
    cannot be read (`unreadable`), each named by its message."""
    emit(
        "datasets_warning_backfill_failed",
        severity="WARNING",
        subject_id=row.subject_id,
        content_version=row.content_version,
        new_format=False,
        reason="malformed_warning",
        refused=True,
        transient=False,
        conflict=False,
        error="; ".join(failure_text(exc) for exc in unreadable),
    )


def _read_warnings(warnings: list[object], *, copy: str) -> list[_Read]:
    """Read one copy's stored warning mappings. Attach a `WarningModel` only to entries
    with `MEMBER_SENTENCE_CODE`. Raise `_Refused` for a non-mapping or an invalid matching
    warning. The other copy is read separately."""
    read: list[_Read] = []
    for position, warning in enumerate(warnings):
        if not isinstance(warning, Mapping):
            raise _Refused(
                f"{copy} warning {position} is a {type(warning).__name__}, not an object",
                reason="malformed_warning",
            )
        stored = cast("Mapping[str, object]", warning)
        model = None
        if stored.get("code") == MEMBER_SENTENCE_CODE:
            try:
                model = warning_model(stored)
            except ValidationError as exc:
                raise _Refused(
                    f"{copy} warning {position} is no warning: {exc.error_count()} errors: "
                    f"{failure_text(exc)}",
                    reason="malformed_warning",
                ) from exc
        read.append((stored, model))
    return read


def _member_sentence(warning: Mapping[str, object]) -> re.Match[str] | None:
    if warning.get("code") != MEMBER_SENTENCE_CODE:
        return None
    return _MEMBER.search(cast(str, warning["message"]))


def _backfill_row(
    row: WarningRow,
    copies: Mapping[str, list[_Read]],
    *,
    store: DatasetStore,
    readers: Readers,
    dry_run: bool,
    counts: _Counts,
    clears_on_retry: Callable[[BaseException], bool],
) -> None:
    """Rewrite each warning with the old member sentence in each of `row`'s copies
    (`copies`, as `_read_copies` reads them), each copy from its stored warnings, and
    update the copies that have one unless `dry_run` or a copy changed since it was read. A
    sentence both copies contain is split once."""
    trace = _trace(row)
    splits: dict[tuple[tuple[str, ...], int], Split] = {}
    dropped: set[str] = set()
    written: dict[str, list[Mapping[str, object]]] = {}
    for copy, read in copies.items():
        warnings: list[Mapping[str, object]] = []
        changed = False
        for warning, _ in read:
            match = _member_sentence(warning)
            if match is None:
                warnings.append(warning)
                continue
            changed = True
            named = match[1].split(", ")
            count = len(named) + int(match[2] or 0)
            key = (tuple(named), count)
            if key not in splits:
                splits[key] = _split(row, named=named, count=count, readers=readers)
            split = splits[key]
            rewritten = _rewritten(warning, match, split, member_count=_member_count(trace))
            if _unwritten(warning, match, split, trace):
                dropped.add(cast(str, warning["message"]))
            else:
                warnings.append(rewritten)
        if changed:
            written[copy] = warnings
    if dry_run:
        for (_named, count), split in splits.items():
            emit(
                "datasets_warning_backfill_row",
                subject_id=row.subject_id,
                content_version=row.content_version,
                new_format=False,
                left_out=count,
                off_cadence=len(split.off_cadence),
                out_of_window=len(split.out_of_window),
                unserved_members=len(split.unserved_members),
                gone=split.gone,
                emptied=split.empty,
                dropped=bool(dropped),
            )
    else:
        updated = _update(store, row, written, clears_on_retry=clears_on_retry)
        if updated is None:
            counts.conflicts += 1
            emit(
                "datasets_warning_backfill_failed",
                severity="ERROR",
                subject_id=row.subject_id,
                content_version=row.content_version,
                new_format=False,
                reason=None,
                refused=False,
                # A rerun reads the changed row again. `conflicts` counts it apart.
                transient=True,
                conflict=True,
                error="the row's warnings changed after they were read",
            )
            return
    counts.rewritten += 1
    counts.gone += sum(split.gone for split in splits.values())
    counts.emptied += sum(split.empty for split in splits.values())
    counts.dropped += len(dropped)


def _update(
    store: DatasetStore,
    row: WarningRow,
    written: Mapping[str, Sequence[Mapping[str, object]]],
    *,
    clears_on_retry: Callable[[BaseException], bool],
) -> Mapping[str, object] | None:
    """Write each copy of `written`, by `_COLUMN` and `_BODY`, to `row` while each still matches
    what was read, and return the row's key, or `None` when one changed. Raises `_Outage` when
    the store fails as `clears_on_retry` says an outage does."""
    assignments: list[str] = []
    held: list[str] = []
    values: list[object] = []
    read: list[object] = []
    if _COLUMN in written:
        assignments.append("warnings = %s::jsonb")
        held.append("warnings = %s::jsonb")
        values.append(json.dumps(written[_COLUMN]))
        read.append(json.dumps(row.warnings))
    if _BODY in written:
        assignments.append("immutable_body = jsonb_set(immutable_body, '{warnings}', %s::jsonb)")
        held.append("immutable_body -> 'warnings' = %s::jsonb")
        values.append(json.dumps(written[_BODY]))
        read.append(json.dumps(row.body_warnings))
    try:
        with store.transaction() as tx:
            return tx.fetch_one(
                f"UPDATE datasets.version_record SET {', '.join(assignments)} "
                "WHERE subject_id = %s AND content_version = %s "
                f"AND {' AND '.join(held)} RETURNING subject_id",
                (*values, row.subject_id, row.content_version, *read),
            )
    except Exception as exc:
        if clears_on_retry(exc):
            raise _Outage(f"the store failed: {failure_text(exc)}") from exc
        raise


def _rewritten(
    warning: Mapping[str, object], match: re.Match[str], split: Split, *, member_count: int
) -> dict[str, object]:
    """`warning` with its old member sentence replaced by the sentences counting `split`,
    and the fields naming it, as a mint writes them. Raises when the result is no
    `WarningModel`."""
    message = cast(str, warning["message"])
    sentences = "".join(f" {sentence}" for sentence in split.sentences(member_count=member_count))
    rewritten: dict[str, object] = {
        **warning,
        "message": f"{message[: match.start()]}{sentences}{message[match.end() :]}",
        **split.fields(member_count=member_count),
    }
    warning_model(rewritten)
    return rewritten


def _unwritten(
    warning: Mapping[str, object],
    match: re.Match[str],
    split: Split,
    trace: Mapping[str, object],
) -> bool:
    """Whether a mint would write no `coverage_below_scope` for the stored `warning` once
    `split` replaces its old sentence `match` (`finish.writes_coverage_below_scope`). Its
    window was clamped when the trace indicates so, and an entity went unserved when the warning
    names one in its fields or its message states anything past the catalogue detail and the
    old sentence but the countries-fallback sentence, which says the request was served the
    countries with data."""
    applied = trace.get("applied_window")
    clamped = isinstance(applied, Mapping) and applied.get("origin") == "coverage_clamp"
    message = cast(str, warning["message"])
    rest = f"{message[: match.start()]}{message[match.end() :]}"
    stated = rest.removeprefix(_DETAIL)
    countries_fallback = f" {COUNTRIES_FALLBACK_SENTENCE}" in stated
    stated = stated.replace(f" {COUNTRIES_FALLBACK_SENTENCE}", "")
    return not writes_coverage_below_scope(
        below_scope=clamped or "unserved_entities" in warning or bool(stated.strip()),
        countries_fallback=countries_fallback,
        off_cadence=split.off_cadence,
        out_of_window=split.out_of_window,
        unserved_members=split.unserved_members,
    )


def _new_format_row(row: WarningRow, read: list[_Read], *, readers: Readers) -> bool:
    """Whether the split of each of `row`'s column warnings (`read`, as `_read_warnings` reads them)
    in the new format equals the stored one, as one `datasets_warning_backfill_row` line per
    warning states."""
    trace = _trace(row)
    agreed = True
    for _, model in read:
        # The member fields as the model reads them, the unset ones left out.
        held = (
            {}
            if model is None
            else model.model_dump(mode="json", include={"member_count", *_MEMBER_KEYS})
        )
        if not any(key in held for key in _MEMBER_KEYS):
            continue
        stored = [cast("Mapping[str, object]", held[key]) for key in _SPLIT_KEYS if key in held]
        refs = [
            cast(str, ref) for counted in stored for ref in cast("list[object]", counted["refs"])
        ]
        # Each field identifies its first five in the mint's order. The sentence named the first
        # five in the trace's dcid order across both kinds, which those fields have.
        order = [cast(str, entry["ref"]) for entry in _resolved(trace)]
        named = sorted(refs, key=lambda ref: order.index(ref) if ref in order else len(order))[
            :MAX_COUNTED_REFS
        ]
        count = sum(cast(int, counted["count"]) for counted in stored)
        split = _split(row, named=named, count=count, readers=readers, new_format=True)
        found = split.fields(member_count=_member_count(trace))
        agrees = found == held
        agreed = agreed and agrees
        emit(
            "datasets_warning_backfill_row",
            severity="INFO" if agrees else "WARNING",
            subject_id=row.subject_id,
            content_version=row.content_version,
            new_format=True,
            agrees=agrees,
            stored=held,
            found=found,
            gone=split.gone,
        )
    return agreed


def _trace(row: WarningRow) -> Mapping[str, object]:
    if not isinstance(row.trace, Mapping):
        raise _Refused("the row stores no trace", reason="no_trace")
    return cast("Mapping[str, object]", row.trace)


def _identity(row: WarningRow) -> Mapping[str, object]:
    identity = row.definition.get("identity") if isinstance(row.definition, Mapping) else None
    if not isinstance(identity, Mapping):
        raise _Refused("the row stores no definition identity", reason="no_definition")
    return cast("Mapping[str, object]", identity)


def _member_count(trace: Mapping[str, object]) -> int:
    return len(_resolved(trace))


def _resolved(trace: Mapping[str, object]) -> list[Mapping[str, object]]:
    return cast("list[Mapping[str, object]]", trace.get("resolved_stat_vars") or [])


def _split(
    row: WarningRow,
    *,
    named: Sequence[str],
    count: int,
    readers: Readers,
    new_format: bool = False,
) -> Split:
    """The members a warning naming `named` of `count` leaves out, split as the module
    docstring says, where `new_format` says `count` is that of a mint's member fields. Raises
    `_Refused` when the row cannot state them and `_Unread` when the probe does not
    complete."""
    trace, identity = _trace(row), _identity(row)
    resolved = _resolved(trace)
    zero = [entry for entry in resolved if entry.get("observation_count") == 0]
    zero_refs = [cast(str, entry["ref"]) for entry in zero]
    missing = [ref for ref in named if ref not in zero_refs]
    if missing:
        raise _Refused(
            f"named members hold observations in the trace or are not in it: {missing}",
            reason="named_member_served",
        )
    after_named = zero_refs[max((zero_refs.index(ref) for ref in named), default=-1) + 1 :]
    if count - len(named) > len(after_named):
        raise _Refused(
            f"{count - len(named)} more members left out, {len(after_named)} zero-count members "
            "follow the last named one",
            reason="too_few_members",
        )
    window = identity_requested_window(identity, clock_year=row.recorded_at.year)
    selections = _selections(trace)
    probed = _probed(row, identity, resolved, window=window, selections=selections, readers=readers)
    members = probed.members
    _continuation_stated(selections, probed)
    kinds: dict[str, UncountedKind | None] = {
        ref: classify_uncounted(
            members[ref].candidates,
            electable=members[ref].electable,
            selections=selections,
            window=window,
        )
        for ref in zero_refs
    }
    zero = absent_zero_members(
        selections,
        partial(
            absent_reads_zero_in,
            readers.code_index,
            held_years=None if readers.coverage is None else readers.coverage.provenance_years,
        ),
        member_provenances={
            ref: frozenset(candidate.provenance_id for candidate in members[ref].candidates)
            for ref in zero_refs
        },
        window=_applied_window(trace),
    )
    # The old sentence named members with a jointly matching facet, so those fill the count
    # first, each part in dcid order. A mint's fields count only the kinds it names, and no
    # member out of the window that the group reads as zero in every requested year. Fewer
    # of those than the fields count is the graph's movement, which the comparison reports.
    matched = [
        ref
        for ref in after_named
        if kinds[ref] == "off_cadence"
        or (kinds[ref] == "out_of_window" and not (new_format and ref in zero))
    ]
    rest = [] if new_format else [ref for ref in after_named if ref not in matched]
    left_out = [*named, *[*matched, *rest][: count - len(named)]]
    return Split(
        off_cadence=tuple(ref for ref in left_out if kinds[ref] == "off_cadence"),
        # A member with no facet of the elected dataset was named as the old sentence named
        # it, and has no observation in the requested years.
        out_of_window=tuple(
            ref for ref in left_out if kinds[ref] in ("out_of_window", None) and ref not in zero
        ),
        unserved_members=tuple(ref for ref in zero_refs if kinds[ref] == "unserved"),
        gone=sum(1 for ref in left_out if not members[ref].candidates),
    )


def _applied_window(trace: Mapping[str, object]) -> AppliedWindow | None:
    """The mint's applied window, from `trace.applied_window`, or `None` when the trace
    has no applied window."""
    entry = trace.get("applied_window")
    if not isinstance(entry, Mapping):
        return None
    return AppliedWindow(
        kind=cast(str, entry.get("kind")),
        start_year=cast("int | None", entry.get("start_year")),
        end_year=cast("int | None", entry.get("end_year")),
        origin=cast("Literal['query', 'default', 'coverage_clamp']", entry.get("origin")),
    )


def _selections(trace: Mapping[str, object]) -> dict[str, FacetSelection]:
    """The mint's selections, from the first `trace.facets` entry on each axis, with the
    `measurementMethod` selection continued by the method `trace.continuations` names, read as
    every reader of a trace reads them (`continued_series.continued_series_of_trace`)."""
    continued = continued_series_of_trace(trace)
    selections: dict[str, FacetSelection] = {}
    for entry in cast("list[Mapping[str, object]]", trace.get("facets") or []):
        axis = cast(str, entry["axis"])
        if axis in selections:
            continue
        continued_by = continued[0].method if axis == _METHOD_AXIS and continued else None
        selections[axis] = FacetSelection.of_trace_entry(entry, continued_by=continued_by)
    return selections


def _continuation_stated(selections: Mapping[str, FacetSelection], probed: _Probed) -> None:
    """Raise `_Refused` when the mint continued the selection on `measurementMethod` with a
    method the trace does not name.

    `trace.continuations` names a continuing method only when it served a row, so a trace
    naming none leaves a continuation that served none unknown. The group's election is
    rebuilt from the selections and the probed members' candidates in trace order
    (`_Probed.election`), ranked by their observation groups under the window as the mint ranked them
    (`_Probed.breadth`).
    The job binds no whole-variable breadth reader (`facets.bound_variable_breadth`), so a
    single-place tie the mint broke by a variable's whole breadth falls here to the unit's
    name, and its cadence can differ from the mint's. When no member has a facet matching
    every selection any more, the cadence and the served observation groups are gone, and the row is
    refused if the mint could have continued them (`_may_continue`)."""
    method = selections.get(_METHOD_AXIS)
    if method is None or method.continued_by is not None:
        return
    election = probed.election(selections)
    if election.cadence is None:
        candidates = [probed.members[ref].candidates for ref in probed.stat_vars]
        if _may_continue(candidates, selections, window=probed.window):
            raise _Refused(
                "no member holds the selected facets any more, and an estimated facet of the "
                "selected source and unit could have continued them",
                reason="continuation_unknown",
            )
        return
    continued_by = election.selections[_METHOD_AXIS].continued_by
    if continued_by is not None:
        raise _Refused(
            f"the mint continued the selected method with {continued_by}, which the trace "
            "does not name",
            reason="continuation_unnamed",
        )


def _may_continue(
    candidates: Sequence[Sequence[Facet]],
    selections: Mapping[str, FacetSelection],
    *,
    window: RequestedWindow,
) -> bool:
    """Whether `candidates` include a continuation of the served observation group in
    `selections`: the method selection must be continuable (`facets.continues_selection`), and
    a candidate must continue an observation group of the selected method, source and unit
    (`facets.continuing_candidates`) whose end is unknown, so no year bounds it. Where no
    source or unit is selected, each candidate value is tried, with source read as the
    provenance axis (`facets.facet_axis_value`)."""
    method = selections.get(_METHOD_AXIS)
    if method is None or not continues_selection(method):
        return False
    facets = [facet for member in candidates for facet in member]
    provenance, unit = selections.get("provenance"), selections.get("unit")
    sources = (
        {provenance.ref}
        if provenance is not None
        else {facet_axis_value(f, "provenance") for f in facets}
    )
    units = {unit.ref} if unit is not None else {f.unit for f in facets}
    return any(
        continuing_candidates(
            facets,
            provenance=source,
            method=method.ref,
            units=units,
            after=None,
            window=window,
            serves=lambda _facet_id: True,
        )
        for source in sources
    )


def _probed(
    row: WarningRow,
    identity: Mapping[str, object],
    resolved: Sequence[Mapping[str, object]],
    *,
    window: RequestedWindow,
    selections: Mapping[str, FacetSelection],
    readers: Readers,
) -> _Probed:
    """The `resolved` members' candidates and observation-group counts, probed as the mint probed them,
    or as a probe, or its failure, earlier in the run left them for the same requests: the subject,
    its members, the mint's window and the provenance its selections dispatch, which elects
    each member's dataset (`_request`). A failure kept from an earlier row is raised afresh,
    of its class when it is a refusal or an incomplete read."""
    key = (
        row.subject_id,
        tuple(_ref(entry) for entry in resolved),
        (window.kind, window.start_year, window.end_year),
        tuple(dispatched_provenances(selections)),
    )
    held = readers.probes.get(key)
    if isinstance(held, Exception):
        message = f"an earlier row's probe of the same requests failed: {held}"
        if isinstance(held, _Refused):
            raise _Refused(message, reason=held.reason) from held
        if isinstance(held, _Unread):
            raise _Unread(message) from held
        raise RuntimeError(message) from held
    if held is not None:
        return held
    try:
        members = _probe(identity, resolved, window=window, selections=selections, readers=readers)
    except Exception as exc:
        readers.probes[key] = exc
        raise
    found = _Probed(
        members=members, stat_vars=tuple(_ref(entry) for entry in resolved), window=window
    )
    readers.probes[key] = found
    return found


def _probe(
    identity: Mapping[str, object],
    resolved: Sequence[Mapping[str, object]],
    *,
    window: RequestedWindow,
    selections: Mapping[str, FacetSelection],
    readers: Readers,
) -> dict[str, _Member]:
    """Probe the `resolved` members as one group under the definition's read scope, and keep
    the candidates each one's elected dataset publishes."""
    readers.probe_calls += 1
    try:
        if composite_components(identity, code_index=readers.code_index) is not None:
            raise _Refused(
                "a composite's members are probed under its component identities",
                reason="composite",
            )
        requests = [
            _request(identity, entry, window=window, selections=selections, readers=readers)
            for entry in resolved
        ]
    except (CompositeUnservable, CurrencyRoleUndeclared, IdentityError) as exc:
        raise _Refused(
            f"the identity is refused: {failure_text(exc)}", reason="identity_refused"
        ) from exc
    except FacetNotAvailableError as exc:
        # A composite bound to a destination off its component's side has no rows there.
        raise _Refused(
            f"the composite holds no rows at the bound destination: {failure_text(exc)}",
            reason="facet_not_available",
        ) from exc
    except DestinationUnclassifiedError as exc:
        raise _Refused(
            f"the composite's destination population is unavailable: {failure_text(exc)}",
            reason="destination_unclassified",
        ) from exc
    try:
        with (
            definition_read_scope(identity, code_index=readers.code_index),
            recording_un_blocked_places() as un_record,
        ):
            probes = probe_collection_candidates(
                requests,
                graph=readers.graph,
                availability=readers.availability,
                settle=True,
                coverage=readers.coverage,
                deadline=time.monotonic() + PROBE_DEADLINE_SECONDS,
            )
    except (CollectionProbeCeilingExceededError, MaterialisationUsageError) as exc:
        raise _Refused(f"the probe refused: {failure_text(exc)}", reason="probe_refused") from exc
    except (GraphReadError, SdmxClientError) as exc:
        if _clears_on_resend(exc):
            raise _Unread(f"the probe failed: {failure_text(exc)}") from exc
        raise _Refused(
            f"the probe was refused: {failure_text(exc)}", reason=_refusal_reason(exc)
        ) from exc
    except TimeoutError as exc:
        # `place_scope.PlaceScopeDeadlineError` among them: the read ran past its deadline.
        raise _Unread(f"the probe timed out: {failure_text(exc)}") from exc
    if failures := un_record.failures():
        raise _Unread(f"a UN read failed beside ours: {failures[0].detail}")
    if unsettled := [r.stat_var for r, p in zip(requests, probes, strict=True) if not p.settled]:
        raise _Unread(f"the default place scope is not settled for {unsettled}")
    try:
        return {
            request.stat_var: _Member(
                probe=probe,
                candidates=tuple(read_as_datasets(probe.candidates)),
                electable=tuple(dataset_candidates(request, probe.candidates)),
            )
            for request, probe in zip(requests, probes, strict=True)
        }
    except DatasetDisagreementError as exc:
        raise _Refused(
            f"the code index disagrees: {failure_text(exc)}", reason="dataset_disagreement"
        ) from exc


def _clears_on_resend(exc: GraphReadError | SdmxClientError) -> bool:
    """Whether a later read can get past `exc`, as the SDMX client judges a resend: a graph
    read no response answered, an SDMX transport failure or unparsable 2xx, or any status
    but a 4xx outside `dfo_data_tools.datacommons.sdmx.hedge.TRANSIENT_CLIENT_ERRORS`, so a 5xx, a 3xx and a 2xx
    body the client could not read are retried. A 4xx outside that set, an SDMX request the
    client refuses before sending it (no status, as `SdmxUnsupportedFilterError`, or
    `SdmxQueryError` and `SdmxCapExceededError`), a paged read whose `nextToken` repeats or
    that still reports one at its page cap (`GraphNotAdvancingError`) and dcids the graph
    omits from a read and its re-request (`GraphOmittedDcidsError`) would repeat, at any
    depth of the cause chain. An availability read failing for a place scope
    (`PlaceScopeReadError`) is judged by the client error it wraps."""
    if any(
        isinstance(cause, GraphNotAdvancingError | GraphOmittedDcidsError) for cause in _causes(exc)
    ):
        return False
    if isinstance(exc, PlaceScopeReadError) and isinstance(
        exc.__cause__, GraphReadError | SdmxClientError
    ):
        return _clears_on_resend(exc.__cause__)
    if isinstance(exc, SdmxTransportError | SdmxResponseError):
        return True
    if not isinstance(exc, GraphReadError | SdmxHttpError):
        return False
    status = exc.upstream_status
    if status is None:
        return isinstance(exc, GraphReadError)
    return not 400 <= status < 500 or status in TRANSIENT_CLIENT_ERRORS


def _refusal_reason(exc: BaseException) -> str:
    """The reason code of a read a later read would repeat (`_clears_on_resend`): a paged read
    that does not advance, dcids the graph omits again, or a request the server or client
    refuses."""
    for cause in _causes(exc):
        if isinstance(cause, GraphNotAdvancingError):
            return "not_advancing"
        if isinstance(cause, GraphOmittedDcidsError):
            return "omitted"
    return "client_refusal"


def _causes(exc: BaseException) -> Iterator[BaseException]:
    """`exc` and each exception it was raised from, in turn."""
    cause: BaseException | None = exc
    while cause is not None:
        yield cause
        cause = cause.__cause__


def _ref(entry: Mapping[str, object]) -> str:
    return cast(str, entry["ref"])


def _request(
    identity: Mapping[str, object],
    entry: Mapping[str, object],
    *,
    window: RequestedWindow,
    selections: Mapping[str, FacetSelection],
    readers: Readers,
) -> MaterialisationRequest:
    """The mint's request for the member `entry`: its roles, the mint's `window`,
    and, for a definition the code index resolves, the dataset the trace's provenance
    selection elected with every dataset the index records the member under."""
    stat_var = cast(str, entry["ref"])
    # `None` for a pinned `StatVar` with no index row whose trace predates entries stating arcs.
    (five_tuple,) = stat_var_five_tuples(
        readers.code_index, (stat_var,), identity=identity, stated=stated_five_tuples((entry,))
    )
    request = to_materialisation_request(
        identity,
        shape=StatVarShape(
            stat_var=stat_var,
            declared_roles=tuple(cast("list[str]", entry["roles"])),
            slots=(),
            measured_property=None,
            population_type=None,
            stat_type=five_tuple.stat_type if five_tuple is not None else None,
            measurement_denominator=(
                five_tuple.measurement_denominator if five_tuple is not None else None
            ),
        ),
        code_index=readers.code_index,
    )
    request = replace(request, window=window)
    provenances = dispatched_provenances(selections)
    if not request.index_sourced or len(provenances) != 1:
        return request
    row = readers.code_index.statvar_by_dcid(stat_var.removeprefix("dcid:"))
    return replace(
        request,
        dataset=ElectedDataset.of(
            provenances[0],
            recorded=row.datasets if row is not None else (),
            provenances_of=readers.code_index.provenances_of,
        ),
    )
