"""The move facts of a frame-layout Parquet file: what guards analysis calls over the frame a root
reads of it.

The facts describe that frame, not the raw file: with the default enrichment, and summed where a
root of several statistical variables would read it summed. Past a cell or distinct-value cap they
are stated unchecked, or not at all.

The facts describe the cells with the default enrichment of the roles of the version's
coverage (`default_enrichment.coverage_roles`). A file whose `columns` name none of it, or part of it, has the rest read
for its cells as that root's render reads it (`render.with_root_enrichment`), once the cells
the facts describe are known, so at most `MOVE_FACTS_MAX_CELLS` of them. A file whose
`columns` name anything else states no facts, since the frame-layout reader reads every column
outside the grammar's as a role, and so does a file of a sum that is no grammar frame
(`groupby.yields_grammar_frame`), which has no `stat_var` column. A file states none either
when the rest has a graph field and the file's columns name no graph field, so its render
reads no name (`RootViewUnread`), which logs
`MOVE_FACTS_SKIPPED_MARKER`. A render leaves the facts unread (`MoveFactsTap.deferred`) when its
enrichment read fails, which logs `MOVE_FACTS_FAILED_MARKER`, when its summed read's fold is not
priced into the render's reservation (`pricing.render_with_facts`, `RenderAsk.sums_facts`
false), when the fold passes the process's fold ceiling (`MoveFactsTap.past_fold_ceiling`), or
when its deadline passed at one of its checks (`render.move_facts_deadline`), which log
`MOVE_FACTS_SKIPPED_MARKER`. An unread file stores nothing, and nothing reads its facts later.
Every other outcome is a read, facts or none, stored under its key (`FactsKey`).

A read of more than `MOVE_FACTS_MAX_CELLS` cells states the facts each column's distinct values
give, with no check over its rows (`MoveFactsModel.checked` false, `calls.unchecked_move_facts`):
its periods, units, statistical variables, facets, roles and their counts, and the facts read from outside
the engine. `calls` is empty and each sum's code null. Past the cap the tap has no cells, only
the distinct values of the columns those facts read (`_Columns`), and the default enrichment is
read for one cell, to name the read's roles. A read whose roles the enrichment would add as
columns states none, and so does a read whose columns have more than `MOVE_FACTS_MAX_DISTINCT`
distinct values together. A file of more than `MOVE_FACTS_MAX_DISTINCT` statistical variables states none
whatever its cells. Both log `MOVE_FACTS_SKIPPED_MARKER` and are no deferral: the same bytes
have the same values whatever a later read's time.

The summed read of a file of two or more statistical variables (`{"by":
["time_period"], "op": "sum"}`) writes one row per group of the other columns under the
definition's `StatVar` ref, `dcid:<subject_id>`, and drops the `stat_var_<code system>`
columns. The facts of a file of several statistical variables describe that read when it sums. Once the file
is written, the tap runs the read's checks over the frame the file was rendered from
(`render.check_summed_read`, the fold of `dfo_data_tools.materialise.output.groupby_codes.collapse_codes`), every
refusal the read makes before or as it folds included, and builds none of its output. When
the read refuses `rollup_not_summable`, the root reads the file unsummed, and the facts describe
the file's cells. Otherwise they describe one cell per group the fold keeps, with the
method its total includes, which is the estimated one where a group adds an estimate to a
reported value (`reshape._estimated_total`). The tap takes each group's other cells from the
file's rows, since the written file has its roles, their written enrichment and its
units in their written form: it keeps the distinct rows of every column but those the read
collapses, the method and `value`, the group cells, and gives each the method and total of its
group (`CodesCollapse.cells`).
`summed_read` states the refusal and how many statistical variables the read sums.

`additive_across_entities` and `dimensionless` read the frame's units and the `statType` and
`measurementDenominator` of every `StatVar` the file's cells have, the members a summed read adds
(`dfo_data_tools.indexes.code_index.views.additivity`), from the code index, the arcs the mint's trace states
(`stated_five_tuples`) and the definition's identity. A file of a `groupby` sum has the
definition's ref, so its statistical variables are those the definition resolved. `periods.complete_through` stops before
the first period the frame serves partly reported or projected (`served_partial_years`), and
is null when the version states none of them.

The facts read the code index, the release's coverage and the version's judged record, so they
are stored under a `FactsKey` (`datasets.move_facts`): the stamp of the index and coverage they
were read under (`facts_stamp`) and the digest of the judged inputs they read (`judged_digest` of `served_partial_years`),
beside the digest of the file they describe. A stored row is final for its key, and a read
under another index, another judged record or of other bytes does not find any row and states none
(`manifest_models.linked_move_facts`).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
from collections.abc import Callable, Collection, Mapping, Sequence

import pyarrow as pa
from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import (
    FACET_IDENTITY_COLUMNS,
    STAT_VAR_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
    UnitCell,
)

from dfo_analysis_engine.kernel.columnar import distinct
from dfo_analysis_engine.kernel.common import Units, entity_roles
from dfo_analysis_engine.run import calls, checked_calls
from dfo_analysis_engine.run.move_facts import MoveFacts, SummedRead
from dfo_analysis_engine.vocabulary.place_type import TYPED_ROLES, enrichment_role
from dfo_apis.datasets.frames.frame_layout import frame_from_frame_layout_table, frame_layout_units
from dfo_apis.datasets.models.manifest import CoverageModel, FactsKey, MoveFactsModel
from dfo_apis.stores.database.version_facts import ManifestFacts
from dfo_apis.stores.dataset_records.snapshot import StoredVersion
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import summable_axes
from dfo_data_tools.indexes.code_index.views.additivity import (
    additive_across_entities,
    dimensionless,
    stat_var_five_tuples,
)
from dfo_data_tools.indexes.statvar_members.types import FiveTuple
from dfo_data_tools.materialise.output.groupby_codes import CodesCollapse
from dfo_data_tools.materialise.output.reshape import RollupNotSummableError
from dfo_data_tools.materialise.vocabulary.errors import OverCeilingError
from dfo_data_tools.release.serving.service import Release
from dfo_data_tools.release.serving.views import ViewRefused

__all__ = [
    "MOVE_FACTS_MAX_CELLS",
    "MOVE_FACTS_MAX_DISTINCT",
    "FactsKey",
    "MoveFactsTap",
    "RootViewUnread",
    "coverage_key",
    "facts_stamp",
    "judged_digest",
    "served_partial_years",
    "stored_judged",
    "version_judged",
]

logger = logging.getLogger(__name__)

MOVE_FACTS_MAX_CELLS = 100_000
"""The most cells the tap holds of either read, unsummed or summed, which bounds its memory."""

MOVE_FACTS_FAILED_MARKER = "datasets_move_facts_failed"

# Logged when a file's facts are skipped for a cap or their deadline.
MOVE_FACTS_SKIPPED_MARKER = "datasets_move_facts_skipped"

UNCELLED = frozenset({"status"})
"""The frame-layout reader drops `status`, so no cell keeps it."""

_METHOD_COLUMN = "measurementMethod"

# Bump when the facts a build reads from the same file under the same index change.
_FACTS_FORMAT = "6"


def coverage_key(release: Release) -> str:
    """Keys on the imported data digest, so only a release that changes the coverage the reporter
    check reads moves it. The release id where that digest cannot be read.
    """
    try:
        return release.imported_data
    except ViewRefused:
        return release.release_id


def facts_stamp(index: CodeIndex, coverage: str) -> str:
    return f"{index.stamp.content_hash}+{coverage}+move_facts.{_FACTS_FORMAT}"


def judged_digest(partial_years: Collection[int] | None) -> str:
    """The only input the version's judged record gives the facts, so a re-judged version reads them
    again.
    """
    years = None if partial_years is None else sorted(partial_years)
    return hashlib.sha256(json.dumps(years).encode("utf-8")).hexdigest()[:32]


def version_judged(
    coverage: CoverageModel, *, incomplete_after: Sequence[Mapping[str, object]] | None
) -> str:
    return judged_digest(served_partial_years(coverage, incomplete_after=incomplete_after))


def stored_judged(stored: StoredVersion) -> str | None:
    """`None` for a version with no manifest facts, as a published frame's lineage."""
    facts = stored.facts
    if not isinstance(facts, ManifestFacts):
        return None
    return version_judged(
        CoverageModel.model_validate(facts.coverage), incomplete_after=facts.incomplete_after
    )


def served_partial_years(
    coverage: CoverageModel, *, incomplete_after: Sequence[Mapping[str, object]] | None
) -> frozenset[int] | None:
    """The partly reported or projected years a version serves, or `None` when they are unknown, as
    for a record with a partial entry and no `held_back` runs.

    The mint and a re-render both read the version's record, so a file states one `complete_through`
    whichever wrote it.
    """
    if coverage.held_back is None:
        if incomplete_after is None or any(
            entry.get("status") in ("partial", "projected") for entry in incomplete_after
        ):
            return None
        return frozenset()
    return frozenset(
        year
        for run in coverage.held_back
        if run.served
        for year in range(run.start_year, run.end_year + 1)
    )


def _years(period: str) -> range:
    start, _, end = period.partition("/")
    first, last = start[:4], (end or start)[:4]
    if not (first.isdigit() and last.isdigit()):
        return range(0)
    return range(int(first), int(last) + 1)


class _Cells:
    """The distinct rows of the tables added, `None` past `MOVE_FACTS_MAX_CELLS`."""

    def __init__(self, *, over: bool = False) -> None:
        self._held: pa.Table | None = None
        self._pending: list[pa.Table] = []
        self._pending_rows = 0
        self._over = over

    def add(self, table: pa.Table) -> None:
        for start in range(0, table.num_rows, SLICE_ROWS):
            if self._over:
                return
            self._pending.append(distinct_rows(table.slice(start, SLICE_ROWS)))
            self._pending_rows += self._pending[-1].num_rows
            if self._pending_rows > max(MOVE_FACTS_MAX_CELLS // 4, SLICE_ROWS):
                self._merge()

    def _merge(self) -> None:
        tables = [self._held, *self._pending] if self._held is not None else self._pending
        self._pending, self._pending_rows = [], 0
        if not tables:
            return
        merged = distinct_rows(pa.concat_tables(tables))
        if merged.num_rows > MOVE_FACTS_MAX_CELLS:
            self._held, self._over = None, True
        else:
            self._held = merged

    @property
    def over(self) -> bool:
        return self._over

    def table(self) -> pa.Table | None:
        if not self._over:
            self._merge()
        return self._held


SLICE_ROWS = 25_000


MOVE_FACTS_MAX_DISTINCT = 100_000
"""The most distinct column values the tap holds. A file past it states no facts for good, since its
bytes would pass the budget again.
"""


class _Columns:
    """The distinct values of the columns the unchecked facts read. Past the shared budget the
    values are dropped.
    """

    def __init__(self, stat_vars: set[str]) -> None:
        self._stat_vars = stat_vars
        self._held: dict[str, set[object]] = {}
        self._types: dict[str, pa.DataType] = {}
        self._count = 0
        self._over = False

    def add(self, table: pa.Table) -> None:
        if self._over:
            return
        fresh: dict[str, set[object]] = {}
        count = self._count + len(self._stat_vars)
        for field in table.schema:
            if field.name == VALUE_COLUMN or enrichment_role(field.name, roles=TYPED_ROLES):
                continue
            self._types.setdefault(field.name, field.type)
            if field.name == STAT_VAR_COLUMN:
                continue
            values = set(table.column(field.name).unique().to_pylist())
            values.difference_update(self._held.get(field.name, ()))
            count += len(values)
            if count > MOVE_FACTS_MAX_DISTINCT:
                self.drop()
                return
            fresh[field.name] = values
        for name, values in fresh.items():
            self._held.setdefault(name, set()).update(values)
        self._count = count - len(self._stat_vars)

    def drop(self) -> None:
        self._held, self._types, self._count, self._over = {}, {}, 0, True

    @property
    def over(self) -> bool:
        return self._over

    def distinct(self) -> dict[str, pa.Array | pa.ChunkedArray]:
        if self._over:
            return {}
        held: dict[str, set[object] | set[str]] = {**self._held}
        if self._stat_vars:
            held[STAT_VAR_COLUMN] = self._stat_vars
        return {
            name: pa.array(list(values), type=self._types[name]) for name, values in held.items()
        }


class RootViewUnread(Exception):
    """The facts would make the render's only graph read, so the file states none."""


def distinct_rows(table: pa.Table) -> pa.Table:
    names = table.column_names
    return table.group_by(names, use_threads=False).aggregate([]).select(names)


class MoveFactsTap:
    """Reads a frame-layout file's move facts from the row groups its writer hands it.

    `summed_read` is `None` when a root reads the file as it is. `sum_deferred` says the reservation
    does not price the summed fold, so the facts are deferred rather than run unpriced.
    `reading_budget_s` and `reading_deadline` bound the reading, so facts no read needs never make
    the write late.
    """

    def __init__(
        self,
        *,
        code_index: CodeIndex,
        resolved_stat_var_refs: Sequence[str],
        partial_years: Collection[int] | None,
        subject_id: str,
        identity: object,
        stated_five_tuples: Mapping[str, FiveTuple],
        entity_columns: Sequence[str],
        default_enrichment_alone: bool,
        enrich: Callable[[pa.Table, float], pa.Table | None],
        summed_read: Callable[[float, int], CodesCollapse | None] | None,
        clock: Callable[[], float],
        sum_deferred: bool = False,
        summed_stat_var_refs: Sequence[str] | None = None,
        reading_budget_s: float | None = None,
        reading_deadline: float | None = None,
    ) -> None:
        self._code_index = code_index
        self._identity = identity
        self._stated_five_tuples = stated_five_tuples
        self._resolved_stat_var_refs = resolved_stat_var_refs
        self._summed_stat_var_refs = summed_stat_var_refs
        self._partial_years = None if partial_years is None else frozenset(partial_years)
        self._subject_id = subject_id
        self._entity_columns = tuple(entity_columns)
        self._read_by_roots = default_enrichment_alone
        self._unread_by_roots = (
            None
            if default_enrichment_alone
            else "its columns name more than the default enrichment of its roles"
        )
        self._enrich = enrich
        self._summed_read = summed_read
        self._sum_deferred = sum_deferred
        self._clock = clock
        self._cells = _Cells()
        self._stat_vars: set[str] = set()
        self._stat_vars_over = False
        self._columns = _Columns(self._stat_vars)
        # The first cell, whose columns name the frame's roles past the cap.
        self._sample: pa.Table | None = None
        # Built once a second `StatVar` is seen, since only then is the frame read summed.
        self._group_cells: _Cells | None = None
        self._collapsed = frozenset(
            f"{STAT_VAR_COLUMN}_{code_system}"
            for code_system in summable_axes(code_index.declarations)
        )
        self._schema: pa.Schema | None = None
        self._rows = 0
        self._reading_budget_s = reading_budget_s
        self._reading_deadline = reading_deadline
        self.reading_s = 0.0
        self.deferred = False
        self.past_fold_ceiling = False

    def add(self, group: pa.Table) -> None:
        """A group that cannot be read is logged and the file states no facts. Out of time, the
        facts are deferred.
        """
        self._rows += group.num_rows
        if STAT_VAR_COLUMN not in group.column_names:
            if self._read_by_roots:
                self._unread_by_roots = f"it has no {STAT_VAR_COLUMN} column"
            self._read_by_roots = False
        if not self._read_by_roots or self.deferred:
            return
        started = self._clock()
        if (self._reading_budget_s is not None and self.reading_s >= self._reading_budget_s) or (
            self._reading_deadline is not None and started >= self._reading_deadline
        ):
            self._deferred()
            return
        try:
            self._add_cells(group)
        except Exception:
            logger.exception("%s subject_id=%s", MOVE_FACTS_FAILED_MARKER, self._subject_id)
            self._read_by_roots = False
        finally:
            self.reading_s += self._clock() - started

    @property
    def states_facts(self) -> bool:
        return self._read_by_roots

    def _capped(self) -> bool:
        return self._cells.over and (
            self._summed_read is None or self._group_cells is None or self._group_cells.over
        )

    def _settled_none(self) -> bool:
        return self._stat_vars_over or (self._capped() and self._columns.over)

    def _add_stat_vars(self, cells: pa.Table) -> None:
        fresh = set(distinct(cells, STAT_VAR_COLUMN)).difference(self._stat_vars)
        if len(self._stat_vars) + len(fresh) > MOVE_FACTS_MAX_DISTINCT:
            self._stat_vars_over = True
            self._release()
            return
        self._stat_vars.update(fresh)

    def _release(self) -> None:
        self._stat_vars.clear()
        self._columns.drop()
        self._cells, self._group_cells = _Cells(over=True), None

    def _add_cells(self, group: pa.Table) -> None:
        if self._settled_none():
            return
        cells = group.drop_columns([name for name in group.column_names if name in UNCELLED])
        if self._schema is None:
            self._schema = cells.schema
            self._sample = cells.take([0])
        self._add_stat_vars(cells)
        if self._stat_vars_over:
            return
        self._columns.add(cells)
        if self._settled_none():
            self._release()
            return
        if self._capped():
            return
        if (
            self._summed_read is not None
            and self._group_cells is None
            and len(self._stat_vars) >= 2
        ):
            # The cells collected so far start the group cells. Past the cap they are gone, so the
            # group cells are over too.
            held = self._cells.table()
            self._group_cells = _Cells(over=self._cells.over)
            if held is not None:
                self._group_cells.add(self._group_cells_of(held))
        self._cells.add(cells)
        if self._group_cells is not None:
            self._group_cells.add(self._group_cells_of(cells))

    def _group_cells_of(self, cells: pa.Table) -> pa.Table:
        kept = cells.drop_columns(
            [
                name
                for name in cells.column_names
                if name in self._collapsed or name in (_METHOD_COLUMN, VALUE_COLUMN)
            ]
        )
        return kept.set_column(
            kept.schema.get_field_index(STAT_VAR_COLUMN),
            STAT_VAR_COLUMN,
            pa.repeat(pa.scalar(f"dcid:{self._subject_id}", pa.string()), kept.num_rows),
        )

    def facts(self, *, deadline: float) -> MoveFactsModel | None:
        """The file's facts, or `None`, logged once. `deferred` is set when they were left unread,
        so nothing is stored for them.
        """
        if not self._rows:
            logger.info(
                "%s subject_id=%s: the file has no rows",
                MOVE_FACTS_SKIPPED_MARKER,
                self._subject_id,
            )
            return None
        if not self._read_by_roots:
            if self._unread_by_roots is not None:
                logger.info(
                    "%s subject_id=%s rows=%s: no analysis root reads the file, since %s",
                    MOVE_FACTS_SKIPPED_MARKER,
                    self._subject_id,
                    self._rows,
                    self._unread_by_roots,
                )
            return None
        if self.deferred:
            return None
        try:
            return self._facts(deadline)
        except Exception:
            logger.exception("%s subject_id=%s", MOVE_FACTS_FAILED_MARKER, self._subject_id)
            return None

    def _facts(self, deadline: float) -> MoveFactsModel | None:
        if self._settled_none():
            return self._too_distinct()
        summed_read = None
        cells: pa.Table | None = None
        rows: int | None = self._rows
        if self._summed_read is not None and len(self._stat_vars) >= 2:
            if self._sum_deferred:
                logger.info(
                    "%s subject_id=%s rows=%s: the render's reservation did not price the summed read",
                    MOVE_FACTS_SKIPPED_MARKER,
                    self._subject_id,
                    self._rows,
                )
                self.deferred = True
                return None
            folded: CodesCollapse | None = None
            try:
                folded = self._summed_read(deadline, len(self._stat_vars))
            except RollupNotSummableError as refused:
                summed_read = SummedRead(
                    refusal=refused.precondition, stat_vars=len(self._stat_vars)
                )
            except OverCeilingError:
                self.past_fold_ceiling = True
                return self._deferred()
            except TimeoutError:
                return self._deferred()
            if self._clock() >= deadline:
                # No check of the fold follows its last stage.
                return self._deferred()
            if folded is not None:
                summed_read = SummedRead(refusal=None, stat_vars=len(self._stat_vars))
                cells = (
                    self._summed_cells(folded) if folded.num_rows <= MOVE_FACTS_MAX_CELLS else None
                )
                if cells is None:
                    return self._unchecked(deadline, summed_read=summed_read, folded=folded)
                rows = folded.num_rows
        if summed_read is None or summed_read.refusal is not None:
            cells = self._cells.table()
            if cells is None:
                return self._unchecked(deadline, summed_read=summed_read, folded=None)
        assert cells is not None
        frame = self._enriched_frame(cells, deadline)
        if frame is None:
            return None
        units = Units.of(frame.table).declared() if frame.num_rows else []
        try:
            facts = checked_calls.move_facts(
                frame,
                rows=rows,
                partial_periods=self._partial_periods(distinct(frame.table, TIME_PERIOD_COLUMN)),
                dimensionless=dimensionless(units),
                additive_across_entities=self._additive(units),
                summed_read=summed_read,
                deadline=deadline,
                clock=self._clock,
            )
        except TimeoutError:
            return self._deferred()
        return _model(facts)

    def _unchecked(
        self, deadline: float, *, summed_read: SummedRead | None, folded: CodesCollapse | None
    ) -> MoveFactsModel | None:
        """Facts from each column's distinct values, with no check over the rows, or `None` when a
        role is no column of the file or the values pass their cap.
        """
        if self._columns.over:
            return self._too_distinct()
        assert self._sample is not None
        columns = self._columns.distinct()
        sample = self._sample
        rows = self._rows
        if folded is not None:
            left = [name for name in sample.column_names if name in self._collapsed]
            left.extend(
                name
                for name in folded.columns
                if name.startswith(f"{STAT_VAR_COLUMN}_") and name in sample.column_names
            )
            sample = sample.drop_columns(left)
            sample = sample.set_column(
                sample.schema.get_field_index(STAT_VAR_COLUMN),
                STAT_VAR_COLUMN,
                pa.array([f"dcid:{self._subject_id}"], pa.string()),
            )
            columns = {name: values for name, values in columns.items() if name not in left}
            columns[STAT_VAR_COLUMN] = sample.column(STAT_VAR_COLUMN).combine_chunks()
            if _METHOD_COLUMN in columns:
                columns[_METHOD_COLUMN] = (
                    folded.cells([_METHOD_COLUMN]).column(_METHOD_COLUMN).unique()
                )
            rows = folded.num_rows
        frame = self._enriched_frame(sample, deadline)
        if frame is None:
            return None
        roles = entity_roles(frame)
        if any(role not in columns for role in roles):
            return self._skipped()
        read = {
            name: (
                columns[name]
                if name in columns
                # A column the reader fills for every row, as an absent facet's nulls.
                else frame.table.column(name)
            )
            for name in (
                STAT_VAR_COLUMN,
                TIME_PERIOD_COLUMN,
                UNIT_COLUMN,
                *FACET_IDENTITY_COLUMNS,
                *roles,
            )
        }
        if UNIT_COLUMN in columns:
            read[UNIT_COLUMN] = frame_layout_units(columns[UNIT_COLUMN])
        units_table = pa.table({UNIT_COLUMN: read[UNIT_COLUMN]})
        units = Units.of(units_table).declared() if units_table.num_rows else []
        facts = calls.unchecked_move_facts(
            read,
            roles=roles,
            rows=rows,
            partial_periods=self._partial_periods(
                distinct(
                    pa.table({TIME_PERIOD_COLUMN: read[TIME_PERIOD_COLUMN]}), TIME_PERIOD_COLUMN
                )
            ),
            dimensionless=dimensionless(units),
            additive_across_entities=self._additive(units),
            summed_read=summed_read,
        )
        return _model(facts)

    def _enriched_frame(self, cells: pa.Table, deadline: float) -> Frame | None:
        try:
            enriched = self._enrich(cells, deadline)
        except TimeoutError:
            return self._deferred()
        except RootViewUnread:
            logger.info(
                "%s subject_id=%s: the render read no name, so the facts read no graph field",
                MOVE_FACTS_SKIPPED_MARKER,
                self._subject_id,
            )
            return None
        if enriched is None:
            logger.warning(
                "%s subject_id=%s: the default enrichment could not be read",
                MOVE_FACTS_FAILED_MARKER,
                self._subject_id,
            )
            # The graph may answer a later read.
            self.deferred = True
            return None
        return frame_from_frame_layout_table(enriched)

    def _additive(self, units: Collection[UnitCell]) -> bool | None:
        return additive_across_entities(
            stat_var_five_tuples(
                self._code_index,
                self._additive_refs(),
                identity=self._identity,
                stated=self._stated_five_tuples,
            ),
            units=units,
        )

    def _additive_refs(self) -> list[str]:
        """Only statistical variables with cells decide additivity. For a `groupby` sum's file these
        are the ones the sum added, not its ref.
        """
        if self._stat_vars == {f"dcid:{self._subject_id}"}:
            return list(
                self._resolved_stat_var_refs
                if self._summed_stat_var_refs is None
                else self._summed_stat_var_refs
            )
        return sorted(self._stat_vars)

    def _skipped(self) -> None:
        logger.info(
            "%s subject_id=%s rows=%s", MOVE_FACTS_SKIPPED_MARKER, self._subject_id, self._rows
        )

    def _too_distinct(self) -> None:
        logger.info(
            "%s subject_id=%s rows=%s: the columns the facts read hold more than %s distinct "
            "values",
            MOVE_FACTS_SKIPPED_MARKER,
            self._subject_id,
            self._rows,
            MOVE_FACTS_MAX_DISTINCT,
        )

    def _deferred(self) -> None:
        self.deferred = True
        self._skipped()

    def _summed_cells(self, folded: CodesCollapse) -> pa.Table | None:
        """One cell per group of the summed read, or `None` past the cell cap.

        Raises:
            ValueError: The group cells do not have one cell per group of `folded`.
        """
        if self._group_cells is None:
            return None
        group_cells = self._group_cells.table()
        if group_cells is None:
            return None
        kept = [name for name in folded.columns if name.startswith(f"{STAT_VAR_COLUMN}_")]
        keys = [
            *(name for name in self._entity_columns if name in group_cells.column_names),
            TIME_PERIOD_COLUMN,
            *kept,
        ]
        schema = self._schema
        assert schema is not None
        read = [*keys, VALUE_COLUMN]
        if _METHOD_COLUMN in schema.names:
            read.append(_METHOD_COLUMN)
        groups = folded.cells(read)
        groups = pa.table(
            {name: groups.column(name).cast(schema.field(name).type) for name in read}
        )
        summed = group_cells.join(groups, keys=keys, join_type="inner", use_threads=False)
        if summed.num_rows != folded.num_rows or group_cells.num_rows != folded.num_rows:
            raise ValueError(
                f"the summed read keeps {folded.num_rows} groups, its file cells "
                f"{group_cells.num_rows}, and {summed.num_rows} match"
            )
        return summed.select(
            [name for name in schema.names if name in summed.column_names and name not in kept]
        )

    def _partial_periods(self, periods: Sequence[str]) -> list[str] | None:
        if self._partial_years is None:
            return None
        return [period for period in periods if not self._partial_years.isdisjoint(_years(period))]


def _model(facts: MoveFacts) -> MoveFactsModel:
    return MoveFactsModel.model_validate(dataclasses.asdict(facts))
