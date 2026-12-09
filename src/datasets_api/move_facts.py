"""The move facts of a frame-layout Parquet file (`render.FRAME_LAYOUT`): the facts that guard
analysis calls over the frame an analysis root reads of it
(`dfo_analysis_engine.engine.move_facts.MoveFacts`), as `manifest_models.MoveFactsModel`.

The Parquet writer hands `MoveFactsTap.add` the Arrow table of each row group as the file has
it (`materialise.formats.write_parquet`). The tap keeps the distinct rows of every column but
`status`, merged across row groups: its cells, each with its value. A frame has one row per
cell, and the frame-layout reader drops `status` (`datasets_api.frame_layout`), so the facts
over the cells are the facts over the file's frame, the growth the facts run over its values
(`calls.move_facts`) included. `rows` is the file's count.

A root that leaves its columns to the default reads the file of the default enrichment of the
roles of its version's coverage (`default_enrichment.coverage_roles`,
`analysis_roots.record_options`), so the facts describe the cells with that enrichment, read
for the same roles. A file whose `columns` name none of it, or part of it, has the rest read
for its cells as that root's render reads it (`render.with_root_enrichment`), once the cells
the facts describe are known, so at most `MOVE_FACTS_MAX_CELLS` of them. A file whose
`columns` name anything else states no facts, since the frame-layout reader reads every column
outside the grammar's as a role, and so does a file of a sum that is no grammar frame
(`groupby.yields_grammar_frame`), which has no `stat_var` column. A file states none either
when the rest has a graph field and the file's columns name no graph field, so its render
reads no name (`RootViewUnread`, `render.reads_graph_names`), which logs
`MOVE_FACTS_SKIPPED_MARKER`. A render leaves the facts unread (`MoveFactsTap.deferred`) when its
enrichment read fails, which logs `MOVE_FACTS_FAILED_MARKER`, when its summed read's fold is not
priced into the render's reservation (`pricing.render_with_facts`, `RenderAsk.sums_facts`
false), when the fold passes the process's fold ceiling (`MoveFactsTap.past_fold_ceiling`),
when its deadline passed at one of its checks (`render.move_facts_deadline`), or when a
`StatVar` the facts read has no code index row and a trace entry that leaves its count fact
unknown (`code_index.additivity.unclassified_refs`), as one of a trace written before entries
stated `measured_property`, or one of a new mint whose graph states no single
`measuredProperty` or `statType`, which log `MOVE_FACTS_SKIPPED_MARKER`. The refill's row ends
that last deferral for the link: it is final for its key, the count unknown where the graph
classifies nothing. An unread file stores nothing,
and the worker's refill reads its facts from the stored frame and the file with no render
(`operations.move_facts_refill`). Every other outcome is a read, facts or none, stored under
its key (`FactsKey`).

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

A root with two or more statistical variables is read summed (`analysis_roots.implied_groupby`, `{"by":
["time_period"], "op": "sum"}`), which writes one row per group of the other columns under the
definition's `StatVar` ref, `dcid:<subject_id>`, and drops the `stat_var_<code system>`
columns. The facts of a file of several statistical variables describe that read when it sums. Once the file
is written, the tap runs the read's checks over the frame the file was rendered from
(`render.check_summed_read`, the fold of `materialise.groupby_codes.collapse_codes`), every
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

`additive_across_entities`, `dimensionless` and `measure_is_count` read the frame's units and
the `measuredProperty`, `statType` and `measurementDenominator` of every `StatVar` the file's
cells have, the members a summed read adds
(`code_index.additivity`), from the code index, the arcs the mint's trace states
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

from code_index.additivity import (
    additive_across_entities,
    dimensionless,
    measure_is_count,
    stat_var_five_tuples,
    unclassified_refs,
)
from code_index.query import CodeIndex
from code_index.types import summable_axes
from dataset_store.snapshot import ManifestFacts, StoredVersion
from datasets_api.frame_layout import frame_from_frame_layout_table, frame_layout_units
from datasets_api.manifest_models import CoverageModel, FactsKey, MoveFactsModel
from dfo_analysis_engine import calls
from dfo_analysis_engine.engine.columnar import distinct
from dfo_analysis_engine.engine.common import Units, entity_roles
from dfo_analysis_engine.engine.move_facts import MoveFacts, SummedRead
from dfo_analysis_engine.place_type import TYPED_ROLES, enrichment_role
from graph_release.context import current_release
from graph_release.service import Release
from graph_release.views import ViewRefused
from materialise.errors import OverCeilingError
from materialise.groupby_codes import CodesCollapse
from materialise.reshape import RollupNotSummableError
from statvar_members import FiveTuple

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
    "serving_facts_stamp",
    "stored_judged",
    "version_judged",
]

logger = logging.getLogger(__name__)

MOVE_FACTS_MAX_CELLS = 100_000
"""The most cells the tap holds of either read, unsummed or summed. A frame of one StatVar
holds a cell per row, and the summed read of a CRS family over 150 recipients, 30 donors and
20 years holds at most 90,000. The tap holds two buffers (`_Cells`): the unsummed cells with
their values, and, once a second StatVar is seen, the summed read's group cells, started from
the unsummed cells held then. A file whose first StatVars hold more than the cap before a
second is seen states its summed read's unchecked facts. At the cap each buffer holds about 11 MB of
Arrow memory for a nine-column CRS cell schema, of which the unsummed cells' values take
0.8 MB, and a merge reads at most a quarter more rows than the cap, so a file of two or more StatVars peaks at about 23 MB in its buffers and a file
of one StatVar at about 11 MB. The tap as a whole, its enrichment and type reads with its
buffers, adds about 90 MB of Arrow memory and about 120 MB of resident memory to a render at
the cap."""

# Logged, with the subject, when a file's move facts could not be read; the file is linked
# with none.
MOVE_FACTS_FAILED_MARKER = "datasets_move_facts_failed"

# Logged, with the subject, when the summed read folds more frame rows than a groupby may, the
# read's roles are no columns of the file, the columns a read past `MOVE_FACTS_MAX_CELLS`
# reads have more than `MOVE_FACTS_MAX_DISTINCT` distinct values, or the facts cannot end by
# their deadline (`render.move_facts_deadline`).
MOVE_FACTS_SKIPPED_MARKER = "datasets_move_facts_skipped"

UNCELLED = frozenset({"status"})
"""The columns no cell keeps (the frame-layout reader drops `status`), which a read of a file's
row groups for its facts leaves out (`render.file_move_facts`)."""

_METHOD_COLUMN = "measurementMethod"

# Moves when the facts a build reads from the same file under the same index change. Format 3
# reads the cells' values and states the checked calls (`MoveFactsModel.version` 2). Format 4
# states a read past `MOVE_FACTS_MAX_CELLS` cells, unchecked, where format 3 stated none.
# Format 5 counts a file's statistical variables against `MOVE_FACTS_MAX_DISTINCT`, states a summing rank
# only for an additive measure and refuses growth keyed on an untyped ISO group of several
# places. Format 6 runs the summed read's reporter check against the release's coverage
# (`groupby.ReporterCheck`) and keys the facts by that coverage (`coverage_key`). Format 7
# states `measure_is_count` (`code_index.additivity.measure_is_count`) and a growth for each
# change, the preferred first, relative for a count as for a money measure.
_FACTS_FORMAT = "7"


def coverage_key(release: Release) -> str:
    """The key of the coverage `release` serves, which the summed read's reporter check reads
    (`render.member_coverage`, `groupby.ReporterCheck`): the release's imported data digest
    (`graph_release.service.Release.imported_data`), which digests every input the coverage
    view is built from, so a release that changes the coverage moves it and one that changes
    only its builder, declarations text or serving revision does not. The release id, which
    moves with every input, for a release lacking a part that digest reads."""
    try:
        return release.imported_data
    except ViewRefused:
        return release.release_id


def facts_stamp(index: CodeIndex, coverage: str) -> str:
    """The stamp of the facts a read under `index` and the release coverage of key `coverage`
    (`coverage_key`) reads: the index's content hash, the coverage key and the facts' format,
    which a row of the facts is keyed by (`FactsKey`). A read under another coverage release
    does not find any row of the earlier one and reads the facts again."""
    return f"{index.stamp.content_hash}+{coverage}+move_facts.{_FACTS_FORMAT}"


def serving_facts_stamp(index: CodeIndex) -> str:
    """`facts_stamp` of `index` under the release bound where it is called, which a request or a
    worker run computes once and hands on (`current.DefinitionDeps.facts_stamp`).

    Raises:
        graph_release.context.ReleaseNotBound: No release is bound.
    """
    return facts_stamp(index, coverage_key(current_release()))


def judged_digest(partial_years: Collection[int] | None) -> str:
    """The digest of `partial_years`, the years a version serves partly reported or projected
    (`served_partial_years`), `None` when they are unknown: the only input of the move facts
    the version's judged record gives, where `periods.complete_through` stops. A re-judged
    version whose served runs move gets a new digest, so its files' facts are read again."""
    years = None if partial_years is None else sorted(partial_years)
    return hashlib.sha256(json.dumps(years).encode("utf-8")).hexdigest()[:32]


def version_judged(
    coverage: CoverageModel, *, incomplete_after: Sequence[Mapping[str, object]] | None
) -> str:
    """The judged digest of the version of `coverage` and the judged record `incomplete_after`
    (`judged_digest` of `served_partial_years`)."""
    return judged_digest(served_partial_years(coverage, incomplete_after=incomplete_after))


def stored_judged(stored: StoredVersion) -> str | None:
    """The judged digest of the stored version `stored` (`version_judged`), `None` for a
    version whose record has no manifest facts, as a published frame's lineage."""
    facts = stored.facts
    if not isinstance(facts, ManifestFacts):
        return None
    return version_judged(
        CoverageModel.model_validate(facts.coverage), incomplete_after=facts.incomplete_after
    )


def served_partial_years(
    coverage: CoverageModel, *, incomplete_after: Sequence[Mapping[str, object]] | None
) -> frozenset[int] | None:
    """The years a frame of the version of `coverage` and the judged record
    `incomplete_after` (`ManifestFacts.incomplete_after`) serves partly reported or projected:
    those of each `held_back` run it serves. A judged record's every partial or projected entry
    lies in a served run (`manifest.judged_record`), and a version stores no `held_back` member
    for a judgement that did not find any run (`manifest.with_held_back`), so with the member absent a
    judged record of no partial or projected entry states none. With the member absent, a
    record with such an entry leaves them unknown, `None`: the version was minted before
    versions stated their runs, or is a computed one whose record states no runs, and an entry
    names the year its partial period starts in but not the last year its rows reach. No
    record leaves them unknown too. The mint and a re-render from the stored frame both read
    the version's record, so a file states one `complete_through` whichever path wrote
    it."""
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
    """The years `period` covers: a point's year, or every year from a span's start to its
    end (`2018/2022`), none for a period that names no year."""
    start, _, end = period.partition("/")
    first, last = start[:4], (end or start)[:4]
    if not (first.isdigit() and last.isdigit()):
        return range(0)
    return range(int(first), int(last) + 1)


class _Cells:
    """The distinct rows of the tables added, `None` once they number more than
    `MOVE_FACTS_MAX_CELLS`. Each table's distinct rows are read in slices of `_SLICE_ROWS`
    and merged into the accumulated cells once a quarter of the cap is pending, so a merge reads
    at most a quarter more rows than the cap."""

    def __init__(self, *, over: bool = False) -> None:
        self._held: pa.Table | None = None
        self._pending: list[pa.Table] = []
        self._pending_rows = 0
        self._over = over

    def add(self, table: pa.Table) -> None:
        for start in range(0, table.num_rows, _SLICE_ROWS):
            if self._over:
                return
            self._pending.append(_distinct(table.slice(start, _SLICE_ROWS)))
            self._pending_rows += self._pending[-1].num_rows
            if self._pending_rows > max(MOVE_FACTS_MAX_CELLS // 4, _SLICE_ROWS):
                self._merge()

    def _merge(self) -> None:
        tables = [self._held, *self._pending] if self._held is not None else self._pending
        self._pending, self._pending_rows = [], 0
        if not tables:
            return
        merged = _distinct(pa.concat_tables(tables))
        if merged.num_rows > MOVE_FACTS_MAX_CELLS:
            self._held, self._over = None, True
        else:
            self._held = merged

    @property
    def over(self) -> bool:
        """Whether the rows added number more than `MOVE_FACTS_MAX_CELLS`, which no later
        table undoes."""
        return self._over

    def table(self) -> pa.Table | None:
        """The distinct rows added, `None` past `MOVE_FACTS_MAX_CELLS` or when none were."""
        if not self._over:
            self._merge()
        return self._held


_SLICE_ROWS = 25_000


MOVE_FACTS_MAX_DISTINCT = 100_000
"""The most distinct values the tap holds of a file's columns: its StatVars, which every read
of the facts counts, and with them every column `_Columns` reads. A held value takes about
100 bytes as a member of a Python set of strings, so the budget holds about 10 MB, as much as
a buffer of `MOVE_FACTS_MAX_CELLS` cells (about 11 MB). A CRS family over 150 recipients, 30
donors, 20 years and a few hundred StatVars holds about 1,000. A file of more StatVars states
no facts, and so does a read past `MOVE_FACTS_MAX_CELLS` cells whose columns hold more: its
distinct values are those of the same bytes whatever a later read's time, so a refill would
pass the budget again."""


class _Columns:
    """The distinct values of the columns the facts past `MOVE_FACTS_MAX_CELLS` read
    (`calls.unchecked_move_facts`): `stat_var`, `time_period`, `unit`, each facet axis and each
    role, every column of a frame-layout file but `value` and the enrichment columns that
    describe a place or party another column names (`place_type.enrichment_role`). Each
    column's values are a running set, which a table adds only its distinct values to.
    The statistical variables are the tap's set, `stat_vars`, which it fills before each table is
    added and which counts against the budget with the rest. Once the sets would have more
    than `MOVE_FACTS_MAX_DISTINCT` values together, the collector drops its accumulated
    column values (`over`). The tap's separate `stat_vars` set persists."""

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
        """Have no more values, as past `MOVE_FACTS_MAX_DISTINCT`."""
        self._held, self._types, self._count, self._over = {}, {}, 0, True

    @property
    def over(self) -> bool:
        """Whether the columns read have more than `MOVE_FACTS_MAX_DISTINCT` distinct values
        together, which no later table undoes."""
        return self._over

    def distinct(self) -> dict[str, pa.Array | pa.ChunkedArray]:
        """Each column's distinct values, in no stated order; none once `over`."""
        if self._over:
            return {}
        held: dict[str, set[object] | set[str]] = {**self._held}
        if self._stat_vars:
            held[STAT_VAR_COLUMN] = self._stat_vars
        return {
            name: pa.array(list(values), type=self._types[name]) for name, values in held.items()
        }


class RootViewUnread(Exception):
    """Raised by a tap's `enrich` when the default enrichment its cells lack has a graph
    field and the render read no separate name, so the facts would make the render's only
    graph read (`render.with_root_enrichment`). The file states no facts."""


def _distinct(table: pa.Table) -> pa.Table:
    names = table.column_names
    return table.group_by(names, use_threads=False).aggregate([]).select(names)


class MoveFactsTap:
    """Reads the move facts of the frame-layout file its writer writes from the row groups it
    is handed (see the module docstring). `entity_columns` are the frame's roles, and
    `default_enrichment_alone` whether the file's requested columns name part of the default
    enrichment a root reads and nothing else (`render.requests_default_enrichment_alone`). A
    file whose columns name more states no facts. `enrich` adds the default enrichment the
    cells lack (`render.with_root_enrichment`), and gives `None` when it cannot be read.
    `summed_read` runs the checks of the summed read an analysis root of more than one `StatVar`
    makes of the file's frame (`render.check_summed_read`), and is `None` when a root reads
    the file as it is, as it does a file a `groupby` already sums. `sum_deferred` says the
    caller's reservation does not price that read's fold, so a file of two or more statistical variables
    defers its facts in place of running it. `reading_budget_s` bounds the
    time its `add` calls take together (`reading_s`): once they have taken it, the tap reads no
    more and its facts are deferred. `reading_deadline`, a `clock` time, bounds them too: a
    group handed once it has passed is not read and the facts are deferred. A render passes
    its deadline less `render._MOVE_FACTS_MARGIN_S`, so facts no read needs never have the
    write past it. `None` for both leaves the bound to a caller that checks its deadline
    between row groups. `past_fold_ceiling` says the summed read's fold passed
    `render.check_summed_read`'s row ceiling, which defers the facts too. `defer_unclassified`
    defers them, as a render's tap does, when a `StatVar` the facts read has no code index row
    and a trace entry that leaves its count fact unknown (`code_index.additivity.unclassified_refs`):
    one of a trace written before entries stated `measured_property`, and one of a new mint
    whose graph states no single `measuredProperty` or `statType`, so every render of such a
    file defers until the worker's refill, which reads those arcs, stores a row. The refill's
    own tap reads the facts with whatever the graph gave, so a `StatVar` the graph does not
    classify is stored as unknown once, and that row ends the deferral for the link."""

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
        defer_unclassified: bool = False,
    ) -> None:
        self._code_index = code_index
        self._defer_unclassified = defer_unclassified
        self._identity = identity
        self._stated_five_tuples = stated_five_tuples
        self._resolved_stat_var_refs = resolved_stat_var_refs
        self._summed_stat_var_refs = summed_stat_var_refs
        self._partial_years = None if partial_years is None else frozenset(partial_years)
        self._subject_id = subject_id
        self._entity_columns = tuple(entity_columns)
        self._read_by_roots = default_enrichment_alone
        # Why no root reads the file, which `facts` logs once.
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
        # The statistical variables of the cells, at most `MOVE_FACTS_MAX_DISTINCT` (`_add_stat_vars`).
        self._stat_vars: set[str] = set()
        self._stat_vars_over = False
        self._columns = _Columns(self._stat_vars)
        # The first cell, whose columns name the frame's roles past the cap (`_unchecked`).
        self._sample: pa.Table | None = None
        # Built once a second `StatVar` is seen, since only a frame of two or more is read
        # summed (`_group_cells_of`).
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
        """Add the cells of `group`, one row group of the file. A group whose cells cannot be
        read is logged with `MOVE_FACTS_FAILED_MARKER` and ends the tap's reading, so the
        file is written and states no facts. A group handed once the reads have taken
        `reading_budget_s`, or once `reading_deadline` has passed, ends it too, and defers the
        facts."""
        self._rows += group.num_rows
        if STAT_VAR_COLUMN not in group.column_names:
            # A sum that is no grammar frame (`groupby.yields_grammar_frame`), which no root
            # reads as a frame.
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
            # Logged here, so `facts` logs nothing more.
            logger.exception("%s subject_id=%s", MOVE_FACTS_FAILED_MARKER, self._subject_id)
            self._read_by_roots = False
        finally:
            self.reading_s += self._clock() - started

    @property
    def states_facts(self) -> bool:
        """Whether the file can state facts: a root reads it and no read of its cells failed.
        A file that cannot state them states none for good, whatever time a later render has."""
        return self._read_by_roots

    def _capped(self) -> bool:
        """Whether every read the facts may describe has more than `MOVE_FACTS_MAX_CELLS`
        cells, so the tap reads no more cells and its facts are those each column's distinct
        values give (`_unchecked`)."""
        return self._cells.over and (
            self._summed_read is None or self._group_cells is None or self._group_cells.over
        )

    def _settled_none(self) -> bool:
        """Whether the file's statistical variables number more than `MOVE_FACTS_MAX_DISTINCT`, or every
        read the facts may describe is past `MOVE_FACTS_MAX_CELLS` cells and its columns past
        `MOVE_FACTS_MAX_DISTINCT` values, so the file states no facts and the tap reads no
        more."""
        return self._stat_vars_over or (self._capped() and self._columns.over)

    def _add_stat_vars(self, cells: pa.Table) -> None:
        """Add the statistical variables of `cells`. Past `MOVE_FACTS_MAX_DISTINCT` of them the tap drops
        every value and cell it has and reads no more (`_settled_none`)."""
        fresh = set(distinct(cells, STAT_VAR_COLUMN)).difference(self._stat_vars)
        if len(self._stat_vars) + len(fresh) > MOVE_FACTS_MAX_DISTINCT:
            self._stat_vars_over = True
            self._release()
            return
        self._stat_vars.update(fresh)

    def _release(self) -> None:
        """Drop every value and cell collected, once the file states no facts (`_settled_none`)."""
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
            # The cells collected before this group start the group cells. Past the cap they are
            # gone, so the group cells, which the same rows describe, are over too.
            held = self._cells.table()
            self._group_cells = _Cells(over=self._cells.over)
            if held is not None:
                self._group_cells.add(self._group_cells_of(held))
        self._cells.add(cells)
        if self._group_cells is not None:
            self._group_cells.add(self._group_cells_of(cells))

    def _group_cells_of(self, cells: pa.Table) -> pa.Table:
        """`cells` as cells of the summed read: under the subject's `StatVar`, with no
        collapsed axis, no method and no value, which the read's fold states for each group."""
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
        """The move facts of the file, read by `deadline` (`render.move_facts_deadline`), the
        one the summed read's fold and the type read stop at. `None` when the file has
        no row or states none (see the module docstring), or reading them failed. Each
        `None` is logged once, with `MOVE_FACTS_SKIPPED_MARKER` or
        `MOVE_FACTS_FAILED_MARKER`. `deferred` is then set when they were left unread for
        want of a priced summed read (`sum_deferred`), of time, of a fold within the process's ceiling
        (`past_fold_ceiling`), of an enrichment read that failed or of a graph read of a
        `StatVar`'s arcs (`defer_unclassified`), which the worker's refill may have, so
        nothing is stored for them (`ArtifactEntryModel.stored_move_facts`)."""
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
            # `_deferred` logged why.
            return None
        try:
            return self._facts(deadline)
        except Exception:
            logger.exception("%s subject_id=%s", MOVE_FACTS_FAILED_MARKER, self._subject_id)
            return None

    def _facts(self, deadline: float) -> MoveFactsModel | None:
        if self._settled_none():
            # The facts are none whatever the summed read's fold finds.
            return self._too_distinct()
        if self._defer_unclassified and (
            unclassified := unclassified_refs(
                self._code_index,
                self._additive_refs(),
                identity=self._identity,
                stated=self._stated_five_tuples,
            )
        ):
            # A row stored now would be final with the count unknown, so the refill, which
            # reads the arcs in one batch off the request, stores the facts.
            logger.info(
                "%s subject_id=%s rows=%s: %d statistical variables need a graph read of "
                "their arcs",
                MOVE_FACTS_SKIPPED_MARKER,
                self._subject_id,
                self._rows,
                len(unclassified),
            )
            self.deferred = True
            return None
        summed_read = None
        cells: pa.Table | None = None
        rows: int | None = self._rows
        if self._summed_read is not None and len(self._stat_vars) >= 2:
            if self._sum_deferred:
                # The caller's reservation did not price the summed read's fold
                # (`pricing.RenderAsk.sums_facts`), so the worker's refill reads it.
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
                # Past the fold ceiling the process runs under, which the worker's refill
                # reads under its larger one (`worker_groupby_fold_max_rows`). Past the
                # worker's, no read of these bytes ends (`past_fold_ceiling`).
                self.past_fold_ceiling = True
                return self._deferred()
            except TimeoutError:
                # Past the facts' deadline during the fold (`FoldDeadlinePassed`).
                return self._deferred()
            if self._clock() >= deadline:
                # The fold's last stage, which no check of the fold follows, ended past it.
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
            facts = calls.move_facts(
                frame,
                rows=rows,
                partial_periods=self._partial_periods(distinct(frame.table, TIME_PERIOD_COLUMN)),
                dimensionless=dimensionless(units),
                additive_across_entities=self._additive(units),
                measure_is_count=measure_is_count(self._five_tuples()),
                summed_read=summed_read,
                deadline=deadline,
                clock=self._clock,
            )
        except TimeoutError:
            # Past the deadline before one of the engine's checks.
            return self._deferred()
        return _model(facts)

    def _unchecked(
        self, deadline: float, *, summed_read: SummedRead | None, folded: CodesCollapse | None
    ) -> MoveFactsModel | None:
        """The facts of a read past `MOVE_FACTS_MAX_CELLS` cells, from each column's distinct
        values with no check over its rows (`calls.unchecked_move_facts`): the file's
        read, or the summed read `folded` when it sums. The summed read keeps every column of
        the file's rows but the axes it collapses, its method and its value, as its cells do
        (`_summed_cells`), so a kept column's distinct values over its groups are those over
        the file's rows, each of which lies in one group. For summed rows, use the
        definition's `StatVar` and the fold's methods. Return `None` and log when a role of the read is
        no column of the file, as one the enrichment would add, and when the columns have more
        than `MOVE_FACTS_MAX_DISTINCT` distinct values (`_Columns`)."""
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
            measure_is_count=measure_is_count(self._five_tuples()),
            summed_read=summed_read,
        )
        return _model(facts)

    def _enriched_frame(self, cells: pa.Table, deadline: float) -> Frame | None:
        """The frame of `cells` with the default enrichment they lack (`enrich`), `None` when
        it cannot be read: deferred when the deadline passed or the read failed."""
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
            # The graph may answer a later read, as it may give a later one time.
            self.deferred = True
            return None
        return frame_from_frame_layout_table(enriched)

    def _additive(self, units: Collection[UnitCell]) -> bool | None:
        return additive_across_entities(self._five_tuples(), units=units)

    def _five_tuples(self) -> tuple[FiveTuple | None, ...]:
        """The arcs of each `StatVar` of `_additive_refs`, `None` where they are unknown."""
        return stat_var_five_tuples(
            self._code_index,
            self._additive_refs(),
            identity=self._identity,
            stated=self._stated_five_tuples,
        )

    def _additive_refs(self) -> list[str]:
        """The statistical variables whose arcs decide `additive_across_entities` and
        `measure_is_count`: those the file's cells
        contain, so a resolved `StatVar` without rows determines nothing. A file of a `groupby` sum
        has the definition's ref alone (`dcid:<subject_id>`), so its arcs are those of
        the statistical variables the sum added, `summed_stat_var_refs` (`groupby.selected_contributors`),
        so a member its `codes` selection leaves out decides nothing either."""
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
        """Skip the facts for want of time, which a later render may have (`deferred`)."""
        self.deferred = True
        self._skipped()

    def _summed_cells(self, folded: CodesCollapse) -> pa.Table | None:
        """One cell per group of the summed read `folded`: the group cells of its key, each
        given the group's method and total. `None` when the group cells number more than
        `MOVE_FACTS_MAX_CELLS` or when the file's cells passed that cap before a second
        `StatVar` was seen.

        Raises:
            ValueError: The group cells do not have one cell per group of `folded`.
        """
        if self._group_cells is None:
            # Past the cap before a second `StatVar` was seen.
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
