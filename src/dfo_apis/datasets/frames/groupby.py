"""Validate `groupby.by` and derive each frame's collapse axes.

The collapse set is the decoded, declared-summable axes minus `by`. Unknown
names refuse before per-frame checks. An undeclared axis absent from one frame
is a no-op. `stat_var` joins the collapse only when a CRS axis collapses or a
kept axis rolls up to a level. A decoded axis not declared summable stays out
of the collapse. Each decoded `stat_var_<axis>` cell has the code's dcid
(`dfo_apis.datasets.frames.decode`), so a kept axis groups by code and two codes sharing a
label stay two rows. `groupby.levels` rewrites a kept hierarchical axis's decoded
codes to their ancestors at one depth (`roll_up_levels`), so the sum groups each
code under its ancestor's dcid.

The guards refuse ambiguous measures, unknown axes, decode gaps, and rows of
several datasets. They use code-index declarations and frame data. The reshape engine
performs the sum.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar import unit_codes

from dfo_analysis_engine.kernel.columnar import named_reporters
from dfo_apis.datasets.frames.decode import build_decode_plan
from dfo_data_tools.indexes.code_index.model.composites import (
    component_of,
    components_splice,
    components_sum,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import (
    CodeSystemDeclaration,
    CompositeDeclaration,
    StatVarRow,
    summable_axes,
)
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY
from dfo_data_tools.materialise.frames.columnar import grouped_in_row_order
from dfo_data_tools.materialise.output.profile import OutputProfile
from dfo_data_tools.materialise.output.reshape import RollupNotSummableError, Table, TableLike
from dfo_data_tools.platform.vocabulary.columns import PROVENANCE_COLUMN
from dfo_data_tools.platform.vocabulary.declared_roles import KNOWN_ROLE_NAMES

if TYPE_CHECKING:
    from dfo_apis.datasets.wire.models.mint import GroupbyOptions
    from dfo_data_tools.indexes.series_coverage.coverage_types import Role
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
    from dfo_data_tools.indexes.series_coverage.schema import RoleNames

_STAT_VAR_COLUMN = "stat_var"
_STAT_VAR_REF_PREFIX = "dcid:"
"""Mirrors `datasets_api.decode`'s own constants of the same name -- see
that module's docstring for why the prefix has to be stripped before a
table ref matches `index.statvars`."""

# Mirrors the fixed frame columns in `dfo_data_tools.materialise.output.reshape`. Keep them local
# to avoid importing the grammar package. `value` stays valid in `by` as the
# summed column, which appears on every frame.
_ALWAYS_PRESENT_COLUMNS: frozenset[str] = frozenset(
    ("time_period", "value", "unit", "measurementMethod", PROVENANCE_COLUMN, "status")
)


def _bare_dcid(ref: str) -> str:
    return ref.removeprefix(_STAT_VAR_REF_PREFIX)


def declared_axes_present(
    *,
    decoded_code_systems: Sequence[str],
    declarations: Mapping[str, CodeSystemDeclaration],
) -> frozenset[str]:
    """Return declared-summable code systems decoded in this frame."""
    return summable_axes(declarations) & frozenset(decoded_code_systems)


def collapse_axes(
    *,
    by: Sequence[str],
    decoded_code_systems: Sequence[str],
    declarations: Mapping[str, CodeSystemDeclaration],
) -> tuple[str, ...]:
    """Return sorted decoded summable axes absent from `by`.

    `stat_var` is added by the caller only when this tuple is non-empty.
    Unknown names are checked separately. An axis absent from this frame contributes
    zero collapse entry.
    """
    keep = frozenset(by)
    present = declared_axes_present(
        decoded_code_systems=decoded_code_systems, declarations=declarations
    )
    return tuple(sorted(present - keep))


def unsummed_axes(
    *,
    decoded_code_systems: Sequence[str],
    declarations: Mapping[str, CodeSystemDeclaration],
) -> tuple[str, ...]:
    """Return sorted decoded code systems not declared summable.

    A sum never collapses these, so each stays a grain column of the summed rows.
    """
    return tuple(sorted(frozenset(decoded_code_systems) - summable_axes(declarations)))


def levels_in_frame(
    *, levels: Mapping[str, int] | None, decoded_code_systems: Sequence[str]
) -> dict[str, int]:
    """Return the `groupby.levels` entries whose axis this frame decodes. A level axis the
    frame's statistical variables do not include rolls nothing up, as an absent `by` axis collapses nothing."""
    decoded = frozenset(decoded_code_systems)
    return {axis: depth for axis, depth in (levels or {}).items() if axis in decoded}


def selected_stat_vars(
    lookup: Mapping[str, Mapping[str, str]],
    *,
    codes: Mapping[str, Sequence[str]] | None,
    decoded_code_systems: Sequence[str],
) -> frozenset[str] | None:
    """Return the `StatVar` refs of `lookup` whose decoded code on each `groupby.codes` axis this
    frame decodes is one of that axis's listed codes, or `None` when `codes` names no such
    axis. `lookup` is the decode lookup after any `levels` roll-up (`roll_up_levels`), so a
    `StatVar` is selected by its rolled code. A row's decoded cell is its `StatVar`'s lookup cell,
    so a row is kept exactly when its `stat_var` is in the result. A `StatVar` with no cell on an
    axis reads an empty cell, which no code matches. An axis outside `decoded_code_systems`
    selects on nothing. A render refuses a selection on one (`render._decoded_selection`)."""
    decoded = frozenset(decoded_code_systems)
    in_frame = {
        axis: frozenset(listed) for axis, listed in (codes or {}).items() if axis in decoded
    }
    if not in_frame:
        return None
    return frozenset(
        ref
        for ref, cells in lookup.items()
        if all(cells.get(axis) in listed for axis, listed in in_frame.items())
    )


def selected_contributors(
    contributors: Iterable[str],
    *,
    index: CodeIndex,
    codes: Mapping[str, Sequence[str]] | None,
    levels: Mapping[str, int] | None = None,
) -> list[str]:
    """Return `contributors` (`dcid:` refs or bare dcids), in their order, that a groupby with
    the selection `codes` and the roll-up `levels` sums: each one whose code-index code on every
    `codes` axis, after any `levels` roll-up (`roll_up_levels`), is listed (`selected_stat_vars`),
    as the render sums only the rows of those codes. An axis no contributor includes selects on
    nothing."""
    refs = list(contributors)
    if not codes:
        return refs
    lookup: dict[str, dict[str, str]] = {}
    for ref in refs:
        statvar = index.statvar_by_dcid(_bare_dcid(ref))
        lookup[ref] = dict(statvar.constraint_properties) if statvar is not None else {}
    if levels:
        lookup = roll_up_levels(lookup, index=index, levels=levels)
    carried = sorted({axis for cells in lookup.values() for axis in cells})
    selected = selected_stat_vars(lookup, codes=codes, decoded_code_systems=carried)
    return refs if selected is None else [ref for ref in refs if ref in selected]


def sums_components(*, by: Sequence[str], composite: CompositeDeclaration | None) -> bool:
    """Return true when the groupby adds the components of `composite`, the composite the
    frame's rows include as their provenance or `None`, into one total: the composite's
    components sum (`dfo_data_tools.indexes.code_index.model.composites.components_sum`) and `by` does not keep any `stat_var`.

    A stacked composite's components are parts of one total by declaration, so their statistical variables
    sum whether or not they decode a summable axis. DAC2a's total ODA and its imputed
    multilateral ODA differ only on the aid type, which is not summable."""
    return composite is not None and components_sum(composite) and _STAT_VAR_COLUMN not in by


def splices_components(*, by: Sequence[str], composite: CompositeDeclaration | None) -> bool:
    """Return true when the groupby splices the components of `composite`, the composite the
    frame's rows include as their provenance or `None`, into one observation group per cell: the
    composite's components splice (`dfo_data_tools.indexes.code_index.model.composites.components_splice`) and `by` omits `stat_var`. Each cell takes the members of the component that supplies it, and
    `SpliceCheck` refuses a frame in which it cannot."""
    return composite is not None and components_splice(composite) and _STAT_VAR_COLUMN not in by


def sums_stat_vars(
    *,
    by: Sequence[str],
    levels: Mapping[str, int] | None,
    decoded_code_systems: Sequence[str],
    declarations: Mapping[str, CodeSystemDeclaration],
    composite: CompositeDeclaration | None = None,
) -> bool:
    """Return true when the groupby collapses this frame's statistical variables: a decoded summable axis
    collapses, `by` leaves out `stat_var` on a frame decoding a summable axis
    (`rekeys_stat_vars`), a kept axis rolls up to a level, the frame's stacked composite adds
    its components (`sums_components`), or its spliced composite splices them
    (`splices_components`)."""
    return (
        bool(
            collapse_axes(
                by=by, decoded_code_systems=decoded_code_systems, declarations=declarations
            )
        )
        or rekeys_stat_vars(
            by=by, decoded_code_systems=decoded_code_systems, declarations=declarations
        )
        or bool(levels_in_frame(levels=levels, decoded_code_systems=decoded_code_systems))
        or sums_components(by=by, composite=composite)
        or splices_components(by=by, composite=composite)
    )


_COMPONENT_COLUMN = "__component"
_CODES_COLUMN = "__codes"


class SpliceCheck:
    """The rows of a spliced composite's frame, noted chunk by chunk as Arrow group-bys before
    its `stat_var` collapse, so the collapse serves each cell from one component and leaves out
    two components' values.

    A cell is a role tuple and time period (`cell_columns`). A row's component is the one of
    `composite` that serves its `StatVar` (`dfo_data_tools.indexes.code_index.model.composites.component_of`). Each noted
    chunk keeps only its distinct cells with their components, and its distinct cells with
    the kept codes and statistical variables of the members `selection` keeps, so the check has at most
    a few short columns per frame row, beside the fold's `config.ARROW_FOLD_BYTES_PER_ROW`, and no
    Python object per row.

    `refuse_structure` reads every row, whatever `selection` keeps, and raises
    `RollupNotSummableError` (`rollup_not_summable`): `spliced_component_unknown` for a
    `StatVar` no one component serves, among the resolved `members` or the rows, else
    `spliced_overlap` for the first cell with rows of two components.

    While a splice runs, every fold of the collapse reads an absent member as no row, since a
    spliced cell has one component's members and none of the others', and its codes on a
    collapsed axis can differ from another component's. `refuse_missing`, run after the
    `stat_var` fold's preconditions, states the folds' missing-member rule for the
    component supplying each cell instead, unless `missing_reads_zero`: a cell's group of kept
    codes (`kept_code_systems`, the decoded axes the collapse does not sum, read from
    `lookup`) expects every member of that component that `selection` keeps with those codes,
    so every code of a collapsed axis that component's members have. A row with a null or
    non-string `stat_var` refuses `missing_members` too, where the fold would read it: with no
    `selection`, since a selection does not keep any row without a member."""

    def __init__(
        self,
        composite: CompositeDeclaration,
        *,
        index: CodeIndex,
        cell_columns: Sequence[str],
        members: Iterable[str],
        lookup: Mapping[str, Mapping[str, str]],
        kept_code_systems: Sequence[str],
        missing_reads_zero: bool,
        selection: Mapping[str, frozenset[str]] | None = None,
    ) -> None:
        self._composite = composite
        self._index = index
        self.cell_columns = tuple(cell_columns)
        self._lookup = lookup
        self._kept = tuple(kept_code_systems)
        self._missing_reads_zero = missing_reads_zero
        self._selection = selection
        self._component_of: dict[str, str | None] = {}
        self._unknown: str | None = None
        self._expected: dict[tuple[str, str], set[str]] = {}
        for ref in members:
            component = self._component(ref)
            if component is not None and self._selected(ref):
                self._expected.setdefault((component, self._codes(ref)), set()).add(ref)
        self._cell_parts: list[pa.Table] = []
        self._member_parts: list[pa.Table] = []
        self._null_rows = 0

    def note(self, stat_vars: pa.Array | pa.ChunkedArray, cells: pa.Table) -> None:
        """Note the rows whose `stat_var` refs are `stat_vars`, strings with a null for a row
        with none, and whose cells are the rows of `cells`, its `cell_columns`."""
        stat_vars = pc.cast(stat_vars, pa.string())
        if stat_vars.null_count:
            if self._selection is None:
                self._null_rows += stat_vars.null_count
            valid = pc.is_valid(stat_vars)
            stat_vars, cells = stat_vars.filter(valid), cells.filter(valid)
        if len(stat_vars) == 0:
            return
        refs = cast("list[str]", pc.unique(stat_vars).to_pylist())
        positions = pc.index_in(stat_vars, value_set=pa.array(refs, pa.string()))
        components = pa.array([self._component(ref) for ref in refs], pa.string()).take(positions)
        keyed = cells.select(list(self.cell_columns)).append_column(_COMPONENT_COLUMN, components)
        self._cell_parts.append(
            grouped_in_row_order(keyed, keys=[*self.cell_columns, _COMPONENT_COLUMN])
        )
        if self._missing_reads_zero:
            return
        selected = pa.array([self._selected(ref) for ref in refs], pa.bool_()).take(positions)
        codes = pa.array([self._codes(ref) for ref in refs], pa.string()).take(positions)
        members = (
            keyed.append_column(_CODES_COLUMN, codes)
            .append_column(_STAT_VAR_COLUMN, stat_vars)
            .filter(selected)
        )
        self._member_parts.append(
            grouped_in_row_order(
                members,
                keys=[*self.cell_columns, _COMPONENT_COLUMN, _CODES_COLUMN, _STAT_VAR_COLUMN],
            )
        )

    def refuse_structure(self) -> None:
        """Raise `RollupNotSummableError` for a `StatVar` no one component serves, else for a
        cell with rows of two components."""
        if self._unknown is not None:
            raise RollupNotSummableError(
                f"groupby axis {_STAT_VAR_COLUMN!r} refused: {self._unknown!r} is a member of "
                f"no one component of the spliced composite {self._composite.provenance!r}, "
                "so no cell can be read as one component's",
                axis=_STAT_VAR_COLUMN,
                precondition="spliced_component_unknown",
            )
        if not self._cell_parts:
            return
        held = grouped_in_row_order(
            pa.concat_tables(self._cell_parts, promote_options="default"),
            keys=self.cell_columns,
            aggregations=[(_COMPONENT_COLUMN, "distinct")],
        )
        lengths = cast(
            "pa.Int32Array",
            pc.list_value_length(held.column(f"{_COMPONENT_COLUMN}_distinct").combine_chunks()),
        )
        overlapping = held.filter(
            cast("pa.BooleanArray", pc.greater(lengths, pa.scalar(1, pa.int32())))
        )
        if overlapping.num_rows == 0:
            return
        first = overlapping.slice(0, 1).to_pylist()[0]
        roles = sorted(first.pop(f"{_COMPONENT_COLUMN}_distinct"))
        raise RollupNotSummableError(
            f"groupby axis {_STAT_VAR_COLUMN!r} refused: the spliced composite "
            f"{self._composite.provenance!r} serves one component in each cell, but the cell "
            f"{first!r} holds rows of {roles!r}, so the frame's components overlap and their "
            "values are not added",
            axis=_STAT_VAR_COLUMN,
            precondition="spliced_overlap",
            cell=first,
        )

    def refuse_missing(self) -> None:
        """Raise `RollupNotSummableError` (`missing_members`) for a row with no `stat_var`, or
        a cell lacking a member of the component supplying it, unless `missing_reads_zero`."""
        if self._missing_reads_zero:
            return
        if self._null_rows:
            raise RollupNotSummableError(
                f"groupby axis {_STAT_VAR_COLUMN!r} refused: {self._null_rows} row(s) of the "
                f"spliced composite {self._composite.provenance!r} hold no {_STAT_VAR_COLUMN!r} "
                "(a null/suppressed member), and the source has not declared missing members "
                "as zero",
                axis=_STAT_VAR_COLUMN,
                precondition="missing_members",
            )
        if not self._member_parts:
            return
        groups = grouped_in_row_order(
            pa.concat_tables(self._member_parts, promote_options="default"),
            keys=[*self.cell_columns, _COMPONENT_COLUMN, _CODES_COLUMN],
            aggregations=[(_STAT_VAR_COLUMN, "distinct")],
        )
        for group in groups.to_pylist():
            observed = set(group.pop(f"{_STAT_VAR_COLUMN}_distinct"))
            component = group.pop(_COMPONENT_COLUMN)
            expected = self._expected.get((component, group.pop(_CODES_COLUMN)), set())
            if absent := expected - observed:
                raise RollupNotSummableError(
                    f"groupby axis {_STAT_VAR_COLUMN!r} refused: expected member(s) "
                    f"{tuple(sorted(absent))!r} of the spliced composite's component "
                    f"{component!r} never appear in the cell {group!r}, and the source has "
                    "not declared missing members as zero",
                    axis=_STAT_VAR_COLUMN,
                    precondition="missing_members",
                    cell=group,
                )

    def _codes(self, ref: str) -> str:
        codes = self._lookup.get(ref, {})
        return json.dumps([codes.get(code_system) for code_system in self._kept])

    def _selected(self, ref: str) -> bool:
        if self._selection is None:
            return True
        codes = self._lookup.get(ref, {})
        return all(codes.get(axis) in kept for axis, kept in self._selection.items())

    def _component(self, ref: str) -> str | None:
        """The role of the one component serving `ref`, noting `ref` as unknown when none
        does."""
        if ref not in self._component_of:
            row = self._index.statvar_by_dcid(_bare_dcid(ref))
            role = component_of(self._composite, row) if row is not None else None
            self._component_of[ref] = role
            if role is None and self._unknown is None:
                self._unknown = ref
        return self._component_of[ref]


_REPORTER_COLUMN = "__reporter"
_TOTAL_COLUMN = "__total"
_YEAR_COLUMN = "__year"
_SERIES_COLUMN = "__series"
# `dfo_data_tools.indexes.series_coverage.index.CoverageIndex.series_provenances`' provenance column.
_PROVENANCE_COLUMN = "provenance"


class MemberCoverage:
    """The release's record of which member provenance files each observation group of a dataset
    declaring `members_report_overlapping_accounts`, as `ReporterCheck` reads it.

    `index` returns the bound release's `CoverageIndex`. It is called at most once, when a
    total first misses a member, and every later read of the collapse reads the index that
    call returned (`index()`), so one collapse reads one release. `scope` has the member
    provenances the request's pin selects (`dfo_apis.datasets.identities.adapter.provenance_pin`), `None`
    for a request pinning none, which selects every member."""

    __slots__ = ("_index", "_read", "scope")

    def __init__(
        self, *, index: Callable[[], CoverageIndex], scope: frozenset[str] | None = None
    ) -> None:
        self._read = index
        self._index: CoverageIndex | None = None
        self.scope = scope

    def index(self) -> CoverageIndex:
        """The release's coverage index, read on the first call."""
        if self._index is None:
            self._index = self._read()
        return self._index


@dataclass(frozen=True, slots=True)
class _Located:
    """Where the release's coverage files the expected members of the totals a
    `ReporterCheck` found short.

    `refs` maps each expected `StatVar`'s bare dcid to its ref. `names` has the coverage role
    names of each expected `StatVar` whose coverage includes role names, by bare dcid, and
    `unlocatable` the refs with coverage but no role names. `rows` are the short totals'
    rows. `filers` records, per short total and filer, the expected statistical variables the filer files at
    the total's key (`filed`) and those present in the total (`held`). `any_filer` contains
    the same per short total for the statistical variables any filer files there. A filer is a member
    provenance, or null for a facet naming no provenance."""

    index: CoverageIndex
    refs: Mapping[str, str]
    names: Mapping[str, RoleNames]
    unlocatable: frozenset[str]
    rows: pa.Table
    filers: pa.Table
    any_filer: pa.Table


class ReporterCheck:
    """The rows a collapse of a dataset declaring `members_report_overlapping_accounts` sums,
    noted chunk by chunk as Arrow group-bys before its `stat_var` collapse: each row's cell,
    kept codes, `StatVar` and reporting organisation (`reporting_organisation`, the member
    provenance that filed it).

    A cell is a role tuple and time period (`cell_columns`). A total is a cell and the codes
    of the decoded axes the collapse does not sum (`kept_code_systems`, read from `lookup`).
    Only the rows of the statistical variables `selection` keeps are noted, and a row with no `stat_var`
    is not, so the check has a few short columns per distinct row.

    `summed_reporters` counts the reporting organisations whose rows the collapse sums, and
    reads zero unless some total folds rows of two or more of them, the figure the
    `reporters_summed` warning describes. `framed_reporters` counts the members of
    `overlapping`, the overlap policy (`dfo_data_tools.indexes.code_index.views.members.overlapping_reporters`), the noted
    rows name, by the rule every count reads (`named_reporters`), the figure the
    `reporters_combined` warning describes when two or more sit side by side in the frame and
    no total adds two of them.

    `refuse_unknown_absence`, run with `reads_zero` after the `stat_var` fold checks its
    preconditions, refuses a total missing a member whose absence the dataset reads as
    unknown in the cell's year. The expected members of a total are the `members` that
    `selection` keeps with its codes. An absent member's observation group is the member at the total's
    key: the cell's values in the columns its coverage role names map the provider and recipient
    to (`CoverageIndex.role_names`), `ABSENT_ENTITY` for a role it lacks, and any value of a
    cell column it records no role in or of a role whose column the cells lack. The coverage
    names the provenances filing it (`coverage`), whatever years the request reads:

    - An observation group some of `member_provenances` file reads zero when each of them inside the
      request's `MemberCoverage.scope` has data in the cell's year,
      `reads_zero(provenance, year)` (`dfo_data_tools.indexes.code_index.views.members.absent_reads_zero_in`). An observation group
      filed only outside the scope adds nothing to the scoped total and is not missing.
    - An observation group no member files, one no member ever published, reads zero when every reporting
      organisation of the total's rows has data in that year, as a publisher reporting only
      some of the family's members reads.
    - A member with coverage but no role names cannot be placed, and an observation group a facet
      naming no provenance files has no known publisher, so either absence reads unknown.

    Without `coverage` no observation group is known to be filed, so each absent member is judged by
    the total's reporting organisations."""

    def __init__(
        self,
        *,
        cell_columns: Sequence[str],
        members: Iterable[str],
        lookup: Mapping[str, Mapping[str, str]],
        kept_code_systems: Sequence[str],
        selection: Mapping[str, frozenset[str]] | None = None,
        reads_zero: Callable[[str | None, int | None], bool] | None = None,
        coverage: MemberCoverage | None = None,
        member_provenances: Iterable[str] = (),
        overlapping: frozenset[str],
    ) -> None:
        self.cell_columns = tuple(cell_columns)
        self._lookup = lookup
        self._kept = tuple(kept_code_systems)
        self._selection = selection
        self._reads_zero = reads_zero
        self._coverage = coverage
        self._member_provenances = frozenset(member_provenances)
        self._overlapping = overlapping
        self._expected: dict[str, set[str]] = {}
        for ref in members:
            if self._selected(ref):
                self._expected.setdefault(self._codes(ref), set()).add(ref)
        self._parts: list[pa.Table] = []

    def note(
        self,
        stat_vars: pa.Array | pa.ChunkedArray,
        reporters: pa.Array | pa.ChunkedArray,
        cells: pa.Table,
    ) -> None:
        """Note the rows whose `stat_var` refs are `stat_vars`, whose reporting organisations
        are `reporters` and whose cells are the rows of `cells`, its `cell_columns`."""
        stat_vars = pc.cast(stat_vars, pa.string())
        reporters = pc.cast(reporters, pa.string())
        valid = pc.is_valid(stat_vars)
        stat_vars, reporters, cells = (
            stat_vars.filter(valid),
            reporters.filter(valid),
            cells.filter(valid),
        )
        if len(stat_vars) == 0:
            return
        refs = cast("list[str]", pc.unique(stat_vars).to_pylist())
        positions = pc.index_in(stat_vars, value_set=pa.array(refs, pa.string()))
        selected = pa.array([self._selected(ref) for ref in refs], pa.bool_()).take(positions)
        codes = pa.array([self._codes(ref) for ref in refs], pa.string()).take(positions)
        noted = (
            cells.select(list(self.cell_columns))
            .append_column(_CODES_COLUMN, codes)
            .append_column(_STAT_VAR_COLUMN, stat_vars)
            .append_column(_REPORTER_COLUMN, reporters)
            .filter(selected)
        )
        self._parts.append(
            noted.group_by(
                [*self.cell_columns, _CODES_COLUMN, _STAT_VAR_COLUMN, _REPORTER_COLUMN],
                use_threads=False,
            ).aggregate([])
        )

    def summed_reporters(self) -> int:
        """How many reporting organisations the totals folding rows of two or more of them
        name, else 0. A row naming no reporting organisation counts as none."""
        if not self._parts:
            return 0
        noted = pa.concat_tables(self._parts, promote_options="default")
        totals = _row_codes(noted, [*self.cell_columns, _CODES_COLUMN])
        reporters = noted.column(_REPORTER_COLUMN)
        aggregation: tuple[str, Literal["count_distinct"], pc.CountOptions] = (
            _REPORTER_COLUMN,
            "count_distinct",
            pc.CountOptions(mode="only_valid"),
        )
        per_total = (
            pa.table({_TOTAL_COLUMN: totals, _REPORTER_COLUMN: reporters})
            .group_by(_TOTAL_COLUMN, use_threads=False)
            .aggregate([aggregation])
        )
        mixing = per_total.filter(
            cast(
                "pa.BooleanArray",
                pc.greater_equal(
                    per_total.column(f"{_REPORTER_COLUMN}_count_distinct"),
                    pa.scalar(2, pa.int64()),
                ),
            )
        ).column(_TOTAL_COLUMN)
        if len(mixing) == 0:
            return 0
        summed = reporters.filter(pc.is_in(totals, value_set=mixing.combine_chunks()))
        return len(pc.unique(summed).drop_null())

    def framed_reporters(self) -> int:
        """How many members of the overlap policy the noted rows name, across every total
        (`named_reporters`). A row naming no reporting organisation, or one outside the
        policy, counts as none."""
        if not self._parts:
            return 0
        reporters = pa.chunked_array(
            [part.column(_REPORTER_COLUMN) for part in self._parts], type=pa.string()
        )
        return len(named_reporters(reporters, self._overlapping))

    def refuse_unknown_absence(self) -> None:
        """Raise `RollupNotSummableError` (`missing_members`) for a total missing a member
        whose absence reads unknown in its cell's year. A no-op without `reads_zero`.

        The check counts, per short total and filer, the distinct expected statistical variables the
        filer files at the total's key against those present in the total
        (`_filed_absences`), and per short total the statistical variables no filer files. The index
        counts the filers per key and names the filers of the observed statistical variables alone
        (`CoverageIndex.series_filers`), so the tables grow with the short totals, their
        filers and the noted rows, whatever the count of expected statistical variables, and no coverage
        row of an unobserved group is listed. Python judges each distinct
        `(provenance, year)` pair once and reads the refused total alone to name its
        member."""
        if self._reads_zero is None or not self._parts:
            return
        noted = pa.concat_tables(self._parts, promote_options="default")
        noted = noted.append_column(
            _TOTAL_COLUMN, _row_codes(noted, [*self.cell_columns, _CODES_COLUMN])
        )
        short = self._short_totals(noted)
        if short is None:
            return
        rows = self._with_years(
            noted.filter(pc.is_in(noted.column(_TOTAL_COLUMN), value_set=short.column(0)))
        )
        located = None if self._coverage is None else self._locate(self._coverage.index(), rows)
        if located is not None:
            self._refuse_unlocatable(located)
            self._refuse_filed(located)
        self._refuse_unfiled(rows, short, located)

    def _short_totals(self, noted: pa.Table) -> pa.Table | None:
        """The totals in `noted` with fewer distinct expected statistical variables than their codes
        expect: `_TOTAL_COLUMN`, then the count of distinct expected statistical variables in each total
        (`observed`) and the count its codes expect (`expected`). None when no total is
        short."""
        pair_columns = [_CODES_COLUMN, _STAT_VAR_COLUMN]
        pairs = [(codes, ref) for codes, refs in self._expected.items() for ref in refs]
        expected_pairs = pa.table(
            {
                _CODES_COLUMN: pa.array([codes for codes, _ in pairs], pa.string()),
                _STAT_VAR_COLUMN: pa.array([ref for _, ref in pairs], pa.string()),
            }
        )
        pair_codes = _row_codes(
            pa.concat_tables(
                [noted.select(pair_columns).cast(expected_pairs.schema), expected_pairs]
            ),
            pair_columns,
        )
        rows = noted.num_rows
        expected_pair = pc.is_in(pair_codes.slice(0, rows), value_set=pair_codes.slice(rows))
        codes_order = list(self._expected)
        expected_count = pa.array(
            [len(self._expected[codes]) for codes in codes_order], pa.int64()
        ).take(
            pc.index_in(noted.column(_CODES_COLUMN), value_set=pa.array(codes_order, pa.string()))
        )
        member = pc.if_else(expected_pair, pair_codes.slice(0, rows), pa.scalar(None, pa.int64()))
        counted: tuple[str, Literal["count_distinct"], pc.CountOptions] = (
            "member",
            "count_distinct",
            pc.CountOptions(mode="only_valid"),
        )
        highest: tuple[str, Literal["max"], None] = ("expected", "max", None)
        per_total = (
            pa.table(
                {
                    _TOTAL_COLUMN: noted.column(_TOTAL_COLUMN),
                    "member": member,
                    "expected": expected_count,
                }
            )
            .group_by(_TOTAL_COLUMN, use_threads=False)
            .aggregate([counted, highest])
            .rename_columns([_TOTAL_COLUMN, "observed", "expected"])
        )
        short = per_total.filter(
            cast(
                "pa.BooleanArray",
                pc.less(per_total.column("observed"), per_total.column("expected")),
            )
        )
        return short if short.num_rows else None

    def _with_years(self, rows: pa.Table) -> pa.Table:
        """`rows` with the year each row's cell begins in (`_leading_year`), each distinct
        period read once."""
        periods = rows.column(self.cell_columns[-1]).combine_chunks()
        distinct = pc.unique(periods)
        years = pa.array([_leading_year(period) for period in distinct.to_pylist()], pa.int64())
        return rows.append_column(
            _YEAR_COLUMN, years.take(pc.index_in(periods, value_set=distinct))
        )

    def _locate(self, index: CoverageIndex, rows: pa.Table) -> _Located:
        """Where the coverage files the expected statistical variables at the keys of `rows`, the short
        totals' rows (`_Located`).

        The expected statistical variables sharing coverage role names form one part, keyed by the cell
        columns those names map (`_part_key`). One `CoverageIndex.series_filers` read per part
        counts the part's filers at each key and names the filers of the totals' observed
        statistical variables at theirs. Parts have disjoint statistical variables, so their counts add."""
        by_variable = {_bare_dcid(ref): ref for refs in self._expected.values() for ref in refs}
        covered = {v: index.role_names.get(v) for v in by_variable if index.covers(v)}
        names = {v: found for v, found in covered.items() if found is not None}
        group_ids = {codes: group for group, codes in enumerate(self._expected)}
        codes_by_group = pa.array(list(self._expected), pa.string())
        parts: dict[RoleNames, list[str]] = {}
        for variable, found in names.items():
            parts.setdefault(found, []).append(variable)
        totals = self._totals(rows)
        filers: list[pa.Table] = []
        any_filer: list[pa.Table] = []
        for found, variables in parts.items():
            key_columns, bound, open_roles = self._part_key(found, rows)
            refs = pa.array([by_variable[v] for v in variables], pa.string())
            queries = (
                rows.filter(pc.is_in(rows.column(_STAT_VAR_COLUMN), value_set=refs))
                .select([_TOTAL_COLUMN, _STAT_VAR_COLUMN, *key_columns])
                .group_by([_TOTAL_COLUMN, _STAT_VAR_COLUMN, *key_columns], use_threads=False)
                .aggregate([])
            )
            counted = index.series_filers(
                variables={v: group_ids[self._codes(by_variable[v])] for v in variables},
                provenances=self._member_provenances,
                bound=bound,
                open_roles=open_roles,
                observed=self._observed_series(queries, found),
            )
            counts = counted.counts
            key = [*key_columns, _CODES_COLUMN]
            count_keys = pa.table(
                {
                    **{
                        column: pc.cast(
                            counts.column("donor" if column == found.donor else "recipient"),
                            rows.schema.field(column).type,
                        )
                        for column in key_columns
                    },
                    _CODES_COLUMN: codes_by_group.take(counts.column("group")),
                }
            )
            series = _row_codes(
                pa.concat_tables([totals.select(key), count_keys], promote_options="default"), key
            )
            at_totals = pa.table(
                {
                    _SERIES_COLUMN: series.slice(totals.num_rows),
                    _PROVENANCE_COLUMN: counts.column(_PROVENANCE_COLUMN),
                    "filed": counts.column("series"),
                    "key_filed": counts.column("key_series"),
                }
            ).join(
                pa.table(
                    {
                        _SERIES_COLUMN: series.slice(0, totals.num_rows),
                        _TOTAL_COLUMN: totals.column(_TOTAL_COLUMN),
                    }
                ),
                keys=_SERIES_COLUMN,
                join_type="inner",
            )
            filers.append(_counted(at_totals, [_TOTAL_COLUMN, _PROVENANCE_COLUMN], "filed"))
            # Every filer's row of one total and part includes the part's one count.
            highest: tuple[str, Literal["max"], None] = ("key_filed", "max", None)
            any_filer.append(
                _counted(
                    at_totals.group_by(_TOTAL_COLUMN, use_threads=False).aggregate([highest]),
                    [_TOTAL_COLUMN],
                    "key_filed_max",
                )
            )
            observed = counted.observed.column("observed")
            held = pa.table(
                {
                    _TOTAL_COLUMN: queries.column(_TOTAL_COLUMN).take(observed),
                    _STAT_VAR_COLUMN: queries.column(_STAT_VAR_COLUMN).take(observed),
                    _PROVENANCE_COLUMN: counted.observed.column(_PROVENANCE_COLUMN),
                }
            )
            filers.append(_held(held, [_TOTAL_COLUMN, _PROVENANCE_COLUMN]))
            any_filer.append(_held(held, [_TOTAL_COLUMN]))
        return _Located(
            index=index,
            refs=by_variable,
            names=names,
            unlocatable=frozenset(by_variable[v] for v, found in covered.items() if found is None),
            rows=rows,
            filers=_summed(filers, [_TOTAL_COLUMN, _PROVENANCE_COLUMN]),
            any_filer=_summed(any_filer, [_TOTAL_COLUMN]),
        )

    def _part_key(
        self, names: RoleNames, rows: pa.Table
    ) -> tuple[tuple[str, ...], dict[Role, frozenset[str]], tuple[Role, ...]]:
        """How a part of statistical variables with coverage role names `names` keys a total: the cell
        columns that have its roles, the values its observation groups can have in each role, and its open
        roles. A role the statistical variables lack has `ABSENT_ENTITY`. A role represented in a cell column
        has that column's values in `rows`. A role whose column the cells lack is open, so
        every value of it matches. A cell column the part records no role in matches any value."""
        role_columns = self.cell_columns[:-1]
        key_columns: list[str] = []
        bound: dict[Role, frozenset[str]] = {}
        open_roles: list[Role] = []
        roles: tuple[Role, ...] = ("donor", "recipient")
        for role in roles:
            column = _role_column(names, role)
            if column is None:
                bound[role] = frozenset({ABSENT_ENTITY})
            elif column in role_columns:
                key_columns.append(column)
                bound[role] = frozenset(
                    cast("list[str]", pc.unique(rows.column(column)).drop_null().to_pylist())
                )
            else:
                open_roles.append(role)
        return tuple(key_columns), bound, tuple(open_roles)

    def _observed_series(self, queries: pa.Table, names: RoleNames) -> pa.Table:
        """The covered observation groups for each row of `queries`, a short total's `StatVar` and key
        columns, as `CoverageIndex.series_filers` reads `observed`: the bare dcid, and each
        role's cell value, `ABSENT_ENTITY` for a role the `StatVar` lacks, null for an open
        role."""
        refs = queries.column(_STAT_VAR_COLUMN).combine_chunks()
        distinct = pc.unique(refs)
        bare = pa.array(
            [_bare_dcid(ref) for ref in cast("list[str]", distinct.to_pylist())], pa.string()
        )
        roles: dict[str, pa.Array | pa.ChunkedArray] = {}
        for role in ("donor", "recipient"):
            column = names.donor if role == "donor" else names.recipient
            if column is None:
                roles[role] = pa.array([ABSENT_ENTITY] * queries.num_rows, pa.string())
            elif column in queries.column_names:
                roles[role] = pc.cast(queries.column(column), pa.string())
            else:
                roles[role] = pa.nulls(queries.num_rows, pa.string())
        return pa.table(
            {
                "variable": bare.take(pc.index_in(refs, value_set=distinct)),
                "donor": roles["donor"],
                "recipient": roles["recipient"],
            }
        )

    def _read_zero(self, table: pa.Table, column: str) -> pa.BooleanArray:
        """Whether an absent row reads zero, for each row of `table`, by `reads_zero` of the
        provenance in `column` and the row's `_YEAR_COLUMN`, each distinct pair judged once."""
        assert self._reads_zero is not None
        keys = [column, _YEAR_COLUMN]
        pairs = table.select(keys).group_by(keys, use_threads=False).aggregate([]).select(keys)
        verdicts = pa.array(
            [
                self._reads_zero(provenance, year)
                for provenance, year in zip(
                    pairs.column(column).to_pylist(),
                    pairs.column(_YEAR_COLUMN).to_pylist(),
                    strict=True,
                )
            ],
            pa.bool_(),
        )
        codes = _row_codes(
            pa.concat_tables([table.select(keys), pairs], promote_options="default"), keys
        )
        rows = table.num_rows
        return verdicts.take(pc.index_in(codes.slice(0, rows), value_set=codes.slice(rows)))

    def _totals(self, rows: pa.Table) -> pa.Table:
        """One row per short total of `rows`: its cell columns, `_TOTAL_COLUMN`,
        `_YEAR_COLUMN`, codes and, once located, `_SERIES_COLUMN`."""
        columns = [
            *self.cell_columns,
            _TOTAL_COLUMN,
            _YEAR_COLUMN,
            _CODES_COLUMN,
            *([_SERIES_COLUMN] if _SERIES_COLUMN in rows.column_names else []),
        ]
        return rows.select(columns).group_by(columns, use_threads=False).aggregate([])

    def _filed_absences(self, located: _Located) -> pa.Table:
        """One row per short total and filer filing an expected `StatVar` at the total's key
        that the total lacks: the `_totals` columns and `provenance`. The table has the
        short totals times their filers, whatever the count of expected statistical variables."""
        filed = _counts(located.filers.column("filed"))
        held = _counts(located.filers.column("held"))
        _assert_held_within_filed(located.filers, filed, held)
        absences = located.filers.filter(pa.array(filed > held))
        totals = self._totals(located.rows)
        at = pc.index_in(
            absences.column(_TOTAL_COLUMN), value_set=totals.column(_TOTAL_COLUMN).combine_chunks()
        )
        return totals.take(at).append_column(
            _PROVENANCE_COLUMN, absences.column(_PROVENANCE_COLUMN)
        )

    def _refuse_unlocatable(self, located: _Located) -> None:
        """Refuse the first short total missing an expected `StatVar` with coverage but no
        role names."""
        if not located.unlocatable:
            return
        unlocatable = pa.array(sorted(located.unlocatable), pa.string())
        counts = {codes: len(refs & located.unlocatable) for codes, refs in self._expected.items()}
        totals = self._totals(located.rows)
        expected = np.array(
            [counts[c] for c in cast("list[str]", totals.column(_CODES_COLUMN).to_pylist())],
            dtype=np.int64,
        )
        held = (
            located.rows.filter(
                pc.is_in(located.rows.column(_STAT_VAR_COLUMN), value_set=unlocatable)
            )
            .group_by(_TOTAL_COLUMN, use_threads=False)
            .aggregate([_distinct_stat_vars()])
            .rename_columns([_TOTAL_COLUMN, "held"])
        )
        missing = expected - _aligned(totals.column(_TOTAL_COLUMN), held, _TOTAL_COLUMN, "held")
        if not (missing > 0).any():
            return
        (row,) = _python_rows(totals.filter(pa.array(missing > 0)).slice(0, 1))
        absent = (
            self._expected.get(cast(str, row[_CODES_COLUMN]), set()) & located.unlocatable
        ) - self._observed_refs(located.rows, row)
        raise self._refusal(self._first_absent(absent, row), row)

    def _refuse_filed(self, located: _Located) -> None:
        """Refuse the first short total lacking an expected `StatVar` a filer files at the
        total's key, where the filer is a member provenance inside the request's scope that
        has no data in the total's year, or a facet naming no provenance, whose publisher
        is unknown."""
        absences = self._filed_absences(located)
        assert self._coverage is not None
        unnamed = pc.is_null(absences.column(_PROVENANCE_COLUMN))
        scope = self._coverage.scope
        if scope is not None:
            in_scope = pc.is_in(
                absences.column(_PROVENANCE_COLUMN), value_set=pa.array(sorted(scope), pa.string())
            )
            absences = absences.filter(cast("pa.BooleanArray", pc.or_(unnamed, in_scope)))
            unnamed = pc.is_null(absences.column(_PROVENANCE_COLUMN))
        if absences.num_rows == 0:
            return
        unread = pc.invert(self._read_zero(absences, _PROVENANCE_COLUMN))
        unknown = absences.filter(cast("pa.BooleanArray", pc.or_(unnamed, unread)))
        if unknown.num_rows == 0:
            return
        order: list[tuple[str, Literal["ascending", "descending"]]] = [
            (column, "ascending") for column in (*self.cell_columns, _PROVENANCE_COLUMN)
        ]
        (row,) = _python_rows(unknown.sort_by(order).slice(0, 1))
        provenance = row[_PROVENANCE_COLUMN]
        observed = self._observed_refs(located.rows, row)
        absent = {
            ref
            for ref, filers in self._filed_at(located, row).items()
            if provenance in filers and ref not in observed
        }
        raise self._refusal(self._first_absent(absent, row), row)

    def _refuse_unfiled(self, rows: pa.Table, short: pa.Table, located: _Located | None) -> None:
        """Refuse the first short total missing an expected `StatVar` no filer files at its key,
        when a reporting organisation of the total's rows has no data in its year."""
        totals = self._totals(rows)
        total_codes = totals.column(_TOTAL_COLUMN)
        missing = _aligned(total_codes, short, _TOTAL_COLUMN, "expected") - _aligned(
            total_codes, short, _TOTAL_COLUMN, "observed"
        )
        if located is not None:
            filed = _aligned(total_codes, located.any_filer, _TOTAL_COLUMN, "filed")
            held = _aligned(total_codes, located.any_filer, _TOTAL_COLUMN, "held")
            _assert_held_within_filed(totals, filed, held)
            missing -= filed - held
        unfiled = totals.filter(pa.array(missing > 0)).column(_TOTAL_COLUMN)
        if len(unfiled) == 0:
            return
        reporter_columns = [_TOTAL_COLUMN, _REPORTER_COLUMN, _YEAR_COLUMN]
        reporters = (
            rows.filter(pc.is_in(rows.column(_TOTAL_COLUMN), value_set=unfiled.combine_chunks()))
            .select(reporter_columns)
            .group_by(reporter_columns, use_threads=False)
            .aggregate([])
        )
        unknown = reporters.filter(pc.invert(self._read_zero(reporters, _REPORTER_COLUMN)))
        if unknown.num_rows == 0:
            return
        total = pc.min(unknown.column(_TOTAL_COLUMN))
        (row,) = _python_rows(totals.filter(pc.equal(totals.column(_TOTAL_COLUMN), total)))
        filed_refs = set() if located is None else set(self._filed_at(located, row))
        absent = (
            self._expected.get(cast(str, row[_CODES_COLUMN]), set())
            - self._observed_refs(rows, row)
            - filed_refs
        )
        raise self._refusal(self._first_absent(absent, row), row)

    def _first_absent(self, absent: set[str], row: Mapping[str, object]) -> str:
        """The first of `absent`, the members the short total `row` lacks that its counts
        found. The counts and this read of the total agree by construction."""
        cell = {column: row[column] for column in self.cell_columns}
        assert absent, (
            f"the short total {cell!r} with codes {row[_CODES_COLUMN]!r} counted a missing "
            "member that a read of that total alone does not find"
        )
        return min(absent)

    def _observed_refs(self, rows: pa.Table, total: Mapping[str, object]) -> set[str]:
        """The statistical variables of `rows` in the short total `total`."""
        held = rows.filter(
            pc.equal(rows.column(_TOTAL_COLUMN), pa.scalar(total[_TOTAL_COLUMN], pa.int64()))
        )
        return set(cast("list[str]", held.column(_STAT_VAR_COLUMN).to_pylist()))

    def _filed_at(
        self, located: _Located, total: Mapping[str, object]
    ) -> dict[str, set[str | None]]:
        """The filers of each expected `StatVar` of the short total `total`'s codes at its key,
        read for that key alone: member provenances, and null for a facet naming none."""
        codes = total[_CODES_COLUMN]
        parts: dict[RoleNames, list[str]] = {}
        for variable, found in located.names.items():
            if self._codes(located.refs[variable]) == codes:
                parts.setdefault(found, []).append(variable)
        filed: dict[str, set[str | None]] = {}
        roles: tuple[Role, ...] = ("donor", "recipient")
        for found, variables in parts.items():
            bound: dict[Role, frozenset[str]] = {}
            for role in roles:
                column = _role_column(found, role)
                if column is None:
                    bound[role] = frozenset({ABSENT_ENTITY})
                elif column in self.cell_columns:
                    value = total[column]
                    bound[role] = frozenset({value}) if isinstance(value, str) else frozenset()
            held = located.index.series_provenances(variables=variables, bound=bound)
            for variable, provenance in zip(
                cast("list[str]", held.column("variable").to_pylist()),
                cast("list[str | None]", held.column(_PROVENANCE_COLUMN).to_pylist()),  # ty: ignore[redundant-cast]  # SUM_FOLD_VERSION pins this code
                strict=True,
            ):
                if provenance is None or provenance in self._member_provenances:
                    filed.setdefault(located.refs[variable], set()).add(provenance)
        return filed

    def _refusal(self, member: str, row: Mapping[str, object]) -> RollupNotSummableError:
        cell = {column: row[column] for column in self.cell_columns}
        return RollupNotSummableError(
            f"groupby axis {_STAT_VAR_COLUMN!r} refused: expected member {member!r} "
            f"never appears in the cell {cell!r}, and its reporting organisation holds no "
            "observation in that year, so its absence there is unknown rather than zero",
            axis=_STAT_VAR_COLUMN,
            precondition="missing_members",
        )

    def _codes(self, ref: str) -> str:
        codes = self._lookup.get(ref, {})
        return json.dumps([codes.get(code_system) for code_system in self._kept])

    def _selected(self, ref: str) -> bool:
        if self._selection is None:
            return True
        codes = self._lookup.get(ref, {})
        return all(codes.get(axis) in kept for axis, kept in self._selection.items())


def _role_column(names: RoleNames, role: Role) -> str | None:
    """The cell column with `role` of a `StatVar` whose coverage role names are `names`."""
    return names.donor if role == "donor" else names.recipient


_FILED_COUNTS = ("filed", "held")
_SUM: Literal["sum"] = "sum"


def _counted(table: pa.Table, keys: Sequence[str], column: str) -> pa.Table:
    """`table`'s `keys` with its `column` as `filed` and no `held`."""
    return pa.table(
        {
            **{key: table.column(key) for key in keys},
            "filed": pc.cast(table.column(column), pa.int64()),
            "held": pa.array(np.zeros(table.num_rows, dtype=np.int64)),
        }
    )


def _held(table: pa.Table, keys: Sequence[str]) -> pa.Table:
    """Per distinct `keys` of `table`, the distinct statistical variables present in the total as `held`, no
    `filed`."""
    counted = table.group_by(list(keys), use_threads=False).aggregate([_distinct_stat_vars()])
    return pa.table(
        {
            **{key: counted.column(key) for key in keys},
            "filed": pa.array(np.zeros(counted.num_rows, dtype=np.int64)),
            "held": counted.column(f"{_STAT_VAR_COLUMN}_count_distinct"),
        }
    )


def _summed(tables: Sequence[pa.Table], keys: Sequence[str]) -> pa.Table:
    """`tables`, each `keys` then `filed` and `held`, with both counts summed per distinct
    `keys`."""
    types = {_TOTAL_COLUMN: pa.int64(), _PROVENANCE_COLUMN: pa.string()}
    schema = pa.schema(
        [*((key, types[key]) for key in keys), *((count, pa.int64()) for count in _FILED_COUNTS)]
    )
    if not tables:
        return schema.empty_table()
    summed = (
        pa.concat_tables([table.cast(schema) for table in tables])
        .group_by(list(keys), use_threads=False)
        .aggregate([(count, _SUM) for count in _FILED_COUNTS])
    )
    return pa.table(
        {
            **{key: summed.column(key) for key in keys},
            **{count: summed.column(f"{count}_sum") for count in _FILED_COUNTS},
        }
    )


def _assert_held_within_filed(table: pa.Table, filed: np.ndarray, held: np.ndarray) -> None:
    """Assert no row of `table` has more filed statistical variables than its filers file (`filed`,
    `held`), naming the first total that does."""
    over = held > filed
    if over.any():
        first = int(np.flatnonzero(over)[0])
        total = table.column(_TOTAL_COLUMN).slice(first, 1).to_pylist()[0]
        raise AssertionError(
            f"the short total {total!r} holds {int(held[over][0])} StatVar(s) filed at its key, "
            f"more than the {int(filed[over][0])} its filers file there"
        )


def _distinct_stat_vars() -> tuple[str, Literal["count_distinct"], pc.CountOptions]:
    return (_STAT_VAR_COLUMN, "count_distinct", pc.CountOptions(mode="only_valid"))


def _counts(column: pa.ChunkedArray | pa.Array) -> np.ndarray:
    """`column`'s integer counts, null read as 0."""
    return np.nan_to_num(column.to_numpy(zero_copy_only=False).astype(np.float64)).astype(np.int64)


def _aligned(
    keys: pa.ChunkedArray, table: pa.Table, key_column: str, value_column: str
) -> np.ndarray:
    """`table`'s `value_column` at each of `keys` in its `key_column`, 0 where `table` has
    no such key."""
    positions = pc.index_in(keys, value_set=table.column(key_column).combine_chunks())
    return _counts(table.column(value_column).take(positions))


def _row_codes(table: pa.Table, columns: Sequence[str]) -> pa.Int64Array:
    """One code per row of `table`, equal exactly where every one of `columns` has the same
    value or null (`dfo_frame_grammar.unit_codes`)."""
    return cast(
        "pa.Int64Array",
        unit_codes(
            pa.StructArray.from_arrays(
                [table.column(column).combine_chunks() for column in columns], names=list(columns)
            )
        ).codes,
    )


def _python_rows(table: pa.Table) -> list[dict[str, object]]:
    """`table`'s rows as Python dicts, the one place `ReporterCheck` reads rows into Python."""
    return table.to_pylist()


def _leading_year(period: object) -> int | None:
    """The year a `time_period` cell begins with, `None` for a cell with no year."""
    if not isinstance(period, str):
        return None
    try:
        return int(period[:4])
    except ValueError:
        return None


def rekeys_stat_vars(
    *,
    by: Sequence[str],
    decoded_code_systems: Sequence[str],
    declarations: Mapping[str, CodeSystemDeclaration],
) -> bool:
    """Return true when `by` leaves out `stat_var` and the frame decodes a declared-summable
    axis: the groupby reads one `stat_var` keyed by the axes `by` keeps, summing those it
    leaves out. With every such axis kept it sums nothing, each kept tuple with one `StatVar`,
    and still reads the frame keyed by them (conformance C118)."""
    return _STAT_VAR_COLUMN not in by and bool(
        declared_axes_present(decoded_code_systems=decoded_code_systems, declarations=declarations)
    )


def kept_axes(
    *,
    by: Sequence[str],
    decoded_code_systems: Sequence[str],
    declarations: Mapping[str, CodeSystemDeclaration],
) -> tuple[str, ...]:
    """Return sorted decoded summable axes named in `by`, the code axes a sum keeps as grain."""
    present = declared_axes_present(
        decoded_code_systems=decoded_code_systems, declarations=declarations
    )
    return tuple(sorted(present & frozenset(by)))


def yields_grammar_frame(
    *,
    decoded_code_systems: Sequence[str],
    declarations: Mapping[str, CodeSystemDeclaration],
    lookup: Mapping[str, Mapping[str, str]],
    components: bool = False,
) -> bool:
    """Return true when the sum leaves a grammar frame: this frame decodes a summable axis, or
    the collapse adds a stacked composite's components (`sums_components`) or splices a
    spliced one's (`splices_components`), either of which `components` states, and every
    unsummed axis has one value across the resolved members in `lookup`.

    The frame includes one `stat_var` on every row and keeps each summable axis named in `by`
    (`kept_axes`) as a string grain column. An unsummed axis with one value describes the
    whole family, so its constant column is left out of that frame. A column with several values
    keeps its column and the rows stay a table grouped by it. An empty summable axis set is
    false unless `components`.
    """
    present = declared_axes_present(
        decoded_code_systems=decoded_code_systems, declarations=declarations
    )
    if not present and not components:
        return False
    return all(
        len({cells.get(code_system) for cells in lookup.values()}) == 1
        for code_system in unsummed_axes(
            decoded_code_systems=decoded_code_systems, declarations=declarations
        )
    )


def roll_up_levels(
    lookup: Mapping[str, Mapping[str, str]],
    *,
    index: CodeIndex,
    levels: Mapping[str, int],
) -> dict[str, dict[str, str]]:
    """Return `lookup` with each level axis's code replaced by its depth ancestor's dcid.

    A `StatVar`'s code maps to `CodeIndex.ancestor_at_depth`. A code shallower than its depth has
    no ancestor there and keeps its dcid, so its row names it. A declared absence and a
    missing cell stay as they are, and an ancestor with no code row drops the cell, which
    `refuse_decode_gaps` then refuses.
    """
    bare_dcids = {_bare_dcid(ref) for ref in lookup}
    statvar_by_dcid = {row.dcid: row for row in index.statvars if row.dcid in bare_dcids}
    rolled: dict[str, dict[str, str]] = {}
    for ref, cells in lookup.items():
        new_cells = dict(cells)
        statvar = statvar_by_dcid.get(_bare_dcid(ref))
        for code_system, depth in levels.items():
            code = statvar.constraint_properties.get(code_system) if statvar else None
            if code is None or code_system not in cells:
                continue
            ancestor = index.ancestor_at_depth(code, depth)
            if ancestor is None:
                continue
            if index.code_by_dcid(ancestor) is None:
                del new_cells[code_system]
            else:
                new_cells[code_system] = ancestor
        rolled[ref] = new_cells
    return rolled


def recorded_fold_groups(
    *,
    by: Sequence[str],
    levels: Mapping[str, int] | None,
    rows: int,
    profile: OutputProfile,
    resolved_stat_var_refs: Sequence[str],
    index: CodeIndex,
) -> int:
    """The most groups a groupby keeping `by`, rolled up to `levels`, keeps of a stored frame of
    `rows` rows, from the records alone: the version's stored output `profile`, the statistical variables its
    trace resolved (`resolved_stat_var_refs`) and the code index, at most `rows`.

    A sum keys its groups by every grain and role column but `stat_var`, which it collapses,
    and by each decoded code column it does not sum away (`collapse_axes`): the kept summable
    axes and the axes no declaration lets it sum (`unsummed_axes`). Facets and units pass
    through, one value a group. So the groups are at most the profile's distinct count of each
    of those frame columns, multiplied, times the distinct code tuples the kept code columns
    contain. Each `StatVar` decodes to one tuple, so the tuples are at most the frame's statistical variables.

    Where the build recorded every `StatVar` of the frame among the trace's
    (`OutputProfile.stat_vars_within_trace`), the tuples are also at most those the resolved
    statistical variables decode to after the roll-up, and one of empty cells for a `StatVar` the decode does
    not read. The decode is the render's (`decode.build_decode_plan`) over the resolved
    statistical variables, so it does not leave any composite's component axes out, which only adds tuples. A
    profile that records a `StatVar` outside the trace, or records nothing, as one stored before
    profiles did, is bounded by its statistical variables alone, as is one whose traced statistical variables decode no
    code system (`recorded_stat_var_bound`).

    The records bound no smaller count, and this returns `rows`, when `by` keeps `stat_var` and
    when a counted column has no distinct count."""
    if _STAT_VAR_COLUMN in by:
        return rows
    tuples = _profiled_stat_vars(profile)
    if tuples is None:
        return rows
    if profile.stat_vars_within_trace:
        traced = _traced_code_tuples(by, levels=levels, refs=resolved_stat_var_refs, index=index)
        if traced is not None:
            tuples = min(tuples, traced)
    groups = tuples
    for column in profile.columns:
        if column.kind not in ("grain", "role") or column.name == _STAT_VAR_COLUMN:
            continue
        if column.distinct is None:
            return rows
        groups *= column.distinct
    return min(rows, groups)


def recorded_stat_var_bound(
    profile: OutputProfile | None, *, traced: Callable[[], int | None]
) -> int | None:
    """The most statistical variables a version's frame has as its records bound them: its stored output
    `profile`'s distinct count of `stat_var`, and at most `traced()`, the count of the statistical variables
    its trace resolved, only where the build recorded every `StatVar` of the frame among the
    trace's (`OutputProfile.stat_vars_within_trace`) and the trace names them. A frame with
    a `StatVar` outside its trace has more than the trace's, so a profile that records one, or
    records nothing, is bounded by its count alone, as is one whose trace names none.
    `None` where the records bound none: no profile, or no distinct count of `stat_var`."""
    counted = _profiled_stat_vars(profile)
    if counted is None or profile is None or not profile.stat_vars_within_trace:
        return counted
    bound = traced()
    return counted if bound is None else min(counted, bound)


def _profiled_stat_vars(profile: OutputProfile | None) -> int | None:
    """The stored output `profile`'s distinct count of `stat_var`, `None` without one."""
    if profile is None:
        return None
    return next(
        (
            column.distinct
            for column in profile.columns
            if column.name == _STAT_VAR_COLUMN and column.kind in ("grain", "role")
        ),
        None,
    )


def _traced_code_tuples(
    by: Sequence[str],
    *,
    levels: Mapping[str, int] | None,
    refs: Sequence[str],
    index: CodeIndex,
) -> int | None:
    """The distinct code tuples the columns a groupby keeping `by` keeps decode to over the
    statistical variables `refs`, after the roll-up to `levels`, with one of empty cells for a `StatVar` the
    decode does not read, `None` when `refs` decode no code system."""
    plan = build_decode_plan(Table(columns=(), rows=()), index=index, extra_refs=refs)
    if plan is None:
        return None
    decoded = tuple(code_system for _column, code_system in plan.requests)
    lookup: Mapping[str, Mapping[str, str]] = plan.lookup
    rolled = levels_in_frame(levels=levels, decoded_code_systems=decoded)
    if rolled:
        lookup = roll_up_levels(lookup, index=index, levels=rolled)
    summed = frozenset(
        collapse_axes(by=by, decoded_code_systems=decoded, declarations=index.declarations)
    )
    kept = tuple(code_system for code_system in decoded if code_system not in summed)
    tuples = {tuple(cells.get(code_system) for code_system in kept) for cells in lookup.values()}
    tuples.add((None,) * len(kept))
    return len(tuples)


def contributing_dcids(table: TableLike) -> frozenset[str]:
    """Return distinct statistical variables with rows, before `stat_var` collapses.

    Only members with rows contribute. The count drives the `stat_vars_summed`
    warning for full collapses.
    """
    if _STAT_VAR_COLUMN not in table.columns:
        return frozenset()
    pos = table.columns.index(_STAT_VAR_COLUMN)
    return frozenset(cast(str, row[pos]) for row in table.rows if isinstance(row[pos], str))


def refuse_stat_var_collision(
    table: TableLike,
    *,
    index: CodeIndex,
    decoded_code_systems: Sequence[str],
    composite: CompositeDeclaration | None = None,
) -> None:
    """Raise `RollupNotSummableError` (`rollup_not_summable`,
    `stat_var_ambiguous`) when distinct statistical variables share values across all decoded axes.

    Once `stat_var` collapses, decoded axes alone distinguish rows. Population
    type, measured property, and related identity fields sit outside the frame,
    so matching axes can merge distinct measures. Check every `StatVar` before
    collapsing, even when rows differ elsewhere.

    `composite` is the declared composite the frame's rows include as their provenance, or
    `None`. Its components' members are parts of one total, so a group of statistical variables passes
    when each is a member of a different component (`dfo_data_tools.indexes.code_index.model.composites.component_of`),
    as the bilateral and imputed parts of one sector are, or the net and grant-equivalent
    years of one aid type, which do not share any year.
    """
    if _STAT_VAR_COLUMN not in table.columns:
        return
    pos = table.columns.index(_STAT_VAR_COLUMN)
    bare_dcids: set[str] = set()
    for row in table.rows:
        cell = row[pos]
        if isinstance(cell, str):
            bare_dcids.add(_bare_dcid(cell))
    statvar_by_dcid = {row.dcid: row for row in index.statvars if row.dcid in bare_dcids}

    sorted_systems = sorted(decoded_code_systems)
    groups: dict[tuple[str | None, ...], set[str]] = {}
    for row in statvar_by_dcid.values():
        key = tuple(row.constraint_properties.get(code_system) for code_system in sorted_systems)
        groups.setdefault(key, set()).add(row.dcid)

    for dcids in groups.values():
        if len(dcids) > 1 and not _one_per_component(dcids, composite, statvar_by_dcid):
            named = ", ".join(sorted(dcids))
            raise RollupNotSummableError(
                f"groupby axis 'stat_var' refused: StatVar(s) {named} decode to the same "
                f"values across {tuple(sorted_systems)!r} but are distinct measures; "
                "collapsing stat_var would merge them with no discriminating column left",
                axis=_STAT_VAR_COLUMN,
                precondition="stat_var_ambiguous",
            )


def adds_stat_vars(
    contributors: Iterable[str],
    *,
    index: CodeIndex,
    kept: Sequence[str],
    levels: Mapping[str, int],
    components: bool,
    composite: CompositeDeclaration | None = None,
) -> bool:
    """Whether a groupby collapse adds statistical variables together: a level roll-up or a stacked
    composite's component sum ran, or two of `contributors` (`dcid:` refs or bare dcids), the
    statistical variables with rows, have one tuple of codes on the `kept` axes. A collapse where each kept
    tuple has one `StatVar` re-keys the frame under one `stat_var` and adds nothing
    (`rekeys_stat_vars`).

    `composite` is the composite the frame's rows include, or `None`. A spliced composite's
    collapse is a splice: each cell has one component's members (`SpliceCheck`), so its
    contributors are keyed on their component (`dfo_data_tools.indexes.code_index.model.composites.component_of`) as well
    as their kept codes, and only two members of one component sharing kept codes add. The
    headline's net and grant-equivalent members add nothing. A `StatVar` no one component
    serves reads as adding, since nothing tells it apart; the mint refuses it
    (`SpliceCheck`, `spliced_component_unknown`)."""
    spliced = composite is not None and composite.kind == "spliced"
    if levels or (components and not spliced):
        return True
    seen: set[tuple[str | None, ...]] = set()
    for ref in contributors:
        statvar = index.statvar_by_dcid(_bare_dcid(ref))
        codes = statvar.constraint_properties if statvar is not None else {}
        key = tuple(codes.get(axis) for axis in kept)
        if spliced:
            assert composite is not None
            role = component_of(composite, statvar) if statvar is not None else None
            if role is None:
                # A `StatVar` no one component serves cannot be told apart from the others, so
                # the collapse is read as adding it (`SpliceCheck` refuses it at the mint).
                return True
            key = (role, *key)
        if key in seen:
            return True
        seen.add(key)
    return False


def _one_per_component(
    dcids: Iterable[str],
    composite: CompositeDeclaration | None,
    statvar_by_dcid: Mapping[str, StatVarRow],
) -> bool:
    """Whether each of `dcids` is a member of a different component of `composite`."""
    if composite is None:
        return False
    roles = [component_of(composite, statvar_by_dcid[dcid]) for dcid in dcids]
    return None not in roles and len(set(roles)) == len(roles)


def refuse_unknown_by_axes(
    *, by: Sequence[str], declarations: Mapping[str, CodeSystemDeclaration]
) -> None:
    """Raise `RollupNotSummableError` (`rollup_not_summable`,
    `not_declared_summable`) for the first `by` name outside declared
    summable axes, known roles, `stat_var`, and always-present columns.

    This check is deployment-wide. A heterogeneous frame can omit a known axis.
    That name is valid across the deployment.
    """
    known = (
        summable_axes(declarations)
        | KNOWN_ROLE_NAMES
        | {_STAT_VAR_COLUMN}
        | _ALWAYS_PRESENT_COLUMNS
    )
    for name in by:
        if name not in known:
            raise RollupNotSummableError(
                f"groupby.by names {name!r}, which this deployment declares neither a "
                "summable code system, a role name, nor a column every frame carries",
                axis=name,
                precondition="not_declared_summable",
            )


def refuse_decode_gaps(
    *, lookup: Mapping[str, Mapping[str, str]], refs: Iterable[str], code_systems: Sequence[str]
) -> None:
    """Raise `RollupNotSummableError` (`rollup_not_summable`, `index_gap`) if a
    ref lacks a decoded value for a requested code system.

    A declared absence has a value. A lookup miss becomes an empty cell and
    could merge distinct statistical variables after collapse. Check every ref, including
    zero-row members, across every decoded code system.
    """
    missing: list[str] = []
    for ref in sorted(set(refs)):
        cells = lookup.get(ref, {})
        missing.extend(
            f"{ref}/{code_system}" for code_system in code_systems if code_system not in cells
        )
    if missing:
        raise RollupNotSummableError(
            f"groupby axis 'stat_var' refused: {', '.join(missing)} have no decoded value "
            "(a genuine code-index gap rather than a declared absence), and merging an "
            "undecoded StatVar into a rollup could silently combine distinct measures",
            axis=_STAT_VAR_COLUMN,
            precondition="index_gap",
        )


def refuse_provenance_disagreement(*, provenance_refs: Sequence[str]) -> None:
    """Raise `RollupNotSummableError` (`rollup_not_summable`,
    `provenance_disagreement`) when the frame spans multiple datasets.

    `provenance_refs` are dataset ids. The rows of a declared dataset's member provenances
    include the dataset's id (`dfo_data_tools.materialise.frames.columnar.dataset_cells`), so the members of one
    dataset agree. Each dataset declares whether absent observations count as zero or stay
    unknown. Mixed datasets can disagree, so refuse before selecting a rule. A materialised
    group includes one dataset, so this guards other callers.
    """
    distinct = sorted(set(provenance_refs))
    if len(distinct) > 1:
        raise RollupNotSummableError(
            f"groupby refused: this frame's rows come from {len(distinct)} distinct "
            f"datasets ({', '.join(distinct)}), and whether an absent member counts as "
            "zero is a per-source declaration -- a summed group spanning sources that could "
            "disagree on it cannot be resolved to one answer",
            axis="provenance",
            precondition="provenance_disagreement",
        )


def latest_window_spans_years(applied_window: Mapping[str, object] | None) -> bool:
    """Whether `applied_window`, a version's stored applied window (`coverage.window`), is a
    `latest` window whose start and end years differ."""
    return (
        applied_window is not None
        and applied_window.get("kind") == "latest"
        and applied_window.get("start_year") != applied_window.get("end_year")
    )


def refuse_mixed_latest_sum(applied_window: Mapping[str, object] | None) -> None:
    """Raise `RollupNotSummableError` (`rollup_not_summable`, `latest_mixed_years`) for a sum
    across the statistical variables of a frame whose stored applied window (`coverage.window`) is
    `latest` and starts and ends in different years.

    A `latest` read serves one period for the whole read, so a stored `latest` frame whose
    window spans several years has its statistical variables at different years, and a sum of it would
    add numbers of different years under each year's label. The refusal identifies one year to
    ask for, the window's last. A frame of any other window, or with no stored window,
    passes."""
    if applied_window is None or not latest_window_spans_years(applied_window):
        return
    start, end = applied_window.get("start_year"), applied_window.get("end_year")
    raise RollupNotSummableError(
        f"groupby refused: this version is a stored latest frame whose window spans several "
        f"years, {start} to {end}, so a sum across its StatVars would add figures of different "
        f"years; ask for one year, such as {end}, or read the spec again for a version whose "
        "latest window serves one year for every StatVar",
        axis=_STAT_VAR_COLUMN,
        precondition="latest_mixed_years",
    )


def refuse_stored_mixed_latest_sum(
    groupby: GroupbyOptions | None, applied_window: Mapping[str, object] | None
) -> None:
    """`refuse_mixed_latest_sum` for a stored rendering of `groupby` over the version whose
    stored applied window is `applied_window`, as a render of any groupby refuses it
    (`render._reshape_groupby_collapse`): a groupby keeping `stat_var` still adds the members
    its statistical variables decode to on the axes it sums. A linked or recorded sum is served without a
    render, so the stored reads check the window before they serve it
    (`current.head_rendering`, `analysis_roots.AnalysisRootSource`). A version such a sum
    recorded is checked where it is read (`recorded_rendering.refuse_summed_version`)."""
    if groupby is not None:
        refuse_mixed_latest_sum(applied_window)


SUMMED_READ_BY: tuple[str, ...] = ("time_period",)
"""The `groupby.by` of a summed read of a spec (`{"by": ["time_period"], "op": "sum"}`): every
StatVar of the frame added into one series per role tuple and period."""


def lacks_summable_axis(
    *,
    by: Sequence[str],
    decoded_code_systems: Sequence[str],
    declarations: Mapping[str, CodeSystemDeclaration],
) -> bool:
    """Whether a groupby that leaves out `stat_var` has no decoded declared-summable axis to
    add the frame's statistical variables over, so it refuses `no_summable_axis` when more than one `StatVar`
    has rows (`refuse_no_summable_axis`)."""
    return _STAT_VAR_COLUMN not in by and not declared_axes_present(
        decoded_code_systems=decoded_code_systems, declarations=declarations
    )


def refuse_no_summable_axis(
    *,
    by: Sequence[str],
    decoded_code_systems: Sequence[str],
    declarations: Mapping[str, CodeSystemDeclaration],
    contributors: int,
) -> None:
    """Raise `RollupNotSummableError` (`rollup_not_summable`, `no_summable_axis`) when `by`
    leaves out `stat_var`, the frame decodes no declared-summable axis
    (`lacks_summable_axis`), and `contributors`, the statistical variables with rows, number more than one.
    A sole contributor reads as itself."""
    if contributors > 1 and lacks_summable_axis(
        by=by, decoded_code_systems=decoded_code_systems, declarations=declarations
    ):
        raise RollupNotSummableError(
            f"groupby.by omits {_STAT_VAR_COLUMN!r} but this frame decodes no "
            "declared-summable axis to collapse its contributing StatVars over; "
            "this family's members carry no summable axis, so they cannot be summed",
            axis=_STAT_VAR_COLUMN,
            precondition="no_summable_axis",
        )


def refuse_frameless_sum(
    *,
    decoded_code_systems: Sequence[str],
    declarations: Mapping[str, CodeSystemDeclaration],
    lookup: Mapping[str, Mapping[str, str]],
    components: bool = False,
) -> None:
    """Raise `RollupNotSummableError` (`rollup_not_summable`) for a sum written as a
    frame-layout file that is no grammar frame (`yields_grammar_frame`, with `components`), so
    the two agree by construction: `unsummed_axis_values` when an axis that no sum collapses has
    several values across the resolved members in `lookup`, so the sum keeps them apart and
    its rows have no `stat_var`, and `no_summable_axis` when the frame decodes no summable
    axis and does not add any composite's components. A frame-layout file has a frame, the one an
    analysis root reads, so such a root is read unsummed (`analysis_roots`)."""
    if yields_grammar_frame(
        decoded_code_systems=decoded_code_systems,
        declarations=declarations,
        lookup=lookup,
        components=components,
    ):
        return
    for code_system in unsummed_axes(
        decoded_code_systems=decoded_code_systems, declarations=declarations
    ):
        if len({cells.get(code_system) for cells in lookup.values()}) > 1:
            raise RollupNotSummableError(
                f"groupby refused for a frame-layout file: the axis {code_system!r}, which no "
                "sum collapses, holds several values across the members, so the sum is no "
                "grammar frame",
                axis=code_system,
                precondition="unsummed_axis_values",
            )
    raise RollupNotSummableError(
        "groupby refused for a frame-layout file: this frame decodes no declared-summable "
        "axis to collapse its StatVars over, so the sum is no grammar frame",
        axis=_STAT_VAR_COLUMN,
        precondition="no_summable_axis",
    )


def refuse_groupby_stat_vars(
    stat_vars: Iterable[str],
    *,
    sums: bool,
    by: Sequence[str],
    decoded_code_systems: Sequence[str],
    index: CodeIndex,
    composite: CompositeDeclaration | None,
) -> None:
    """The check of a groupby over `stat_vars`, the `dcid:` refs of the statistical variables with rows: one
    that sums them (`sums`) refuses two that decode alike (`refuse_stat_var_collision`), and one
    that sums nothing refuses several with no summable axis (`refuse_no_summable_axis`)."""
    distinct = sorted(set(stat_vars))
    if not sums:
        refuse_no_summable_axis(
            by=by,
            decoded_code_systems=decoded_code_systems,
            declarations=index.declarations,
            contributors=len(distinct),
        )
        return
    refuse_stat_var_collision(
        Table(columns=(_STAT_VAR_COLUMN,), rows=tuple((ref,) for ref in distinct)),
        index=index,
        decoded_code_systems=decoded_code_systems,
        composite=composite,
    )
