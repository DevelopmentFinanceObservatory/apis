"""Validate `groupby.by` and derive each frame's collapse axes.

The collapse set is the decoded, declared-summable axes minus `by`. Unknown
names refuse before per-frame checks. An undeclared axis absent from one frame
is a no-op. `stat_var` joins the collapse only when a CRS axis collapses or a
kept axis rolls up to a level. A decoded axis not declared summable stays out
of the collapse. Each decoded `stat_var_<axis>` cell holds the code's dcid
(`datasets_api.decode`), so a kept axis groups by code and two codes sharing a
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

from code_index.composites import component_of, components_splice, components_sum
from code_index.query import CodeIndex
from code_index.types import (
    CodeSystemDeclaration,
    CompositeDeclaration,
    StatVarRow,
    summable_axes,
)
from dfo_platform.columns import PROVENANCE_COLUMN
from materialise.reshape import RollupNotSummableError, TableLike
from materialise.roles import KNOWN_ROLE_NAMES
from series_coverage.schema import ABSENT_ENTITY

if TYPE_CHECKING:
    from series_coverage.coverage_types import Role
    from series_coverage.index import CoverageIndex
    from series_coverage.schema import RoleNames

_STAT_VAR_COLUMN = "stat_var"
_STAT_VAR_REF_PREFIX = "dcid:"
"""Mirrors `datasets_api.decode`'s own constants of the same name -- see
that module's docstring for why the prefix has to be stripped before a
table ref matches `index.statvars`."""

# Mirrors the fixed frame columns in `materialise.reshape`. Keep them local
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
    Unknown names are checked separately. An axis absent from this frame adds
    no collapse entry.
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
    frame's StatVars do not carry rolls nothing up, as an absent `by` axis collapses nothing."""
    decoded = frozenset(decoded_code_systems)
    return {axis: depth for axis, depth in (levels or {}).items() if axis in decoded}


def selected_stat_vars(
    lookup: Mapping[str, Mapping[str, str]],
    *,
    codes: Mapping[str, Sequence[str]] | None,
    decoded_code_systems: Sequence[str],
) -> frozenset[str] | None:
    """Return the StatVar refs of `lookup` whose decoded code on each `groupby.codes` axis this
    frame decodes is one of that axis's listed codes, or `None` when `codes` names no such
    axis. `lookup` is the decode lookup after any `levels` roll-up (`roll_up_levels`), so a
    StatVar is selected by its rolled code. A row's decoded cell is its StatVar's lookup cell,
    so a row is kept exactly when its `stat_var` is in the result; a StatVar with no cell on an
    axis reads an empty cell, which no code matches. An axis outside `decoded_code_systems`
    selects on nothing; a render refuses a selection on one (`render._decoded_selection`)."""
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
    as the render sums only the rows of those codes. An axis no contributor carries selects on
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
    frame's rows carry as their provenance or `None`, into one total: the composite's
    components sum (`code_index.composites.components_sum`) and `by` keeps no `stat_var`.

    A stacked composite's components are parts of one total by declaration, so their StatVars
    sum whether or not they decode a summable axis. DAC2a's total ODA and its imputed
    multilateral ODA differ only on the aid type, which is not summable."""
    return composite is not None and components_sum(composite) and _STAT_VAR_COLUMN not in by


def splices_components(*, by: Sequence[str], composite: CompositeDeclaration | None) -> bool:
    """Return true when the groupby splices the components of `composite`, the composite the
    frame's rows carry as their provenance or `None`, into one series per cell: the
    composite's components splice (`code_index.composites.components_splice`) and `by` keeps
    no `stat_var`. Each cell takes the members of the one component holding it, and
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
    """Return true when the groupby collapses this frame's StatVars: a decoded summable axis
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
    its `stat_var` collapse, so the collapse serves each cell from one component and adds no
    two components' values.

    A cell is a role tuple and time period (`cell_columns`). A row's component is the one of
    `composite` that serves its StatVar (`code_index.composites.component_of`). Each noted
    chunk keeps only its distinct cells with their components, and its distinct cells with
    the kept codes and StatVars of the members `selection` keeps, so the check holds at most
    a few short columns per frame row, beside the fold's `_ARROW_FOLD_BYTES_PER_ROW`, and no
    Python object per row.

    `refuse_structure` reads every row, whatever `selection` keeps, and raises
    `RollupNotSummableError` (`rollup_not_summable`): `spliced_component_unknown` for a
    StatVar no one component serves, among the resolved `members` or the rows, else
    `spliced_overlap` for the first cell holding rows of two components.

    While a splice runs, every fold of the collapse reads an absent member as no row, since a
    spliced cell holds one component's members and none of the others', and its codes on a
    collapsed axis can differ from another component's. `refuse_missing`, run after the
    `stat_var` fold's own preconditions, states the folds' missing-member rule for the
    component holding each cell instead, unless `missing_reads_zero`: a cell's group of kept
    codes (`kept_code_systems`, the decoded axes the collapse does not sum, read from
    `lookup`) expects every member of that component that `selection` keeps with those codes,
    so every code of a collapsed axis that component's members hold. A row with a null or
    non-string `stat_var` refuses `missing_members` too, where the fold would read it: with no
    `selection`, since a selection keeps no row without a member."""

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
        holding none, and whose cells are the rows of `cells`, its `cell_columns`."""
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
            keyed.group_by([*self.cell_columns, _COMPONENT_COLUMN], use_threads=False).aggregate([])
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
            members.group_by(
                [*self.cell_columns, _COMPONENT_COLUMN, _CODES_COLUMN, _STAT_VAR_COLUMN],
                use_threads=False,
            ).aggregate([])
        )

    def refuse_structure(self) -> None:
        """Raise `RollupNotSummableError` for a StatVar no one component serves, else for a
        cell holding rows of two components."""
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
        held = (
            pa.concat_tables(self._cell_parts, promote_options="default")
            .group_by(list(self.cell_columns), use_threads=False)
            .aggregate([(_COMPONENT_COLUMN, "distinct")])  # ty: ignore[invalid-argument-type]  # pyarrow-stubs widen the aggregation name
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
        )

    def refuse_missing(self) -> None:
        """Raise `RollupNotSummableError` (`missing_members`) for a row with no `stat_var`, or
        a cell lacking a member of the component holding it, unless `missing_reads_zero`."""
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
        groups = (
            pa.concat_tables(self._member_parts, promote_options="default")
            .group_by([*self.cell_columns, _COMPONENT_COLUMN, _CODES_COLUMN], use_threads=False)
            .aggregate([(_STAT_VAR_COLUMN, "distinct")])  # ty: ignore[invalid-argument-type]  # pyarrow-stubs widen the aggregation name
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
# `series_coverage.index.CoverageIndex.series_provenances`' provenance column.
_PROVENANCE_COLUMN = "provenance"


class MemberCoverage:
    """The release's record of which member provenance files each series of a dataset
    declaring `members_report_overlapping_accounts`, as `ReporterCheck` reads it.

    `index` returns the bound release's `CoverageIndex`. It is called at most once, when a
    total first misses a member, and every later read of the collapse reads the index that
    call returned (`index()`), so one collapse reads one release. `scope` holds the member
    provenances the request's pin selects (`datasets_api.adapter.provenance_pin`), `None`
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

    `refs` maps each expected StatVar's bare dcid to its ref. `names` holds the coverage role
    names of each expected StatVar the coverage holds and
    names roles for, by bare dcid, and `unlocatable` the refs of those it holds with no role
    names. `key_columns` are the cell role columns some StatVar of `names` plays a role in;
    the other role columns match any value. `rows` are the short totals' rows with each
    row's series key (`_SERIES_COLUMN`, its `key_columns` values and codes). `filers` holds,
    per series key and member provenance, the expected StatVars the provenance files there
    (`series`) and those any member files there (`key_series`, one count per part), and
    `observed` each observed StatVar of a short total with a member provenance filing it at
    the total's key."""

    index: CoverageIndex
    refs: Mapping[str, str]
    names: Mapping[str, RoleNames]
    unlocatable: frozenset[str]
    key_columns: tuple[str, ...]
    rows: pa.Table
    filers: pa.Table
    observed: pa.Table


class ReporterCheck:
    """The rows a collapse of a dataset declaring `members_report_overlapping_accounts` sums,
    noted chunk by chunk as Arrow group-bys before its `stat_var` collapse: each row's cell,
    kept codes, StatVar and reporting organisation (`reporting_organisation`, the member
    provenance that filed it).

    A cell is a role tuple and time period (`cell_columns`). A total is a cell and the codes
    of the decoded axes the collapse does not sum (`kept_code_systems`, read from `lookup`).
    Only the rows of the StatVars `selection` keeps are noted, and a row with no `stat_var`
    is not, so the check holds a few short columns per distinct row.

    `summed_reporters` counts the reporting organisations whose rows the collapse sums, and
    reads zero unless some total folds rows of two or more of them, the figure the
    `reporters_summed` warning describes.

    `refuse_unknown_absence`, run with `reads_zero` after the `stat_var` fold's own
    preconditions, refuses a total missing a member whose absence the dataset reads as
    unknown in the cell's year. The expected members of a total are the `members` that
    `selection` keeps with its codes. An absent member's series is the member at the cell's
    role values that the release's coverage records (`CoverageIndex.role_names`, donor and
    recipient), any value of a role column it records none for, and the coverage names the
    provenances filing it (`coverage`), whatever years the request reads:

    - A series some of `member_provenances` file reads zero when each of them inside the
      request's `MemberCoverage.scope` holds data in the cell's year,
      `reads_zero(provenance, year)` (`code_index.members.absent_reads_zero_in`). A series
      filed only outside the scope adds nothing to the scoped total and is not missing.
    - A series no member files, one no member ever published, reads zero when every reporting
      organisation of the total's rows holds data in that year, as a publisher reporting only
      some of the family's members reads.
    - A member the coverage holds with no role names cannot be placed, so its absence reads
      unknown.

    Without `coverage` no series is known to be filed, so each absent member is judged by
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
    ) -> None:
        self.cell_columns = tuple(cell_columns)
        self._lookup = lookup
        self._kept = tuple(kept_code_systems)
        self._selection = selection
        self._reads_zero = reads_zero
        self._coverage = coverage
        self._member_provenances = frozenset(member_provenances)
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

    def refuse_unknown_absence(self) -> None:
        """Raise `RollupNotSummableError` (`missing_members`) for a total missing a member
        whose absence reads unknown in its cell's year. A no-op without `reads_zero`.

        The check counts in Arrow: per short total and member provenance, the expected
        StatVars the provenance files at the total's role values against those the total
        holds (`_filed_absences`), and per short total the StatVars no member files. Its
        tables grow with the short totals, their filers and the noted rows, whatever the
        count of expected StatVars; the coverage read grows with the expected StatVars'
        series at the totals' role values (`CoverageIndex.series_filers`). Python judges
        each distinct `(provenance, year)` pair once and reads the refused total alone to
        name its member."""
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
        """The totals of `noted` holding fewer distinct expected StatVars than their codes
        expect: `_TOTAL_COLUMN`, then the count of distinct expected StatVars each holds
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
        """Where the coverage files the expected StatVars at the role values of `rows`, the
        short totals' rows (`_Located`)."""
        by_variable = {_bare_dcid(ref): ref for refs in self._expected.values() for ref in refs}
        covered = {v: index.role_names.get(v) for v in by_variable if index.covers(v)}
        names = {v: found for v, found in covered.items() if found is not None}
        role_columns = self.cell_columns[:-1]
        key_columns = tuple(
            column
            for column in role_columns
            if any(column in (found.donor, found.recipient) for found in names.values())
        )
        bound = self._bound(rows, names)
        group_ids = {codes: group for group, codes in enumerate(self._expected)}
        codes_by_group = pa.array(list(self._expected), pa.string())
        parts: dict[RoleNames, list[str]] = {}
        for variable, found in names.items():
            parts.setdefault(found, []).append(variable)
        observed_refs = frozenset(
            cast("list[str]", pc.unique(rows.column(_STAT_VAR_COLUMN)).to_pylist())
        )
        filers: list[pa.Table] = []
        observed: list[pa.Table] = []
        for part, (found, variables) in enumerate(parts.items()):
            counted = index.series_filers(
                variables={v: group_ids[self._codes(by_variable[v])] for v in variables},
                provenances=self._member_provenances,
                bound=bound,
            )
            filers.append(
                pa.table(
                    {
                        **_keyed(counted, found, key_columns, rows.schema),
                        _CODES_COLUMN: codes_by_group.take(counted.column("group")),
                        _PROVENANCE_COLUMN: counted.column(_PROVENANCE_COLUMN),
                        "series": counted.column("series"),
                        "key_series": counted.column("key_series"),
                        "part": pa.array([part] * counted.num_rows, pa.int64()),
                    }
                )
            )
            held = index.series_provenances(
                variables=[v for v in variables if by_variable[v] in observed_refs], bound=bound
            )
            held = held.filter(self._is_member(held.column(_PROVENANCE_COLUMN)))
            refs = pa.array(
                [by_variable[v] for v in cast("list[str]", held.column("variable").to_pylist())],
                pa.string(),
            )
            observed.append(
                pa.table(
                    {
                        **_keyed(held, found, key_columns, rows.schema),
                        _CODES_COLUMN: pa.array(
                            [self._codes(ref) for ref in cast("list[str]", refs.to_pylist())],
                            pa.string(),
                        ),
                        _STAT_VAR_COLUMN: refs,
                        _PROVENANCE_COLUMN: held.column(_PROVENANCE_COLUMN),
                    }
                )
            )
        key = [*key_columns, _CODES_COLUMN]
        keys_schema = [rows.schema.field(column) for column in key_columns]
        filed = _concat(
            filers,
            pa.schema(
                [
                    *keys_schema,
                    pa.field(_CODES_COLUMN, pa.string()),
                    pa.field(_PROVENANCE_COLUMN, pa.string()),
                    pa.field("series", pa.int64()),
                    pa.field("key_series", pa.int64()),
                    pa.field("part", pa.int64()),
                ]
            ),
        )
        held_observed = _concat(
            observed,
            pa.schema(
                [
                    *keys_schema,
                    pa.field(_CODES_COLUMN, pa.string()),
                    pa.field(_STAT_VAR_COLUMN, pa.string()),
                    pa.field(_PROVENANCE_COLUMN, pa.string()),
                ]
            ),
        )
        series = _row_codes(
            pa.concat_tables(
                [rows.select(key), filed.select(key), held_observed.select(key)],
                promote_options="default",
            ),
            key,
        )
        first, second = rows.num_rows, rows.num_rows + filed.num_rows
        rows = rows.append_column(_SERIES_COLUMN, series.slice(0, first))
        filed = filed.append_column(_SERIES_COLUMN, series.slice(first, filed.num_rows)).select(
            [_SERIES_COLUMN, _PROVENANCE_COLUMN, "series", "key_series", "part"]
        )
        held_observed = held_observed.append_column(_SERIES_COLUMN, series.slice(second)).select(
            [_SERIES_COLUMN, _STAT_VAR_COLUMN, _PROVENANCE_COLUMN]
        )
        observed_pairs = (
            rows.select([_TOTAL_COLUMN, _SERIES_COLUMN, _STAT_VAR_COLUMN])
            .group_by([_TOTAL_COLUMN, _SERIES_COLUMN, _STAT_VAR_COLUMN], use_threads=False)
            .aggregate([])
        )
        return _Located(
            index=index,
            refs=by_variable,
            names=names,
            unlocatable=frozenset(by_variable[v] for v, found in covered.items() if found is None),
            key_columns=key_columns,
            rows=rows,
            filers=filed,
            observed=observed_pairs.join(
                held_observed, keys=[_SERIES_COLUMN, _STAT_VAR_COLUMN], join_type="inner"
            ).select([_TOTAL_COLUMN, _STAT_VAR_COLUMN, _PROVENANCE_COLUMN]),
        )

    def _is_member(self, provenances: pa.ChunkedArray) -> pa.BooleanArray | pa.ChunkedArray:
        """Whether each of `provenances` is one of `member_provenances`."""
        return pc.is_in(
            provenances, value_set=pa.array(sorted(self._member_provenances), pa.string())
        )

    def _bound(self, rows: pa.Table, names: Mapping[str, RoleNames]) -> dict[Role, frozenset[str]]:
        """The values the series a short total can miss hold in each coverage role: those of
        `rows`' cells in the columns the role maps to, and `ABSENT_ENTITY` for a StatVar
        lacking the role. A role some StatVar maps to a column the cells lack binds
        nothing."""
        bound: dict[Role, frozenset[str]] = {}
        role_columns = self.cell_columns[:-1]
        roles: tuple[Role, ...] = ("donor", "recipient")
        for role in roles:
            columns = {_role_column(found, role) for found in names.values()}
            if not columns or any(c is not None and c not in role_columns for c in columns):
                continue
            values = {ABSENT_ENTITY} if None in columns else set()
            for column in columns:
                if column is not None:
                    values.update(
                        cast("list[str]", pc.unique(rows.column(column)).drop_null().to_pylist())
                    )
            bound[role] = frozenset(values)
        return bound

    def _read_zero(self, table: pa.Table, column: str) -> pa.BooleanArray:
        """Whether an absent row reads zero for each row of `table`: `reads_zero` of the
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
        """One row per short total and member provenance filing an expected StatVar at the
        total's key that the total lacks: the `_totals` columns and `provenance`. The
        provenance's filed StatVars at the key (`series`) are compared with those of the
        total's rows it files, so the table holds the short totals times their filers."""
        summed: tuple[str, Literal["sum"], None] = ("series", "sum", None)
        per_filer = (
            located.filers.group_by([_SERIES_COLUMN, _PROVENANCE_COLUMN], use_threads=False)
            .aggregate([summed])
            .rename_columns([_SERIES_COLUMN, _PROVENANCE_COLUMN, "filed"])
        )
        held = (
            located.observed.group_by([_TOTAL_COLUMN, _PROVENANCE_COLUMN], use_threads=False)
            .aggregate([_distinct_stat_vars()])
            .rename_columns([_TOTAL_COLUMN, _PROVENANCE_COLUMN, "held"])
        )
        candidates = (
            self._totals(located.rows)
            .join(per_filer, keys=_SERIES_COLUMN, join_type="inner")
            .join(held, keys=[_TOTAL_COLUMN, _PROVENANCE_COLUMN], join_type="left outer")
        )
        filed = candidates.column("filed").to_numpy(zero_copy_only=False)
        observed = _counts(candidates.column("held"))
        return candidates.filter(pa.array(filed - observed > 0)).drop_columns(["filed", "held"])

    def _refuse_unlocatable(self, located: _Located) -> None:
        """Refuse the first short total missing an expected StatVar the coverage holds with no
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
        raise self._refusal(min(absent), row)

    def _refuse_filed(self, located: _Located) -> None:
        """Refuse the first short total lacking an expected StatVar a member provenance
        inside the request's scope files at the total's key, where that provenance holds no
        data in the total's year."""
        absences = self._filed_absences(located)
        assert self._coverage is not None
        scope = self._coverage.scope
        if scope is not None:
            absences = absences.filter(
                pc.is_in(
                    absences.column(_PROVENANCE_COLUMN),
                    value_set=pa.array(sorted(scope), pa.string()),
                )
            )
        if absences.num_rows == 0:
            return
        unknown = absences.filter(pc.invert(self._read_zero(absences, _PROVENANCE_COLUMN)))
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
        raise self._refusal(min(absent), row)

    def _refuse_unfiled(self, rows: pa.Table, short: pa.Table, located: _Located | None) -> None:
        """Refuse the first short total missing an expected StatVar no member provenance files
        at its key, when a reporting organisation of the total's rows holds no data in its
        year."""
        totals = self._totals(rows if located is None else located.rows)
        total_codes = totals.column(_TOTAL_COLUMN)
        missing = _aligned(total_codes, short, _TOTAL_COLUMN, "expected") - _aligned(
            total_codes, short, _TOTAL_COLUMN, "observed"
        )
        if located is not None:
            highest: tuple[str, Literal["max"], None] = ("key_series", "max", None)
            summed: tuple[str, Literal["sum"], None] = ("key_series_max", "sum", None)
            per_key = (
                located.filers.group_by([_SERIES_COLUMN, "part"], use_threads=False)
                .aggregate([highest])
                .group_by(_SERIES_COLUMN, use_threads=False)
                .aggregate([summed])
                .rename_columns([_SERIES_COLUMN, "filed"])
            )
            held = (
                located.observed.group_by(_TOTAL_COLUMN, use_threads=False)
                .aggregate([_distinct_stat_vars()])
                .rename_columns([_TOTAL_COLUMN, "held"])
            )
            missing -= _aligned(
                totals.column(_SERIES_COLUMN), per_key, _SERIES_COLUMN, "filed"
            ) - _aligned(total_codes, held, _TOTAL_COLUMN, "held")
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
        filed = set() if located is None else set(self._filed_at(located, row))
        absent = (
            self._expected.get(cast(str, row[_CODES_COLUMN]), set())
            - self._observed_refs(rows, row)
            - filed
        )
        raise self._refusal(min(absent), row)

    def _observed_refs(self, rows: pa.Table, total: Mapping[str, object]) -> set[str]:
        """The StatVars of `rows` in the short total `total`."""
        held = rows.filter(
            pc.equal(rows.column(_TOTAL_COLUMN), pa.scalar(total[_TOTAL_COLUMN], pa.int64()))
        )
        return set(cast("list[str]", held.column(_STAT_VAR_COLUMN).to_pylist()))

    def _filed_at(self, located: _Located, total: Mapping[str, object]) -> dict[str, set[str]]:
        """The member provenances filing each expected StatVar of the short total `total`'s
        codes at its key, read for that key alone."""
        codes = total[_CODES_COLUMN]
        parts: dict[RoleNames, list[str]] = {}
        for variable, found in located.names.items():
            if self._codes(located.refs[variable]) == codes:
                parts.setdefault(found, []).append(variable)
        filed: dict[str, set[str]] = {}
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
                cast("list[str | None]", held.column(_PROVENANCE_COLUMN).to_pylist()),
                strict=True,
            ):
                if provenance in self._member_provenances:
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
    """The cell column holding `role` of a StatVar whose coverage role names are `names`."""
    return names.donor if role == "donor" else names.recipient


def _keyed(
    table: pa.Table, names: RoleNames, key_columns: Sequence[str], schema: pa.Schema
) -> dict[str, pa.Array | pa.ChunkedArray]:
    """`table`'s `donor` and `recipient` columns as the cell role columns `key_columns` that
    `names` maps them to, each typed as `schema` types it, null in a column `names` maps
    neither to."""
    columns: dict[str, pa.Array | pa.ChunkedArray] = {}
    for column in key_columns:
        if column == names.donor:
            values: pa.Array | pa.ChunkedArray = table.column("donor")
        elif column == names.recipient:
            values = table.column("recipient")
        else:
            values = pa.nulls(table.num_rows, pa.string())
        columns[column] = pc.cast(values, schema.field(column).type)
    return columns


def _concat(tables: Sequence[pa.Table], schema: pa.Schema) -> pa.Table:
    """`tables` as one table, `schema`'s empty table when there are none."""
    if not tables:
        return schema.empty_table()
    return pa.concat_tables([t.cast(schema) for t in tables], promote_options="default")


def _distinct_stat_vars() -> tuple[str, Literal["count_distinct"], pc.CountOptions]:
    return (_STAT_VAR_COLUMN, "count_distinct", pc.CountOptions(mode="only_valid"))


def _counts(column: pa.ChunkedArray | pa.Array) -> np.ndarray:
    """`column`'s integer counts, null read as 0."""
    return np.nan_to_num(column.to_numpy(zero_copy_only=False).astype(np.float64)).astype(np.int64)


def _aligned(
    keys: pa.ChunkedArray, table: pa.Table, key_column: str, value_column: str
) -> np.ndarray:
    """`table`'s `value_column` at each of `keys` in its `key_column`, 0 where `table` holds
    no such key."""
    positions = pc.index_in(keys, value_set=table.column(key_column).combine_chunks())
    return _counts(table.column(value_column).take(positions))


def _row_codes(table: pa.Table, columns: Sequence[str]) -> pa.Int64Array:
    """One code per row of `table`, equal exactly where every one of `columns` holds the same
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
    """The year a `time_period` cell begins with, `None` for a cell holding none."""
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
    leaves out. With every such axis kept it sums nothing, each kept tuple holding one StatVar,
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
    unsummed axis holds one value across the resolved members in `lookup`.

    The frame carries one `stat_var` on every row and keeps each summable axis named in `by`
    (`kept_axes`) as a string grain column. An unsummed axis holding one value describes the
    whole family, so its constant column is left out of that frame. One holding several values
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

    A StatVar's code maps to `CodeIndex.ancestor_at_depth`. A code shallower than its depth has
    no ancestor there and keeps its own dcid, so its row names it. A declared absence and a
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


def contributing_dcids(table: TableLike) -> frozenset[str]:
    """Return distinct StatVars with rows, before `stat_var` collapses.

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
    `stat_var_ambiguous`) when distinct StatVars share values across all decoded axes.

    Once `stat_var` collapses, decoded axes alone distinguish rows. Population
    type, measured property, and related identity fields sit outside the frame,
    so matching axes can merge distinct measures. Check every StatVar before
    collapsing, even when rows differ elsewhere.

    `composite` is the declared composite the frame's rows carry as their provenance, or
    `None`. Its components' members are parts of one total, so a group of StatVars passes
    when each is a member of a different component (`code_index.composites.component_of`),
    as the bilateral and imputed parts of one sector are, or the net and grant-equivalent
    years of one aid type, which share no year.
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
    """Whether a groupby collapse adds StatVars together: a level roll-up or a stacked
    composite's component sum ran, or two of `contributors` (`dcid:` refs or bare dcids), the
    StatVars with rows, hold one tuple of codes on the `kept` axes. A collapse where each kept
    tuple holds one StatVar re-keys the frame under one `stat_var` and adds nothing
    (`rekeys_stat_vars`).

    `composite` is the composite the frame's rows carry, or `None`. A spliced composite's
    collapse is a splice: each cell holds one component's members (`SpliceCheck`), so its
    contributors are keyed on their component (`code_index.composites.component_of`) as well
    as their kept codes, and only two members of one component sharing kept codes add. The
    headline's net and grant-equivalent members add nothing. A StatVar no one component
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
                # A StatVar no one component serves cannot be told apart from the others, so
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
    could merge distinct StatVars after collapse. Check every ref, including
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
    carry the dataset's id (`materialise.columnar.dataset_cells`), so the members of one
    dataset agree. Each dataset declares whether absent observations count as zero or stay
    unknown. Mixed datasets can disagree, so refuse before selecting a rule. A materialised
    group carries one dataset, so this guards other callers.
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
