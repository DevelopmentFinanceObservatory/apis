"""The `compare` engine: value comparison between two slices, each a
`Frame`'s table narrowed to one entity's observations over time, over the intersection
of the periods each side offers. Periods are intersected, both realised
coverages are recorded, and the comparison refuses only on an empty
intersection -- the "proceed" side of `dfo_analysis_engine.kernel.common`'s
partial-overlap policy.

A "slice" is `frame_ref` (or `right_frame_ref`) plus an `entity` binding, a
`{role_column: value}` mapping narrowing the frame to one row per
`time_period` before unit/facets are resolved; empty when the frame already
names exactly one entity. The same `frame_ref` for both sides with two
different `entity` bindings is two slices of one frame; two different
`frame_ref`s is two frame_refs -- both reach this engine as
`(left_frame, right_frame)`, so there is one code path.

`delta` (right value minus left value) is a single subtraction, never a
reduction over rows, so `sums.summed_total` is never used here. Every result row
includes the caller-supplied `stat_var`, the operation's ref
(`dcid:<op_spec_hash>`, which `calls.call_verb` passes in), because a difference
of two variables is a third variable, as `dfo_analysis_engine.verbs.sum_of` treats a sum.
Two finite doubles of opposite sign and large magnitude can still subtract to
an infinite result under IEEE-754, so `compare` checks `delta` the same way
`aggregate` and `growth` check their results.

Each side resolves its unit independently. Subtraction across two
different units is silently wrong, so `run_compare` refuses
(`CompareUnitMismatchError`) if the two sides' resolved units differ. One
side's rows leaving `unit` unbound fully is a separate case
(`CompareUnitUnboundError`), unless the caller's `compare_units` knows what they
are in and finds it to be the other side's unit. Facets are
checked across the sides too, cell by cell once the periods are aligned:
when a cell has one `StatVar` on both sides, a left slice scoped to
`provenance=dcid:P1` paired against a right slice scoped to `dcid:P2` refuses
(`CompareFacetMismatchError`), since that cell is one measure from two
sources. When every cell pairs two different statistical variables the comparison runs with
a warning naming both selections, and the result leaves that axis unbound. The
unit check does not run when either side's slice is empty, and the facet check
runs only on aligned cells. `ComparisonPeriodsDisjointError` names an empty
side once the period intersection is checked.

`slice_pair` (both slices and the unit check) and `align_periods` (the
period intersection) serve `dfo_analysis_engine.verbs.sum_of` as well, which
pairs its two sides the same way and differs in the value it computes and
in its facet policy. `slice_pair` and `compare_facets` also serve
`dfo_analysis_engine.paired_verbs.paired`, the form of both verbs whose sides include many
members paired by `on`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal, cast

import pyarrow as pa
from dfo_client_contract.analysis_summary import NAMED_CAP
from dfo_frame_grammar import Frame, array_kernel
from dfo_frame_grammar.grammar import (
    STAT_VAR_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
    UnitCell,
)

from dfo_analysis_engine.kernel.columnar import (
    agreed_cells,
    attribute_column,
    distinct,
    equal_row_values,
    equal_rows,
    frame_from_columns,
    in_periods,
    keys_unique,
    repeated,
    reported,
    row_cells,
)
from dfo_analysis_engine.kernel.common import (
    NOT_A_FACT,
    Exclusions,
    FacetSelection,
    available_entity_columns,
    combine_exclusions,
    cross_side_differing_facet_axes,
    cross_side_one_sided_facet_axes,
    entity_roles,
    facet_columns,
    first_cross_side_facet_mismatch,
    narrow_and_resolve,
    record_exclusion,
    validate_entity_columns,
)
from dfo_analysis_engine.kernel.compared_units import ComparesUnits, UnitVerdict, compare_cells
from dfo_analysis_engine.verbs.side_read import SideRead


class CompareAmbiguousSliceError(Exception):
    """More than one row shares one side's `time_period` after narrowing by
    its `entity` binding -- the binding doesn't uniquely identify one row
    per period, so there is no single value to compare for that period. For
    a call pairing members by role, `by` names the side's member columns, and
    the rows that share a period also share a member.
    """

    def __init__(
        self,
        *,
        side: str,
        entity: Mapping[str, str],
        available: Sequence[str],
        by: Sequence[str] = (),
    ) -> None:
        self.side = side
        self.entity = dict(entity)
        self.available = tuple(available)
        self.by = tuple(by)
        per = "one row per time_period" if not by else f"one row per {[*by]!r} and time_period"
        super().__init__(
            f"{side} side's entity binding {self.entity!r} does not uniquely identify {per}"
        )


class ComparisonPeriodsDisjointError(Exception):
    """The two sides do not share any overlapping `time_period` at all."""

    def __init__(self, *, left_periods: Sequence[str], right_periods: Sequence[str]) -> None:
        self.left_periods = tuple(left_periods)
        self.right_periods = tuple(right_periods)
        super().__init__("the two sides share no overlapping time_period")


class CompareUnitMismatchError(Exception):
    """Each side resolved its single unit, but the two sides' resolved
    units differ from each other -- a USD-denominated left slice and a
    Percent-denominated right slice, say. Distinct from `UnitHeterogeneousError`,
    which fires when *one* frame includes more than one unit. Here each side
    is internally uniform, and it's the pairing across sides that's unsafe.
    """

    def __init__(
        self, *, left_unit: UnitCell | None, right_unit: UnitCell | None, verdict: UnitVerdict
    ) -> None:
        self.left_unit = left_unit
        self.right_unit = right_unit
        self.verdict = verdict
        super().__init__(f"left resolved to unit {left_unit!r}, right to {right_unit!r}")


class CompareUnitUnboundError(Exception):
    """One side's rows leave `unit` unbound, while the other
    side resolved to a real declared unit. Distinct from
    `CompareUnitMismatchError`, which fires when both sides resolve to a
    real, differing unit -- here there is no second resolved unit to
    disagree with, only a fact about `unbound_side`'s data: none of its
    rows ever declared one. Inheriting `bound_side`'s
    resolved unit would state something `unbound_side`'s rows never
    declared.
    """

    def __init__(
        self, *, unbound_side: str, bound_side: str, bound_unit: UnitCell, verdict: UnitVerdict
    ) -> None:
        self.unbound_side = unbound_side
        self.bound_side = bound_side
        self.bound_unit = bound_unit
        self.verdict = verdict
        super().__init__(
            f"{unbound_side} side's own rows leave `unit` unbound; {bound_side} resolved "
            f"to {bound_unit!r}"
        )


class CompareFacetMismatchError(Exception):
    """The two slices resolved their facet selections independently and
    disagree on at least one axis, and at least one result cell has one
    `stat_var` on both sides -- a `provenance=dcid:P1` left slice
    compared against a `provenance=dcid:P2` right slice, say. Distinct from
    `dfo_analysis_engine.kernel.common.FacetHeterogeneousError`, which fires when
    *one* slice itself includes more than one declared value on an axis;
    here each side is internally uniform (or unbound) independently, and it's
    the pairing across sides that's unsafe -- the same "each side resolves
    independently, the pairing is what's checked" shape
    `CompareUnitMismatchError` already applies to `unit`.

    `stat_vars` names the first `NAMED_CAP` statistical variables of those cells in sorted
    order and `stat_var_count` counts them all, as the bounded summary names
    a list, so a refusal over hundreds of statistical variables stays small.
    """

    def __init__(
        self, *, axis: str, left_ref: str, right_ref: str, stat_vars: Iterable[str]
    ) -> None:
        shared = sorted(stat_vars)
        self.axis = axis
        self.left_ref = left_ref
        self.right_ref = right_ref
        self.stat_vars = tuple(shared[:NAMED_CAP])
        self.stat_var_count = len(shared)
        more = self.stat_var_count - len(self.stat_vars)
        super().__init__(
            f"both sides hold {self.stat_vars!r}{f' and {more} more' if more else ''}; "
            f"left resolved facet {axis!r} to {left_ref!r}, right to {right_ref!r}"
        )


class CompareNonFiniteResultError(Exception):
    """A period's combined value overflowed to a non-finite value.
    `quantity` names it: `delta` for `compare`, `sum` for `sum_of`."""

    def __init__(self, *, time_period: str, quantity: str = "delta") -> None:
        self.time_period = time_period
        self.quantity = quantity
        super().__init__(f"non-finite {quantity} for time_period {time_period!r}")


@dataclass(frozen=True, kw_only=True)
class PeriodComparison:
    """One intersected period's two values and their delta, addressed
    by `time_period` rather than by position -- the same "never trust row
    order" discipline `dfo_analysis_engine.verbs.aggregate.GroupSummary` follows.
    """

    time_period: str
    left_value: float
    right_value: float
    delta: float


@dataclass(frozen=True, kw_only=True)
class CompareResult:
    """Everything `dfo_analysis_engine.run.checked_calls.call_verb` needs to mint identity, write the store,
    and render the digest -- the frame is here for the store write and
    replay; the digest itself renders from `period_comparisons`, never
    `frame.rows`. `stat_var` labels every result row; `left_stat_vars` and
    `right_stat_vars` keep what each side measured, `same_stat_var_cell_count`
    how many intersected periods include one `StatVar` on both sides, and
    `left_entities` and `right_entities` the entities each side has
    (`held_entities`), for the step's `sides` and the digest's label.
    `reporter_cells` contains one reporter cell per row of `frame`, which names the
    overlapping reporters its value reads (`columnar.reported`) for a next verb. None when no
    cell names any beside the member it shows.
    """

    frame: Frame
    stat_var: str
    left_stat_vars: tuple[str, ...]
    right_stat_vars: tuple[str, ...]
    same_stat_var_cell_count: int
    left_entities: Mapping[str, str]
    right_entities: Mapping[str, str]
    left_resolved_unit: UnitCell | None
    right_resolved_unit: UnitCell | None
    left_facet_selections: tuple[FacetSelection, ...]
    right_facet_selections: tuple[FacetSelection, ...]
    warnings: tuple[str, ...]
    left_periods: tuple[str, ...]
    right_periods: tuple[str, ...]
    intersected_periods: tuple[str, ...]
    left_coverage_fraction: float
    right_coverage_fraction: float
    period_comparisons: tuple[PeriodComparison, ...]
    exclusions: Exclusions = field(default_factory=Exclusions)
    reporter_cells: pa.Array | None = field(default=None, repr=False, metadata={NOT_A_FACT: True})
    reads: tuple[SideRead, ...] = field(repr=False, metadata={NOT_A_FACT: True})


def _differing_facet_warning(axis: str, left_ref: str, right_ref: str) -> str:
    """One `cross_side_differing_facet_axes` finding, worded for compare's
    left/right vocabulary. It reaches a result only when no cell has one
    `StatVar` on both sides, each side read under its selection, and the result
    leaves the axis unbound, as `dfo_analysis_engine.kernel.common.agreed_facets`
    does for `sum_of` and `quotient_of`. Short enough to fit
    `dfo_analysis_engine.refusal.MAX_LABEL_CHARS` with refs of 45 characters
    each, the digest's cap on one warning line.
    """
    return (
        f"facet {axis!r} differs: left {left_ref!r}, right {right_ref!r}; two stat_vars, "
        "each keeps its own, result has none"
    )


def _one_sided_facet_warning(axis: str, left_ref: str | None, right_ref: str | None) -> str:
    """One `cross_side_one_sided_facet_axes` finding, worded for compare's
    left/right vocabulary. The result includes only the left side's facet
    selections, so the warning states not only which side left the axis
    unbound, but whether the other side's value reaches the result.
    """
    if left_ref is not None:
        return (
            f"facet {axis!r} was left unbound on the right side's own rows; the left "
            f"side's own declared value {left_ref!r} is what the result carries."
        )
    return (
        f"facet {axis!r} was left unbound on the left side's own rows; the right side's "
        f"own declared value {right_ref!r} exists but the result carries no value for "
        "this axis (compare's own output always carries the left side's facet selections)."
    )


@dataclass(frozen=True, kw_only=True)
class SideSlice:
    """One side narrowed to its entity's rows, with the unit/facets
    resolved over exactly that slice. `table` has one row per period."""

    table: pa.Table
    unit: UnitCell | None
    facet_selections: tuple[FacetSelection, ...]
    warnings: tuple[str, ...]
    exclusions: Exclusions

    def periods(self) -> tuple[str, ...]:
        """This side's periods, sorted."""
        return tuple(distinct(self.table, TIME_PERIOD_COLUMN))

    def matched(self, periods: Sequence[str]) -> tuple[pa.Table, pa.Table]:
        """This side's rows at `periods`, sorted by period, and its other rows."""
        matched = in_periods(self.table, periods)
        return (
            self.table.filter(matched).sort_by(TIME_PERIOD_COLUMN),
            self.table.filter(array_kernel("invert", matched)),
        )

    @property
    def populated(self) -> bool:
        """Whether any row survived narrowing."""
        return self.table.num_rows > 0


def held_entities(frame: Frame, table: pa.Table, *, entity: Mapping[str, str]) -> dict[str, str]:
    """The entities one side has, as column to value in `frame`'s column
    order. `table` is the side's narrowed slice. A column counts if it is an
    entity column of `frame` (`entity_roles`) or `entity` binds it, and it
    appears if it contains exactly one value across `table`. A binding narrows
    its column to one value, so every bound column appears. A column with
    several values, or a null, is left out.
    """
    columns = set(entity_roles(frame)) | set(entity)
    held: dict[str, str] = {}
    for column in (column for column in frame.columns if column in columns):
        values = array_kernel("unique", table.column(column)).to_pylist()
        if len(values) == 1 and isinstance(values[0], str):
            held[column] = values[0]
    return held


def _slice(
    frame: Frame,
    *,
    side: Literal["left", "right"],
    entity: Mapping[str, str],
    pinned_unit: UnitCell | None,
    by: Sequence[str] = (),
) -> SideSlice:
    """Narrow `frame` to `entity`'s rows and resolve unit/facets over
    exactly that slice.

    Refuses (`UnknownEntityColumnError`) if `entity` or `by` names a column
    this frame has no grain for. Refuses (`CompareAmbiguousSliceError`) if
    `entity` fails to narrow the frame to exactly one row per period, or per
    `by` member and period when `by` is set.
    """
    validate_entity_columns(frame, (*entity, *by))
    # `exclude_unitless=True`: a period whose row leaves `unit` unbound is
    # excluded from this pairing, shrinking this side's
    # `left_periods`/`right_periods` list (and, if it empties the side
    # raising `ComparisonPeriodsDisjointError`). This side's
    # coverage fraction can still read 1.0 after losing a period, if its
    # shorter list still equals the intersection. The other side's fraction
    # drops when the intersection it measures against shrinks.
    table, resolved, exclusions = narrow_and_resolve(
        frame, entity=entity, pinned_unit=pinned_unit, exclude_unitless=True, side=side
    )
    if not keys_unique(table, [*by, TIME_PERIOD_COLUMN]):
        raise CompareAmbiguousSliceError(
            side=side, entity=entity, available=available_entity_columns(frame), by=by
        )
    return SideSlice(
        table=table,
        unit=resolved.unit,
        facet_selections=resolved.facet_selections,
        warnings=tuple(resolved.warnings),
        exclusions=exclusions,
    )


type SlicesRead = Callable[[SideSlice, SideSlice], None]
"""Told the rows a call reads of its left side and of its right."""


def slice_pair(
    left_frame: Frame,
    right_frame: Frame,
    *,
    left_entity: Mapping[str, str],
    right_entity: Mapping[str, str],
    left_pinned_unit: UnitCell | None,
    right_pinned_unit: UnitCell | None,
    left_by: Sequence[str] = (),
    right_by: Sequence[str] = (),
    read: SlicesRead | None = None,
    compare_units: ComparesUnits = compare_cells,
) -> tuple[SideSlice, SideSlice]:
    """Both sides' slices, refused (`CompareUnitUnboundError`,
    `CompareUnitMismatchError`) unless their resolved units agree. `left_by`
    and `right_by` name each side's member columns for a call that pairs
    members by role, each slice with one row per member and period. `read` is
    told both slices. `compare_units` says whether two units are one, by their cells where it
    is not given.

    The unit check runs only when both sides have rows. An empty slice
    resolves to `unit=None` with no facet selections
    (`narrow_and_resolve`'s documented behaviour), which would otherwise
    misread as a mismatch against whatever the other, populated side
    resolved to. The real problem an empty side has is no periods at all,
    which `align_periods`' `ComparisonPeriodsDisjointError` names.
    """
    left = _slice(
        left_frame, side="left", entity=left_entity, pinned_unit=left_pinned_unit, by=left_by
    )
    right = _slice(
        right_frame, side="right", entity=right_entity, pinned_unit=right_pinned_unit, by=right_by
    )
    if read is not None:
        read(left, right)
    if not (left.populated and right.populated):
        return left, right
    left_unit, right_unit = left.unit, right.unit
    if (verdict := compare_units(left_unit, right_unit)).reason is not None:
        if left_unit is None and right_unit is not None:
            raise CompareUnitUnboundError(
                unbound_side="left", bound_side="right", bound_unit=right_unit, verdict=verdict
            )
        if right_unit is None and left_unit is not None:
            raise CompareUnitUnboundError(
                unbound_side="right", bound_side="left", bound_unit=left_unit, verdict=verdict
            )
        raise CompareUnitMismatchError(left_unit=left_unit, right_unit=right_unit, verdict=verdict)
    return _in_unit_of(left, right), _in_unit_of(right, left)


def _in_unit_of(side: SideSlice, other: SideSlice) -> SideSlice:
    """`side` in the unit of `other` where its rows state none, which `compare_units` found to be
    one."""
    if side.unit is not None or other.unit is None:
        return side
    first = pa.array([0] * side.table.num_rows, type=pa.int64())
    column = side.table.schema.get_field_index(UNIT_COLUMN)
    unit = other.table.column(UNIT_COLUMN).take(first)
    return replace(side, unit=other.unit, table=side.table.set_column(column, UNIT_COLUMN, unit))


@dataclass(frozen=True, kw_only=True)
class PeriodAlignment:
    """Two slices matched on the periods both offer. `left_matched` and
    `right_matched` have one row per intersected period, in period order."""

    left_periods: tuple[str, ...]
    right_periods: tuple[str, ...]
    intersected_periods: tuple[str, ...]
    left_coverage_fraction: float
    right_coverage_fraction: float
    left_matched: pa.Table
    right_matched: pa.Table
    exclusions: Exclusions


def align_periods(
    left: SideSlice, right: SideSlice, *, left_frame: Frame, right_frame: Frame
) -> PeriodAlignment:
    """Intersect `left`'s and `right`'s periods, refusing
    (`ComparisonPeriodsDisjointError`) when they share none. Each side's
    coverage fraction is the intersection's share of the periods that side
    offered."""
    left_periods = left.periods()
    right_periods = right.periods()
    intersected_periods = tuple(sorted(set(left_periods) & set(right_periods)))
    if not intersected_periods:
        raise ComparisonPeriodsDisjointError(left_periods=left_periods, right_periods=right_periods)

    # Every period each side offered but the intersection dropped, recorded
    # as an exclusion. The coverage fractions state the ratio, not which
    # rows that ratio cost. dfo-ai's digest renders only the coverage
    # line, not a second line repeating these records.
    left_matched, left_unmatched = left.matched(intersected_periods)
    right_matched, right_unmatched = right.matched(intersected_periods)
    exclusions = combine_exclusions(left.exclusions, right.exclusions)
    exclusions = record_exclusion(
        exclusions,
        frame=left_frame,
        reason="period_unmatched",
        dropped=left_unmatched,
        side="left",
    )
    exclusions = record_exclusion(
        exclusions,
        frame=right_frame,
        reason="period_unmatched",
        dropped=right_unmatched,
        side="right",
    )
    return PeriodAlignment(
        left_periods=left_periods,
        right_periods=right_periods,
        intersected_periods=intersected_periods,
        left_coverage_fraction=len(intersected_periods) / len(left_periods),
        right_coverage_fraction=len(intersected_periods) / len(right_periods),
        left_matched=left_matched,
        right_matched=right_matched,
        exclusions=exclusions,
    )


def compare_facets(
    left: SideSlice, right: SideSlice, *, left_rows: pa.Table, right_rows: pa.Table
) -> tuple[tuple[FacetSelection, ...], tuple[str, ...]]:
    """The facet selections a compare result includes and the warnings it
    gives: the left side's selections, less any axis the sides declare to
    different values. `left_rows` and `right_rows` are the two sides' rows
    aligned cell by cell, one row per result cell. Refuses
    (`CompareFacetMismatchError`) when the sides disagree on an axis and some
    cell has one `StatVar` on both sides, naming the statistical variables of those cells.
    A cell pairing two different statistical variables refuses nothing.
    """
    same_cell_stat_vars = equal_row_values(left_rows, right_rows, STAT_VAR_COLUMN)
    facet_mismatch = first_cross_side_facet_mismatch(
        left.facet_selections,
        right.facet_selections,
        left_stat_vars=same_cell_stat_vars,
        right_stat_vars=same_cell_stat_vars,
    )
    if facet_mismatch is not None:
        axis, left_ref, right_ref = facet_mismatch
        raise CompareFacetMismatchError(
            axis=axis, left_ref=left_ref, right_ref=right_ref, stat_vars=same_cell_stat_vars
        )

    # An axis both sides declare to different values reaches here only when
    # no cell has one `StatVar` on both sides. The delta belongs to neither
    # side's selection, so the result leaves that axis unbound.
    differing = cross_side_differing_facet_axes(left.facet_selections, right.facet_selections)
    differing_axes = {axis for axis, _left_ref, _right_ref in differing}
    output_facets = tuple(
        selection for selection in left.facet_selections if selection.axis not in differing_axes
    )
    # A one-sided axis (see `cross_side_one_sided_facet_axes`) doesn't
    # refuse, but still deserves the visibility a single slice's
    # auto-selection gives -- worded here, not in the shared helper,
    # since only this verb knows its rule for which side's facets the
    # result includes (the left side's).
    cross_side_facet_warnings = (
        *(
            _differing_facet_warning(axis, left_ref, right_ref)
            for axis, left_ref, right_ref in differing
        ),
        *(
            _one_sided_facet_warning(axis, left_ref, right_ref)
            for axis, left_ref, right_ref in cross_side_one_sided_facet_axes(
                left.facet_selections, right.facet_selections
            )
        ),
    )
    return output_facets, cross_side_facet_warnings


def run_compare(
    left_frame: Frame,
    right_frame: Frame,
    *,
    stat_var: str,
    left_entity: Mapping[str, str],
    right_entity: Mapping[str, str],
    left_pinned_unit: UnitCell | None = None,
    right_pinned_unit: UnitCell | None = None,
    overlapping_reporters: frozenset[str] = frozenset(),
    read: SlicesRead | None = None,
    compare_units: ComparesUnits = compare_cells,
) -> CompareResult:
    """Compare `left_frame`'s (narrowed by `left_entity`) and `right_frame`'s
    (narrowed by `right_entity`) single-entity observations over their
    intersected periods, labelling every result row `stat_var`. See the
    module docstring for what a "slice" and "the two sides" mean. See each
    raised exception's docstring for its refusal condition.
    `overlapping_reporters` names the member provenances whose accounts overlap. Each row's
    reporter cell continues those the left side's row read, the value compared
    (`columnar.agreed_cells`). A difference adds none. `read` is told the rows of each side.
    `compare_units` is `slice_pair`'s.
    """
    left, right = slice_pair(
        left_frame,
        right_frame,
        left_entity=left_entity,
        right_entity=right_entity,
        left_pinned_unit=left_pinned_unit,
        right_pinned_unit=right_pinned_unit,
        read=read,
        compare_units=compare_units,
    )

    alignment = align_periods(left, right, left_frame=left_frame, right_frame=right_frame)
    intersected_periods = alignment.intersected_periods
    left_matched, right_matched = alignment.left_matched, alignment.right_matched
    output_facets, cross_side_facet_warnings = compare_facets(
        left, right, left_rows=left_matched, right_rows=right_matched
    )

    period_comparisons = []
    for period, left_value, right_value in zip(
        intersected_periods,
        cast("list[float]", left_matched.column(VALUE_COLUMN).to_pylist()),
        cast("list[float]", right_matched.column(VALUE_COLUMN).to_pylist()),
        strict=True,
    ):
        delta = right_value - left_value
        if not math.isfinite(delta):
            raise CompareNonFiniteResultError(time_period=period)
        # Signed zero is normalised at the engine boundary, the same
        # invariant every verb in this toolkit applies (see
        # `engine/growth.py`'s `growth_rate += 0.0`), so a `-0.0` cannot
        # persist into the stored output frame and re-chain to another verb.
        delta += 0.0
        period_comparisons.append(
            PeriodComparison(
                time_period=period,
                left_value=left_value,
                right_value=right_value,
                delta=delta,
            )
        )
    period_comparisons = tuple(period_comparisons)

    # The output frame includes `stat_var`, and the left side's unit and facet
    # selections, less any axis the sides declare to different values. The
    # right side's unit/facets are returned above, for the trace and
    # digest to record in full. Every row of the left slice includes its
    # resolved unit, so its `unit` column is the output's.
    count = len(period_comparisons)
    output_frame, reporter_cells = reported(
        frame_from_columns(
            {
                STAT_VAR_COLUMN: repeated(stat_var, count),
                TIME_PERIOD_COLUMN: left_matched.column(TIME_PERIOD_COLUMN),
                VALUE_COLUMN: pa.array(
                    [comparison.delta for comparison in period_comparisons], type=pa.float64()
                ),
                UNIT_COLUMN: left_matched.column(UNIT_COLUMN),
                **facet_columns(output_facets, count=count),
                **attribute_column(
                    agreed_cells(
                        row_cells(left_matched),
                        row_cells(right_matched),
                        overlapping=overlapping_reporters,
                        carried=(0,),
                    )
                ),
            },
            role_keys=(),
        )
    )

    return CompareResult(
        frame=output_frame,
        stat_var=stat_var,
        left_stat_vars=tuple(distinct(left_matched, STAT_VAR_COLUMN)),
        right_stat_vars=tuple(distinct(right_matched, STAT_VAR_COLUMN)),
        same_stat_var_cell_count=equal_rows(left_matched, right_matched, STAT_VAR_COLUMN),
        left_entities=held_entities(left_frame, left.table, entity=left_entity),
        right_entities=held_entities(right_frame, right.table, entity=right_entity),
        left_resolved_unit=left.unit,
        right_resolved_unit=right.unit,
        left_facet_selections=left.facet_selections,
        right_facet_selections=right.facet_selections,
        warnings=tuple(
            dict.fromkeys((*left.warnings, *right.warnings, *cross_side_facet_warnings))
        ),
        left_periods=alignment.left_periods,
        right_periods=alignment.right_periods,
        intersected_periods=intersected_periods,
        left_coverage_fraction=alignment.left_coverage_fraction,
        right_coverage_fraction=alignment.right_coverage_fraction,
        period_comparisons=period_comparisons,
        exclusions=alignment.exclusions,
        reporter_cells=reporter_cells,
        reads=(
            SideRead(slot="frame_ref", rows=left_matched, names={}),
            SideRead(slot="right_frame_ref", rows=right_matched, names={}),
        ),
    )
