"""The `compare` engine: the difference between two slices of frames over the periods both have.

Each side resolves its unit and facets independently, and the pairing is checked, since subtracting
across units or sources is silently wrong. A difference of two variables is a third, so rows have
the operation's `stat_var`.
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
    """More than one row of a side shares a period, so there is no single value to compare. `by`
    names the member columns of a call pairing by role.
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
    def __init__(self, *, left_periods: Sequence[str], right_periods: Sequence[str]) -> None:
        self.left_periods = tuple(left_periods)
        self.right_periods = tuple(right_periods)
        super().__init__("the two sides share no overlapping time_period")


class CompareUnitMismatchError(Exception):
    """The two sides resolved to different units."""

    def __init__(
        self, *, left_unit: UnitCell | None, right_unit: UnitCell | None, verdict: UnitVerdict
    ) -> None:
        self.left_unit = left_unit
        self.right_unit = right_unit
        self.verdict = verdict
        super().__init__(f"left resolved to unit {left_unit!r}, right to {right_unit!r}")


class CompareUnitUnboundError(Exception):
    """One side leaves `unit` unbound and the other declares one, which the first must not inherit."""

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
    """The sides declare different values on a facet axis for a cell with one `stat_var`: one
    measure from two sources.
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
    """`quantity` is `delta` for `compare`, `sum` for `sum_of`."""

    def __init__(self, *, time_period: str, quantity: str = "delta") -> None:
        self.time_period = time_period
        self.quantity = quantity
        super().__init__(f"non-finite {quantity} for time_period {time_period!r}")


@dataclass(frozen=True, kw_only=True)
class PeriodComparison:
    time_period: str
    left_value: float
    right_value: float
    delta: float


@dataclass(frozen=True, kw_only=True)
class CompareResult:
    """What `call_verb` needs of a `compare`."""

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
    """Must fit `MAX_LABEL_CHARS` with refs of 45 characters each."""
    return (
        f"facet {axis!r} differs: left {left_ref!r}, right {right_ref!r}; two stat_vars, "
        "each keeps its own, result has none"
    )


def _one_sided_facet_warning(axis: str, left_ref: str | None, right_ref: str | None) -> str:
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
    """One side narrowed to its entity, with unit and facets resolved. `table` has one row per
    period.
    """

    table: pa.Table
    unit: UnitCell | None
    facet_selections: tuple[FacetSelection, ...]
    warnings: tuple[str, ...]
    exclusions: Exclusions

    def periods(self) -> tuple[str, ...]:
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
        return self.table.num_rows > 0


def held_entities(frame: Frame, table: pa.Table, *, entity: Mapping[str, str]) -> dict[str, str]:
    """The entity columns of a side that have exactly one value, by column."""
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
    """Narrow `frame` to `entity`'s rows and resolve unit and facets over that slice.

    Raises:
        UnknownEntityColumnError: `entity` or `by` names a column the frame lacks.
        CompareAmbiguousSliceError: Not one row per period, or per `by` member and period.
    """
    validate_entity_columns(frame, (*entity, *by))
    # `exclude_unitless=True`, so a period whose row has no unit leaves this side's periods.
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
    """Both sides' slices, with agreeing units.

    The unit check runs only when both sides have rows, since an empty slice resolves to
    `unit=None`. `align_periods` refuses an empty side.

    Raises:
        CompareUnitUnboundError, CompareUnitMismatchError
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
    if side.unit is not None or other.unit is None:
        return side
    first = pa.array([0] * side.table.num_rows, type=pa.int64())
    column = side.table.schema.get_field_index(UNIT_COLUMN)
    unit = other.table.column(UNIT_COLUMN).take(first)
    return replace(side, unit=other.unit, table=side.table.set_column(column, UNIT_COLUMN, unit))


@dataclass(frozen=True, kw_only=True)
class PeriodAlignment:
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
    """Intersect the two sides' periods.

    Raises:
        ComparisonPeriodsDisjointError: They share none.
    """
    left_periods = left.periods()
    right_periods = right.periods()
    intersected_periods = tuple(sorted(set(left_periods) & set(right_periods)))
    if not intersected_periods:
        raise ComparisonPeriodsDisjointError(left_periods=left_periods, right_periods=right_periods)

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
    """The left side's facet selections, less any axis the sides declare differently, and the
    warnings. The two sides' rows are aligned cell by cell.

    Raises:
        CompareFacetMismatchError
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

    differing = cross_side_differing_facet_axes(left.facet_selections, right.facet_selections)
    differing_axes = {axis for axis, _left_ref, _right_ref in differing}
    output_facets = tuple(
        selection for selection in left.facet_selections if selection.axis not in differing_axes
    )
    # Worded here since only this verb knows the result includes the left side's facets.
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
    """Compare the two slices over their shared periods, labelling every row `stat_var`."""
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
        # Normalise `-0.0`, as every verb does, so it cannot reach a stored frame and chain on.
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
