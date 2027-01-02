"""`compare` and `sum_of` over two slices paired member by member.

`on` maps member columns of `data` to those of `other`. `data` is `sum_of`'s left side but
`compare`'s right, since `compare` gives right minus left. Each side has one row per member and
period, so nothing is summed within a side. Unpaired members and periods are left out and recorded.
Refuses when `on` names an unusable column (`reporting_organisation` cannot pair), when nothing
pairs or shares a period, and on overflow.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, cast

import pyarrow as pa
from dfo_frame_grammar import Frame, FrameError
from dfo_frame_grammar.grammar import (
    STAT_VAR_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
    ComposedUnit,
    UnitCell,
    normalize_role_keys,
)

from dfo_analysis_engine.kernel.columnar import (
    attribute_column,
    cells_of,
    distinct,
    equal_rows,
    no_sets,
    repeated,
    reported,
    reporters_of,
    row_cells,
    row_members,
    summed_sets_of,
)
from dfo_analysis_engine.kernel.common import (
    NOT_A_FACT,
    Exclusions,
    FacetSelection,
    KeyPairs,
    agreed_facets,
    combine_exclusions,
    facet_columns,
    frame_keeping_role_types,
    record_exclusion,
)
from dfo_analysis_engine.kernel.compared_units import ComparesUnits, compare_cells
from dfo_analysis_engine.paired_verbs.two_sided import (
    CellCodes,
    Key,
    KeyPeriods,
    PeriodPairing,
    key_sample,
    pair_periods,
    split_keys,
)
from dfo_analysis_engine.verbs.aggregate import (
    ComposedUnitSumError,
    refuse_untyped_code_groups,
    refuse_untyped_code_matches,
)
from dfo_analysis_engine.verbs.compare import (
    CompareNonFiniteResultError,
    ComparisonPeriodsDisjointError,
    SideSlice,
    SlicesRead,
    compare_facets,
    held_entities,
    slice_pair,
)
from dfo_analysis_engine.verbs.side_read import SideRead

type PairedVerb = Literal["compare", "sum_of"]
type SliceSide = Literal["left", "right"]

DATA_SIDE: Mapping[str, SliceSide] = {"compare": "right", "sum_of": "left"}


class PairedUnknownColumnError(Exception):
    """`on` names columns `side` lacks or the grammar reserves. `available` is what a retry could
    name.
    """

    def __init__(
        self, *, side: SliceSide, columns: Sequence[str], available: Sequence[str]
    ) -> None:
        self.side = side
        self.columns = tuple(columns)
        self.available = tuple(available)
        super().__init__(f"on names column(s) the {side} side lacks: {self.columns!r}")


class PairedNoKeyMatchedError(Exception):
    """Both sides have members but none match under `on`."""

    def __init__(
        self,
        *,
        left_keys: Sequence[KeyPairs],
        right_keys: Sequence[KeyPairs],
        left_key_count: int,
        right_key_count: int,
    ) -> None:
        self.left_keys = tuple(left_keys)
        self.right_keys = tuple(right_keys)
        self.left_key_count = left_key_count
        self.right_key_count = right_key_count
        super().__init__(
            f"none of the left side's {left_key_count} member(s) pairs with any of the "
            f"right side's {right_key_count}"
        )


@dataclass(frozen=True, kw_only=True)
class PairedCell:
    """`key` names the member as `data` names it."""

    key: KeyPairs
    time_period: str
    left_value: float
    right_value: float
    value: float


@dataclass(frozen=True, kw_only=True)
class PairedResult:
    """A paired `compare` or `sum_of` result, keyed by `data_side`'s column names.

    Periods and coverage read only members that pair. Unmatched keys are under their side's names;
    `keys_without_shared_period` are lost by both. `reporters_summed` is the most overlapping
    reporters a `sum_of` cell adds, else 0. `reporter_cells` has one cell per row of `frame`, None
    when none names a reporter beyond the shown member.
    """

    frame: Frame
    stat_var: str
    data_side: SliceSide
    left_stat_vars: tuple[str, ...]
    right_stat_vars: tuple[str, ...]
    same_stat_var_cell_count: int
    left_entities: Mapping[str, str]
    right_entities: Mapping[str, str]
    unit: UnitCell | None
    left_resolved_unit: UnitCell | None
    right_resolved_unit: UnitCell | None
    facet_selections: tuple[FacetSelection, ...]
    left_facet_selections: tuple[FacetSelection, ...]
    right_facet_selections: tuple[FacetSelection, ...]
    warnings: tuple[str, ...]
    left_periods: tuple[str, ...]
    right_periods: tuple[str, ...]
    intersected_periods: tuple[str, ...]
    left_coverage_fraction: float
    right_coverage_fraction: float
    cells: tuple[PairedCell, ...]
    left_unmatched_keys: tuple[KeyPairs, ...] = ()
    right_unmatched_keys: tuple[KeyPairs, ...] = ()
    keys_without_shared_period: tuple[KeyPairs, ...] = ()
    left_only_periods: tuple[KeyPeriods, ...] = ()
    right_only_periods: tuple[KeyPeriods, ...] = ()
    exclusions: Exclusions = field(default_factory=Exclusions)
    reporters_summed: int = field(default=0, metadata={NOT_A_FACT: True})
    summed_reporters: pa.Array = field(
        default_factory=no_sets, repr=False, metadata={NOT_A_FACT: True}
    )
    reporter_cells: pa.Array | None = field(default=None, repr=False, metadata={NOT_A_FACT: True})
    reads: tuple[SideRead, ...] = field(repr=False, metadata={NOT_A_FACT: True})

    @property
    def left_dropped_key_count(self) -> int:
        return len(self.left_unmatched_keys) + len(self.keys_without_shared_period)

    @property
    def right_dropped_key_count(self) -> int:
        return len(self.right_unmatched_keys) + len(self.keys_without_shared_period)


@dataclass(frozen=True, kw_only=True)
class _Members:
    slice: SideSlice
    frame: Frame
    columns: tuple[str, ...]
    by_key: dict[Key, dict[str, float]]
    rows: dict[tuple[Key, str], int]

    def taken(self, cells: Iterable[tuple[Key, str]]) -> pa.Table:
        indices = [self.rows[cell] for cell in cells]
        return self.slice.table.take(pa.array(indices, type=pa.int64()))

    def key_pairs(self, keys: Iterable[Key]) -> tuple[KeyPairs, ...]:
        return tuple(tuple(zip(self.columns, key, strict=True)) for key in keys)


def _members(side: SideSlice, frame: Frame, columns: tuple[str, ...]) -> _Members:
    table = side.table
    key_columns = [cast("list[str]", table.column(column).to_pylist()) for column in columns]
    periods = cast("list[str]", table.column(TIME_PERIOD_COLUMN).to_pylist())
    values = cast("list[float]", table.column(VALUE_COLUMN).to_pylist())
    by_key: dict[Key, dict[str, float]] = {}
    rows: dict[tuple[Key, str], int] = {}
    for index, (period, value) in enumerate(zip(periods, values, strict=True)):
        key = tuple(column[index] for column in key_columns)
        by_key.setdefault(key, {})[period] = value
        rows[key, period] = index
    return _Members(slice=side, frame=frame, columns=columns, by_key=by_key, rows=rows)


def _paired_cells(
    left: _Members, right: _Members, *, paired_keys: Sequence[Key], data_columns: Sequence[str]
) -> tuple[PeriodPairing, list[tuple[Key, str]], list[tuple[Key, str]], list[tuple[Key, str]]]:
    """Returns the pairing, the matched cells and each side's unshared cells, freeing the code
    columns before the output frame is built.
    """
    left_cells = CellCodes.from_mapping(left.by_key)
    right_cells = CellCodes.from_mapping(right.by_key)
    pairing = pair_periods(
        left_cells, right_cells, numerator_by=data_columns, paired_keys=paired_keys, pooled=False
    )
    return (
        pairing,
        left_cells.pairs(pairing.matched),
        left_cells.pairs(pairing.numerator_unmatched),
        right_cells.pairs(pairing.denominator_unmatched),
    )


def _record(
    exclusions: Exclusions,
    members: _Members,
    *,
    reason: Literal["unmatched_key", "period_unmatched"],
    side: SliceSide,
    cells: Iterable[tuple[Key, str]],
) -> Exclusions:
    return record_exclusion(
        exclusions, frame=members.frame, reason=reason, dropped=members.taken(cells), side=side
    )


def run_paired_compare(
    left_frame: Frame,
    right_frame: Frame,
    *,
    stat_var: str,
    on: Mapping[str, str],
    left_entity: Mapping[str, str],
    right_entity: Mapping[str, str],
    left_pinned_unit: UnitCell | None = None,
    right_pinned_unit: UnitCell | None = None,
    overlapping_reporters: frozenset[str] = frozenset(),
    read: SlicesRead | None = None,
    compare_units: ComparesUnits = compare_cells,
) -> PairedResult:
    """`right_frame` (the call's `data`) minus `left_frame` per member and period on both sides.

    Each row's reporter cell takes the left side's reads (`columnar.row_members`).
    """
    return _run_paired(
        "compare",
        left_frame,
        right_frame,
        stat_var=stat_var,
        on=on,
        left_entity=left_entity,
        right_entity=right_entity,
        left_pinned_unit=left_pinned_unit,
        right_pinned_unit=right_pinned_unit,
        overlapping=overlapping_reporters,
        read=read,
        compare_units=compare_units,
    )


def run_paired_sum_of(
    left_frame: Frame,
    right_frame: Frame,
    *,
    stat_var: str,
    on: Mapping[str, str],
    left_entity: Mapping[str, str],
    right_entity: Mapping[str, str],
    left_pinned_unit: UnitCell | None = None,
    right_pinned_unit: UnitCell | None = None,
    overlapping_reporters: frozenset[str] = frozenset(),
    read: SlicesRead | None = None,
    compare_units: ComparesUnits = compare_cells,
) -> PairedResult:
    """`left_frame` (the call's `data`) plus `right_frame` per member and period on both sides."""
    return _run_paired(
        "sum_of",
        left_frame,
        right_frame,
        stat_var=stat_var,
        on=on,
        left_entity=left_entity,
        right_entity=right_entity,
        left_pinned_unit=left_pinned_unit,
        right_pinned_unit=right_pinned_unit,
        overlapping=overlapping_reporters,
        read=read,
        compare_units=compare_units,
    )


def _pairable_columns(frame: Frame) -> tuple[str, ...]:
    """Role columns the grammar allows as role keys, since the output keys its rows on them."""
    pairable = []
    for column in frame.columns:
        try:
            normalize_role_keys((column,))
        except FrameError:
            continue
        pairable.append(column)
    return tuple(pairable)


def _run_paired(
    verb: PairedVerb,
    left_frame: Frame,
    right_frame: Frame,
    *,
    stat_var: str,
    on: Mapping[str, str],
    left_entity: Mapping[str, str],
    right_entity: Mapping[str, str],
    left_pinned_unit: UnitCell | None,
    right_pinned_unit: UnitCell | None,
    overlapping: frozenset[str],
    read: SlicesRead | None,
    compare_units: ComparesUnits,
) -> PairedResult:
    data_side = DATA_SIDE[verb]
    data_columns, other_columns = tuple(on), tuple(on.values())
    left_by, right_by = (
        (data_columns, other_columns) if data_side == "left" else (other_columns, data_columns)
    )
    for side, frame, by in (("left", left_frame, left_by), ("right", right_frame, right_by)):
        available = _pairable_columns(frame)
        if unknown := [column for column in by if column not in available]:
            raise PairedUnknownColumnError(side=side, columns=unknown, available=available)
    left_slice, right_slice = slice_pair(
        left_frame,
        right_frame,
        left_entity=left_entity,
        right_entity=right_entity,
        left_pinned_unit=left_pinned_unit,
        right_pinned_unit=right_pinned_unit,
        left_by=left_by,
        right_by=right_by,
        read=read,
        compare_units=compare_units,
    )
    refuse_untyped_code_groups(left_frame, dict.fromkeys(left_by, "on"), table=left_slice.table)
    refuse_untyped_code_groups(right_frame, dict.fromkeys(right_by, "on"), table=right_slice.table)
    refuse_untyped_code_matches(
        left_frame,
        right_frame,
        [((left, "on"), (right, "on")) for left, right in zip(left_by, right_by, strict=True)],
        left_table=left_slice.table,
        right_table=right_slice.table,
    )
    if verb == "sum_of":
        for side, side_slice in (("left", left_slice), ("right", right_slice)):
            if isinstance(side_slice.unit, ComposedUnit):
                raise ComposedUnitSumError(side_slice.unit, side=side)

    left = _members(left_slice, left_frame, left_by)
    right = _members(right_slice, right_frame, right_by)
    if not (left.by_key and right.by_key):
        raise ComparisonPeriodsDisjointError(
            left_periods=left_slice.periods(), right_periods=right_slice.periods()
        )
    paired, left_unmatched = split_keys(sorted(left.by_key), right.by_key, pooled=False)
    _, right_unmatched = split_keys(sorted(right.by_key), left.by_key, pooled=False)
    if not paired:
        raise PairedNoKeyMatchedError(
            left_keys=key_sample(left.by_key, left_by),
            right_keys=key_sample(right.by_key, right_by),
            left_key_count=len(left.by_key),
            right_key_count=len(right.by_key),
        )
    pairing, matched, left_outside, right_outside = _paired_cells(
        left, right, paired_keys=paired, data_columns=data_columns
    )
    if not pairing.matched_periods:
        raise ComparisonPeriodsDisjointError(
            left_periods=pairing.numerator_periods, right_periods=pairing.denominator_periods
        )

    cells: list[PairedCell] = []
    kept: list[tuple[Key, str]] = []
    for key, period in matched:
        key_pairs = tuple(zip(data_columns, key, strict=True))
        left_value, right_value = left.by_key[key][period], right.by_key[key][period]
        value = left_value + right_value if verb == "sum_of" else right_value - left_value
        if not math.isfinite(value):
            raise CompareNonFiniteResultError(
                time_period=period, quantity="sum" if verb == "sum_of" else "delta"
            )
        kept.append((key, period))
        cells.append(
            PairedCell(
                key=key_pairs,
                time_period=period,
                left_value=left_value,
                right_value=right_value,
                # Signed zero normalised, as every verb's output is.
                value=value + 0.0,
            )
        )

    exclusions = combine_exclusions(left_slice.exclusions, right_slice.exclusions)
    for side, members, unmatched in (
        ("left", left, left_unmatched),
        ("right", right, right_unmatched),
    ):
        exclusions = _record(
            exclusions,
            members,
            reason="unmatched_key",
            side=side,
            cells=((key, period) for key in unmatched for period in members.by_key[key]),
        )
    for side, members, outside in (
        ("left", left, left_outside),
        ("right", right, right_outside),
    ):
        exclusions = _record(
            exclusions, members, reason="period_unmatched", side=side, cells=outside
        )

    left_rows, right_rows = left.taken(kept), right.taken(kept)
    if verb == "sum_of":
        facets, facet_warnings = agreed_facets(
            left_slice.facet_selections,
            right_slice.facet_selections,
            sides=("left", "right"),
            result="sum",
        )
    else:
        facets, facet_warnings = compare_facets(
            left_slice, right_slice, left_rows=left_rows, right_rows=right_rows
        )
    data = left if data_side == "left" else right
    data_rows = left_rows if data_side == "left" else right_rows
    count = len(cells)
    members = row_members(
        row_cells(left.taken(kept)),
        row_cells(right.taken(kept)),
        overlapping=overlapping,
        adds=verb == "sum_of",
        carried=None if verb == "sum_of" else (0,),
    )
    output_frame, reporter_cells = reported(
        frame_keeping_role_types(
            {
                STAT_VAR_COLUMN: repeated(stat_var, count),
                TIME_PERIOD_COLUMN: pa.array(
                    [cell.time_period for cell in cells], type=pa.string()
                ),
                VALUE_COLUMN: pa.array([cell.value for cell in cells], type=pa.float64()),
                UNIT_COLUMN: data_rows.column(UNIT_COLUMN),
                **facet_columns(facets, count=count),
                **{column: data_rows.column(column) for column in data_columns},
                **attribute_column(cells_of(members)),
            },
            role_keys=data_columns,
            source=data.frame,
        )
    )

    return PairedResult(
        frame=output_frame,
        stat_var=stat_var,
        data_side=data_side,
        left_stat_vars=tuple(distinct(left_rows, STAT_VAR_COLUMN)),
        right_stat_vars=tuple(distinct(right_rows, STAT_VAR_COLUMN)),
        same_stat_var_cell_count=equal_rows(left_rows, right_rows, STAT_VAR_COLUMN),
        left_entities=held_entities(left_frame, left_slice.table, entity=left_entity),
        right_entities=held_entities(right_frame, right_slice.table, entity=right_entity),
        unit=left_slice.unit,
        left_resolved_unit=left_slice.unit,
        right_resolved_unit=right_slice.unit,
        facet_selections=facets,
        left_facet_selections=left_slice.facet_selections,
        right_facet_selections=right_slice.facet_selections,
        warnings=tuple(
            dict.fromkeys((*left_slice.warnings, *right_slice.warnings, *facet_warnings))
        ),
        left_periods=pairing.numerator_periods,
        right_periods=pairing.denominator_periods,
        intersected_periods=pairing.matched_periods,
        left_coverage_fraction=pairing.numerator_coverage_fraction,
        right_coverage_fraction=pairing.denominator_coverage_fraction,
        cells=tuple(cells),
        left_unmatched_keys=left.key_pairs(left_unmatched),
        right_unmatched_keys=right.key_pairs(right_unmatched),
        keys_without_shared_period=pairing.keys_without_shared_period,
        left_only_periods=pairing.numerator_only_periods,
        right_only_periods=pairing.denominator_only_periods,
        exclusions=exclusions,
        summed_reporters=summed_sets_of(members),
        reporters_summed=reporters_of(members),
        reporter_cells=reporter_cells,
        reads=(
            SideRead(
                slot="frame_ref",
                rows=left_rows,
                names=dict(zip(left_by, data_columns, strict=True)),
            ),
            SideRead(
                slot="right_frame_ref",
                rows=right_rows,
                names=dict(zip(right_by, data_columns, strict=True)),
            ),
        ),
    )
