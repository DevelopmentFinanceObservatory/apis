"""`compare` and `sum_of` over two slices paired member by member.

`on` maps each member column of the call's `data` side to the column of its
`other` side that has the same entities: `{"destination":
"observationAbout"}` pairs a CRS recipient with a WDI country. `data` is
`sum_of`'s left side and `compare`'s right side, since `compare` gives right
minus left (`dfo_analysis_engine.verbs.compare`), so either call returns `data`
plus or minus `other` with its rows keyed as `data` names them.

Each side is sliced as the single-observation-group form slices it
(`dfo_analysis_engine.verbs.compare.slice_pair`), and must have one row per member
and period, so nothing is summed within a side (`CompareAmbiguousSliceError`).
Units and facets follow each verb's single-observation-group policy: both refuse two
different units, `compare` includes its left side's facets less the axes the
sides declare apart (`compare.compare_facets`), and `sum_of` includes the axes
both sides agree on (`dfo_analysis_engine.kernel.common.agreed_facets`) and refuses a
composed unit.

Members pair as `quotient_of` pairs its keys
(`dfo_analysis_engine.paired_verbs.two_sided.split_keys` and `pair_periods`). A member one
side has and the other lacks is left out and recorded as `unmatched_key`
with its side. A paired member's periods the other side lacks are recorded as
`period_unmatched`, and a paired member sharing no period with its partner is
dropped from both sides. Each result row is one paired member and one period
both sides contain.

`on` naming a column a side lacks, or one that cannot be a role column of a frame,
refuses before any work (`PairedUnknownColumnError`). The grammar reserves
`reporting_organisation` and the other fixed columns
(`dfo_frame_grammar.grammar.normalize_role_keys`), so `on` cannot pair by reporter.
Three calls have no row to return and refuse: a side with no row, or no
paired member sharing a period (`ComparisonPeriodsDisjointError`), and no
member pairing at all (`PairedNoKeyMatchedError`). A sum or difference that
overflows refuses (`CompareNonFiniteResultError`).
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

# The side each paired verb's `data` fills: `compare` gives right minus left.
DATA_SIDE: Mapping[str, SliceSide] = {"compare": "right", "sum_of": "left"}


class PairedUnknownColumnError(Exception):
    """`on` names `columns` that `side`'s frame has no member column for: a
    column it lacks, or one the grammar reserves (`_pairable_columns`).
    `available` is what a retry could name there."""

    def __init__(
        self, *, side: SliceSide, columns: Sequence[str], available: Sequence[str]
    ) -> None:
        self.side = side
        self.columns = tuple(columns)
        self.available = tuple(available)
        super().__init__(f"on names column(s) the {side} side lacks: {self.columns!r}")


class PairedNoKeyMatchedError(Exception):
    """Both sides have members but none match under `on`. `left_keys` and
    `right_keys` are each side's sample of members
    (`dfo_analysis_engine.paired_verbs.two_sided.key_sample`), as `(column, value)` pairs
    under that side's column names. `left_key_count` and
    `right_key_count` are how many members each side has."""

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
    """One paired member and period: both sides' values and the result's.
    `key` names the member as `data` names it."""

    key: KeyPairs
    time_period: str
    left_value: float
    right_value: float
    value: float


@dataclass(frozen=True, kw_only=True)
class PairedResult:
    """Everything `dfo_analysis_engine.run.checked_calls.call_verb` needs to mint identity, write the
    store and render the digest for a paired `compare` or `sum_of`.

    `data_side` is the side the call's `data` fills, whose column names key
    `frame` and every `KeyPairs` below but the unmatched members. Periods and
    coverage read the members that pair: `left_periods` and `right_periods`
    are every period those members have on each side, `intersected_periods`
    every period some member shares with its partner, and a side's coverage
    fraction the (member, period) cells it shares divided by all its cells.
    `unit` is the result's unit, and `left_resolved_unit` and
    `right_resolved_unit` each side's. `same_stat_var_cell_count` is how many
    `cells` include one `StatVar` on both sides. Every field a single-observation-group `compare`
    (`CompareResult`) or `sum_of` (`SumOfResult`) result names is named
    alike here, but for those it keeps per period, which a paired result
    keeps per member: `cells` and the `*_only_periods` below.

    The dropped members are those the frame has no row for:
    `left_unmatched_keys` and `right_unmatched_keys`, with no partner, each
    under its side's column names, and `keys_without_shared_period`,
    paired and sharing no period, which both sides lose.
    `left_only_periods` and `right_only_periods` are, for each member with a
    row, the periods present on that side alone. `reporters_summed` is, for a
    `sum_of`, the most overlapping reporters (`run_paired_sum_of`'s
    `overlapping_reporters`) one cell's two rows read, where two or more, else 0.
    `summed_reporters` has the distinct sets of them each cell adding two or
    more adds (`columnar.summed_sets_of`), none when `reporters_summed` is 0.
    `reporter_cells` contains one reporter cell per row of `frame`, which names
    the overlapping reporters its value reads (`columnar.reported`) for a next verb.
    None when no cell names any beside the member it shows.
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
    """One side's slice by member: each member's value in each period it
    contains, and the row of the slice each value is in."""

    slice: SideSlice
    frame: Frame
    columns: tuple[str, ...]
    by_key: dict[Key, dict[str, float]]
    rows: dict[tuple[Key, str], int]

    def taken(self, cells: Iterable[tuple[Key, str]]) -> pa.Table:
        """The slice's rows with `cells`, in order."""
        indices = [self.rows[cell] for cell in cells]
        return self.slice.table.take(pa.array(indices, type=pa.int64()))

    def key_pairs(self, keys: Iterable[Key]) -> tuple[KeyPairs, ...]:
        return tuple(tuple(zip(self.columns, key, strict=True)) for key in keys)


def _members(side: SideSlice, frame: Frame, columns: tuple[str, ...]) -> _Members:
    """`side`, a slice with one row per member of `columns` and period, by member."""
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
    """`pair_periods` over the two sides' members, with the (key, period) of
    each matched cell and of each side's cells outside every shared period.
    The sides' values stay in their `by_key` maps; the code columns
    `pair_periods` reads are freed on return, before the output frame is
    built."""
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
    """`right_frame` minus `left_frame` for each member and period present on both sides.
    `on` maps each member column of `right_frame`, the call's `data`, to the
    column of `left_frame` with the same entities. See the module docstring.
    `overlapping_reporters` names the member provenances whose accounts overlap. Each row's
    reporter cell continues those the left side's row read, the value compared
    (`columnar.row_members`). A difference adds none. `read` is told the rows of each side."""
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
    """`left_frame` plus `right_frame` for each member and period present on both sides.
    `on` maps each member column of `left_frame`, the call's `data`, to the
    column of `right_frame` with the same entities. See the module docstring.
    `overlapping_reporters` names the member provenances whose accounts overlap,
    which `PairedResult.reporters_summed` counts. `read` is told the rows of each side."""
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
    """The columns of `frame` that `on` may name: its role columns, each a column the grammar
    lets a frame declare as a role (`normalize_role_keys`). The output keys its rows on the
    data side's `on` columns, so a reserved column such as `reporting_organisation` cannot
    pair, whether its cells are all named or partly null."""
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
