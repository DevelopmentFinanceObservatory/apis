"""The `aggregate` engine: group-by reduction over a frame's Arrow table.

Sums go through `sums.summed_total`, so a result is bit-identical under any input row order.
Coverage counts absent grid cells, since a frame cannot have a null value. The grid is read before
`leave_out` takes members out, so a group they alone filled is no gap.

Refusals are typed exceptions that `engine_refusals.refusal_for_engine_error` maps.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, cast

import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar import Frame, array_kernel
from dfo_frame_grammar.grammar import (
    FACET_IDENTITY_COLUMNS,
    REPORTING_ORGANISATION_COLUMN,
    STAT_VAR_COLUMN,
    STATUS_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
    ComposedUnit,
    UnitCell,
)

from dfo_analysis_engine.kernel.columnar import (
    Groups,
    attribute_column,
    cells_of,
    distinct,
    entity_counts,
    group_cells,
    group_members,
    group_rows,
    no_sets,
    repeated,
    reported,
    reporters_of,
    summed_sets_of,
    unit_column,
)
from dfo_analysis_engine.kernel.common import (
    NOT_A_FACT,
    Exclusions,
    FacetSelection,
    FloorGrid,
    PooledParties,
    ResolvedUnitAndFacets,
    combine_exclusions,
    entity_roles,
    facet_columns,
    frame_keeping_role_types,
    grid_columns,
    iso_role,
    member_columns,
    narrow_and_resolve,
    pooled_parties,
    pooled_roles,
    require_one_place_level,
    role_columns,
    split_party_totals,
    table_before_unitless_exclusion,
    with_gaps,
)
from dfo_analysis_engine.kernel.keys import (
    MissingYears,
    YearsHeld,
    years_held,
)
from dfo_analysis_engine.kernel.memberships import Memberships, parties_of
from dfo_analysis_engine.verbs.leave_out import (
    Checked,
    LeavingOut,
    LeftOutColumn,
    named_members,
    rows_covered,
    without_listed,
    without_members,
)
from dfo_analysis_engine.verbs.side_read import SideRead, same_names
from dfo_analysis_engine.vocabulary.place_type import (
    ATTRIBUTE_WORDS,
    UNTYPED,
    described_role,
    told_apart_by,
)
from dfo_analysis_engine.vocabulary.sums import summed_total
from dfo_analysis_engine.vocabulary.time_grain import span_label

# `AggregateOpSpec.aggregation` is a plain `str` so that a value outside this tuple reaches the
# `operation_uncovered` refusal instead of a schema error.
AGGREGATIONS: tuple[str, ...] = ("sum", "mean", "max", "min")

# Never a `group_by` dimension: `value` is reduced, `status` is always `None`, `unit` and facets are
# resolved first and may not be strings, and `reporting_organisation` is outside the grain.
_DISALLOWED_GROUP_BY_COLUMNS = frozenset(
    {
        VALUE_COLUMN,
        STATUS_COLUMN,
        UNIT_COLUMN,
        REPORTING_ORGANISATION_COLUMN,
        *FACET_IDENTITY_COLUMNS,
    }
)


class UnsupportedAggregationError(Exception):
    """`aggregation` is not one of `AGGREGATIONS`."""

    def __init__(self, aggregation: str) -> None:
        self.aggregation = aggregation
        super().__init__(f"unsupported aggregation {aggregation!r}; supported: {AGGREGATIONS!r}")


class ComposedUnitSumError(Exception):
    """A sum was asked over a composed unit: two figures of "X per Y" added are not a figure per Y.
    A mean, max or min computes. `side` names the side for a two-sided verb.
    """

    def __init__(self, unit: ComposedUnit, *, side: str | None = None) -> None:
        self.unit = unit
        self.side = side
        super().__init__(f"a sum over the composed unit {unit!r}")


def refuse_sum_over_composed_unit(aggregation: str | None, unit: UnitCell | None) -> None:
    if aggregation == "sum" and isinstance(unit, ComposedUnit):
        raise ComposedUnitSumError(unit)


class UnknownGroupByColumnError(Exception):
    """A `group_by` entry is absent from the frame or is not a grain column."""

    def __init__(self, columns: Sequence[str], *, available: Sequence[str]) -> None:
        self.columns = tuple(columns)
        self.available = tuple(available)
        super().__init__(f"group_by names unknown/disallowed column(s): {self.columns!r}")


class UntypedCodeGroupError(Exception):
    """An ISO code key whose `untyped` cells, the places with no code, belong to several places, so
    the key would merge them.
    """

    def __init__(self, column: str, *, parameter: str, role: str, places: Sequence[str]) -> None:
        self.column = column
        self.parameter = parameter
        self.role = role
        self.places = tuple(places)
        super().__init__(
            f"{parameter} column {column!r} reads {UNTYPED!r} for {len(self.places)} places"
        )


type KeyedColumn = tuple[str, str]


def _untyped(table: pa.Table, column: str) -> pa.Table:
    return table.filter(
        pc.equal(table.column(column).cast(pa.string()), pa.scalar(UNTYPED, pa.string()))
    )


def refuse_untyped_code_groups(frame: Frame, keys: Mapping[str, str], *, table: pa.Table) -> None:
    """Raise `UntypedCodeGroupError` for the first of `keys` that would merge places with no code.
    `table` is the rows the verb keeps, so places it leaves out merge nothing.
    """
    for column, parameter in keys.items():
        role = iso_role(column, frame.columns)
        if role is None or role in keys or column not in table.column_names:
            continue
        places = distinct(_untyped(table, column), role)
        if len(places) > 1:
            raise UntypedCodeGroupError(column, parameter=parameter, role=role, places=places)


class UntypedCodeMatchError(Exception):
    """A two-input key matches tuples reading `untyped`, which equates places with no code."""

    def __init__(self, column: str, *, parameter: str, role: str, places: Sequence[str]) -> None:
        self.column = column
        self.parameter = parameter
        self.role = role
        self.places = tuple(places)
        super().__init__(
            f"{parameter} column {column!r} matches {UNTYPED!r} across inputs "
            f"for places {list(self.places)!r}"
        )


def _untyped_key_tuples(
    table: pa.Table, columns: Sequence[str], *, position: int, role: str | None
) -> pa.Table:
    rows = _untyped(table, columns[position])
    tuples = pa.table(
        {
            **{f"key_{i}": rows.column(c).cast(pa.string()) for i, c in enumerate(columns)},
            "place": rows.column(role).cast(pa.string())
            if role is not None
            else pa.nulls(rows.num_rows, pa.string()),
        }
    )
    return tuples.group_by(tuples.column_names).aggregate([])


def refuse_untyped_code_matches(
    left: Frame,
    right: Frame,
    pairs: Sequence[tuple[KeyedColumn, KeyedColumn]],
    *,
    left_table: pa.Table,
    right_table: pa.Table,
) -> None:
    """Raise `UntypedCodeMatchError` where a key would match places with no code.

    The match stands when the key also pairs the ISO column's role at another position, since the
    tuples then match on the place identifier too. Run it after `refuse_untyped_code_groups`.
    """
    left_columns = [*(column for (column, _), _ in pairs), TIME_PERIOD_COLUMN]
    right_columns = [*(column for _, (column, _) in pairs), TIME_PERIOD_COLUMN]
    if not set(left_columns) <= set(left_table.column_names) or not set(right_columns) <= set(
        right_table.column_names
    ):
        return
    paired = {(left_column, right_column) for (left_column, _), (right_column, _) in pairs}
    keys = [f"key_{i}" for i in range(len(left_columns))]
    for position, ((left_column, left_parameter), (right_column, right_parameter)) in enumerate(
        pairs
    ):
        left_role = iso_role(left_column, left.columns)
        right_role = iso_role(right_column, right.columns)
        if (left_role is None and right_role is None) or (left_role, right_role) in paired:
            continue
        left_tuples = _untyped_key_tuples(
            left_table, left_columns, position=position, role=left_role
        )
        right_tuples = _untyped_key_tuples(
            right_table, right_columns, position=position, role=right_role
        )
        if left_tuples.num_rows == 0 or right_tuples.num_rows == 0:
            continue
        left_matched = left_tuples.join(right_tuples.select(keys), keys=keys, join_type="left semi")
        if left_matched.num_rows == 0:
            continue
        right_matched = right_tuples.join(
            left_tuples.select(keys), keys=keys, join_type="left semi"
        )
        places = {
            place
            for matched in (left_matched, right_matched)
            for place in matched.column("place").to_pylist()
            if place is not None
        }
        column, parameter, role = (
            (left_column, left_parameter, left_role)
            if left_role is not None
            else (right_column, right_parameter, cast("str", right_role))
        )
        raise UntypedCodeMatchError(column, parameter=parameter, role=role, places=sorted(places))


class StatVarUnresolvedError(Exception):
    """The frame has no rows, or several `stat_var` values the result cannot tell apart."""

    def __init__(self, *, reason: str, distinct_stat_vars: Sequence[str] = ()) -> None:
        self.reason = reason
        self.distinct_stat_vars = tuple(distinct_stat_vars)
        super().__init__(reason)


class NonFiniteAggregateResultError(Exception):
    def __init__(self, *, group_key: dict[str, str], aggregation: str) -> None:
        self.group_key = dict(group_key)
        self.aggregation = aggregation
        super().__init__(f"non-finite {aggregation} for group {group_key!r}")


def reduce[Period: (str, int)](
    values: Sequence[float], periods: Sequence[Period], *, aggregation: str, zeros: int = 0
) -> tuple[float, Period | None]:
    """The reduction `run_aggregate` and `run_rank` apply, with the period that supplied a `max` or
    `min`, the earliest among ties.

    `zeros` counts members without a row as zero. A non-finite result is returned for the caller to
    refuse.
    """
    if aggregation in ("sum", "mean"):
        result = summed_total(values)
        if aggregation == "mean":
            result = result / (len(values) + zeros)
        return result, None

    # NaN compares false with every value, so `max` and `min` would pick by row order.
    if any(map(math.isnan, values)):
        return math.nan, None
    picker = max if aggregation == "max" else min
    winning_value = picker(values)
    if aggregation == "min" and zeros and winning_value > 0:
        return 0.0, None
    winning_period = min(
        period for value, period in zip(values, periods, strict=True) if value == winning_value
    )
    return winning_value, winning_period


@dataclass(frozen=True, kw_only=True)
class GroupSummary:
    """A group is identified by its key, since frame construction sorts rows."""

    group_key: tuple[tuple[str, str], ...]
    value: float
    row_count: int
    time_period_min: str
    time_period_max: str
    value_period: str | None = None


@dataclass(frozen=True, kw_only=True)
class AggregateResult:
    """What `call_verb` needs of an `aggregate`.

    `collapsed_periods` is every distinct `time_period` this call's narrowed
    input rows included, across every group, sorted, with the years without a row that a sum
    covers or a mean counts (`keys.MissingYears.added`). `period_label` is the
    one `time_period` every row of `frame` includes under sum or mean with
    `time_period` outside `group_by`, `span_label(collapsed_periods)`, and
    `None` otherwise. `calls.call_verb` passes `collapsed_periods` to
    the call's interval (`calls.call_verb`) as `observed` when that label
    collapses more than one point, to say whether the span is contiguous.

    `entity_count` is how many output entities have a total: the distinct
    value combinations across the entity roles (`engine.common.entity_roles`) in
    `group_by`, and `None` when `group_by` names none. `period_entities`
    maps each of them that has a row to how many input entities its totals
    pool: the distinct value combinations, across all groups, of the entity
    roles outside `group_by`, or of the grouped ones when every one is
    grouped, since each total then pools only its entity. A place's
    type or a party's kind, class or whole cell describes an entity and
    counts as none.

    `pooled_parties` records, under `sum`, for each flow party role the call pooled,
    how many parties it summed and how many of them are of the private class,
    with their value. It is empty under any other aggregation.

    `reporters_summed` is, under `sum`, the most overlapping reporters
    (`run_aggregate`'s `overlapping_reporters`) one total of two or more rows
    adds together, every one those rows read (`columnar.group_cells`), and 0
    under any other aggregation: a mean, maximum or minimum of two accounts of
    one flow counts it once, and a total of one row adds none. Every
    aggregation continues the overlapping reporters its rows read, a mean
    since it is a sum over its rows; a maximum or minimum is one row's figure,
    so including every row's reporters over-states it.
    `summed_reporters` has the distinct sets of them each total adding two or
    more adds (`columnar.summed_sets_of`), none when `reporters_summed` is 0.
    `reporter_cells` contains one reporter cell per row of `frame`, which names
    the overlapping reporters its value reads (`columnar.reported`) for a next verb.
    None when no cell names any beside the member it shows.

    `years_held` states, for a call that makes one value of several years, which keys have a row
    in fewer of them than there are: the groups, or the entities behind them where a mean or a
    call with no grouped entity counts a missing year of one of them. None where `time_period` is
    grouped.

    `leaving_out` is what `leave_out` took out of the sum, None without one. The
    coverage counts then describe the whole's groups, less those of members named on a
    `group_by` column, and `group_summaries` the result's.
    `reads` has the rows the reduction read, once every other was left out.
    """

    frame: Frame
    resolved_unit: UnitCell | None
    facet_selections: tuple[FacetSelection, ...]
    warnings: tuple[str, ...]
    realised_coverage_fraction: float
    skipped_cell_count: int
    expected_cell_count: int
    present_cell_count: int
    group_summaries: tuple[GroupSummary, ...]
    collapsed_periods: tuple[str, ...] = ()
    period_label: str | None = None
    entity_count: int | None = None
    period_entities: tuple[tuple[str, int], ...] = ()
    exclusions: Exclusions = field(default_factory=Exclusions)
    pooled_parties: tuple[PooledParties, ...] = ()
    floor_grid: FloorGrid | None = field(default=None, metadata={NOT_A_FACT: True})
    reporters_summed: int = field(default=0, metadata={NOT_A_FACT: True})
    summed_reporters: pa.Array = field(
        default_factory=no_sets, repr=False, metadata={NOT_A_FACT: True}
    )
    reporter_cells: pa.Array | None = field(default=None, repr=False, metadata={NOT_A_FACT: True})
    years_held: YearsHeld | None = field(default=None, repr=False, metadata={NOT_A_FACT: True})
    leaving_out: LeavingOut | None = field(default=None, metadata={NOT_A_FACT: True})
    reads: tuple[SideRead, ...] = field(repr=False, metadata={NOT_A_FACT: True})


def _grid_size(table: pa.Table, columns: Sequence[str]) -> int:
    """The cells of the grid of `columns`. Class and type of one party or place count together, and
    add no cell beside it.
    """
    attributes: dict[str, list[str]] = {}
    for column in columns:
        if column in ATTRIBUTE_WORDS and described_role(column, columns=columns) is None:
            attributes.setdefault(ATTRIBUTE_WORDS[column], []).append(column)
    return math.prod(
        len(array_kernel("unique", table.column(column)))
        for column in columns
        if column not in ATTRIBUTE_WORDS
    ) * math.prod(group_rows(table, each).count for each in attributes.values())


@dataclass(frozen=True, kw_only=True)
class CheckedAggregateInput:
    """What `checked_aggregate_input` leaves for `run_aggregate`. `whole` is the rows before
    `leave_out`, which the coverage grid reads.
    """

    frame: Frame
    pooled: tuple[str, ...]
    stat_vars: list[str]
    table: pa.Table
    resolved: ResolvedUnitAndFacets
    exclusions: Exclusions
    whole: pa.Table
    leaving_out: LeavingOut | None = None

    def read(self, group_by: Sequence[str]) -> SideRead:
        return SideRead(
            slot="frame_ref",
            rows=self.table,
            names=same_names(group_by),
            left_out=() if self.leaving_out is None else self.leaving_out.members,
        )


def checked_aggregate_input(
    frame: Frame,
    *,
    group_by: Sequence[str],
    aggregation: str,
    pinned_unit: UnitCell | None = None,
    memberships: Memberships | None = None,
    leave_out: Sequence[LeftOutColumn[Any]] = (),
    covers: Checked | None = None,
) -> CheckedAggregateInput:
    """Every refusal `run_aggregate` makes before it reduces a group, and the rows it reduces."""
    if aggregation not in AGGREGATIONS:
        raise UnsupportedAggregationError(aggregation)

    group_by = tuple(group_by)
    disallowed = [
        column
        for column in group_by
        if column not in frame.columns or column in _DISALLOWED_GROUP_BY_COLUMNS
    ]
    if disallowed:
        available = [c for c in frame.columns if c not in _DISALLOWED_GROUP_BY_COLUMNS]
        raise UnknownGroupByColumnError(disallowed, available=available)

    if not frame.num_rows:
        raise StatVarUnresolvedError(reason="the input frame carries no rows")
    pooled = pooled_roles(frame, group_by)
    named = named_members(
        frame,
        leave_out,
        columns=member_columns(frame.columns, group_by),
        group_by=group_by,
        covers=covers,
        memberships=memberships,
    )
    if memberships is None:
        require_one_place_level(frame, pooled)
    frame, party_exclusions, left_out = split_party_totals(
        frame,
        pooled,
        told_apart=told_apart_by(group_by, roles=pooled),
        members=parties_of(memberships),
    )

    distinct_stat_vars = distinct(frame.table, STAT_VAR_COLUMN)
    if len(distinct_stat_vars) > 1 and STAT_VAR_COLUMN not in group_by:
        raise StatVarUnresolvedError(
            reason=(
                "the input frame carries more than one StatVar; read it summed, or include "
                "'stat_var' in group_by to keep each StatVar apart"
            ),
            distinct_stat_vars=distinct_stat_vars,
        )

    # `exclude_unitless=True` so that the unpinned path drops unbound rows as the pinned path does.
    table, resolved, exclusions = narrow_and_resolve(
        frame, pinned_unit=pinned_unit, exclude_unitless=True
    )
    refuse_sum_over_composed_unit(aggregation, resolved.unit)
    exclusions = combine_exclusions(
        with_gaps(
            party_exclusions,
            {
                role: rows.filter(array_kernel("invert", rows_covered(rows, named)))
                for role, rows in left_out.items()
            },
            table,
            members=parties_of(memberships),
            stays=array_kernel("invert", rows_covered(table, named)),
        ),
        exclusions,
    )
    whole, leaving_out = table, None
    if named:
        table, leaving_out = without_members(
            whole, named, covers=covers, settled_out=party_exclusions, memberships=memberships
        )
        if any(one.listed for one in named):
            whole = without_listed(whole, named)
            frame = Frame.from_table(
                columns=frame.columns, table=without_listed(frame.table, named)
            )
    return CheckedAggregateInput(
        frame=frame,
        pooled=pooled,
        stat_vars=distinct_stat_vars,
        table=table,
        resolved=resolved,
        exclusions=exclusions,
        whole=whole,
        leaving_out=leaving_out,
    )


@dataclass(frozen=True, kw_only=True)
class AggregateGrid:
    """The groups of a checked input and their coverage grid. `floor_grid` is the one the floor
    reads under `allow_sparse_breakdowns`.
    """

    groups: Groups
    expected_cell_count: int
    present_cell_count: int
    skipped_cell_count: int
    realised_coverage_fraction: float
    floor_grid: FloorGrid | None
    groups_left_empty: tuple[tuple[tuple[str, str], ...], ...] = ()


def aggregate_grid(
    checked: CheckedAggregateInput,
    *,
    group_by: Sequence[str],
    pinned_unit: UnitCell | None = None,
    allow_sparse_breakdowns: bool = False,
) -> AggregateGrid:
    group_by = tuple(group_by)
    table = checked.table
    key_columns = tuple(dict.fromkeys(group_by))
    groups = group_rows(table, key_columns)
    whole = groups if checked.leaving_out is None else group_rows(checked.whole, key_columns)
    emptied = (
        set(_group_keys(whole.keys, key_columns, count=whole.count)).difference(
            _group_keys(groups.keys, key_columns, count=groups.count)
        )
        if whole.count > groups.count
        else ()
    )

    # The grid reads the rows before unit-unbound ones are dropped, so a cell they alone filled
    # counts as skipped.
    pre_exclusion_table = table_before_unitless_exclusion(checked.frame, pinned_unit=pinned_unit)
    expected_cell_count = _grid_size(pre_exclusion_table, group_by)
    present_cell_count = whole.count
    counted = grid_columns(group_by, allow_sparse_breakdowns=allow_sparse_breakdowns)
    return AggregateGrid(
        groups=groups,
        expected_cell_count=expected_cell_count,
        present_cell_count=present_cell_count,
        skipped_cell_count=max(expected_cell_count - present_cell_count, 0),
        realised_coverage_fraction=(
            present_cell_count / expected_cell_count if expected_cell_count else 1.0
        ),
        floor_grid=(
            None
            if counted == group_by
            else FloorGrid(
                present=group_rows(checked.whole, tuple(dict.fromkeys(counted))).count,
                expected=_grid_size(pre_exclusion_table, counted),
            )
        ),
        groups_left_empty=tuple(sorted(emptied)),
    )


def _group_keys(
    keys: pa.Table, columns: Sequence[str], *, count: int
) -> list[tuple[tuple[str, str], ...]]:
    if not columns:
        return [()] * count
    per_column = []
    for column in columns:
        encoded = array_kernel(
            "dictionary_encode", keys.column(column).combine_chunks(), null_encoding="encode"
        )
        assert isinstance(encoded, pa.DictionaryArray)
        pairs = [(column, value) for value in encoded.dictionary.to_pylist()]
        codes = cast("list[int]", encoded.indices.to_pylist())
        per_column.append([pairs[code] for code in codes])
    return list(zip(*per_column, strict=True))


def _key_order(
    keys: pa.Table, columns: Sequence[str], group_keys: Sequence[tuple[tuple[str, str], ...]]
) -> list[int]:
    """Arrow sorts strings by UTF-8 bytes, which matches Python's code point order. Null and
    non-string key columns are sorted in Python.
    """
    if (
        all(
            pa.types.is_string(keys.schema.field(column).type)
            and keys.column(column).null_count == 0
            for column in columns
        )
        and columns
    ):
        order = array_kernel(
            "sort_indices", keys, sort_keys=[(column, "ascending") for column in columns]
        )
        return cast("list[int]", order.to_pylist())
    return sorted(range(len(group_keys)), key=group_keys.__getitem__)


def reduce_aggregate(
    checked: CheckedAggregateInput,
    grid: AggregateGrid,
    *,
    group_by: Sequence[str],
    aggregation: str,
    overlapping_reporters: frozenset[str] = frozenset(),
    missing: MissingYears | None = None,
) -> AggregateResult:
    """Each group of `grid` reduced with `aggregation`.

    Raises:
        NonFiniteAggregateResultError: A group's result is not finite.
    """
    group_by = tuple(group_by)
    frame, pooled, table = checked.frame, checked.pooled, checked.table
    resolved, exclusions = checked.resolved, checked.exclusions
    distinct_stat_vars = checked.stat_vars
    summed_parties = pooled_parties(table, pooled) if aggregation == "sum" else ()

    key_columns = tuple(dict.fromkeys(group_by))
    groups = grid.groups
    members = group_members(table, groups)
    periods, values, codes = members.periods, members.values, members.period_codes
    group_keys = _group_keys(groups.keys, key_columns, count=groups.count)

    missing = missing or MissingYears()
    covered = sorted({*periods, *missing.added})
    zeros_of = missing.by_key(key_columns)

    period_label = (
        span_label(covered)
        if aggregation in ("sum", "mean") and TIME_PERIOD_COLUMN not in key_columns
        else None
    )
    picks = aggregation in ("max", "min")
    output_periods: list[str] = []
    output_values: list[float] = []
    summaries: list[GroupSummary] = []
    offsets = groups.offsets
    for group in range(groups.count):
        start, end = offsets[group], offsets[group + 1]
        added = zeros_of.get(group_keys[group], [])
        if end - start == 1 and not added and math.isfinite(values[start]):
            # Matches `reduce` on one finite member (`-0.0` becomes `0.0`). A non-finite one goes
            # through `reduce` to be refused.
            result_value = values[start] if picks else values[start] + 0.0
            first_code = last_code = codes[start]
            value_code = first_code if picks else None
        else:
            group_values, period_codes = values[start:end], codes[start:end]
            result_value, value_code = reduce(
                group_values, period_codes, aggregation=aggregation, zeros=len(added)
            )
            first_code, last_code = min(period_codes), max(period_codes)
        if not math.isfinite(result_value):
            raise NonFiniteAggregateResultError(
                group_key=dict(group_keys[group]), aggregation=aggregation
            )

        time_period_max = periods[last_code]
        value_period = None if value_code is None else periods[value_code]
        if picks and value_code is None:
            value_period = min(added)
        output_periods.append(value_period or period_label or time_period_max)
        output_values.append(result_value)
        summaries.append(
            GroupSummary(
                group_key=group_keys[group],
                value=result_value,
                row_count=end - start,
                time_period_min=periods[first_code],
                time_period_max=time_period_max,
                value_period=value_period,
            )
        )

    role_in_group_by = [column for column in group_by if column in role_columns(frame)]
    cells = group_cells(table, groups, overlapping=overlapping_reporters, adds=aggregation == "sum")
    columns: dict[str, pa.Array | pa.ChunkedArray] = {
        STAT_VAR_COLUMN: repeated(distinct_stat_vars[0], groups.count),
        TIME_PERIOD_COLUMN: pa.array(output_periods, type=pa.string()),
        VALUE_COLUMN: pa.array(output_values, type=pa.float64()),
        UNIT_COLUMN: unit_column(table, count=groups.count),
        **facet_columns(resolved.facet_selections, count=groups.count),
        **attribute_column(cells_of(cells)),
    }
    for column in key_columns:
        columns[column] = groups.keys.column(column)
    output_frame, reporter_cells = reported(
        frame_keeping_role_types(columns, role_keys=role_in_group_by, source=frame)
    )

    roles = entity_roles(frame)
    grouped = tuple(column for column in roles if column in key_columns)
    pooled = tuple(column for column in roles if column not in key_columns)
    per_period = entity_counts(table, keys=(TIME_PERIOD_COLUMN,), entity_columns=pooled or grouped)
    return AggregateResult(
        frame=output_frame,
        resolved_unit=resolved.unit,
        facet_selections=resolved.facet_selections,
        warnings=resolved.warnings,
        realised_coverage_fraction=grid.realised_coverage_fraction,
        skipped_cell_count=grid.skipped_cell_count,
        expected_cell_count=grid.expected_cell_count,
        present_cell_count=grid.present_cell_count,
        group_summaries=tuple(
            summaries[group] for group in _key_order(groups.keys, key_columns, group_keys)
        ),
        collapsed_periods=tuple(covered),
        period_label=period_label,
        entity_count=(
            entity_counts(table, keys=(), entity_columns=grouped).get((), 0) if grouped else None
        ),
        period_entities=tuple((period, per_period[(period,)]) for period in periods),
        exclusions=exclusions,
        pooled_parties=summed_parties,
        floor_grid=grid.floor_grid,
        reporters_summed=reporters_of(cells),
        summed_reporters=summed_sets_of(cells),
        reporter_cells=reporter_cells,
        years_held=None
        if TIME_PERIOD_COLUMN in key_columns
        else years_held(
            table,
            roles if aggregation == "mean" or not grouped else grouped,
            window=missing.window,
            zeros=missing.lines,
        ),
        leaving_out=None
        if checked.leaving_out is None
        else replace(checked.leaving_out, groups_left_empty=grid.groups_left_empty),
        reads=(checked.read(key_columns),),
    )


def run_aggregate(
    frame: Frame,
    *,
    group_by: Sequence[str],
    aggregation: str,
    pinned_unit: UnitCell | None = None,
    allow_sparse_breakdowns: bool = False,
    overlapping_reporters: frozenset[str] = frozenset(),
    memberships: Memberships | None = None,
    leave_out: Sequence[LeftOutColumn[Any]] = (),
    covers: Checked | None = None,
) -> AggregateResult:
    """Group `frame`'s rows by `group_by` and reduce each group with `aggregation`."""
    checked = checked_aggregate_input(
        frame,
        group_by=group_by,
        aggregation=aggregation,
        pinned_unit=pinned_unit,
        memberships=memberships,
        leave_out=leave_out,
        covers=covers,
    )
    grid = aggregate_grid(
        checked,
        group_by=group_by,
        pinned_unit=pinned_unit,
        allow_sparse_breakdowns=allow_sparse_breakdowns,
    )
    return reduce_aggregate(
        checked,
        grid,
        group_by=group_by,
        aggregation=aggregation,
        overlapping_reporters=overlapping_reporters,
    )
