"""The `aggregate` engine: group-by reduction over a frame's Arrow table.

Rows are grouped with `dfo_analysis_engine.kernel.columnar.group_rows`, and each
group's values are reduced in Python. Every additive reduction is
`sums.summed_total`, the rule `dfo_data_tools.materialise`'s groupby folds total by -- a plain
running `+=` accumulates IEEE-754 rounding error across a group's rows, and the
rule's sum is correctly rounded to the nearest representable double whatever
the accumulation order, which
is what makes the input-order-perturbation test in dfo-ai's `test_aggregate_tool.py`
meaningful: shuffle the input rows before `Frame.build` and the result must
still be bit-identical.

Coverage is over ABSENT GRAIN CELLS, not null values. `Frame.build` has no
way to represent an in-frame null observation -- `value` must be a finite
number and `status` is reserved, always `None` (see
`tests/frame_fixtures.py`'s module docstring) -- so "skip nulls" for this verb
can only mean "skip grid cells the frame never materialised a row for."
`expected_cell_count` is the cartesian product of each `group_by` column's
distinct values across the (unit-resolved) input rows. `present_cell_count`
is the number of group keys that appear. The difference is
`skipped_cell_count`. This is exactly `sparse_coverage_frame`'s shape: some
`(recipient, year)` cells are missing rows. With
`allow_sparse_breakdowns` the floor reads a grid without the
`stat_var_<axis>` columns in `group_by` (`engine.common.grid_columns`,
`AggregateResult.floor_grid`): a cell of the other columns is present when
any of its breakdown cells is. The published counts still describe the
groups the result has.

The reduction runs after `dfo_analysis_engine.kernel.common.narrow_and_resolve`.
On the pinned path, narrowing to `pinned_unit`'s rows already excludes
a row leaving `unit` unbound for free (`None` never matches a real pinned
unit). On the unpinned path, `narrow_and_resolve` resolves once first to
learn whether this slice has a real unit at all; only if it does, it drops
rows leaving `unit` unbound and resolves a second time over what remains.
A frame where no row declares any unit at all is left alone either way:
there is no declared unit for "unitless" to mean anything relative to, and
every such row is already part of one consistent, dimensionless whole.
Either path's exclusion, when it drops anything, is reported as a
warning -- unit safety is load-bearing, so it is checked first, not folded
into the reduction loop.

`leave_out` takes named members out of a sum once all of that is settled for the
whole (`dfo_analysis_engine.verbs.leave_out`). The coverage grid is read before they
go, so a group they alone filled is no gap: it has no row in the result and is named
in `AggregateResult.leaving_out`. A member named on a `group_by` column is a group the
result was asked to do without, so the grid counts none of its cells and nothing names it
as empty.

Every function here raises a typed exception on refusal rather than
returning one. `dfo_analysis_engine.run.engine_refusals.refusal_for_engine_error` maps
them to a `Refusal` once, at the top.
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

# The closed aggregation vocabulary. `AggregateOpSpec.aggregation` is
# a plain `str`, not a pydantic `Literal`, precisely so a value outside this
# tuple reaches `UnsupportedAggregationError`, the tool's
# `operation_uncovered` refusal, rather than a generic schema error.
AGGREGATIONS: tuple[str, ...] = ("sum", "mean", "max", "min")

# Never a valid `group_by` dimension. `value` is what's being reduced.
# `status` is reserved and always `None` at this grammar version (grouping
# by it would always yield exactly one, uninformative group); `unit` and the
# facet axes are resolved to a single value (or refused) before this engine
# ever groups anything, so grouping by them too would be redundant at best
# -- and, since a `unit` cell can be `None` or include a `grammar.UnitRequest`
# rather than a plain string, allowing it here would break the "every
# group_by column is string-valued" guarantee the rest of this function
# relies on (stat_var, time_period, and every role column are always plain,
# non-null strings by construction -- see `Frame.build`'s normalisation).
# `reporting_organisation` names the member that reported a row, an attribute
# outside the grain, so it keys no group either: a group's row shows the
# member its rows share, null where they differ (`columnar.group_cells`).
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
    """A sum was asked over values in `unit`, a composed unit. Two numbers
    of the form "X per Y" added together are not a figure per Y, so no verb
    writes their total under that unit. `aggregate` and `rank` raise it for
    the `sum` aggregation and `sum_of` for either side, where `side` is
    `left` or `right`; a mean, max or min over a composed unit computes.
    `two_sided.sum_side` raises it for a `numerator` or `denominator` side
    whose (key, period) cell has more than one row.
    """

    def __init__(self, unit: ComposedUnit, *, side: str | None = None) -> None:
        self.unit = unit
        self.side = side
        super().__init__(f"a sum over the composed unit {unit!r}")


def refuse_sum_over_composed_unit(aggregation: str | None, unit: UnitCell | None) -> None:
    """Raise `ComposedUnitSumError` when `aggregation` is `sum` and `unit`,
    the one unit the reduced rows resolved to, is composed."""
    if aggregation == "sum" and isinstance(unit, ComposedUnit):
        raise ComposedUnitSumError(unit)


class UnknownGroupByColumnError(Exception):
    """One or more `group_by` entries name a column this frame has no grain
    for -- absent from `frame.columns`, or one of the disallowed reduction/
    reserved columns (`value`, `status`)."""

    def __init__(self, columns: Sequence[str], *, available: Sequence[str]) -> None:
        self.columns = tuple(columns)
        self.available = tuple(available)
        super().__init__(f"group_by names unknown/disallowed column(s): {self.columns!r}")


class UntypedCodeGroupError(Exception):
    """A key column of a keyed verb, named by its `parameter`, is an ISO code column of a role
    the frame has (`<role>_iso2` or `<role>_iso3`) whose `untyped` cells, the places with no
    code, belong to more than one place, so the key would merge places the column cannot tell
    apart."""

    def __init__(self, column: str, *, parameter: str, role: str, places: Sequence[str]) -> None:
        self.column = column
        self.parameter = parameter
        self.role = role
        self.places = tuple(places)
        super().__init__(
            f"{parameter} column {column!r} reads {UNTYPED!r} for {len(self.places)} places"
        )


type KeyedColumn = tuple[str, str]
"""A column a verb keys an input on, and the parameter naming it."""


def _untyped(table: pa.Table, column: str) -> pa.Table:
    """The rows of `table` whose `column` reads `untyped`."""
    return table.filter(
        pc.equal(table.column(column).cast(pa.string()), pa.scalar(UNTYPED, pa.string()))
    )


def refuse_untyped_code_groups(frame: Frame, keys: Mapping[str, str], *, table: pa.Table) -> None:
    """Raise `UntypedCodeGroupError` for the first of `keys`, the columns a verb keys `frame`
    on, each mapped to the parameter naming it, that is an ISO code column for a role `frame`
    has and whose `untyped` cells in `table` name more than one place of that role. `table`
    is the rows of `frame` the verb keeps once it has narrowed them, so places whose rows it
    leaves out merge nothing. Keyed with the role column too, the places stay apart, so such
    keys pass. A key `table` lacks is the verb's check to refuse. Every keyed verb runs
    this on each input it keys: `aggregate`'s `group_by` and `rank`'s `rank_by` and
    `partition_by` (`calls.refuse_untyped_keys`), `growth`'s `entity_by` over its window's rows
    (`engine.growth.run_growth`), and the keys of every two-input verb on each input, the
    numerator's alone for a pooled denominator."""
    for column, parameter in keys.items():
        role = iso_role(column, frame.columns)
        if role is None or role in keys or column not in table.column_names:
            continue
        places = distinct(_untyped(table, column), role)
        if len(places) > 1:
            raise UntypedCodeGroupError(column, parameter=parameter, role=role, places=places)


class UntypedCodeMatchError(Exception):
    """A key of a two-input verb, named by its `parameter`, pairs an ISO code column of a role
    (`<role>_iso2` or `<role>_iso3`) with a column of the other input, and some key tuple both
    inputs share in one period reads `untyped` there, the code of a place with none. The key pairs no
    place-identifier column of the two, so the match cannot tell which places it equates, and
    `places` are the places in the matched tuples on either side, sorted."""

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
    """The distinct key tuples over `columns` of `table`'s rows reading `untyped` at
    `position`, as string columns `key_<i>`, each beside its row's `role` value as `place`."""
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
    """Raise `UntypedCodeMatchError` for the first of `pairs`, a two-input verb's key
    position by position as the left input's column beside the right input's, at which an ISO
    code column of either side reads `untyped` in a key tuple present in both inputs. `left_table`
    and `right_table` are the rows of `left` and `right` the verb matches once it has narrowed
    them, and a key tuple is the `pairs` columns with `time_period`, which every two-input verb
    matches beside its key. A match there equates places with no code, so it stands only when
    the key pairs the left ISO column's role with the right one's at another position: the
    tuples then also match on the place identifier. A column a table lacks is the verb's
    check to refuse. Each side's tuples are deduplicated and kept by a semi-join on the other
    side's, so the check has at most one row per distinct tuple, however many rows match.
    `join`, the paired `compare` and `sum_of`, and `share_of` and `quotient_of` over a keyed
    denominator run this before they match, once each input's kept rows pass
    `refuse_untyped_code_groups`."""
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
    """The input frame has no rows, or includes more than one distinct
    `stat_var` with no way to tell them apart in the result.

    `distinct_stat_vars` is empty for the "no rows at all" case.
    """

    def __init__(self, *, reason: str, distinct_stat_vars: Sequence[str] = ()) -> None:
        self.reason = reason
        self.distinct_stat_vars = tuple(distinct_stat_vars)
        super().__init__(reason)


class NonFiniteAggregateResultError(Exception):
    """A group's reduction produced a non-finite (`inf`/`nan`) result."""

    def __init__(self, *, group_key: dict[str, str], aggregation: str) -> None:
        self.group_key = dict(group_key)
        self.aggregation = aggregation
        super().__init__(f"non-finite {aggregation} for group {group_key!r}")


def reduce[Period: (str, int)](
    values: Sequence[float], periods: Sequence[Period], *, aggregation: str, zeros: int = 0
) -> tuple[float, Period | None]:
    """The reduction `run_aggregate` and `run_rank` both apply: `sum`
    (`sums.summed_total`), `mean` (that same sum divided by the member count and the `zeros`, how
    many members without a row count as zero), or the
    `max`/`min` member's value, each value paired by position with
    `periods`. A `min` of members above zero is `0.0` with `zeros`, and
    its period is `None`, since no row supplied it. Returns the reduced value paired with a period. For
    `max`/`min` that period is the member that supplied the value, the
    earliest period among any tie, so the result is unchanged under any row order.
    For `sum` and `mean` the period is `None`, since no single member
    supplies the answer.

    `periods` contains either the periods themselves or their `GroupMembers`
    codes, which order as the periods do. `values` and `periods` are the
    same length and never empty. Both
    callers build them from one group's member rows. A sum whose exact
    value exceeds the finite double range is `inf` or `-inf`, a `max` or `min`
    over a NaN member is NaN, and the caller converts any non-finite result to
    its typed refusal with its group or entity context.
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
    """One realised group's computed result, identified by its
    `group_by`-keyed identity rather than by position in `AggregateResult.frame`.
    Frame construction sorts rows by the frame grammar's total ordering, so
    a caller matching a summary back to a group by list position would be
    matching against an order this module never chose.

    `value_period` names the period of the member row that supplied `value`
    under `max` and `min`. It is `None` under `sum` and `mean`, where no
    single member supplies the answer.
    """

    group_key: tuple[tuple[str, str], ...]
    value: float
    row_count: int
    time_period_min: str
    time_period_max: str
    value_period: str | None = None


@dataclass(frozen=True, kw_only=True)
class AggregateResult:
    """Everything `dfo_analysis_engine.run.checked_calls.call_verb` needs to mint identity, write the store,
    and render the digest -- the frame is here for the store write and replay.
    the digest itself renders from `group_summaries`, never `frame.rows`.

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
    """The cells of the grid of `columns`: the product of their distinct counts in `table`. The
    class and type of one party or place (`ATTRIBUTE_WORDS`) count together, as the pairs that
    `table` has, and beside the party or place itself they add no cell."""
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
    """What `checked_aggregate_input` leaves for `run_aggregate` to reduce.

    `frame` is the input less the party totals `split_party_totals` left out,
    `pooled` the roles the call pools (`pooled_roles`), `stat_vars` the distinct
    statistical variables of `frame`, and `table`, `resolved` and `exclusions` what
    `narrow_and_resolve` gave over `frame`, with the party exclusions first.
    `leaving_out` is what `leave_out` then took out of `table`, None without one, and
    `whole` the rows before it did, which the coverage grid reads. Neither `whole` nor `frame`
    has the rows of a member named on a `group_by` column.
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
        """What a sum by `group_by` reads of the input."""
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
    """Every refusal `run_aggregate` makes before it reduces a group, in the
    order it makes them, and the rows it reduces. `run_aggregate` calls this
    first, and `calls.checked_call` calls it, for `calls.call_verb` and
    `calls.move_facts` alike. Raises the exceptions `run_aggregate` documents for
    the aggregation, `group_by`, `StatVar`, place-level, party-kind, unit, facet,
    composed-unit and `leave_out` checks.
    """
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

    # `exclude_unitless=True` excludes a row leaving `unit` unbound from the
    # arithmetic on both the pinned and the unpinned path alike. The pinned
    # path already gets this for free (`None` never matches a real
    # `pinned_unit`), so the unpinned path opts in explicitly to agree with
    # it, rather than silently summing an unbound row in. Either path warns
    # when this drops a row.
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
    """The groups `aggregate_grid` finds in a checked input, and their coverage grid.

    `groups` groups the checked rows by the `group_by` columns, each once.
    `expected_cell_count`, `present_cell_count`, `skipped_cell_count` and
    `realised_coverage_fraction` are the grid `AggregateResult` reports, and `floor_grid`
    the one the floor reads under `allow_sparse_breakdowns`, `None` when it reads that one.
    Where `leave_out` took rows, `groups` groups those that stay, the grid counts every row
    the whole reads, and `groups_left_empty` are the keys of the groups that lost every row,
    sorted.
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
    """The groups of `checked` by `group_by` and their coverage grid: what `run_aggregate`
    reads after its checks and before it reduces a group. Raises nothing."""
    group_by = tuple(group_by)
    table = checked.table
    # Every `group_by` column left after `_DISALLOWED_GROUP_BY_COLUMNS` is
    # stat_var, time_period, or a role, always a plain, non-null string by
    # the frame grammar's normalisation. A column named twice groups
    # once.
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

    # `expected_cell_count`'s cartesian product is computed over the rows
    # before `exclude_unitless` drops any, and `table` above has already had
    # them removed. A row `exclude_unitless` excludes still names a real
    # group_by cell this grid expected to see. If excluding it empties that
    # cell's only row, the cell counts as skipped and stays in the grid's
    # denominator (coverage accounting is this module's honesty mechanism,
    # see the module docstring). The grid reads
    # `table_before_unitless_exclusion` because on the pinned path
    # `pinned_unit`'s comparison drops an unbound row before
    # `exclude_unitless` runs, so a second unpinned `narrow_and_resolve`
    # would miss that undercount.
    pre_exclusion_table = table_before_unitless_exclusion(checked.frame, pinned_unit=pinned_unit)
    expected_cell_count = _grid_size(pre_exclusion_table, group_by)
    present_cell_count = whole.count
    # With `allow_sparse_breakdowns` the floor reads the grid without the
    # breakdown columns, and the counts above still describe the input groups.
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
    """Each group's key as `(column, value)` pairs in `columns` order, one pair built per
    distinct value of a column, a null among them, and shared by the groups with that value."""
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
    """The groups in order of their keys, as `sorted` orders the `group_keys` tuples. Arrow
    sorts string columns by UTF-8 bytes, which order as Python orders the code points, so
    the sort runs in Arrow unless a key column is not a string column or has a null."""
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
    """Each group of `grid`, the groups `aggregate_grid` found in `checked`, reduced with
    `aggregation`, counting `overlapping_reporters` as `run_aggregate` does. A `mean` or `min` over
    years counts the years of `missing` that a line of a group has no row in, and a `sum` covers
    them. Raises `NonFiniteAggregateResultError` as `run_aggregate` documents."""
    group_by = tuple(group_by)
    frame, pooled, table = checked.frame, checked.pooled, checked.table
    resolved, exclusions = checked.resolved, checked.exclusions
    distinct_stat_vars = checked.stat_vars
    # Only a sum's digest reports the parties it pooled.
    summed_parties = pooled_parties(table, pooled) if aggregation == "sum" else ()

    key_columns = tuple(dict.fromkeys(group_by))
    groups = grid.groups
    members = group_members(table, groups)
    periods, values, codes = members.periods, members.values, members.period_codes
    group_keys = _group_keys(groups.keys, key_columns, count=groups.count)

    missing = missing or MissingYears()
    covered = sorted({*periods, *missing.added})
    zeros_of = missing.by_key(key_columns)

    # Under sum or mean with `time_period` outside `group_by`, every output
    # row includes the one label covering every period the call collapsed,
    # across all groups. A single-span input keeps its span and a
    # one-period input keeps its point. Under max or min a row includes the
    # period its value came from. A grouped `time_period` is overwritten by
    # the group's key below.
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
            # One finite member reduces to itself, as `reduce` reduces it. Its sum is
            # `summed_total([value])`, Python's `sum` from `0`, which is `0.0 + value`: the
            # same double, `-0.0` turning to `0.0`. A member that is not finite goes through
            # `reduce`, so it meets the same refusals.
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
    # A grouped stat_var, time_period or role is the group's key.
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
    """Group `frame`'s rows by `group_by` and reduce each group's `value` with
    `aggregation`. See the module docstring for the coverage and unit/facet
    resolution rules. `overlapping_reporters` names the member provenances whose
    accounts overlap, which `AggregateResult.reporters_summed` counts. `memberships` is
    `split_party_totals`'s `members`. `leave_out` names members a sum leaves out, and
    `covers` what each covers. See each
    raised exception's docstring for its refusal condition. Never raises a
    bare exception type. Every refusal condition below has its named class.

    The three stages are `checked_aggregate_input`, `aggregate_grid` and
    `reduce_aggregate`.
    """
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
