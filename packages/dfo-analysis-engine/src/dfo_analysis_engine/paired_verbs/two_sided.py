"""What every numerator-over-denominator verb does before and after its
pairing rules: sum one side per (key, period), map `denominator_by` onto the
denominator's columns, split the numerator keys with a denominator
group from those with none and record the latter, match each paired key's
periods with its group's and record the periods left out, and divide one
matched cell. A side's sums and the pairing are stored column by column
(`Cells`, `CellCodes`, `PeriodPairing`), so a side of a million cells has no Python
object per cell.

Which units, facets and keys may pair across the two sides is each verb's
rule and stays in its engine module
(`dfo_analysis_engine.paired_verbs.share_of`, `dfo_analysis_engine.paired_verbs.quotient_of`). The
exceptions here have no verb's name, so each verb surfaces them as its
refusal.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, Self, cast

import pyarrow as pa
from dfo_frame_grammar import Frame, array_kernel, scalar_kernel, unit_codes
from dfo_frame_grammar.grammar import (
    REPORTING_ORGANISATION_COLUMN,
    TIME_PERIOD_COLUMN,
    VALUE_COLUMN,
    ComposedUnit,
    UnitCell,
)

from dfo_analysis_engine.kernel.columnar import (
    GroupCells,
    GroupCodes,
    Groups,
    code_counts,
    code_sums,
    distinct,
    group_cells,
    group_codes,
    positions,
)
from dfo_analysis_engine.kernel.common import (
    DATA_GAP_REASONS,
    ExclusionReason,
    Exclusions,
    FacetSelection,
    KeyPairs,
    PooledParties,
    Units,
    combine_exclusions,
    entity_roles,
    narrow_and_resolve,
    pooled_parties,
    record_counted_exclusion,
    require_one_place_level,
    require_single_stat_var,
    role_columns,
    series_rows,
    split_party_totals,
    validate_entity_columns,
    with_gaps,
)
from dfo_analysis_engine.kernel.memberships import Memberships, parties_of
from dfo_analysis_engine.kernel.row_codes import row_codes
from dfo_analysis_engine.verbs.aggregate import (
    ComposedUnitSumError,
    refuse_untyped_code_groups,
    refuse_untyped_code_matches,
)
from dfo_analysis_engine.verbs.side_read import SideRead, described
from dfo_analysis_engine.vocabulary.place_type import PARTY_ROLES, PLACE_ROLE, told_apart_by
from dfo_analysis_engine.vocabulary.sums import summed_total

type Side = Literal["numerator", "denominator"]
# One key's `by` values, in `numerator_by`'s order; `()` for an un-keyed
# call or a pooled denominator.
type Key = tuple[str, ...]
# One key and the sorted periods present on only one side.
type KeyPeriods = tuple[KeyPairs, tuple[str, ...]]

# The number of keys per side that the refusal for a call with no paired key samples.
KEY_SAMPLE_CAP = 20


class NonFiniteCellError(Exception):
    """A period's denominator summed to exactly zero (`reason="zero
    denominator"`), or a side's sum or the ratio overflowed
    (`reason="overflow"`)."""

    def __init__(self, *, time_period: str, reason: str) -> None:
        self.time_period = time_period
        self.reason = reason
        super().__init__(f"non-finite result for period {time_period!r}: {reason}")


class DenominatorByPartialError(Exception):
    """`denominator_by` is non-empty but does not cover every `numerator_by`
    column -- a partial mapping has no defined pairing for the column(s) it
    leaves out. `column` is the first `numerator_by` column with no
    `denominator_by` entry (sorted, for a deterministic message);
    `denominator_by_keys` are the keys `denominator_by` does include.
    """

    def __init__(
        self, *, column: str, numerator_by: Sequence[str], denominator_by_keys: Sequence[str]
    ) -> None:
        self.column = column
        self.numerator_by = tuple(numerator_by)
        self.denominator_by_keys = tuple(denominator_by_keys)
        super().__init__(
            f"denominator_by does not cover numerator_by column {column!r}; "
            f"denominator_by names: {self.denominator_by_keys!r}"
        )


@dataclass(frozen=True, kw_only=True)
class CellCodes:
    """One side's (key, period) cells as codes, a column per field, so a
    million cells have no Python object each.

    `keys` lists each key once, by its `by` values, and `periods` each
    period a cell has once, sorted. Cell `i` is key `keys[key[i]]` in
    period `periods[period[i]]`. `key` and `period` are `int64` codes. A
    cell appears once, and a key's cells appear in the order its periods
    were first read. `keys` may have a key with no cell, which a verb reads
    as a key with no period. `pair_periods` reads only these codes, so a
    verb with its values elsewhere pairs through `CellCodes` alone.
    """

    keys: tuple[Key, ...]
    periods: tuple[str, ...]
    key: pa.Array
    period: pa.Array

    def __len__(self) -> int:
        return len(self.key)

    @staticmethod
    def from_mapping(by_key: Mapping[Key, Collection[str]]) -> CellCodes:
        """The cells of `by_key`, each key's periods, in its order."""
        periods = sorted({period for series in by_key.values() for period in series})
        period_codes = {period: code for code, period in enumerate(periods)}
        return CellCodes(
            keys=tuple(by_key),
            periods=tuple(periods),
            key=pa.array(
                [code for code, series in enumerate(by_key.values()) for _ in series],
                type=pa.int64(),
            ),
            period=pa.array(
                [period_codes[period] for series in by_key.values() for period in series],
                type=pa.int64(),
            ),
        )

    def with_key(self, key: Key) -> Self:
        """These cells, with `key` among `keys` if it is not already."""
        return self if key in self.keys else replace(self, keys=(*self.keys, key))

    def codes(self, keys: Iterable[Key]) -> list[int]:
        """The code of each key in `keys`, in order."""
        codes = {key: code for code, key in enumerate(self.keys)}
        return [code for key in keys if (code := codes.get(key)) is not None]

    def pairs(self, cells: pa.Array) -> list[tuple[Key, str]]:
        """The (key, period) of each of `cells`, cell positions, in order."""
        keys = cast("list[int]", self.key.take(cells).to_pylist())
        periods = cast("list[int]", self.period.take(cells).to_pylist())
        return [
            (self.keys[key], self.periods[period])
            for key, period in zip(keys, periods, strict=True)
        ]


@dataclass(frozen=True, kw_only=True)
class Cells(CellCodes):
    """One side's (key, period) cells and their sums: `CellCodes` and
    `value`, cell `i`'s sum as `float64`."""

    value: pa.Array

    def series(self) -> dict[Key, dict[str, float]]:
        """Each key's `{period: value}` mapping, a key with no cell absent."""
        series: dict[Key, dict[str, float]] = {}
        for (key, period), value in zip(
            self.pairs(positions(len(self))), self.value.to_pylist(), strict=True
        ):
            series.setdefault(key, {})[period] = cast("float", value)
        return series


@dataclass(frozen=True, kw_only=True)
class SideSums:
    """One side's summed values and what its slice resolved to.

    `cells` has one sum per (key, period) the side's rows have, keyed by
    `by`'s key tuple. A key with no rows has no entry in `cells.keys`.
    the caller decides what such a key means for its side. `rows` has how many rows each cell's sum read, and
    `entities` how many entities those rows have: distinct value
    combinations across the entity roles (`engine.common.entity_roles`)
    outside `by`. Both are `int64`, a value per cell. `stat_var` is the
    whole frame's sole `stat_var`. `table` is the side's narrowed rows,
    `row_cells` the cell (`int64`) each row of `table` sums into, and
    `pooled_roles` the flow party roles outside `entity` and `by`, which
    `pooled_over` reads. `totals_left_out` are the rows of the group totals the side leaves
    out of each role it pools.
    """

    stat_var: str
    cells: Cells
    rows: pa.Array
    entities: pa.Array
    unit: UnitCell | None
    facet_selections: tuple[FacetSelection, ...]
    warnings: tuple[str, ...]
    exclusions: Exclusions
    table: pa.Table
    row_cells: pa.Array
    pooled_roles: tuple[str, ...]
    totals_left_out: Mapping[str, pa.Table]

    def pooled_over(self, cells: pa.Array) -> tuple[PooledParties, ...]:
        """What the sums of `cells`, the cell positions a result divides,
        pooled in each of `pooled_roles` (`engine.common.PooledParties`). A cell the
        verb leaves out, such as a period the other side lacks, adds nothing."""
        chosen = array_kernel("is_in", self.row_cells, value_set=cells)
        return pooled_parties(self.table.filter(chosen), self.pooled_roles)

    def read(
        self, cells: pa.Array, *, frame: Frame, slot: str, names: Mapping[str, str]
    ) -> SideRead:
        """What the result read of this side of `frame`: the rows its sums of `cells`, the cell
        positions a result divides, added, which leaves out a cell the verb leaves out."""
        chosen = array_kernel("is_in", self.row_cells, value_set=cells)
        rows = described(frame, self.table)
        every = scalar_kernel("all", chosen, min_count=0).as_py()
        return SideRead(
            slot=slot,
            rows=rows if every else rows.filter(chosen),
            names=names,
        )

    def members(self, cells: pa.Array, *, overlapping: frozenset[str]) -> GroupCells | None:
        """The reporter cell of each of `cells`, the cell positions a result divides, read
        off the rows its sum reads, with how many of `overlapping` its sum adds together where
        it adds two or more rows (`columnar.group_cells`). None when the side's rows include no
        `reporting_organisation` column."""
        if REPORTING_ORGANISATION_COLUMN not in self.table.column_names:
            return None
        # `table`'s rows in cell order, each cell's rows ascending, since the sort is stable.
        ordered = array_kernel("sort_indices", self.row_cells)
        ends = array_kernel("cumulative_sum", self.rows)
        starts = array_kernel("subtract", ends, self.rows).take(cells)
        sizes = self.rows.take(cells)
        offsets = array_kernel("cumulative_sum", sizes)
        count = cast("int", offsets[-1].as_py()) if len(offsets) else 0
        # Output row `i` belongs to chosen cell `owner[i]`, at `i - (offsets[owner] - size)`
        # among its rows.
        owner = (
            array_kernel(
                "run_end_decode",
                pa.RunEndEncodedArray.from_arrays(
                    cast("pa.Int64Array", offsets), positions(len(cells))
                ),
            )
            if count
            else pa.array([], type=pa.int64())
        )
        within = array_kernel(
            "subtract",
            positions(count),
            array_kernel("subtract", offsets, sizes).take(owner),
        )
        return group_cells(
            self.table,
            Groups(
                keys=pa.table({}),
                indices=ordered.take(array_kernel("add", starts.take(owner), within)),
                offsets=(0, *cast("list[int]", offsets.to_pylist())),
            ),
            overlapping=overlapping,
            adds=True,
        )


type SummedRows = Callable[[Side, pa.Table, tuple[str, ...]], None]
"""Told the rows one side sums and the columns it sums them by."""


def sum_side(
    frame: Frame,
    *,
    side: Literal["numerator", "denominator"],
    entity: Mapping[str, str],
    by: Sequence[str],
    pinned_unit: UnitCell | None,
    numerator_by: Sequence[str] = (),
    memberships: Memberships | None = None,
    summed: SummedRows | None = None,
    whole_lacks: Mapping[str, pa.Table] | None = None,
) -> SideSums:
    """Narrow `frame` to `entity`'s rows, resolve unit/facets over
    exactly that slice, then sum (`sums.summed_total`) every remaining row sharing
    both `by`'s key values and a `time_period` -- one summed value per
    (key, period), never a per-row value, so more than one matching row in
    one cell is a deliberate total, not an ambiguity. `by=()` computes one
    key, the empty tuple, covering every remaining row. Refuses
    (`ComposedUnitSumError`, naming `side`) when the slice resolves to a
    composed unit and some cell has more than one row: numbers per head
    have no total, and a cell of one row adds nothing. Refuses
    (`UnknownEntityColumnError`) if `entity` or `by` names a column this
    frame has no grain for, and (`PlaceLevelsMixedError`) if `frame`'s
    places do not share any level, whether this side sums across them or keys by them,
    as the harness's `planner.shapes` refuses either side of a share over such a frame.
    Given `memberships`, a side keys by places of any level, and a numerator sums them, what its
    sums count twice being found by `dfo_analysis_engine.run.amounts`. A denominator refuses to
    sum them, since every ratio over it would divide by the same amounts several times.
    A flow party that totals other parties is left out of the side, whether
    the side sums across its role or keys by it, unless `entity` binds that
    role (`split_party_totals`). A whole total beside members of other
    classes stays, summed across or its key. A whole total that may contain
    a member is left out of a role in `by` or `numerator_by` and refused on
    any other. A denominator passes its numerator's `numerator_by`, so a role
    the numerator keys by keeps the same rows on both sides even where the
    denominator sums across it.
    Given `memberships`, a numerator keyed by a role that its denominator pools leaves out each
    figure of a total of which the denominator lacks a row (`whole_lacks`, its
    `SideSums.totals_left_out`), since that figure is no part of the whole.

    Cells are summed a column at a time (`_cell_sums`), and a sum that
    overflows refuses (`NonFiniteCellError`) for the first such cell, keys
    taken in order of their first row and each key's periods in order of
    theirs.
    """
    stat_var = require_single_stat_var(frame)
    validate_entity_columns(frame, (*entity, *by))
    if memberships is None:
        require_one_place_level(frame, role_columns(frame))
    elif side == "denominator":
        pooled = [column for column in role_columns(frame) if column not in (*entity, *by)]
        require_one_place_level(frame, pooled)
    frame, party_exclusions, left_out = split_party_totals(
        frame,
        (column for column in role_columns(frame) if column not in entity),
        # The rule `memberships` selects counts the same parties of a cell whether a side keys by
        # the role or sums it, so a denominator's sum over a numerator's key is checked as a sum.
        keyed=by if memberships is not None else (*by, *numerator_by),
        told_apart=told_apart_by((*by, *numerator_by), roles=role_columns(frame)),
        side=side,
        members=parties_of(memberships),
    )
    # `exclude_unitless=True`: a row leaving `unit` unbound is excluded from
    # this side's sum, consistent with the policy `aggregate` applies.
    table, resolved, exclusions = narrow_and_resolve(
        frame, entity=entity, pinned_unit=pinned_unit, exclude_unitless=True, side=side
    )
    pooled_roles = tuple(column for column in role_columns(frame) if column not in (*entity, *by))
    left_out = {
        role: _of_slice(left_out[role], entity, resolved.unit)
        for role in pooled_roles
        if role in left_out
    }
    party_exclusions = with_gaps(party_exclusions, left_out, table, members=parties_of(memberships))
    for role, rows in (whole_lacks or {}).items():
        if role in by:
            table, party_exclusions = _without_figures(
                table, rows, role=role, by=by, side=side, exclusions=party_exclusions
            )
    exclusions = combine_exclusions(party_exclusions, exclusions)
    if summed is not None:
        summed(side, table, (*by, TIME_PERIOD_COLUMN))

    # Groups come in order of their first row, so keys are numbered in order
    # of their first row and each key's periods follow in order of theirs.
    groups = group_codes(table, (*by, TIME_PERIOD_COLUMN))
    rows = groups.sizes()
    if (
        isinstance(resolved.unit, ComposedUnit)
        and groups.count
        and cast("int", scalar_kernel("max", rows).as_py()) > 1
    ):
        raise ComposedUnitSumError(resolved.unit, side=side)
    cells = _cells(groups, by=by, values=_cell_sums(table, groups, rows))
    _refuse_overflow(cells)
    return SideSums(
        stat_var=stat_var,
        cells=cells,
        rows=rows,
        entities=_cell_entities(table, groups, entity_columns=entity_roles(frame)),
        unit=resolved.unit,
        facet_selections=resolved.facet_selections,
        warnings=tuple(resolved.warnings),
        exclusions=exclusions,
        table=table,
        row_cells=groups.codes,
        pooled_roles=pooled_roles,
        totals_left_out=left_out,
    )


def sum_sides(
    numerator: Callable[[Mapping[str, pa.Table]], SideSums],
    denominator: Callable[[], SideSums],
    *,
    pooled: bool,
) -> tuple[SideSums, SideSums]:
    """Both sides, the `numerator` given the group totals that a `pooled` denominator left out."""
    if not pooled:
        return numerator({}), denominator()
    whole = denominator()
    return numerator(whole.totals_left_out), whole


def _of_slice(rows: pa.Table, entity: Mapping[str, str], unit: UnitCell | None) -> pa.Table:
    """Those of `rows` of one `entity` and `unit`."""
    for column, value in entity.items():
        rows = rows.filter(array_kernel("equal", rows.column(column).combine_chunks(), value))
    return rows.filter(Units.of(rows).mask(unit)) if rows.num_rows else rows


def rows_of_totals(table: pa.Table, left_out: pa.Table, *, role: str) -> pa.Array:
    """Whether each row of `table` is of a total of `role`, a period and the other places and parties
    that a row of `left_out` is of."""
    columns = [
        name
        for name in (role, TIME_PERIOD_COLUMN, *sorted({*PARTY_ROLES, PLACE_ROLE} - {role}))
        if name in table.column_names and name in left_out.column_names
    ]
    mine, theirs = row_codes(
        [(table.column(name), left_out.column(name)) for name in columns],
        counts=(table.num_rows, left_out.num_rows),
    )
    return array_kernel("is_in", mine, value_set=theirs)


def _without_figures(
    table: pa.Table,
    lacking: pa.Table,
    *,
    role: str,
    by: Sequence[str],
    side: Side,
    exclusions: Exclusions,
) -> tuple[pa.Table, Exclusions]:
    """`table` less each figure, its rows of one period and the values `by`, that a row of
    `lacking` is of, and `exclusions` with those totals of `role` as one record."""
    columns = [name for name in (*by, TIME_PERIOD_COLUMN) if name in lacking.column_names]
    mine, theirs = row_codes(
        [(table.column(name), lacking.column(name)) for name in columns],
        counts=(table.num_rows, lacking.num_rows),
    )
    gone = array_kernel("is_in", mine, value_set=theirs)
    dropped = table.filter(gone)
    parties = distinct(dropped, role)
    exclusions = record_counted_exclusion(
        exclusions,
        reason="party_total",
        row_count=dropped.num_rows,
        entities={role: parties},
        parties=tuple(parties),
        side=side,
    )
    return table.filter(array_kernel("invert", gone)), exclusions


def _cell_sums(table: pa.Table, groups: GroupCodes, rows: pa.Array) -> pa.Array:
    """Each group's total (`sums.summed_total`), `float64`. A group of one or two
    rows is summed a column at a time as Python's `sum` from `0` adds them,
    each addition correctly rounded. A group of three or more is read into
    Python and summed by `summed_total`, which no column kernel matches."""
    if not groups.count:
        return pa.array([], type=pa.float64())
    values = table.column(VALUE_COLUMN).combine_chunks()
    starts = array_kernel("subtract", groups.ends, rows)
    one_row = array_kernel("add", pa.scalar(0.0), values.take(groups.indices.take(starts)))
    second = array_kernel(
        "if_else",
        array_kernel("greater", rows, 1),
        array_kernel("add", starts, 1),
        starts,
    )
    sums = array_kernel(
        "if_else",
        array_kernel("equal", rows, 1),
        one_row,
        array_kernel("add", one_row, values.take(groups.indices.take(second))),
    )
    many = array_kernel("greater_equal", rows, 3)
    if not scalar_kernel("any", many).as_py():
        return sums
    # The rows of every group of three or more, in group order, then each
    # group's run of them.
    held = groups.indices.filter(many.take(groups.codes.take(groups.indices)))
    addends = cast("list[float]", values.take(held).to_pylist())
    totals: list[float] = []
    start = 0
    for count in cast("list[int]", rows.filter(many).to_pylist()):
        totals.append(summed_total(addends[start : start + count]))
        start += count
    del addends
    return array_kernel("replace_with_mask", sums, many, pa.array(totals, type=pa.float64()))


def _cells(groups: GroupCodes, *, by: Sequence[str], values: pa.Array) -> Cells:
    """The `Cells` of `groups`, a side's rows grouped by `by` and period,
    summed to `values`. Keys are numbered in order of their first group, so
    in order of their first row."""
    if by:
        codes = unit_codes(
            pa.StructArray.from_arrays(
                [groups.keys.column(column).combine_chunks() for column in by],
                names=list(by),
            )
        )
        firsts = groups.keys.select(list(by)).take(codes.first_rows)
        keys = tuple(
            zip(
                *(cast("list[str]", firsts.column(column).to_pylist()) for column in by),
                strict=True,
            )
        )
        key = array_kernel("cast", codes.codes, pa.int64())
    else:
        keys = ((),) if groups.count else ()
        key = pa.repeat(pa.scalar(0, type=pa.int64()), groups.count)
    periods = distinct(groups.keys, TIME_PERIOD_COLUMN)
    period = array_kernel(
        "index_in",
        groups.keys.column(TIME_PERIOD_COLUMN).combine_chunks(),
        value_set=pa.array(periods, type=pa.string()),
    )
    return Cells(
        keys=keys,
        periods=tuple(periods),
        key=key,
        period=array_kernel("cast", period, pa.int64()),
        value=values,
    )


def _refuse_overflow(cells: Cells) -> None:
    """Refuse (`NonFiniteCellError`) the first of `cells` whose sum is not
    finite, keys taken in order of their code and each key's cells in order.
    A sum whose exact value exceeds the finite double range is `inf` or
    `-inf` (`sums.summed_total`), refused as `aggregate.run_aggregate` and
    `rank.run_rank` refuse their overflowing results."""
    overflowing = array_kernel("invert", array_kernel("is_finite", cells.value))
    if not scalar_kernel("any", overflowing).as_py():
        return
    found = positions(len(cells)).filter(overflowing)
    keys = cast("list[int]", cells.key.take(found).to_pylist())
    first = cast("int", found[min(range(len(keys)), key=lambda at: (keys[at], at))].as_py())
    period = cast("int", cells.period[first].as_py())
    raise NonFiniteCellError(time_period=cells.periods[period], reason="overflow")


def _cell_entities(
    table: pa.Table, groups: GroupCodes, *, entity_columns: Sequence[str]
) -> pa.Array:
    """`int64`, the entity count for each of `groups`: the distinct
    value combinations across `entity_columns` among its rows, one when
    `entity_columns` names no column outside the groups' keys."""
    if set(entity_columns) <= set(groups.keys.column_names):
        return pa.repeat(pa.scalar(1, type=pa.int64()), groups.count)
    combinations = group_codes(
        table, tuple(dict.fromkeys((*groups.keys.column_names, *entity_columns)))
    )
    # Each combination lies in one group, the group of its first row, and
    # every group has one at least.
    return code_counts(groups.codes.take(combinations.firsts))


def refuse_untyped_key_matches(
    numerator_frame: Frame,
    denominator_frame: Frame,
    *,
    numerator: SideSums,
    denominator: SideSums,
    numerator_by: Sequence[str],
    denominator_columns: Sequence[str],
) -> None:
    """Refuse a side's key that merges places with no ISO code within the rows the side sums
    (`engine.aggregate.refuse_untyped_code_groups`), or a keyed denominator whose key matches
    such places across the two (`engine.aggregate.refuse_untyped_code_matches`), each
    `numerator_by` column beside its `denominator_columns` column. A pooled denominator is one
    total every numerator key divides by and keys nothing, so only the numerator's key is
    checked."""
    refuse_untyped_code_groups(
        numerator_frame, dict.fromkeys(numerator_by, "numerator_by"), table=numerator.table
    )
    if not denominator_columns:
        return
    refuse_untyped_code_groups(
        denominator_frame,
        dict.fromkeys(denominator_columns, "denominator_by"),
        table=denominator.table,
    )
    refuse_untyped_code_matches(
        numerator_frame,
        denominator_frame,
        [
            ((column, "numerator_by"), (other, "denominator_by"))
            for column, other in zip(numerator_by, denominator_columns, strict=True)
        ],
        left_table=numerator.table,
        right_table=denominator.table,
    )


def denominator_key_columns(
    *, numerator_by: Sequence[str], denominator_by: Mapping[str, str]
) -> tuple[str, ...]:
    """The denominator's column for each `numerator_by` column, in
    `numerator_by`'s order, so a numerator key tuple and its matching
    denominator key tuple include identical values. An empty `denominator_by`
    means a pooled denominator and maps to `()`. Refuses
    (`DenominatorByPartialError`) when a non-empty `denominator_by` leaves a
    `numerator_by` column out.
    """
    if not denominator_by:
        return ()
    missing = sorted(set(numerator_by) - set(denominator_by))
    if missing:
        raise DenominatorByPartialError(
            column=missing[0],
            numerator_by=numerator_by,
            denominator_by_keys=tuple(sorted(denominator_by)),
        )
    return tuple(denominator_by[column] for column in numerator_by)


def divide_cell(*, numerator_value: float, denominator_value: float, time_period: str) -> float:
    """The numerator divided by the denominator for a matched (key, period) pair.
    Refuses (`NonFiniteCellError`) on a denominator of exactly zero, before
    any division is attempted, and on a ratio that overflows.
    """
    if denominator_value == 0.0:
        raise NonFiniteCellError(time_period=time_period, reason="zero denominator")
    quotient = numerator_value / denominator_value
    if not math.isfinite(quotient):
        raise NonFiniteCellError(time_period=time_period, reason="overflow")
    # Signed zero is normalised at the engine boundary. This is an
    # engine-level invariant this toolkit states for every verb
    # (see `engine/growth.py`'s `growth_rate += 0.0`), applied
    # so a `-0.0` cannot persist into the stored output frame where
    # it might be re-chained to another verb.
    return quotient + 0.0


def split_keys(
    numerator_keys: Iterable[Key], denominator_keys: Iterable[Key], *, pooled: bool
) -> tuple[list[Key], list[Key]]:
    """`numerator_keys`, in the order given, split into the keys with a
    denominator group, one of `denominator_keys` (every key when `pooled`),
    and the keys with none, which a verb leaves out and records as
    `unmatched_key` (`record_unmatched_keys`). `denominator_keys` is read
    once into a set, so the split takes time linear in both sides' keys."""
    held = frozenset(denominator_keys)
    paired: list[Key] = []
    unmatched: list[Key] = []
    for key in numerator_keys:
        (paired if pooled or key in held else unmatched).append(key)
    return paired, unmatched


def totals_only_one_side_keeps(
    keys: Iterable[Key],
    by: Sequence[str],
    exclusions: Exclusions,
    columns: Sequence[str],
) -> tuple[str, ...]:
    """The group totals among the parties of `keys`, grouped by `by`, that the other side left
    out of the role of `columns` in the same place, by the `exclusions` of that side."""
    held = {pair for key in keys for pair in zip(columns, key, strict=True)}
    return tuple(sorted({party for _, party in _totals_left_out(exclusions) & held}))


def keys_of_totals_left_out(
    keys: Iterable[Key], by: Sequence[str], exclusions: Exclusions, columns: Sequence[str]
) -> tuple[KeyPairs, ...]:
    """The keys among `keys`, under `by`, that name a group total the other side left out of the
    role of `columns` in the same place (`exclusions`). None when that side is pooled, which has
    no `columns`."""
    left_out = _totals_left_out(exclusions)
    if not (left_out and columns):
        return ()
    return tuple(
        tuple(zip(by, key, strict=True))
        for key in keys
        if not left_out.isdisjoint(zip(columns, key, strict=True))
    )


def totals_the_whole_lacks(numerator: SideSums) -> tuple[str, ...]:
    """The group totals that `numerator` has alone, all of which its whole left out
    (`SideSums.totals_left_out`), and none where it has any other row."""
    lacking = {party for _, party in _totals_left_out(numerator.exclusions)}
    return () if numerator.cells.keys else tuple(sorted(lacking))


def _totals_left_out(exclusions: Exclusions) -> set[tuple[str, str]]:
    """Each group total `exclusions` names, with the role column it was left out of."""
    return {
        (column, party)
        for record in exclusions.records
        if record.reason == "party_total"
        for column in record.entities
        for party in record.parties or ()
    }


def key_sample(keys: Iterable[Key], columns: Sequence[str]) -> tuple[KeyPairs, ...]:
    """The `KEY_SAMPLE_CAP` smallest of `keys`, as `(column, value)` pairs
    under `columns`."""
    return tuple(
        tuple(zip(columns, key, strict=True)) for key in heapq.nsmallest(KEY_SAMPLE_CAP, keys)
    )


@dataclass(frozen=True, kw_only=True)
class PeriodPairing:
    """How each numerator key that pairs with a denominator group meets it
    in time.

    `matched` has the numerator cells (positions in the numerator's
    `CellCodes`) a key shares with its group, ordered by key in the order given
    and then by period, and `matched_denominator` the group's cell each one
    divides by. `keys_without_shared_period` are the paired keys sharing no
    period with their group, in the same order and as `(column, value)`
    pairs: a verb leaves each out of its result and names it, and refuses
    only when no key shares a period (`matched_periods` is empty).
    `numerator_periods` and `denominator_periods` are every period the
    paired keys and their groups contain, and `matched_periods` every period
    some key shares with its group, all sorted. A side's coverage fraction
    counts (key, period) cells: those a key shares with its group, over
    those the side has for the paired keys. A pooled group counts each of
    its periods once, and an un-keyed call has one cell per period.

    `numerator_unmatched` and `denominator_unmatched` are the cells a side has
    for the paired keys and groups outside every shared period, which
    a verb records as `period_unmatched` (`record_unmatched_periods`), each
    ordered by key, or group, and then as the side's cells are.
    `numerator_only_periods` and `denominator_only_periods` are, for each
    paired key of a keyed call sharing at least one period, the periods it has
    on that side alone; a key with none is absent, and a pooled
    denominator has no periods specific to a key.
    """

    matched: pa.Array
    matched_denominator: pa.Array
    keys_without_shared_period: tuple[KeyPairs, ...]
    numerator_periods: tuple[str, ...]
    denominator_periods: tuple[str, ...]
    matched_periods: tuple[str, ...]
    numerator_coverage_fraction: float
    denominator_coverage_fraction: float
    numerator_unmatched: pa.Array
    denominator_unmatched: pa.Array
    numerator_only_periods: tuple[KeyPeriods, ...]
    denominator_only_periods: tuple[KeyPeriods, ...]


def pair_periods(
    numerator: CellCodes,
    denominator: CellCodes,
    *,
    numerator_by: Sequence[str],
    paired_keys: Sequence[Key],
    pooled: bool,
) -> PeriodPairing:
    """Match each of `paired_keys` (numerator keys with a denominator
    group, or every key when `pooled`) with its group over the periods both
    report. A key absent from a side's cells has no period there.
    """
    periods = tuple(sorted({*numerator.periods, *denominator.periods}))
    numerator_period = _recoded(numerator, periods)
    denominator_period = _recoded(denominator, periods)
    numerator_codes = {key: code for code, key in enumerate(numerator.keys)}
    denominator_codes = {key: code for code, key in enumerate(denominator.keys)}
    # Each numerator key's place among `paired_keys` and the code of its
    # group, and each denominator group's place among the paired groups;
    # -1 for a key or group outside them.
    key_rank = [-1] * len(numerator.keys)
    key_group = [-1] * len(numerator.keys)
    for rank, key in enumerate(paired_keys):
        if (code := numerator_codes.get(key)) is not None:
            key_rank[code] = rank
            key_group[code] = denominator_codes.get(() if pooled else key, -1)
    group_rank = [-1] * len(denominator.keys)
    for rank, group in enumerate([()] if pooled else paired_keys):
        if (code := denominator_codes.get(group)) is not None:
            group_rank[code] = rank

    rank = pa.array(key_rank, type=pa.int64()).take(numerator.key)
    paired = array_kernel("greater_equal", rank, 0)
    # A cell's group and period as one number, unique per denominator cell;
    # a key with no group reads below every denominator cell's.
    width = pa.scalar(len(periods), type=pa.int64())
    wanted = array_kernel(
        "add",
        array_kernel("multiply", pa.array(key_group, type=pa.int64()).take(numerator.key), width),
        numerator_period,
    )
    held = array_kernel("add", array_kernel("multiply", denominator.key, width), denominator_period)
    found = array_kernel("index_in", wanted, value_set=held)
    shared = array_kernel("and", paired, array_kernel("is_valid", found))
    matched = _ordered(
        positions(len(numerator)).filter(shared),
        rank.filter(shared),
        numerator_period.filter(shared),
    )
    matched_denominator = array_kernel("cast", found.take(matched), pa.int64())

    numerator_left = array_kernel("and", paired, array_kernel("invert", shared))
    numerator_unmatched = _ordered(
        positions(len(numerator)).filter(numerator_left), rank.filter(numerator_left)
    )
    denominator_rank = pa.array(group_rank, type=pa.int64()).take(denominator.key)
    grouped = array_kernel("greater_equal", denominator_rank, 0)
    denominator_left = array_kernel(
        "and",
        grouped,
        array_kernel(
            "invert",
            array_kernel("is_in", positions(len(denominator)), value_set=matched_denominator),
        ),
    )
    denominator_unmatched = _ordered(
        positions(len(denominator)).filter(denominator_left),
        denominator_rank.filter(denominator_left),
    )

    sharing = set(cast("list[int]", array_kernel("unique", rank.filter(shared)).to_pylist()))
    numerator_cells = _true_count(paired)
    denominator_cells = _true_count(grouped)
    denominator_shared = len(array_kernel("unique", matched_denominator))
    numerator_only: tuple[KeyPeriods, ...] = ()
    denominator_only: tuple[KeyPeriods, ...] = ()
    if numerator_by:
        numerator_only = _only_periods(
            rank.take(numerator_unmatched),
            numerator_period.take(numerator_unmatched),
            sharing=sharing,
            keys=paired_keys,
            columns=numerator_by,
            periods=periods,
        )
        if not pooled:
            denominator_only = _only_periods(
                denominator_rank.take(denominator_unmatched),
                denominator_period.take(denominator_unmatched),
                sharing=sharing,
                keys=paired_keys,
                columns=numerator_by,
                periods=periods,
            )
    return PeriodPairing(
        matched=matched,
        matched_denominator=matched_denominator,
        keys_without_shared_period=tuple(
            tuple(zip(numerator_by, key, strict=True))
            for at, key in enumerate(paired_keys)
            if at not in sharing
        ),
        numerator_periods=period_names(numerator_period.filter(paired), periods),
        denominator_periods=period_names(denominator_period.filter(grouped), periods),
        matched_periods=period_names(numerator_period.filter(shared), periods),
        numerator_coverage_fraction=len(matched) / numerator_cells if numerator_cells else 0.0,
        denominator_coverage_fraction=(
            denominator_shared / denominator_cells if denominator_cells else 0.0
        ),
        numerator_unmatched=numerator_unmatched,
        denominator_unmatched=denominator_unmatched,
        numerator_only_periods=numerator_only,
        denominator_only_periods=denominator_only,
    )


def _recoded(cells: CellCodes, periods: Sequence[str]) -> pa.Array:
    """`cells`' period codes as positions in `periods`, which has each of
    `cells.periods`."""
    places = array_kernel(
        "index_in",
        pa.array(cells.periods, type=pa.string()),
        value_set=pa.array(periods, type=pa.string()),
    )
    return array_kernel("cast", places.take(cells.period), pa.int64())


def _ordered(cells: pa.Array, *orders: pa.Array) -> pa.Array:
    """`cells` sorted by each of `orders` in turn, aligned with it, and
    otherwise kept in their order."""
    table = pa.table({**{f"order_{at}": order for at, order in enumerate(orders)}, "cell": cells})
    indices = array_kernel(
        "sort_indices",
        table,
        sort_keys=[(f"order_{at}", "ascending") for at in range(len(orders))],
    )
    return array_kernel("cast", cells.take(indices), pa.int64())


def _true_count(mask: pa.Array) -> int:
    return cast("int", scalar_kernel("sum", mask, min_count=0).as_py())


def period_names(codes: pa.Array, periods: Sequence[str]) -> tuple[str, ...]:
    """The distinct periods `codes` names, codes into `periods`, sorted."""
    return tuple(
        periods[code]
        for code in sorted(cast("list[int]", array_kernel("unique", codes).to_pylist()))
    )


def _only_periods(
    ranks: pa.Array,
    period_codes: pa.Array,
    *,
    sharing: Collection[int],
    keys: Sequence[Key],
    columns: Sequence[str],
    periods: Sequence[str],
) -> tuple[KeyPeriods, ...]:
    """The cells of one side outside every shared period, each the rank of
    its key in `keys` and its period's code in `periods`, as each key's
    sorted periods, for the keys with a rank in `sharing`, in rank order."""
    alone: dict[int, list[str]] = {}
    for rank, code in zip(
        cast("list[int]", ranks.to_pylist()),
        cast("list[int]", period_codes.to_pylist()),
        strict=True,
    ):
        if rank in sharing:
            alone.setdefault(rank, []).append(periods[code])
    return tuple(
        (tuple(zip(columns, keys[rank], strict=True)), tuple(sorted(alone[rank])))
        for rank in sorted(alone)
    )


def record_cells(
    exclusions: Exclusions,
    *,
    reason: ExclusionReason,
    side: Side,
    sums: SideSums,
    columns: Sequence[str],
    cells: pa.Array,
) -> Exclusions:
    """`exclusions`, plus one record for `side`'s `cells` (positions in
    `sums.cells`) under `reason`: the rows `sums` read for them, each of
    `columns`' values across their keys, and for a data gap each key as an
    observation group. Unchanged when `cells` is empty."""
    codes, rows = code_sums(sums.cells.key.take(cells), sums.rows.take(cells))
    keys = [sums.cells.keys[code] for code in codes]
    return record_counted_exclusion(
        exclusions,
        reason=reason,
        row_count=sum(rows),
        entities={column: [key[index] for key in keys] for index, column in enumerate(columns)},
        side=side,
        series=series_rows(columns, zip(keys, rows, strict=True))
        if reason in DATA_GAP_REASONS
        else None,
    )


def record_unmatched_keys(
    exclusions: Exclusions,
    *,
    numerator: SideSums,
    numerator_by: Sequence[str],
    keys: Sequence[Key],
) -> Exclusions:
    """`exclusions`, plus an `unmatched_key` record for every numerator cell
    of `keys`, the keys with no denominator group (`split_keys`)."""
    held = array_kernel(
        "is_in",
        numerator.cells.key,
        value_set=pa.array(numerator.cells.codes(keys), type=pa.int64()),
    )
    return record_cells(
        exclusions,
        reason="unmatched_key",
        side="numerator",
        sums=numerator,
        columns=numerator_by,
        cells=positions(len(numerator.cells)).filter(held),
    )


def record_unmatched_periods(
    exclusions: Exclusions,
    pairing: PeriodPairing,
    *,
    numerator: SideSums,
    denominator: SideSums,
    numerator_by: Sequence[str],
    denominator_columns: Sequence[str],
) -> Exclusions:
    """`exclusions`, plus a `period_unmatched` record for each side's cells
    outside every shared period, the numerator's first."""
    exclusions = record_cells(
        exclusions,
        reason="period_unmatched",
        side="numerator",
        sums=numerator,
        columns=numerator_by,
        cells=pairing.numerator_unmatched,
    )
    return record_cells(
        exclusions,
        reason="period_unmatched",
        side="denominator",
        sums=denominator,
        columns=denominator_columns,
        cells=pairing.denominator_unmatched,
    )


@dataclass(frozen=True, kw_only=True)
class ResultCoverage:
    """What a numerator-over-denominator result kept, counted.

    `entities` is how many numerator keys have a row and
    `entities_with_fewer_periods` how many of them have fewer than
    `periods`, the distinct periods the result has; both are `None` for an
    un-keyed call, whose one observation group is no entity count. `period_entities`
    maps each of the result's periods, sorted, to how many entities the
    denominator totals it divides by sum there: a pooled total counts once,
    and paired groups add up, since their keys are disjoint.
    """

    entities: int | None = None
    entities_with_fewer_periods: int | None = None
    periods: int = 0
    period_entities: tuple[tuple[str, int], ...] = ()


def result_coverage(
    numerator: Cells,
    denominator: SideSums,
    *,
    cells: pa.Array,
    groups: pa.Array,
    keyed: bool,
) -> ResultCoverage:
    """The `ResultCoverage` of a result with the numerator `cells`
    (positions in `numerator`), each divided by the `denominator` cell at
    the same place in `groups`."""
    period_count = len(array_kernel("unique", numerator.period.take(cells)))
    held = numerator.key.take(cells)
    _, per_key = code_sums(held, pa.repeat(pa.scalar(1, type=pa.int64()), len(held)))
    divided = array_kernel("unique", groups)
    period_codes, entities = code_sums(
        denominator.cells.period.take(divided), denominator.entities.take(divided)
    )
    period_entities = sorted(
        zip((denominator.cells.periods[code] for code in period_codes), entities, strict=True)
    )
    return ResultCoverage(
        entities=len(per_key) if keyed else None,
        entities_with_fewer_periods=(
            sum(count < period_count for count in per_key) if keyed else None
        ),
        periods=period_count,
        period_entities=tuple(period_entities),
    )
