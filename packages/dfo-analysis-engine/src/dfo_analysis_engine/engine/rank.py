"""The `rank` engine: competition ranking of entities by a value, optionally
reduced over a calendar window first, over a frame's Arrow table. `rank` ranks what's
present, reports per-entity coverage in the trace with a digest warning
when it's unequal, and refuses below the coverage floor.

Reuses `dfo_analysis_engine.engine.aggregate`'s own reduction internals directly --
`AGGREGATIONS` (the closed vocabulary, one source of truth), `_reduce` (the
reduction itself), `UnsupportedAggregationError`, and
`NonFiniteAggregateResultError` -- rather than redefining them, since
`rank`'s optional aggregation step *is* `aggregate`'s own reduction, just
windowed and followed by a sort. Ranking itself (a sort and a rank-number
assignment) is not a reduction and calls `_reduce` for none of it.

Coverage is per entity: the fraction of the window's own "period calendar"
(every distinct `time_period` any ranked entity contributes) that this
entity actually has a row for. This engine reports the *overall* grid's own
coverage -- every entity times every calendar period -- for the tool
wrapper to check against `settings.aggregate_coverage_floor`, the same
floor `aggregate` itself uses, and refuse (reusing `aggregate`'s own
`coverage_insufficient` shape) when it falls short.

Tie policy: competition ranking ("1224") -- entities sharing a value share a
rank number, and the next distinct value's rank skips ahead by the count of
entities that shared the previous one. The rank *number* never breaks a tie;
the *order* two tied entities are listed in does, deterministically, via
`dfo_frame_grammar.grammar.cell_sort_key` applied to the entity's own
`rank_by` values -- the frame grammar's own total ordering, not an
accident of dict iteration or insertion order. Ties, and this ordering, are
resolved per period under `per_period=True` below, independently of every
other period.

What the two modes are: `per_period=False` (the default) collapses the
window into one ranking, one row per entity, whose own `value` is the
measured value. `per_period=True` keeps the window's
periods apart: each period is ranked on its own, and the output carries one
row per entity per period whose own `value` is that entity's rank
*position* in that period, not the measured value -- so a rank series can
be grown ("how has Kenya's rank changed since 2010"). A `limit` keeps the
measured value instead; see below. `aggregation` still
means "reduce to one value before ranking" in either mode; the grouping key
it reduces to changes from (entity) to (entity, period).

`limit` keeps every entity whose rank number is at most `limit`, within
each period under `per_period=True`. The rank number decides membership
and the tie-break order never does: entities sharing the boundary value
share its rank number, so all of them stay and a ranking can keep more
than `limit` entities. The cut runs after ranking and before the output frame
is built, because the frame grammar sorts the frame's rows on its grain
columns and the rank order exists only here. A limited ranking's output
`value` is the measured value in both modes: "the top 5 donors each year"
asks for their amounts, and the kept rows already say who placed. Coverage
and `RankResult.entity_ranks` describe the whole ranked population; the
input rows behind the cells the limit leaves out are recorded as a
`beyond_limit` exclusion, which names only the entities left out of every
period, since an entity kept in one period is still in the frame.

`partition_by` ranks within each partition: the entities sharing the values
of its role columns form one ranking, with its own rank numbers, ties and
`limit`, so "the top 6 donors per recipient" keeps up to six donors (more on
a tie) for each recipient. Under `per_period` each (partition, period) pair
is a ranking. Each output row names its partition beside its entity, and the
partition roles keep their totals out as a keyed role does
(`engine.common.without_party_totals`). Coverage counts each partition's own
entities over the window's periods. An entity is a (partition, `rank_by`)
pair that holds a row, so a donor that gave nothing to a recipient leaves no
missing cell in that recipient's ranking. `beyond_limit` names an entity
only when no partition keeps it.

With `allow_sparse_breakdowns`, the coverage floor reads a grid without the
`stat_var_<axis>` columns among `partition_by` and `rank_by`
(`engine.common.grid_columns`, `RankResult.floor_grid`): its entities are the
distinct values of the other columns, each present in a period when any of
its breakdown entities holds a row then. The published counts and each
entity's coverage still describe the periods each entity holds.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Sequence, Set
from dataclasses import dataclass, field, replace
from typing import Any, cast, overload

import pyarrow as pa
from dfo_frame_grammar import Frame, array_kernel
from dfo_frame_grammar import grammar as frame_grammar
from dfo_frame_grammar.grammar import (
    STAT_VAR_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
    UnitCell,
)

from dfo_analysis_engine.engine.aggregate import (
    AGGREGATIONS,
    NonFiniteAggregateResultError,
    UnsupportedAggregationError,
    _reduce,
    refuse_sum_over_composed_unit,
)
from dfo_analysis_engine.engine.columnar import (
    GroupCells,
    GroupMembers,
    Groups,
    attribute_column,
    cells_of,
    distinct,
    group_cells,
    group_members,
    group_rows,
    in_periods,
    no_sets,
    positions,
    repeated,
    reported,
    reporters_of,
    summed_sets_of,
    unit_column,
)
from dfo_analysis_engine.engine.common import (
    FACT_WHEN_SET,
    NOT_A_FACT,
    Exclusions,
    FacetSelection,
    FloorGrid,
    PooledParties,
    ResolvedUnitAndFacets,
    available_entity_columns,
    combine_exclusions,
    facet_columns,
    floor_grid,
    frame_keeping_role_types,
    grid_columns,
    narrow_and_resolve,
    pooled_parties,
    pooled_roles,
    private_parties,
    record_counted_exclusion,
    record_exclusion,
    require_one_place_level_within,
    require_single_stat_var,
    role_columns,
    table_before_unitless_exclusion,
    validate_entity_columns,
    without_party_totals_within,
)
from dfo_analysis_engine.place_type import PARTY_ROLES
from dfo_analysis_engine.time_grain import span_label

# One entity's or one cell's member rows: their values and `GroupMembers`
# period codes, in row order.
type _Members = tuple[list[float], list[int]]


class RankNoRowsInWindowError(Exception):
    """No row falls inside `[window_start, window_end]` (or, with no window,
    the frame carries no rows at all) -- there is nothing to rank."""

    def __init__(self, *, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


class RankAmbiguousEntityError(Exception):
    """`aggregation` was left `None` (no reduction requested), but at least
    one entity's own rows within the window number more than one -- there is
    no single, unambiguous value to rank that entity by without reducing.
    """

    def __init__(self, *, rank_by: Sequence[str], available: Sequence[str]) -> None:
        self.rank_by = tuple(rank_by)
        self.available = tuple(available)
        super().__init__(
            f"rank_by {self.rank_by!r} does not uniquely identify one row per entity; "
            "supply `aggregation` to reduce first"
        )


@dataclass(frozen=True, kw_only=True)
class EntityRank:
    """One entity's own ranked result, in *ranked order* -- unlike
    `dfo_analysis_engine.engine.aggregate.GroupSummary`, position here is load-
    bearing: `RankResult.entity_ranks` is the tie-broken order itself, not a
    canonical-but-arbitrary ordering a caller must re-sort.

    `time_period` is the label this entity's own output row carries. It is
    the period it was ranked in under `per_period=True`, else the window's
    observed extent (`span_label` over `RankResult.periods_in_window`),
    shared by every entity. It defaults to the empty string only so a
    hand-built `EntityRank` in a test that doesn't care about it (e.g.
    `digest_corpus.py`) need not set it.

    `period_count` is how many of the window's `RankResult.window_period_count`
    periods the entity holds, the count `coverage_fraction` divides.
    """

    entity_key: tuple[tuple[str, str], ...]
    value: float
    rank: int
    row_count: int
    coverage_fraction: float
    time_period: str = ""
    period_count: int = 0


# The cells an iterated `Ranking` builds `EntityRank`s for at a time.
ITERATION_BATCH = 1024


@dataclass(frozen=True, kw_only=True, eq=False)
class Ranking(Sequence[EntityRank]):
    """Every ranked cell, an entity or an (entity, period) pair, in ranked order: by
    period, then partition, then rank (`_ranked_cells`), so the cells of one period, and
    of one partition within it, are one run. The cells are Arrow columns of one entry
    per cell: `entities` indexes the facts of each entity below, `values` holds the
    measured value, `ranks` the rank number and `periods` the `time_period` the cell's
    output row carries. `entity_keys`, `row_counts`, `coverage` and `period_counts` are
    each entity's `entity_key`, `row_count`, `coverage_fraction` and `period_count`.

    It reads as the sequence of the cells' `EntityRank`s, and builds one only for each
    cell it is asked for (`at`), or, iterated, for each cell of the next
    `ITERATION_BATCH` it reaches, so a caller that reads the head of a ranking builds no
    `EntityRank` for the rest. Two rankings are equal when their `EntityRank`s are."""

    entities: pa.Array
    values: pa.Array
    ranks: pa.Array
    periods: pa.Array
    entity_keys: Sequence[tuple[tuple[str, str], ...]]
    row_counts: Sequence[int]
    coverage: Sequence[float]
    period_counts: Sequence[int]

    def __len__(self) -> int:
        return len(self.ranks)

    @overload
    def __getitem__(self, index: int) -> EntityRank: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[EntityRank, ...]: ...

    def __getitem__(self, index: int | slice) -> EntityRank | tuple[EntityRank, ...]:
        positions = range(len(self))[index]
        if isinstance(positions, range):
            return self.at(positions)
        return self.at((positions,))[0]

    def __iter__(self) -> Iterator[EntityRank]:
        for start in range(0, len(self), ITERATION_BATCH):
            yield from self.at(range(start, min(start + ITERATION_BATCH, len(self))))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Sequence):
            return NotImplemented
        return tuple(self) == tuple(other)

    def at(self, positions: Iterable[int]) -> tuple[EntityRank, ...]:
        """The `EntityRank` of the cell at each of `positions`, in the order given."""
        indices = pa.array(positions, type=pa.int64())

        def cells(column: pa.Array) -> list[Any]:
            return column.take(indices).to_pylist()

        return tuple(
            EntityRank(
                entity_key=self.entity_keys[entity],
                value=value,
                rank=rank,
                row_count=self.row_counts[entity],
                coverage_fraction=self.coverage[entity],
                time_period=period,
                period_count=self.period_counts[entity],
            )
            for entity, value, rank, period in zip(
                cells(self.entities),
                cells(self.values),
                cells(self.ranks),
                cells(self.periods),
                strict=True,
            )
        )

    def within(self, limit: int | None) -> Ranking:
        """The cells whose rank number is at most `limit`, in ranked order; every cell
        when `limit` is `None` or at least the cell count, which no rank number passes."""
        if limit is None or limit >= len(self):
            return self
        kept = array_kernel("less_equal", self.ranks, pa.scalar(max(limit, 0), type=pa.int64()))
        return replace(
            self,
            entities=self.entities.filter(kept),
            values=self.values.filter(kept),
            ranks=self.ranks.filter(kept),
            periods=self.periods.filter(kept),
        )

    def entity_order(self) -> list[int]:
        """The entities the cells name, each once, in the order of its first cell."""
        encoded = array_kernel("dictionary_encode", self.entities)
        assert isinstance(encoded, pa.DictionaryArray)
        return cast("list[int]", encoded.dictionary.to_pylist())  # ty: ignore[invalid-argument-type]  # pyarrow-stubs


@dataclass(frozen=True, kw_only=True)
class RankResult:
    """Everything `dfo_analysis_engine.calls.call_verb` needs to mint identity, write the store,
    and render the digest.

    `entity_ranks` is the whole ranking (`Ranking`); `kept_ranks` is the
    part of it the output frame holds, every entity within `limit`. `ordinal` is
    whether the output frame's `value` is the rank position.
    `window_period_count` is how many periods the window holds before
    unit-less rows are left out, the periods each entity's coverage is
    measured against. `private_parties` are the `(role, party)` pairs of the
    ranked roles whose party is of the private class, which the digest tags.
    `pooled_parties` holds, under `sum`, for each flow party role the ranking
    neither ranks nor partitions by, what the kept value summing the most of
    its parties pooled (`engine.common.PooledParties` over that value's own
    rows: within its partition, and within its period under `per_period`),
    when that is two or more parties. A ranking of donors each giving to
    Afghanistan, Somalia and Haiti states 3 recipients. Donors each giving to
    one of them state none, and so does a value `limit` leaves out. It is
    empty under any other aggregation, and a fact only when it holds an entry
    (`FACT_WHEN_SET`).
    `reporters_summed` is, under `sum`, the most overlapping reporters
    (`run_rank`'s `overlapping_reporters`) one kept entity's value of two or
    more rows adds together, every one those rows read
    (`columnar.group_cells`), and 0 otherwise. Every aggregation carries on
    the overlapping reporters its rows read; a maximum or minimum is one
    row's figure, so carrying every row's reporters over-states it.
    `summed_reporters` holds the distinct sets of them each value adding two or
    more adds (`columnar.summed_sets_of`), none when `reporters_summed` is 0.
    `reporter_cells` holds, per row of `frame`, its reporter cell, which names
    the overlapping reporters its value reads (`columnar.reported`) for a next verb;
    None when no cell names any beside the member it shows.
    """

    frame: Frame
    resolved_unit: UnitCell | None
    facet_selections: tuple[FacetSelection, ...]
    warnings: tuple[str, ...]
    aggregation: str | None
    window_start: str | None
    window_end: str | None
    periods_in_window: tuple[str, ...]
    expected_cell_count: int
    present_cell_count: int
    overall_coverage_fraction: float
    entity_ranks: Ranking
    per_period: bool = False
    limit: int | None = None
    exclusions: Exclusions = field(default_factory=Exclusions)
    window_period_count: int = 0
    private_parties: tuple[tuple[str, str], ...] = ()
    pooled_parties: tuple[PooledParties, ...] = field(default=(), metadata={FACT_WHEN_SET: True})
    floor_grid: FloorGrid | None = field(default=None, metadata={NOT_A_FACT: True})
    reporters_summed: int = field(default=0, metadata={NOT_A_FACT: True})
    summed_reporters: pa.Array = field(
        default_factory=no_sets, repr=False, metadata={NOT_A_FACT: True}
    )
    reporter_cells: pa.Array | None = field(default=None, repr=False, metadata={NOT_A_FACT: True})

    @property
    def kept_ranks(self) -> Ranking:
        """The `entity_ranks` the output frame holds."""
        return self.entity_ranks.within(self.limit)

    @property
    def ordinal(self) -> bool:
        """Whether the output frame's `value` is the rank position."""
        return _writespositions(per_period=self.per_period, limit=self.limit)


def _writespositions(*, per_period: bool, limit: int | None) -> bool:
    """Whether a rank's output `value` is the rank position: per period
    with no `limit`. Every other rank writes the measured value."""
    return per_period and limit is None


def _kept_groups(
    table: pa.Table,
    *,
    kept: Ranking,
    entities: Groups,
    key_names: Sequence[str],
    entity_keys: Sequence[tuple[str, ...]],
    entity_columns: Sequence[str],
    per_period: bool,
) -> tuple[Groups, pa.Array]:
    """The groups of `table`, the windowed rows, that `kept`'s values reduce, and each kept
    value's group among them, which holds its entity's rows, or under `per_period` the rows
    its entity holds in its period. `entities` groups `table` by `entity_columns`, and `entity_keys[e]`
    holds entity `e`'s cells in `key_names` order (`RankWindow`)."""
    if not per_period:
        return entities, kept.entities
    keys = (*entity_columns, TIME_PERIOD_COLUMN)
    groups = group_rows(table, keys)
    group_keys = zip(
        *(cast("list[str]", groups.keys.column(key).to_pylist()) for key in keys), strict=True
    )
    position = {key: group for group, key in enumerate(group_keys)}
    at = [key_names.index(column) for column in entity_columns]
    wanted = [
        position[(*(entity_keys[entity][i] for i in at), period)]
        for entity, period in zip(
            cast("list[int]", kept.entities.to_pylist()),
            cast("list[str]", kept.periods.to_pylist()),
            strict=True,
        )
    ]
    return groups, pa.array(wanted, type=pa.int64())


def _kept_members(
    table: pa.Table,
    *,
    groups: Groups,
    kept_groups: pa.Array,
    overlapping: frozenset[str],
    adds: bool,
) -> GroupCells | None:
    """Each kept value's reporter cell, read off the rows of `table` in its group of `groups`,
    `kept_groups` naming each one's (`_kept_groups`), with, when `adds`, how many of
    `overlapping` its value adds together (`columnar.group_cells`). None when `table` carries
    no `reporting_organisation` column."""
    cells = group_cells(table, groups, overlapping=overlapping, adds=adds)
    return None if cells is None else cells.take(kept_groups)


def _pooled_by_value(
    table: pa.Table, *, groups: Groups, kept_groups: pa.Array, roles: Iterable[str]
) -> tuple[PooledParties, ...]:
    """For each flow party role among `roles`, what the kept value summing the most of its
    parties pooled (`engine.common.pooled_parties` over that value's rows), when that is two
    or more parties. A value's rows are its group of `groups` in `table`, `kept_groups` naming
    each kept value's (`_kept_groups`). Of values summing equally many parties, the first in
    ranked order is stated, so entries for two roles can describe two values. Only the kept
    values' rows are counted, every role in one pass."""
    roles = [role for role in dict.fromkeys(roles) if role in PARTY_ROLES]
    if not roles or not len(kept_groups):
        return ()
    owners = array_kernel(
        "run_end_decode",
        pa.RunEndEncodedArray.from_arrays(
            pa.array(groups.offsets[1:], type=pa.int64()),
            pa.array(range(groups.count), type=pa.int64()),
        ),
    )
    kept_rows = array_kernel("is_in", owners, value_set=kept_groups)
    rows = groups.indices.filter(kept_rows)
    counted = (
        pa.table(
            {
                "group": owners.filter(kept_rows),
                **{role: table.column(role).take(rows) for role in roles},
            }
        )
        .group_by("group")
        .aggregate([(role, "count_distinct") for role in roles])  # ty: ignore[invalid-argument-type]  # pyarrow-stubs
    )
    # Each kept value's row in `counted`, in ranked order.
    at = array_kernel("index_in", kept_groups, value_set=counted.column("group").combine_chunks())
    pooled: list[PooledParties] = []
    for role in roles:
        per_value = cast("list[int]", counted.column(f"{role}_count_distinct").take(at).to_pylist())
        most = max(per_value)
        if most < 2:
            continue
        group = cast("int", kept_groups[per_value.index(most)].as_py())
        start, end = groups.offsets[group], groups.offsets[group + 1]
        pooled.extend(pooled_parties(table.take(groups.indices[start:end]), (role,)))
    return tuple(pooled)


def _beyond_limit_exclusion(
    exclusions: Exclusions,
    *,
    frame: Frame,
    entities: Groups,
    members: GroupMembers,
    entity_keys: Sequence[tuple[str, ...]],
    rank_by: Sequence[str],
    partition_by: Sequence[str],
    kept_entities: Set[int],
    kept_cells: Set[tuple[int, str]],
    per_period: bool,
) -> Exclusions:
    """`exclusions`, plus the `beyond_limit` record for the input rows that
    fed a ranked cell the kept ranks leave out. A cell is an entity, or an
    (entity, period) pair under `per_period`, so an entity kept in one
    period still loses its rows in the periods where it ranked beyond the
    limit, while the frame still holds it. The record names, on each
    `rank_by` column, only the entities left out whole, in every
    partition, and on each `partition_by` column the partitions that lost a
    cell. `entities` partitions the ranked rows, `members` holds them in
    group order, and `entity_keys[g]` is group `g`'s key, its
    `partition_by` values then its `rank_by` values. `kept_entities` are the
    groups a kept rank names, and `kept_cells` each kept rank's group and
    `time_period` under `per_period`.

    The count comes from the grouping and copies no row: an entity left
    out whole counts its group's size, and only a kept entity's period
    codes are read, to count the cells it lost under `per_period`."""
    width = len(partition_by)
    row_count = 0
    cut_partitions: set[tuple[str, ...]] = set()
    for group, key in enumerate(entity_keys):
        start, end = entities.offsets[group], entities.offsets[group + 1]
        if group not in kept_entities:
            cut = end - start
        elif per_period:
            cut = sum(
                (group, members.periods[code]) not in kept_cells
                for code in members.period_codes[start:end]
            )
        else:
            cut = 0
        row_count += cut
        if cut:
            cut_partitions.add(key[:width])

    kept_members = {entity_keys[group][width:] for group in kept_entities}

    def left_out(position: int) -> Iterator[str]:
        return (key[width + position] for key in entity_keys if key[width:] not in kept_members)

    def cut_in(position: int) -> Iterator[str]:
        return (partition[position] for partition in cut_partitions)

    roles = role_columns(frame)
    named = {
        column: cut_in(partition_by.index(column)) for column in roles if column in partition_by
    }
    named |= {column: left_out(rank_by.index(column)) for column in roles if column in rank_by}
    return record_counted_exclusion(
        exclusions, reason="beyond_limit", row_count=row_count, entities=named
    )


def _tie_break_key(entity_key: tuple[str, ...]) -> tuple[object, ...]:
    """The frame grammar's own total ordering over an entity's `rank_by`
    values -- what breaks a tie in *order*, never in rank number."""
    return tuple(frame_grammar.cell_sort_key(value) for value in entity_key)


def _year_in_window(time_period: str, *, start_year: int, end_year: int) -> bool:
    """Whether every calendar year `time_period` covers falls inside
    `[start_year, end_year]`, compared as numbers.

    `window_start`/`window_end` are whole calendar years (`RankOpSpec`'s
    `^[0-9]{4}$` pattern). `time_period` is a point at any grain or an
    interval, read by `dfo_frame_grammar.grammar.parse_time_period`. A
    monthly or daily point counts in the year it falls in, so `2020-03` is
    inside a 2020 window. An interval is inside only when both its start
    and end years are, so `2018/2022` is inside a 2018-2022 window and
    outside a 2020-2024 one, since a row labelled with a span the window
    cuts would carry years the caller left out.
    """
    cell = frame_grammar.parse_time_period(time_period)
    years = (int(cell.start[: len("YYYY")]), int(cell.end[: len("YYYY")]))
    return all(start_year <= year <= end_year for year in years)


def _window_mask(table: pa.Table, *, start_year: int, end_year: int) -> pa.Array:
    """Whether each row of `table` falls inside the window, by
    `_year_in_window` over each distinct `time_period`."""
    return in_periods(
        table,
        (
            period
            for period in distinct(table, TIME_PERIOD_COLUMN)
            if _year_in_window(period, start_year=start_year, end_year=end_year)
        ),
    )


def _changed(column: pa.Array) -> pa.Array:
    """Whether each entry of `column` differs from the one before it, the first entry
    true."""
    if not len(column):
        return pa.array([], type=pa.bool_())
    later = array_kernel("not_equal", column.slice(1), column.slice(0, len(column) - 1))
    return pa.concat_arrays([pa.array([True]), later])


def _latest_start(starts: pa.Array) -> pa.Array:
    """For each entry, the position of the latest entry at or before it that `starts`
    marks."""
    marked = array_kernel("if_else", starts, positions(len(starts)), pa.scalar(0, type=pa.int64()))
    return array_kernel("cumulative_max", marked)


def _ranked_cells(
    *,
    cell_entities: pa.Array,
    cell_codes: pa.Array,
    cell_values: pa.Array,
    entity_keys: Sequence[tuple[str, ...]],
    width: int,
    ascending: bool,
) -> tuple[pa.Array, pa.Array, pa.Array, pa.Array]:
    """Each cell's entity, period code, value and rank number, in ranked order.

    Cell `c` is entity `cell_entities[c]` in the period coded `cell_codes[c]`, of value
    `cell_values[c]`. One ranking holds the cells sharing a period code and the first
    `width` values of their entity's key (its partition), partitions in
    `_tie_break_key` order of those values. Within one, cells are ordered by value
    (`ascending` picks the direction), a tie by its entities' `_tie_break_key`, the
    frame grammar's total ordering, and numbered by competition rank ("1224"): the
    rank *number* never breaks a tie (see the module docstring's tie policy).

    Each entity's tie-break key and its partition's are read once, as a rank among the
    entities' (`_dense_ranks`), so one stable Arrow sort orders every cell. A cell's
    rank number is one more than the offset into its ranking of the first cell holding
    its value."""
    tie_ranks = _dense_ranks([_tie_break_key(key) for key in entity_keys])
    partition_ranks = (
        _dense_ranks([_tie_break_key(key[:width]) for key in entity_keys])
        if width
        else [0] * len(entity_keys)
    )
    partitions = pa.array(partition_ranks, type=pa.int64()).take(cell_entities)
    ordered_by = (
        cell_values
        if ascending
        else array_kernel("add", array_kernel("negate", cell_values), pa.scalar(0.0))
    )
    order = array_kernel(
        "sort_indices",
        pa.table(
            {
                "period": cell_codes,
                "partition": partitions,
                "value": ordered_by,
                "tie": pa.array(tie_ranks, type=pa.int64()).take(cell_entities),
                "entity": cell_entities,
            }
        ),
        sort_keys=[
            (column, "ascending") for column in ("period", "partition", "value", "tie", "entity")
        ],
    )
    codes, values = cell_codes.take(order), cell_values.take(order)
    rankings = array_kernel("or", _changed(codes), _changed(partitions.take(order)))
    first = _latest_start(rankings)
    tied_from = _latest_start(array_kernel("or", rankings, _changed(values)))
    ranks = array_kernel(
        "add", array_kernel("subtract", tied_from, first), pa.scalar(1, type=pa.int64())
    )
    return cell_entities.take(order), codes, values, ranks


def _reduced_cell_value(
    *,
    members: _Members,
    entity_key_map: dict[str, str],
    rank_by: Sequence[str],
    available: Sequence[str],
    aggregation: str | None,
) -> float:
    """One cell's own ranked value: its one member's raw value when
    `aggregation` is `None` and there's exactly one member, `_reduce`'s
    output otherwise. Raises `RankAmbiguousEntityError` for more than one row with
    no `aggregation`, and `NonFiniteAggregateResultError` for a reduction
    that overflows or isn't finite -- the identical two refusals `run_rank`'s
    own collapsing path raises, now shared with `_rank_per_period`'s own
    per-(entity, period) cells.
    """
    values, period_codes = members
    if aggregation is None:
        if len(values) > 1:
            raise RankAmbiguousEntityError(rank_by=rank_by, available=available)
        return values[0]
    reduced, _ = _reduce(values, period_codes, aggregation=aggregation)
    if not math.isfinite(reduced):
        raise NonFiniteAggregateResultError(group_key=entity_key_map, aggregation=aggregation)
    return reduced


def _dense_ranks(keys: Sequence[tuple[object, ...]]) -> list[int]:
    """Each of `keys`' position among the distinct keys in sorted order, equal keys sharing
    one, so comparing two ranks compares their keys."""
    ranks = [0] * len(keys)
    rank = -1
    previous: tuple[object, ...] | None = None
    for index in sorted(range(len(keys)), key=keys.__getitem__):
        if previous is None or keys[index] != previous:
            rank += 1
            previous = keys[index]
        ranks[index] = rank
    return ranks


def _ranking(
    *,
    cell_entities: pa.Array,
    cell_codes: pa.Array,
    cell_values: pa.Array,
    periods: Sequence[str],
    members: GroupMembers,
    entity_keys: Sequence[tuple[str, ...]],
    entity_coverage: dict[tuple[str, ...], float],
    entity_present_periods: dict[tuple[str, ...], tuple[str, ...]],
    key_names: Sequence[str],
    width: int,
    ascending: bool,
) -> Ranking:
    """The `Ranking` of the cells `_ranked_cells` ranks, each cell's `time_period` the
    entry of `periods` its period code names, and each entity's facts read off
    `members`, `entity_coverage` and `entity_present_periods`."""
    entities, codes, values, ranks = _ranked_cells(
        cell_entities=cell_entities,
        cell_codes=cell_codes,
        cell_values=cell_values,
        entity_keys=entity_keys,
        width=width,
        ascending=ascending,
    )
    offsets = members.offsets
    return Ranking(
        entities=entities,
        values=values,
        ranks=ranks,
        periods=pa.array(periods, type=pa.string()).take(codes),
        entity_keys=tuple(tuple(zip(key_names, key, strict=True)) for key in entity_keys),
        row_counts=tuple(
            offsets[entity + 1] - offsets[entity] for entity in range(len(entity_keys))
        ),
        coverage=tuple(entity_coverage[key] for key in entity_keys),
        period_counts=tuple(len(entity_present_periods[key]) for key in entity_keys),
    )


def _rank_per_period(
    *,
    frame: Frame,
    members: GroupMembers,
    entity_keys: Sequence[tuple[str, ...]],
    entity_coverage: dict[tuple[str, ...], float],
    entity_present_periods: dict[tuple[str, ...], tuple[str, ...]],
    rank_by: Sequence[str],
    key_names: Sequence[str],
    width: int,
    aggregation: str | None,
    ascending: bool,
) -> Ranking:
    """Rank every period apart, rather than collapsing the window into one
    ranking -- see the module docstring's "What the two modes are" and
    `run_rank`'s own per-period paragraph. The grouping key becomes
    (entity, period): each period's own cell is optionally reduced by
    `aggregation` (needed only when a cell carries more than one row --
    with none, `_reduced_cell_value` raises `RankAmbiguousEntityError`
    exactly as the collapsing path does), and competition ranking runs
    independently per period (`_ranked_cells`), so a tie inside
    one period cannot affect another's. Row counts, `entity_coverage` and
    `entity_present_periods` stay entity-wide -- unaffected by this per-period grouping, since
    coverage is still measured against the whole window, not one period at
    a time. `members` holds each entity's rows, entity `g` keyed
    `entity_keys[g]`, the values of `key_names`, the first `width` of them a partition's.

    The cells are found by one stable Arrow sort of the member rows on
    (period, entity), and stay Arrow columns: only a cell of more than one row,
    or one row `aggregation` refuses, is read in Python, to reduce it.

    Returns one cell per (entity, period), whose `time_period` is the period it
    was ranked in.
    """
    offsets = members.offsets
    entity_of_row = array_kernel(
        "run_end_decode",
        pa.RunEndEncodedArray.from_arrays(
            pa.array(offsets[1:], type=pa.int64()), positions(len(entity_keys))
        ),
    )
    rows = pa.table(
        {
            "period": pa.array(members.period_codes, pa.int64()),
            "entity": entity_of_row,
            "value": pa.array(members.values, pa.float64()),
        }
    )
    # A stable sort keeps each cell's rows in row order.
    rows = rows.take(
        array_kernel(
            "sort_indices",
            rows,
            sort_keys=[("period", "ascending"), ("entity", "ascending")],
        )
    )
    periods_sorted = rows.column("period").combine_chunks()
    entities_sorted = rows.column("entity").combine_chunks()
    values_sorted = rows.column("value").combine_chunks()
    cells = array_kernel(
        "run_end_encode",
        array_kernel(
            "add",
            array_kernel(
                "multiply", periods_sorted, pa.scalar(max(len(entity_keys), 1), pa.int64())
            ),
            entities_sorted,
        ),
    )
    assert isinstance(cells, pa.RunEndEncodedArray)
    ends = cells.run_ends.cast(pa.int64())
    starts = pa.concat_arrays([pa.array([0], type=pa.int64()), ends.slice(0, len(ends) - 1)])
    cell_entities = entities_sorted.take(starts)
    cell_codes = periods_sorted.take(starts)
    first_values = values_sorted.take(starts)

    # Each cell's value, in period then entity order: the order
    # `_reduced_cell_value` meets them. One finite row reduces to itself, as
    # `_reduce` reduces it, and a signed zero is normalised; a cell of more rows, or
    # a row reduced by `aggregation` that is not finite, goes through
    # `_reduced_cell_value`, which reduces or refuses it.
    cell_values = array_kernel("add", first_values, pa.scalar(0.0))
    reduced = array_kernel(
        "greater", array_kernel("subtract", ends, starts), pa.scalar(1, type=pa.int64())
    )
    if aggregation is not None:
        reduced = array_kernel(
            "or", reduced, array_kernel("invert", array_kernel("is_finite", first_values))
        )
    reduced_cells = positions(len(starts)).filter(reduced)
    if len(reduced_cells):
        available = available_entity_columns(frame)
        # Only the rows of the cells reduced here become Python floats, in cell order, so
        # one duplicate cell converts its own rows and not the whole column.
        reduced_rows = array_kernel(
            "run_end_decode",
            pa.RunEndEncodedArray.from_arrays(cast("pa.Int64Array", ends), reduced),
        )
        values = cast("list[float]", values_sorted.filter(reduced_rows).to_pylist())

        def column(of: pa.Array) -> list[int]:
            return cast("list[int]", of.take(reduced_cells).to_pylist())

        replacements: list[float] = []
        at = 0
        for start, end, entity, code in zip(
            column(starts), column(ends), column(cell_entities), column(cell_codes), strict=True
        ):
            count = end - start
            replacements.append(
                _reduced_cell_value(
                    members=(values[at : at + count], [code] * count),
                    entity_key_map=dict(zip(key_names, entity_keys[entity], strict=True)),
                    rank_by=rank_by,
                    available=available,
                    aggregation=aggregation,
                )
                + 0.0
            )
            at += count
        cell_values = array_kernel(
            "replace_with_mask", cell_values, reduced, pa.array(replacements, type=pa.float64())
        )

    return _ranking(
        cell_entities=cell_entities,
        cell_codes=cell_codes,
        cell_values=cell_values,
        periods=members.periods,
        members=members,
        entity_keys=entity_keys,
        entity_coverage=entity_coverage,
        entity_present_periods=entity_present_periods,
        key_names=key_names,
        width=width,
        ascending=ascending,
    )


@dataclass(frozen=True, kw_only=True)
class CheckedRankInput:
    """What `checked_rank_input` leaves for `run_rank` to rank.

    `stat_var` is the frame's one StatVar, `rank_by` and `partition_by` the
    validated columns, `frame` the input less the party rows
    `without_party_totals_within` left out, and `table`, `resolved` and
    `exclusions` what `narrow_and_resolve` gave over `frame`, with the party
    exclusions first.
    """

    stat_var: str
    rank_by: tuple[str, ...]
    partition_by: tuple[str, ...]
    frame: Frame
    table: pa.Table
    resolved: ResolvedUnitAndFacets
    exclusions: Exclusions


def checked_rank_input(
    frame: Frame,
    *,
    rank_by: Sequence[str],
    partition_by: Sequence[str] = (),
    aggregation: str | None,
    pinned_unit: UnitCell | None = None,
) -> CheckedRankInput:
    """Every refusal `run_rank` makes before it reads a window, in the order
    it makes them, and the rows it ranks. `run_rank` calls this first, and
    `calls.checked_call` calls it, for `calls.call_verb` and `calls.move_facts`
    alike. Raises the exceptions `run_rank` documents for the
    aggregation, StatVar, column, place-level, party-kind, unit, facet and
    composed-unit checks.
    """
    if aggregation is not None and aggregation not in AGGREGATIONS:
        raise UnsupportedAggregationError(aggregation)

    stat_var = require_single_stat_var(frame)
    rank_by = validate_entity_columns(frame, rank_by)
    partition_by = validate_entity_columns(frame, partition_by)
    require_one_place_level_within(frame, rank_by, partition_by=partition_by)
    # A total of other parties is neither ranked beside them nor summed into
    # an entity's value, whether its role is ranked or pooled. A ranked role
    # holding only totals ("which regions receive the most?") ranks them, and
    # a ranked role holding parties leaves out its unallocated residuals.
    # Each partition is judged on its own rows, as a ranking of it alone is.
    frame, party_exclusions = without_party_totals_within(
        frame, role_columns(frame), partition_by=partition_by, ranked=rank_by
    )
    # `exclude_unitless=True`: `resolved.unit` labels every ranked entity's
    # output row alike. An entity whose rows leave `unit` unbound is excluded;
    # it must not be ranked alongside entities denominated in a real unit.
    table, resolved, exclusions = narrow_and_resolve(
        frame, pinned_unit=pinned_unit, exclude_unitless=True
    )
    refuse_sum_over_composed_unit(aggregation, resolved.unit)
    return CheckedRankInput(
        stat_var=stat_var,
        rank_by=rank_by,
        partition_by=partition_by,
        frame=frame,
        table=table,
        resolved=resolved,
        exclusions=combine_exclusions(party_exclusions, exclusions),
    )


@dataclass(frozen=True, kw_only=True)
class RankWindow:
    """The window `rank_window` reads from a checked input, and its coverage grid.

    `table` and `exclusions` are the checked rows and exclusions less the rows outside
    the window. `entities` groups `table` by `key_names`, a partition's columns then the
    `rank_by` columns (the first `width` of them a partition's), `members` holds its rows
    in group order, and `entity_members` maps each group's key to its values and period
    codes. `entity_coverage` and `entity_present_periods` are each entity's coverage of
    the window's periods. `expected_cell_count`, `present_cell_count` and
    `overall_coverage_fraction` are the grid `RankResult` reports, and `floor_grid` the
    one the floor reads under `allow_sparse_breakdowns`.
    """

    window_start: str | None
    window_end: str | None
    table: pa.Table
    exclusions: Exclusions
    key_names: tuple[str, ...]
    width: int
    entity_columns: tuple[str, ...]
    entities: Groups
    members: GroupMembers
    entity_keys: list[tuple[str, ...]]
    entity_members: dict[tuple[str, ...], _Members]
    periods_in_window: tuple[str, ...]
    window_period_count: int
    entity_coverage: dict[tuple[str, ...], float]
    entity_present_periods: dict[tuple[str, ...], tuple[str, ...]]
    expected_cell_count: int
    present_cell_count: int
    overall_coverage_fraction: float
    floor_grid: FloorGrid | None


def rank_window(
    checked: CheckedRankInput,
    *,
    window_start: str | None,
    window_end: str | None,
    pinned_unit: UnitCell | None = None,
    allow_sparse_breakdowns: bool = False,
) -> RankWindow:
    """The rows of `checked` inside `[window_start, window_end]`, grouped by entity, and
    their coverage grid: what `run_rank` reads after its checks and before it reduces a
    value. Raises `RankNoRowsInWindowError` when no row falls inside the window.
    """
    frame, table = checked.frame, checked.table
    rank_by, partition_by = checked.rank_by, checked.partition_by
    exclusions = checked.exclusions
    pre_exclusion_table = table_before_unitless_exclusion(frame, pinned_unit=pinned_unit)

    if window_start is not None and window_end is not None:
        start_year, end_year = int(window_start), int(window_end)
        in_window = _window_mask(table, start_year=start_year, end_year=end_year)
        exclusions = record_exclusion(
            exclusions,
            frame=frame,
            reason="outside_window",
            dropped=table.filter(array_kernel("invert", in_window)),
        )
        table = table.filter(in_window)
        pre_exclusion_table = pre_exclusion_table.filter(
            _window_mask(pre_exclusion_table, start_year=start_year, end_year=end_year)
        )

    if not table.num_rows:
        reason = (
            "no rows fall inside the requested window"
            if window_start is not None
            else "the input frame carries no rows"
        )
        raise RankNoRowsInWindowError(reason=reason)

    # An entity is keyed by its partition's values, then its own. A column
    # named twice groups once.
    key_names = (*partition_by, *rank_by)
    width = len(partition_by)
    entity_columns = tuple(dict.fromkeys(key_names))
    entities = group_rows(table, entity_columns)
    members = group_members(table, entities)
    periods_in_window = tuple(members.periods)
    key_columns = [
        cast("list[str]", entities.keys.column(column).to_pylist()) for column in key_names
    ]
    entity_keys = [
        tuple(values[entity] for values in key_columns) for entity in range(entities.count)
    ]
    entity_members = {key: members.of(entity) for entity, key in enumerate(entity_keys)}

    # `pre_exclusion_period_count` is computed before the per-entity coverage
    # loop, using the pre-exclusion row set. This ensures all entities are
    # measured against the same denominator (the same grid), rather than each
    # entity's per-entity `coverage_fraction` shrinking to its own excluded
    # subset's denominator.
    pre_exclusion_period_count = len(
        array_kernel("unique", pre_exclusion_table.column(TIME_PERIOD_COLUMN))
    )

    # `entity_coverage`/`entity_present_periods` are entity-wide regardless
    # of `per_period` -- coverage is always measured against the whole
    # window, never one period at a time (see the module docstring's own
    # coverage paragraph).
    entity_coverage: dict[tuple[str, ...], float] = {}
    entity_present_periods: dict[tuple[str, ...], tuple[str, ...]] = {}
    for key, (_, period_codes) in entity_members.items():
        present_periods = tuple(members.periods[code] for code in sorted(set(period_codes)))
        entity_present_periods[key] = present_periods
        entity_coverage[key] = len(present_periods) / pre_exclusion_period_count

    # `expected_cell_count`'s own grid is computed over the rows before
    # `exclude_unitless` drops any -- not `entity_members`/
    # `periods_in_window` above, both derived from the already-excluded
    # `table` -- the same "an excluded row must still count as an
    # expected-but-missing cell" fix `aggregate.py` applies to its own
    # coverage grid, and for the identical reason: a wholly-unitless entity
    # would otherwise vanish from both the ranking *and* the coverage
    # denominator together, reading as 100% coverage of a grid that quietly
    # shrank to fit. `pre_exclusion_period_count` was already computed
    # above, before the per-entity coverage loop, which needs the identical
    # denominator.
    pre_exclusion_entity_count = group_rows(pre_exclusion_table, entity_columns).count
    expected_cell_count = pre_exclusion_entity_count * pre_exclusion_period_count
    present_cell_count = sum(len(periods) for periods in entity_present_periods.values())
    overall_coverage_fraction = (
        present_cell_count / expected_cell_count if expected_cell_count else 1.0
    )
    # With `allow_sparse_breakdowns` the floor reads the grid without the
    # breakdown columns: an entity of the other columns holds a period when
    # any of its breakdown entities does. The counts above, and each entity's
    # own coverage, still describe the periods the entities hold.
    counted = grid_columns(entity_columns, allow_sparse_breakdowns=allow_sparse_breakdowns)
    relaxed = (
        None
        if counted == entity_columns
        else floor_grid(
            present=group_rows(table, (*counted, TIME_PERIOD_COLUMN)).count,
            expected=group_rows(pre_exclusion_table, counted).count * pre_exclusion_period_count,
        )
    )
    return RankWindow(
        window_start=window_start,
        window_end=window_end,
        table=table,
        exclusions=exclusions,
        key_names=key_names,
        width=width,
        entity_columns=entity_columns,
        entities=entities,
        members=members,
        entity_keys=entity_keys,
        entity_members=entity_members,
        periods_in_window=periods_in_window,
        window_period_count=pre_exclusion_period_count,
        entity_coverage=entity_coverage,
        entity_present_periods=entity_present_periods,
        expected_cell_count=expected_cell_count,
        present_cell_count=present_cell_count,
        overall_coverage_fraction=overall_coverage_fraction,
        floor_grid=relaxed,
    )


def reduce_rank(
    checked: CheckedRankInput,
    window: RankWindow,
    *,
    aggregation: str | None,
    ascending: bool,
    per_period: bool = False,
    limit: int | None = None,
    overlapping_reporters: frozenset[str] = frozenset(),
) -> RankResult:
    """The ranking of `window`, the window `rank_window` read from `checked`: each
    entity's rows reduced with `aggregation`, ranked, and cut to `limit`, counting
    `overlapping_reporters` as `run_rank` does. Raises
    `RankAmbiguousEntityError` and `NonFiniteAggregateResultError` as `run_rank` documents.
    """
    stat_var, rank_by, partition_by = checked.stat_var, checked.rank_by, checked.partition_by
    frame, resolved = checked.frame, checked.resolved
    table, exclusions = window.table, window.exclusions
    key_names, width, entity_columns = window.key_names, window.width, window.entity_columns
    entities, members, entity_keys = window.entities, window.members, window.entity_keys
    entity_members, periods_in_window = window.entity_members, window.periods_in_window
    entity_coverage = window.entity_coverage
    entity_present_periods = window.entity_present_periods

    ranking: Ranking
    if per_period:
        ranking = _rank_per_period(
            frame=frame,
            members=members,
            entity_keys=entity_keys,
            entity_coverage=entity_coverage,
            entity_present_periods=entity_present_periods,
            rank_by=rank_by,
            key_names=key_names,
            width=width,
            aggregation=aggregation,
            ascending=ascending,
        )
    else:
        available = available_entity_columns(frame)
        entity_values = [
            _reduced_cell_value(
                members=entity_members[key],
                entity_key_map=dict(zip(key_names, key, strict=True)),
                rank_by=rank_by,
                available=available,
                aggregation=aggregation,
            )
            for key in entity_keys
        ]
        # Every row carries the observed extent of the window
        # (`span_label`), such as `2018/2022` over points 2018 to 2022, the
        # point itself over one period, and the input's own span over a span
        # frame: one ranking, its cells the entities, coded as one period.
        count = len(entity_keys)
        ranking = _ranking(
            cell_entities=positions(count),
            cell_codes=pa.repeat(pa.scalar(0, type=pa.int64()), count),
            cell_values=array_kernel(
                "add", pa.array(entity_values, type=pa.float64()), pa.scalar(0.0)
            ),
            periods=(span_label(periods_in_window),),
            members=members,
            entity_keys=entity_keys,
            entity_coverage=entity_coverage,
            entity_present_periods=entity_present_periods,
            key_names=key_names,
            width=width,
            ascending=ascending,
        )

    # Every entity holds a cell, so the ranking's coverage is every entity's.
    warnings = list(resolved.warnings)
    if len({round(coverage, 9) for coverage in ranking.coverage}) > 1:
        warnings.append(
            "ranked entities have unequal coverage of the window's own periods -- some "
            "entities' values rest on sparser data than others."
        )

    kept = ranking.within(limit)
    if limit is not None:
        kept_entities = cast("list[int]", kept.entities.to_pylist())
        exclusions = _beyond_limit_exclusion(
            exclusions,
            frame=frame,
            entities=entities,
            members=members,
            entity_keys=entity_keys,
            rank_by=rank_by,
            partition_by=partition_by,
            kept_entities=set(kept_entities),
            kept_cells=set(
                zip(kept_entities, cast("list[str]", kept.periods.to_pylist()), strict=True)
            )
            if per_period
            else set(),
            per_period=per_period,
        )

    # The frame's own `value` is the rank position in per-period mode with
    # no `limit` and the measured value otherwise -- `EntityRank.value` is
    # always the measured value; only the frame's own column changes
    # meaning, which is why the ordinal marker (`calls.DerivedMarker.ordinal`) travels with the frame rather than with
    # `EntityRank`. The frame's own `unit` follows the identical split: a
    # rank position has no unit.
    ordinal = _writespositions(per_period=per_period, limit=limit)
    count = len(kept)
    columns: dict[str, pa.Array | pa.ChunkedArray] = {
        STAT_VAR_COLUMN: repeated(stat_var, count),
        TIME_PERIOD_COLUMN: kept.periods,
        VALUE_COLUMN: kept.ranks.cast(pa.float64()) if ordinal else kept.values,
        **facet_columns(resolved.facet_selections, count=count),
    }
    if not ordinal:
        columns[UNIT_COLUMN] = unit_column(table, count=count)
    for position, column in enumerate(key_names):
        values = pa.array([key[position] for key in entity_keys], type=pa.string())
        columns[column] = values.take(kept.entities)
    value_groups, kept_groups = _kept_groups(
        table,
        kept=kept,
        entities=entities,
        key_names=key_names,
        entity_keys=entity_keys,
        entity_columns=entity_columns,
        per_period=per_period,
    )
    kept_cells = _kept_members(
        table,
        groups=value_groups,
        kept_groups=kept_groups,
        overlapping=overlapping_reporters,
        adds=aggregation == "sum",
    )
    columns |= attribute_column(cells_of(kept_cells))
    output_frame, reporter_cells = reported(
        frame_keeping_role_types(columns, role_keys=entity_columns, source=frame)
    )

    return RankResult(
        frame=output_frame,
        resolved_unit=resolved.unit,
        facet_selections=resolved.facet_selections,
        warnings=tuple(warnings),
        aggregation=aggregation,
        per_period=per_period,
        limit=limit,
        window_start=window.window_start,
        window_end=window.window_end,
        periods_in_window=periods_in_window,
        expected_cell_count=window.expected_cell_count,
        present_cell_count=window.present_cell_count,
        overall_coverage_fraction=window.overall_coverage_fraction,
        entity_ranks=ranking,
        exclusions=exclusions,
        window_period_count=window.window_period_count,
        private_parties=private_parties(table, entity_columns),
        pooled_parties=_pooled_by_value(
            table,
            groups=value_groups,
            kept_groups=kept_groups,
            roles=pooled_roles(frame, entity_columns),
        )
        if aggregation == "sum"
        else (),
        floor_grid=window.floor_grid,
        reporters_summed=reporters_of(kept_cells),
        summed_reporters=summed_sets_of(kept_cells),
        reporter_cells=reporter_cells,
    )


def run_rank(
    frame: Frame,
    *,
    rank_by: Sequence[str],
    aggregation: str | None,
    window_start: str | None,
    window_end: str | None,
    ascending: bool,
    pinned_unit: UnitCell | None = None,
    per_period: bool = False,
    limit: int | None = None,
    partition_by: Sequence[str] = (),
    allow_sparse_breakdowns: bool = False,
    overlapping_reporters: frozenset[str] = frozenset(),
) -> RankResult:
    """Rank entities identified by `rank_by`, optionally reducing each
    entity's own rows with `aggregation` first. See the module docstring for
    the coverage and tie policies, and each raised exception's own docstring
    for its refusal condition. `overlapping_reporters` names the member
    provenances whose accounts overlap, which `RankResult.reporters_summed`
    counts.

    `per_period=False` (the default) collapses the window's rows into one
    ranking, one row per entity, whose own `value` is the measured value.
    `per_period=True` keeps the window's periods apart. Each is ranked on its
    own (`_rank_per_period`), and the output frame's `value` column carries
    the rank *position* instead, where the two modes fork. `EntityRank.value`
    is the measured value in either mode. Only the output frame's column
    changes meaning, so the ordinal marker `calls.call_verb` writes travels
    with the frame and `EntityRank` carries none.

    `limit` cuts the output frame to `RankResult.kept_ranks`, and its
    `value` column carries the measured value in both modes (see the module
    docstring).

    `partition_by` ranks within each partition, and each `EntityRank.entity_key`
    names its partition's values before its `rank_by` values. The module
    docstring covers it and `allow_sparse_breakdowns`.

    The three stages are `checked_rank_input`, `rank_window` and `reduce_rank`.
    """
    checked = checked_rank_input(
        frame,
        rank_by=rank_by,
        partition_by=partition_by,
        aggregation=aggregation,
        pinned_unit=pinned_unit,
    )
    window = rank_window(
        checked,
        window_start=window_start,
        window_end=window_end,
        pinned_unit=pinned_unit,
        allow_sparse_breakdowns=allow_sparse_breakdowns,
    )
    return reduce_rank(
        checked,
        window,
        aggregation=aggregation,
        ascending=ascending,
        per_period=per_period,
        limit=limit,
        overlapping_reporters=overlapping_reporters,
    )
