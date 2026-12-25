"""The `growth` engine: growth-rate computation over a frame's table,
across each entity's calendar window, read from the window's two endpoint
years.

Growth is single-op arithmetic -- one subtraction, one division per entity
-- not a reduction over many rows, so `sums.summed_total` is never used here.
Single-op arithmetic (growth, compare, filter predicates) is IEEE-exact
as-is: IEEE-754 arithmetic on two already-finite floats is exact for that
purpose.

Declared policy: `change="relative"` (the default) computes
`growth_rate = (value_end - value_start) / value_start`, the total change
across the window as a fraction of its start value -- a plainer, directly
sanity-checkable number, not a compound annual rate. Each output row states
it under `dfo_analysis_engine.vocabulary.unit_refs.RELATIVE_CHANGE_UNIT`, a distinct unit,
so a growth rate never pairs with a share (`Percent`) in a two-sided
verb. `change="absolute"` computes `value_end - value_start` directly, the
change in the input's unit. Both read only the entity's rows in `window_start` and `window_end`.
An entity with a row in each is computed, whatever years between them it
lacks. Those interior gaps lower its `realised_coverage_fraction` and add a
warning counting the entities that have them. An entity missing either
endpoint is left out of the output and its in-window rows are recorded as an
`endpoint_missing` exclusion. When no entity has both endpoints, the call
refuses (`GrowthEndpointsMissingError`), counting how many entities miss
each endpoint and suggesting a window at least one entity has both ends
of.

Under `change="relative"` only, a zero or sign-crossing base (`value_start`
or `value_end` zero, or the two differing in sign) makes a percentage change
undefined, so that entity is excluded as `zero_or_sign_crossing_base` before
any division is attempted, checked explicitly and not caught after a
`ZeroDivisionError` or a `**` on a negative base silently promoting to a
complex number. An absolute change over the same base is defined
(subtraction, unlike division, does not break at zero or across a sign
crossing), so that exclusion does not apply there. Either mode excludes an
entity whose computed value overflows to a non-finite float as
`non_finite`. The call refuses (`GrowthNonFiniteResultError`) only when
every entity with both endpoints is excluded this way.

Where the caller says which years without a row count as zero (`kernel.keys.ZeroYears`), an
entity with a row in the window and none in an endpoint year has zero there if that year counts
for each of its lines. Its absolute change counts the zero. A relative change from zero is
undefined as above, and one from a positive value to zero is a fall of the whole, -1.
`GrowthResult.keys_at_zero` names the entities by the year.

Each output row's `time_period` is the window as a span,
`span_label([window_start, window_end])` (`2018/2022`), so two growth results
over different windows include different labels.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Literal, cast

import pyarrow as pa
from dfo_frame_grammar import Frame, array_kernel, unit_cell_array
from dfo_frame_grammar.grammar import (
    STAT_VAR_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
    UnitCell,
)

from dfo_analysis_engine.kernel.columnar import (
    Groups,
    agreed_cells,
    attribute_column,
    distinct,
    group_rows,
    in_periods,
    keys_unique,
    repeated,
    reported,
    row_cells,
    unit_column,
)
from dfo_analysis_engine.kernel.common import (
    NOT_A_FACT,
    ExclusionReason,
    Exclusions,
    FacetSelection,
    GapReason,
    KeyPairs,
    available_entity_columns,
    entity_roles,
    facet_columns,
    frame_keeping_role_types,
    narrow_and_resolve,
    record_exclusion,
    require_single_stat_var,
    validate_entity_columns,
)
from dfo_analysis_engine.kernel.keys import ZeroYears, keys_of, zero_years
from dfo_analysis_engine.verbs.aggregate import refuse_untyped_code_groups
from dfo_analysis_engine.vocabulary.time_grain import span_label
from dfo_analysis_engine.vocabulary.unit_refs import RELATIVE_CHANGE_UNIT


class GrowthEndpointsMissingError(Exception):
    """No entity has a row in both `window_start` and `window_end`, so no
    entity has the two values growth reads.

    The counts cover every entity in the narrowed input, including one
    with no row inside the window: `missing_start` and `missing_end` count
    the entities lacking each endpoint, so an entity lacking both counts in
    each. `suggested_window` is a window inside the requested one that
    `suggested_window_entities` entities (at least one) have both endpoints
    of. It spans the earliest and latest year every entity with an in-window
    row has or, when those entities share fewer than two years, the widest
    observed span of one entity (the first in sorted entity order on a tie). It is
    `()` with a count of 0 when no entity has two years inside the window.
    These are what the `growth_gap_year` refusal's fix names.
    """

    def __init__(
        self,
        *,
        window_start: str,
        window_end: str,
        entity_count: int,
        missing_start: int,
        missing_end: int,
        suggested_window: tuple[str, str] | tuple[()],
        suggested_window_entities: int,
    ) -> None:
        self.window_start = window_start
        self.window_end = window_end
        self.entity_count = entity_count
        self.missing_start = missing_start
        self.missing_end = missing_end
        self.suggested_window = suggested_window
        self.suggested_window_entities = suggested_window_entities
        super().__init__(
            f"no entity of {entity_count} has rows in both {window_start} and {window_end}"
        )


class GrowthAmbiguousEntityError(Exception):
    """More than one row shares one entity's `time_period` inside the
    window -- `entity_by` doesn't uniquely identify one row per period, so
    there is no single value to call "the" observation for that year.
    """

    def __init__(self, *, entity_by: Sequence[str], available: Sequence[str]) -> None:
        self.entity_by = tuple(entity_by)
        self.available = tuple(available)
        super().__init__(
            f"entity_by {self.entity_by!r} does not uniquely identify one row per time_period"
        )


class GrowthNonFiniteResultError(Exception):
    """No entity with both endpoints has a finite growth value.
    `zero_or_sign_crossing_base` counts the entities whose zero or
    sign-crossing base leaves a relative change undefined (only under
    `change="relative"`). `non_finite` counts those whose computed value
    overflowed to a non-finite float. Together they make `entity_count`."""

    def __init__(
        self, *, entity_count: int, zero_or_sign_crossing_base: int, non_finite: int
    ) -> None:
        self.entity_count = entity_count
        self.zero_or_sign_crossing_base = zero_or_sign_crossing_base
        self.non_finite = non_finite
        super().__init__(
            f"no finite growth for any of {entity_count} entities: "
            f"{zero_or_sign_crossing_base} zero or sign-crossing base, {non_finite} non-finite"
        )


# The closed two-member vocabulary `GrowthOpSpec.change` and `run_growth`
# both compare against -- see `op_spec.GrowthOpSpec`'s docstring for why
# a `Literal` here rather than an engine-enforced open `str`.
GrowthChange = Literal["relative", "absolute"]


@dataclass(frozen=True, kw_only=True)
class EntityGrowth:
    """One entity's growth result, addressed by its `entity_by`-keyed
    identity -- the same "never trust row position" discipline
    `dfo_analysis_engine.verbs.aggregate.GroupSummary` follows.

    `growth_rate` is a relative rate (a fraction of the start value) under
    `change="relative"`, and an absolute change in the input's unit
    under `change="absolute"` -- the field keeps its established name across
    both, since which reading applies is `GrowthResult.change`'s job to
    state, not a second field's.

    `realised_coverage_fraction` is the share of the window's calendar years
    this entity has a row in. It is below 1.0 when the entity lacks interior
    years.
    """

    entity_key: tuple[tuple[str, str], ...]
    value_start: float
    value_end: float
    growth_rate: float
    realised_coverage_fraction: float


@dataclass(frozen=True, kw_only=True)
class GrowthResult:
    """Everything `dfo_analysis_engine.run.checked_calls.call_verb` needs to mint identity, write the store,
    and render the digest.

    `observed_periods` is every distinct `time_period` the computed
    entities' rows include inside the window, sorted. `calls.call_verb` passes
    them to the call's interval (`calls.call_verb`) to say whether the window
    is contiguous across them.

    `entities_left_out` counts the entities of the narrowed input each
    reason leaves out, for each reason that leaves any out:
    `endpoint_missing` for an entity with no row in `window_start` or in
    `window_end` (one with no row inside the window included), then
    `zero_or_sign_crossing_base` and `non_finite`. With
    `len(entity_growths)` they make every entity in the narrowed input.
    `keys_left_out` names every one of them: those with no row in `window_start`, those with one
    there and none in `window_end`, and those whose change cannot be computed.
    `keys_at_zero` names, by endpoint year, the entities with no row in it whose value there
    counts as zero, those no change can be computed for among them.
    `reporter_cells` contains one reporter cell per row of `frame`, which names
    the overlapping reporters its value reads (`columnar.reported`) for a next verb.
    None when no cell names any beside the member it shows.
    """

    frame: Frame
    resolved_unit: UnitCell | None
    facet_selections: tuple[FacetSelection, ...]
    warnings: tuple[str, ...]
    window_start: str
    window_end: str
    entity_growths: tuple[EntityGrowth, ...]
    observed_periods: tuple[str, ...] = ()
    change: GrowthChange = "relative"
    exclusions: Exclusions = field(default_factory=Exclusions)
    entities_left_out: dict[ExclusionReason, int] = field(default_factory=dict)
    keys_left_out: Mapping[GapReason, tuple[KeyPairs, ...]] = field(
        default_factory=dict, repr=False, metadata={NOT_A_FACT: True}
    )
    keys_at_zero: Mapping[str, tuple[KeyPairs, ...]] = field(
        default_factory=dict, repr=False, metadata={NOT_A_FACT: True}
    )
    reporter_cells: pa.Array | None = field(default=None, repr=False, metadata={NOT_A_FACT: True})


def _indices(positions: Iterable[int]) -> pa.Array:
    """`positions` as an `int64` array `take` accepts, empty included."""
    return pa.array(positions, pa.int64())


def _group_rows(
    indices: Sequence[int], groups: Groups, *, without: Collection[int] = ()
) -> pa.Array:
    """The row positions of every group in `indices`, for a table whose
    groups are contiguous runs in `groups.offsets` order, less those of `without`."""
    return _indices(
        row
        for index in indices
        for row in range(groups.offsets[index], groups.offsets[index + 1])
        if row not in without
    )


def _at_zero(
    windowed: pa.Table,
    zeros: ZeroYears | None,
    *,
    lines_by: Sequence[str],
    entity_by: Sequence[str],
    window: tuple[str, str],
) -> tuple[pa.Table, dict[str, tuple[KeyPairs, ...]]]:
    """One row of zero for each entity of `windowed` and year of `window` it has no row in, where
    `zeros` counts that year for every line of the entity, its cells of `lines_by`, and the
    entities by that year. Each is the entity's first row with the year and the value changed."""
    of_lines, _ = zero_years(windowed, lines_by, zeros, window=(int(window[0]), int(window[1])))
    if not of_lines:
        return windowed.slice(0, 0), {}
    counted: dict[KeyPairs, frozenset[int]] = {}
    for line in keys_of(windowed, lines_by):
        cells = dict(line)
        key = tuple((column, cells[column]) for column in entity_by)
        years = of_lines.get(line, frozenset())
        counted[key] = counted[key] & years if key in counted else years
    groups = group_rows(windowed, entity_by)
    named = [
        tuple(zip(entity_by, cells, strict=True))
        for cells in zip(*(groups.keys.column(each).to_pylist() for each in entity_by), strict=True)
    ] or [()]
    periods = windowed.column(TIME_PERIOD_COLUMN).to_pylist()
    added: list[pa.Table] = []
    at_zero: dict[str, tuple[KeyPairs, ...]] = {}
    for year in dict.fromkeys(window):
        lacking = [
            index
            for index, key in enumerate(named)
            if int(year) in counted[key]
            and year not in periods[groups.offsets[index] : groups.offsets[index + 1]]
        ]
        if not lacking:
            continue
        rows = windowed.take(_indices(groups.offsets[index] for index in lacking))
        for column, value in ((TIME_PERIOD_COLUMN, year), (VALUE_COLUMN, 0.0)):
            cells = pa.array([value] * len(lacking), rows.schema.field(column).type)
            rows = rows.set_column(rows.schema.get_field_index(column), column, cells)
        added.append(rows)
        at_zero[year] = tuple(sorted(named[index] for index in lacking))
    return pa.concat_tables(added) if added else windowed.slice(0, 0), at_zero


def _endpoints_missing(
    table: pa.Table,
    windowed: pa.Table,
    groups: Groups,
    *,
    entity_by: Sequence[str],
    window_start: str,
    window_end: str,
) -> GrowthEndpointsMissingError:
    """The refusal for a call where no group of `windowed` has both
    endpoints, counted over every entity in `table` (the narrowed input before
    windowing)."""
    entity_count = group_rows(table, entity_by).count
    periods = cast("list[str]", windowed.column(TIME_PERIOD_COLUMN).to_pylist())
    # One year set per entity with an in-window row, in sorted entity order.
    held = [set(periods[start:end]) for start, end in pairwise(groups.offsets)]
    shared = sorted(set.intersection(*held)) if held else []
    if len(shared) > 1:
        suggested: tuple[str, str] | tuple[()] = (shared[0], shared[-1])
    else:
        # `max` keeps the first of equally wide spans.
        first, last = max(
            ((min(years), max(years)) for years in held),
            key=lambda span: int(span[1]) - int(span[0]),
            default=("", ""),
        )
        suggested = (first, last) if first != last else ()
    return GrowthEndpointsMissingError(
        window_start=window_start,
        window_end=window_end,
        entity_count=entity_count,
        missing_start=entity_count - sum(window_start in years for years in held),
        missing_end=entity_count - sum(window_end in years for years in held),
        suggested_window=suggested,
        suggested_window_entities=sum(
            bool(suggested) and set(suggested) <= years for years in held
        ),
    )


def run_growth(
    frame: Frame,
    *,
    window_start: str,
    window_end: str,
    entity_by: Sequence[str],
    change: GrowthChange = "relative",
    pinned_unit: UnitCell | None = None,
    overlapping_reporters: frozenset[str] = frozenset(),
    zeros: ZeroYears | None = None,
) -> GrowthResult:
    """Compute each entity's growth across `[window_start, window_end]`
    (whole calendar years) -- a relative rate or an absolute change per
    `change`. See the module docstring for the endpoint and non-finite-base
    policies. See each raised exception's docstring for its refusal
    condition. An `entity_by` ISO code column whose window rows read
    `untyped` for more than one place refuses
    (`aggregate.refuse_untyped_code_groups`), since those places would grow
    as one observation group.
    `overlapping_reporters` names the member provenances whose accounts overlap. Each row's
    reporter cell continues those its `window_end` row read, the current period
    (`columnar.agreed_cells`). A growth rate adds none.
    `zeros` gives the years without a row that count as zero at an endpoint, `None` none.
    """
    stat_var = require_single_stat_var(frame)
    entity_by = validate_entity_columns(frame, entity_by)
    # `exclude_unitless=True`: `resolved.unit` is one frame-wide label for
    # every entity's growth rate. An entity whose rows leave `unit` unbound
    # fully is excluded. A wholly-unitless entity never becomes a group in
    # the output, only surfaced as a row-count warning. A partially-unitless
    # entity is computed when its unit-bound rows include both endpoints and
    # excluded as `endpoint_missing` otherwise.
    table, resolved, exclusions = narrow_and_resolve(
        frame, pinned_unit=pinned_unit, exclude_unitless=True
    )

    expected_years = [str(year) for year in range(int(window_start), int(window_end) + 1)]

    in_window = in_periods(table, expected_years)
    exclusions = record_exclusion(
        exclusions,
        frame=frame,
        reason="outside_window",
        dropped=table.filter(array_kernel("invert", in_window)),
    )
    # Sorted by entity then period, so groups come out in sorted entity order
    # and each group's rows in period order. Role values are never null, and
    # Arrow orders strings by UTF-8 bytes, which is code-point order.
    in_order: list[tuple[str, Literal["ascending", "descending"]]] = [
        (column, "ascending") for column in (*entity_by, TIME_PERIOD_COLUMN)
    ]
    windowed = table.filter(in_window).sort_by(in_order)

    refuse_untyped_code_groups(frame, dict.fromkeys(entity_by, "entity_by"), table=windowed)
    if not keys_unique(windowed, (*entity_by, TIME_PERIOD_COLUMN)):
        raise GrowthAmbiguousEntityError(
            entity_by=entity_by, available=available_entity_columns(frame)
        )

    zero_rows, keys_at_zero = _at_zero(
        windowed,
        zeros,
        lines_by=tuple(dict.fromkeys((STAT_VAR_COLUMN, *entity_roles(frame), *entity_by))),
        entity_by=entity_by,
        window=(window_start, window_end),
    )
    if keys_at_zero:
        windowed = pa.concat_tables([windowed, zero_rows]).sort_by(in_order)

    # With one row per period in period order, a group has both endpoints
    # exactly when its first row is `window_start` and its last `window_end`.
    groups = group_rows(windowed, entity_by)
    periods = windowed.column(TIME_PERIOD_COLUMN)
    firsts = periods.take(_indices(groups.offsets[:-1])).to_pylist()
    lasts = periods.take(_indices(end - 1 for end in groups.offsets[1:])).to_pylist()
    kept = [
        index
        for index in range(groups.count)
        if firsts[index] == window_start and lasts[index] == window_end
    ]
    if not kept:
        raise _endpoints_missing(
            table,
            windowed,
            groups,
            entity_by=entity_by,
            window_start=window_start,
            window_end=window_end,
        )

    keys = (
        list(zip(*(groups.keys.column(column).to_pylist() for column in entity_by), strict=True))
        if entity_by
        else [()]
    )
    # The rows of zero are none of the input's, so no exclusion counts them.
    zero_at = {
        groups.offsets[index] if year == window_start else groups.offsets[index + 1] - 1
        for year, of_year in ((year, set(named)) for year, named in keys_at_zero.items())
        for index, key in enumerate(keys)
        if tuple(zip(entity_by, key, strict=True)) in of_year
    }

    kept_set = set(kept)
    exclusions = record_exclusion(
        exclusions,
        frame=frame,
        reason="endpoint_missing",
        dropped=windowed.take(
            _group_rows(
                [index for index in range(groups.count) if index not in kept_set],
                groups,
                without=zero_at,
            )
        ),
    )

    values = windowed.column(VALUE_COLUMN)
    starts_at = cast(
        "list[float]", values.take(_indices(groups.offsets[index] for index in kept)).to_pylist()
    )
    ends_at = cast(
        "list[float]",
        values.take(_indices(groups.offsets[index + 1] - 1 for index in kept)).to_pylist(),
    )

    entity_growths: list[EntityGrowth] = []
    computed: list[int] = []
    undefined_base: list[int] = []
    non_finite: list[int] = []
    for index, value_start, value_end in zip(kept, starts_at, ends_at, strict=True):
        if change == "relative":
            falls_to_zero = zeros is not None and value_start > 0.0 and value_end == 0.0
            if not falls_to_zero and (
                value_start == 0.0 or value_end == 0.0 or (value_start < 0) != (value_end < 0)
            ):
                undefined_base.append(index)
                continue
            growth_rate = (value_end - value_start) / value_start
        else:
            # `change == "absolute"`: subtraction is defined over a zero or
            # sign-crossing base, so the relative-only check above does not
            # apply here.
            growth_rate = value_end - value_start
        if not math.isfinite(growth_rate):
            non_finite.append(index)
            continue
        # Normalised here, at the engine boundary, not left to the digest's
        # render-time `+ 0.0` -- signed zero is an engine-level
        # invariant this toolkit states for every verb, not a render patch.
        growth_rate += 0.0

        computed.append(index)
        size = groups.offsets[index + 1] - groups.offsets[index]
        entity_growths.append(
            EntityGrowth(
                entity_key=tuple(zip(entity_by, cast("tuple[str, ...]", keys[index]), strict=True)),
                value_start=value_start,
                value_end=value_end,
                growth_rate=growth_rate,
                realised_coverage_fraction=size / len(expected_years),
            )
        )

    if not computed:
        raise GrowthNonFiniteResultError(
            entity_count=len(kept),
            zero_or_sign_crossing_base=len(undefined_base),
            non_finite=len(non_finite),
        )
    exclusions = record_exclusion(
        exclusions,
        frame=frame,
        reason="zero_or_sign_crossing_base",
        dropped=windowed.take(_group_rows(undefined_base, groups, without=zero_at)),
    )
    exclusions = record_exclusion(
        exclusions,
        frame=frame,
        reason="non_finite",
        dropped=windowed.take(_group_rows(non_finite, groups, without=zero_at)),
    )
    computed_rows = windowed.take(_group_rows(computed, groups))

    warnings = resolved.warnings
    gapped = sum(growth.realised_coverage_fraction < 1.0 for growth in entity_growths)
    if gapped:
        warnings = (
            *warnings,
            f"{gapped} of {len(entity_growths)} entit(y/ies) have no row in some year between "
            f"{window_start} and {window_end}; growth reads only the two endpoint years, "
            "so those gaps do not change their values",
        )

    def named(indices: Iterable[int]) -> tuple[KeyPairs, ...]:
        return tuple(
            tuple(zip(entity_by, cast("tuple[str, ...]", keys[index]), strict=True))
            for index in sorted(indices)
        )

    started = [index for index in range(groups.count) if firsts[index] == window_start]
    with_a_start = frozenset(named(started))
    keys_left_out: dict[GapReason, tuple[KeyPairs, ...]] = {
        "first_year_missing": tuple(
            key for key in keys_of(table, entity_by) if key not in with_a_start
        ),
        "last_year_missing": named(index for index in started if index not in kept_set),
        "no_rate": named((*undefined_base, *non_finite)),
    }

    count = len(entity_growths)
    columns: dict[str, pa.Array | pa.ChunkedArray] = {
        STAT_VAR_COLUMN: repeated(stat_var, count),
        TIME_PERIOD_COLUMN: repeated(span_label([window_start, window_end]), count),
        VALUE_COLUMN: pa.array([growth.growth_rate for growth in entity_growths], pa.float64()),
        **{column: groups.keys.column(column).take(computed) for column in entity_by},
        **facet_columns(resolved.facet_selections, count=count),
        # A growth row reads its two endpoint rows alone, so it keeps the members they name.
        **attribute_column(
            agreed_cells(
                row_cells(windowed, _indices(groups.offsets[index] for index in computed)),
                row_cells(windowed, _indices(groups.offsets[index + 1] - 1 for index in computed)),
                overlapping=overlapping_reporters,
                carried=(1,),
            )
        ),
    }
    # A relative growth rate is a fraction of its start value, regardless of the input unit:
    # `resolved.unit` selected which input rows this entity's `value_start`/`value_end` were
    # read from, and the ratio of those two values cancels it. An absolute change keeps the
    # input's unit -- it is that unit's value, subtracted -- which is `None` when the
    # input itself was unitless, and `Percent` over a share_of result.
    columns[UNIT_COLUMN] = (
        unit_column(computed_rows, count=count)
        if change == "absolute"
        else unit_cell_array(RELATIVE_CHANGE_UNIT, count)
    )
    output_frame, reporter_cells = reported(
        frame_keeping_role_types(columns, role_keys=entity_by, source=frame)
    )

    return GrowthResult(
        frame=output_frame,
        resolved_unit=resolved.unit,
        facet_selections=resolved.facet_selections,
        warnings=warnings,
        window_start=window_start,
        window_end=window_end,
        entity_growths=tuple(entity_growths),
        observed_periods=tuple(distinct(computed_rows, TIME_PERIOD_COLUMN)),
        change=change,
        exclusions=exclusions,
        entities_left_out={
            reason: count
            for reason, count in (
                ("endpoint_missing", group_rows(table, entity_by).count - len(kept)),
                ("zero_or_sign_crossing_base", len(undefined_base)),
                ("non_finite", len(non_finite)),
            )
            if count
        },
        keys_left_out=keys_left_out,
        keys_at_zero=keys_at_zero,
        reporter_cells=reporter_cells,
    )
