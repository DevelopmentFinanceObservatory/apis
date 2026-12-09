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
it under `dfo_analysis_engine.unit_refs.RELATIVE_CHANGE_UNIT`, a distinct unit,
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

Each output row's `time_period` is the window as a span,
`span_label([window_start, window_end])` (`2018/2022`), so two growth results
over different windows include different labels.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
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

from dfo_analysis_engine.engine.aggregate import refuse_untyped_code_groups
from dfo_analysis_engine.engine.columnar import (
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
from dfo_analysis_engine.engine.common import (
    NOT_A_FACT,
    ExclusionReason,
    Exclusions,
    FacetSelection,
    ResolvedUnitAndFacets,
    available_entity_columns,
    facet_columns,
    frame_keeping_role_types,
    narrow_and_resolve,
    record_exclusion,
    require_single_stat_var,
    validate_entity_columns,
)
from dfo_analysis_engine.time_grain import span_label
from dfo_analysis_engine.unit_refs import RELATIVE_CHANGE_UNIT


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
    `dfo_analysis_engine.engine.aggregate.GroupSummary` follows.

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
    """Everything `dfo_analysis_engine.calls.call_verb` needs to mint identity, write the store,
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
    `reporter_cells` contains one reporter cell per row of `frame`, which names
    the overlapping reporters its value reads (`columnar.reported`) for a next verb.
    None when no cell names any beside the member it shows.
    `measure_is_count` is whether the input's values are counts, as its roots state
    (`calls.CarriedFacts.measure_is_count`), None where none states it. It describes the
    measure the growth read, whose unit `resolved_unit` names; the growth rate is no count.
    """

    frame: Frame
    resolved_unit: UnitCell | None
    measure_is_count: bool | None = None
    facet_selections: tuple[FacetSelection, ...]
    warnings: tuple[str, ...]
    window_start: str
    window_end: str
    entity_growths: tuple[EntityGrowth, ...]
    observed_periods: tuple[str, ...] = ()
    change: GrowthChange = "relative"
    exclusions: Exclusions = field(default_factory=Exclusions)
    entities_left_out: dict[ExclusionReason, int] = field(default_factory=dict)
    reporter_cells: pa.Array | None = field(default=None, repr=False, metadata={NOT_A_FACT: True})


def _indices(positions: Iterable[int]) -> pa.Array:
    """`positions` as an `int64` array `take` accepts, empty included."""
    return pa.array(positions, pa.int64())


def _group_rows(indices: Sequence[int], groups: Groups) -> pa.Array:
    """The row positions of every group in `indices`, for a table whose
    groups are contiguous runs in `groups.offsets` order."""
    return _indices(
        row for index in indices for row in range(groups.offsets[index], groups.offsets[index + 1])
    )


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


@dataclass(frozen=True, kw_only=True)
class _Endpoints:
    """What every change of a growth reads: the frame narrowed to its unit (`table`,
    `resolved`, `exclusions`), its in-window rows by entity (`windowed`, `groups`), the
    positions of the groups with both endpoints (`kept`), and their start and end values."""

    stat_var: str
    entity_by: Sequence[str]
    table: pa.Table
    resolved: ResolvedUnitAndFacets
    exclusions: Exclusions
    windowed: pa.Table
    groups: Groups
    expected_years: list[str]
    kept: list[int]
    starts_at: list[float]
    ends_at: list[float]


def _read_endpoints(
    frame: Frame,
    *,
    window_start: str,
    window_end: str,
    entity_by: Sequence[str],
    pinned_unit: UnitCell | None,
) -> _Endpoints:
    """The endpoints every change of a growth over `frame` reads, or the refusal they give
    whatever the change."""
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
    windowed = table.filter(in_window).sort_by(
        [(column, "ascending") for column in (*entity_by, TIME_PERIOD_COLUMN)]
    )

    refuse_untyped_code_groups(frame, dict.fromkeys(entity_by, "entity_by"), table=windowed)
    if not keys_unique(windowed, (*entity_by, TIME_PERIOD_COLUMN)):
        raise GrowthAmbiguousEntityError(
            entity_by=entity_by, available=available_entity_columns(frame)
        )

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

    values = windowed.column(VALUE_COLUMN)
    return _Endpoints(
        stat_var=stat_var,
        entity_by=entity_by,
        table=table,
        resolved=resolved,
        exclusions=exclusions,
        windowed=windowed,
        groups=groups,
        expected_years=expected_years,
        kept=kept,
        starts_at=cast(
            "list[float]",
            values.take(_indices(groups.offsets[index] for index in kept)).to_pylist(),
        ),
        ends_at=cast(
            "list[float]",
            values.take(_indices(groups.offsets[index + 1] - 1 for index in kept)).to_pylist(),
        ),
    )


@dataclass(frozen=True, kw_only=True)
class _Grown:
    """A change over a growth's endpoints: each computed group's position with its start,
    end and growth value, and the positions of the groups left out for a zero or
    sign-crossing base and for a non-finite value."""

    computed: list[tuple[int, float, float, float]]
    undefined_base: list[int]
    non_finite: list[int]


def _grow(endpoints: _Endpoints, change: GrowthChange) -> _Grown:
    """Each kept group's growth under `change`, or the refusal when none is finite.

    Raises:
        GrowthNonFiniteResultError: no kept group has a finite value under `change`.
    """
    computed: list[tuple[int, float, float, float]] = []
    undefined_base: list[int] = []
    non_finite: list[int] = []
    for index, value_start, value_end in zip(
        endpoints.kept, endpoints.starts_at, endpoints.ends_at, strict=True
    ):
        if change == "relative":
            if value_start == 0.0 or value_end == 0.0 or (value_start < 0) != (value_end < 0):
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
        computed.append((index, value_start, value_end, growth_rate + 0.0))
    if not computed:
        raise GrowthNonFiniteResultError(
            entity_count=len(endpoints.kept),
            zero_or_sign_crossing_base=len(undefined_base),
            non_finite=len(non_finite),
        )
    return _Grown(computed=computed, undefined_base=undefined_base, non_finite=non_finite)


def growth_refusals(
    frame: Frame,
    *,
    window_start: str,
    window_end: str,
    entity_by: Sequence[str],
    changes: Sequence[GrowthChange],
    pinned_unit: UnitCell | None = None,
) -> dict[GrowthChange, GrowthNonFiniteResultError | None]:
    """For each of `changes`, the error `run_growth` raises over the same arguments, None
    where it computes, read from one pass over `frame`'s rows. Every error but
    `GrowthNonFiniteResultError` is read before the change matters, so it is raised here for
    all of `changes`. After the endpoints, `run_growth` builds its result from the groups it
    computed and refuses nothing more, so these are the outcomes of a run of each change.

    Raises:
        Every error `run_growth` raises but `GrowthNonFiniteResultError`.
    """
    endpoints = _read_endpoints(
        frame,
        window_start=window_start,
        window_end=window_end,
        entity_by=entity_by,
        pinned_unit=pinned_unit,
    )
    refusals: dict[GrowthChange, GrowthNonFiniteResultError | None] = {}
    for change in changes:
        try:
            _grow(endpoints, change)
        except GrowthNonFiniteResultError as refused:
            refusals[change] = refused
        else:
            refusals[change] = None
    return refusals


def run_growth(
    frame: Frame,
    *,
    window_start: str,
    window_end: str,
    entity_by: Sequence[str],
    change: GrowthChange = "relative",
    pinned_unit: UnitCell | None = None,
    overlapping_reporters: frozenset[str] = frozenset(),
    measure_is_count: bool | None = None,
) -> GrowthResult:
    """Compute each entity's growth across `[window_start, window_end]`
    (whole calendar years) -- a relative rate or an absolute change per
    `change`. See the module docstring for the endpoint and non-finite-base
    policies. See each raised exception's docstring for its refusal
    condition. An `entity_by` ISO code column whose window rows read
    `untyped` for more than one place refuses
    (`aggregate.refuse_untyped_code_groups`), since those places would grow
    as one observation group. Every refusal is raised before the result is built
    (`growth_refusals`).
    `overlapping_reporters` names the member provenances whose accounts overlap. Each row's
    reporter cell continues those its `window_end` row read, the current period
    (`columnar.agreed_cells`). A growth rate adds none.
    `measure_is_count` is whether `frame`'s values are counts, which the result states as given
    (`GrowthResult.measure_is_count`).
    """
    endpoints = _read_endpoints(
        frame,
        window_start=window_start,
        window_end=window_end,
        entity_by=entity_by,
        pinned_unit=pinned_unit,
    )
    grown = _grow(endpoints, change)
    stat_var, entity_by = endpoints.stat_var, endpoints.entity_by
    table, resolved, windowed, groups = (
        endpoints.table,
        endpoints.resolved,
        endpoints.windowed,
        endpoints.groups,
    )
    kept_set = set(endpoints.kept)
    exclusions = record_exclusion(
        endpoints.exclusions,
        frame=frame,
        reason="endpoint_missing",
        dropped=windowed.take(
            _group_rows([index for index in range(groups.count) if index not in kept_set], groups)
        ),
    )

    keys = (
        list(zip(*(groups.keys.column(column).to_pylist() for column in entity_by), strict=True))
        if entity_by
        else [()]
    )
    computed = [index for index, *_ in grown.computed]
    undefined_base, non_finite = grown.undefined_base, grown.non_finite
    entity_growths = [
        EntityGrowth(
            entity_key=tuple(zip(entity_by, cast("tuple[str, ...]", keys[index]), strict=True)),
            value_start=value_start,
            value_end=value_end,
            growth_rate=growth_rate,
            realised_coverage_fraction=(groups.offsets[index + 1] - groups.offsets[index])
            / len(endpoints.expected_years),
        )
        for index, value_start, value_end, growth_rate in grown.computed
    ]
    exclusions = record_exclusion(
        exclusions,
        frame=frame,
        reason="zero_or_sign_crossing_base",
        dropped=windowed.take(_group_rows(undefined_base, groups)),
    )
    exclusions = record_exclusion(
        exclusions,
        frame=frame,
        reason="non_finite",
        dropped=windowed.take(_group_rows(non_finite, groups)),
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
        measure_is_count=measure_is_count,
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
                ("endpoint_missing", group_rows(table, entity_by).count - len(endpoints.kept)),
                ("zero_or_sign_crossing_base", len(undefined_base)),
                ("non_finite", len(non_finite)),
            )
            if count
        },
        reporter_cells=reporter_cells,
    )
