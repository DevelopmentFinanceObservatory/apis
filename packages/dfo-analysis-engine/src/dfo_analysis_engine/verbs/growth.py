"""The `growth` engine: each entity's change across a window, read from its two endpoint years.

`relative` is the total change as a fraction of the start value, not a compound annual rate, and has
a separate unit so it never pairs with a share. It is undefined on a zero or sign-crossing base,
which `absolute` allows.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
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
    facet_columns,
    frame_keeping_role_types,
    narrow_and_resolve,
    record_exclusion,
    require_single_stat_var,
    validate_entity_columns,
)
from dfo_analysis_engine.kernel.keys import MissingYears, keys_of
from dfo_analysis_engine.verbs.aggregate import refuse_untyped_code_groups
from dfo_analysis_engine.verbs.side_read import SideRead, described, same_names
from dfo_analysis_engine.vocabulary.time_grain import span_label
from dfo_analysis_engine.vocabulary.unit_refs import RELATIVE_CHANGE_UNIT


class GrowthEndpointsMissingError(Exception):
    """No entity has a row in both endpoint years.

    An entity lacking both counts in `missing_start` and `missing_end`. `suggested_window` is `()`
    when no entity has two years inside the window.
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
    """`entity_by` does not identify one row per period inside the window."""

    def __init__(self, *, entity_by: Sequence[str], available: Sequence[str]) -> None:
        self.entity_by = tuple(entity_by)
        self.available = tuple(available)
        super().__init__(
            f"entity_by {self.entity_by!r} does not uniquely identify one row per time_period"
        )


class GrowthNonFiniteResultError(Exception):
    """No entity with both endpoints has a finite growth value. The two counts make `entity_count`."""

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


GrowthChange = Literal["relative", "absolute"]


@dataclass(frozen=True, kw_only=True)
class EntityGrowth:
    """One entity's growth. `growth_rate` is an absolute change under `change="absolute"`."""

    entity_key: tuple[tuple[str, str], ...]
    value_start: float
    value_end: float
    growth_rate: float
    realised_coverage_fraction: float


@dataclass(frozen=True, kw_only=True)
class GrowthResult:
    """What `call_verb` needs of a `growth`."""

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
    reads: tuple[SideRead, ...] = field(repr=False, metadata={NOT_A_FACT: True})


def _indices(positions: Iterable[int]) -> pa.Array:
    return pa.array(positions, pa.int64())


def _group_rows(
    indices: Sequence[int], groups: Groups, *, without: Collection[int] = ()
) -> pa.Array:
    return _indices(
        row
        for index in indices
        for row in range(groups.offsets[index], groups.offsets[index + 1])
        if row not in without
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
    """The refusal when no group has both endpoints, counted over every entity in `table`, the input
    before windowing.
    """
    entity_count = group_rows(table, entity_by).count
    periods = cast("list[str]", windowed.column(TIME_PERIOD_COLUMN).to_pylist())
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
    missing_in: Callable[[pa.Table], MissingYears | None] = lambda _: None,
) -> GrowthResult:
    """Compute each entity's growth across `[window_start, window_end]`.

    A row's reporter cell continues that of its `window_end` row.
    """
    stat_var = require_single_stat_var(frame)
    entity_by = validate_entity_columns(frame, entity_by)
    # `exclude_unitless=True` since `resolved.unit` labels every entity's result.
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
    # Groups must come out in sorted entity order, each in period order.
    in_order: list[tuple[str, Literal["ascending", "descending"]]] = [
        (column, "ascending") for column in (*entity_by, TIME_PERIOD_COLUMN)
    ]
    windowed = table.filter(in_window).sort_by(in_order)

    refuse_untyped_code_groups(frame, dict.fromkeys(entity_by, "entity_by"), table=windowed)
    if not keys_unique(windowed, (*entity_by, TIME_PERIOD_COLUMN)):
        raise GrowthAmbiguousEntityError(
            entity_by=entity_by, available=available_entity_columns(frame)
        )

    missing = missing_in(windowed)
    keys_at_zero = {} if missing is None else missing.at_zero
    if missing is not None and missing.rows is not None:
        windowed = pa.concat_tables([windowed, missing.rows]).sort_by(in_order)

    # A group has both endpoints exactly when its first row is `window_start` and its last
    # `window_end`.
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
            falls_to_zero = missing is not None and value_start > 0.0 and value_end == 0.0
            if not falls_to_zero and (
                value_start == 0.0 or value_end == 0.0 or (value_start < 0) != (value_end < 0)
            ):
                undefined_base.append(index)
                continue
            growth_rate = (value_end - value_start) / value_start
        else:
            growth_rate = value_end - value_start
        if not math.isfinite(growth_rate):
            non_finite.append(index)
            continue
        # Normalise `-0.0` here, as every verb does.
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
        **attribute_column(
            agreed_cells(
                row_cells(windowed, _indices(groups.offsets[index] for index in computed)),
                row_cells(windowed, _indices(groups.offsets[index + 1] - 1 for index in computed)),
                overlapping=overlapping_reporters,
                carried=(1,),
            )
        ),
    }
    # A relative rate cancels the input unit. An absolute change keeps it.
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
        reads=(
            SideRead(
                slot="frame_ref",
                rows=described(frame, computed_rows),
                names=same_names(entity_by),
            ),
        ),
    )
