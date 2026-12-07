"""Builds the `series-statistics/1` Parquet artefact for a materialised `Frame`.

Each output row groups frame rows that share every column except `time_period`, `value`,
and `status`, in first-appearance order. Arrow performs grouping and reductions. The output
builds `entities` and canonical JSON `facet` from each group's first row. Unit cells use
`dfo_frame_grammar.unit_codes`.

`SeriesStatisticsSink` also folds written tables into `SeriesFigures`. Its counts cover
version-wide counts for groups reaching the latest period, groups per source and unit, span
and grain, role entities and variables, and estimated and provisional values. Status counts
class each group's `measurementMethod` and, when no method is stated, its provenance through
`dfo_data_tools.indexes.source_facts.method_status`. When estimates continue a reported group
(`FacetSelection.continued_by`), the file has a row for each method but the counts include the
group once.

`summarise_series` folds the same tables into a `SeriesSummary` without retaining tables or
entities. It answers continuation-dependent counts for any set of continuations
(`SeriesSummary.counted`), so a caller can release the frame first.
"""

from __future__ import annotations

import decimal
import io
import json
import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Literal, cast

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from dfo_frame_grammar import (
    TimePeriod,
    UnitCell,
    parse_time_period,
    unit_cell_to_json,
    unit_cells,
    unit_codes,
)

from dfo_data_tools.indexes.source_facts.held_back import source_of
from dfo_data_tools.indexes.source_facts.member_folds import is_projection, reported_sources
from dfo_data_tools.indexes.source_facts.method_status import StatusClass, method_status_classes
from dfo_data_tools.materialise.frames.columnar import _as_dictionary_array, row_positions
from dfo_data_tools.materialise.frames.frame_build import Frame
from dfo_data_tools.materialise.vocabulary.continued_series import (
    ContinuedSeries,
    continuation_leads,
)
from dfo_data_tools.platform.vocabulary.columns import (
    PROVENANCE_COLUMN,
    REPORTING_ORGANISATION_COLUMN,
)

_STAT_VAR_COLUMN = "stat_var"
_TIME_PERIOD_COLUMN = "time_period"
_VALUE_COLUMN = "value"
_UNIT_COLUMN = "unit"
_STATUS_COLUMN = "status"
_MEASUREMENT_METHOD_COLUMN = "measurementMethod"

# `derive_columns` reserves these fixed columns. Remaining columns are
# alphabetically sorted role-property dcids.
_FIXED_COLUMNS: frozenset[str] = frozenset(
    {
        _STAT_VAR_COLUMN,
        _TIME_PERIOD_COLUMN,
        _VALUE_COLUMN,
        _UNIT_COLUMN,
        _STATUS_COLUMN,
        _MEASUREMENT_METHOD_COLUMN,
        PROVENANCE_COLUMN,
        REPORTING_ORGANISATION_COLUMN,
    }
)

# 60-digit Decimal precision keeps realistic observation subtraction exact.
_CHANGE_DECIMAL_PRECISION = 60

# A null grain cell keys as this string, outside grain values. Output values come
# from the source frame.
_NULL_SENTINEL = "\x00"

# The largest observation group-key code `_series_ids` builds before it re-codes the key densely.
_SERIES_KEY_LIMIT = 2**62

# An Arrow `group_by` aggregate: a column and the function reducing it.
_Aggregate = tuple[str, Literal["first", "last", "count", "min", "sum"]]

SERIES_STATISTICS_SCHEMA_ID = "series-statistics/1"

_ENTITY_TYPE = pa.struct(
    [
        pa.field("role", pa.string(), nullable=False),
        pa.field("ref", pa.string(), nullable=False),
    ]
)

# `dfo.schema` becomes Parquet key-value metadata for readers.
SERIES_STATISTICS_SCHEMA = pa.schema(
    [
        pa.field("stat_var", pa.string(), nullable=False),
        pa.field(
            "entities",
            pa.list_(pa.field("item", _ENTITY_TYPE, nullable=False)),
            nullable=False,
        ),
        pa.field("facet", pa.string(), nullable=False),
        pa.field("observations", pa.int64(), nullable=False),
        pa.field("first_value", pa.float64(), nullable=False),
        pa.field("latest_value", pa.float64(), nullable=False),
        pa.field("minimum_value", pa.float64(), nullable=False),
        pa.field("maximum_value", pa.float64(), nullable=False),
        pa.field("first_period", pa.string(), nullable=False),
        pa.field("latest_period", pa.string(), nullable=False),
        pa.field("minimum_period", pa.string(), nullable=False),
        pa.field("maximum_period", pa.string(), nullable=False),
        pa.field("change_absolute", pa.float64(), nullable=True),
        pa.field("change_percent", pa.float64(), nullable=True),
    ],
    metadata={"dfo.schema": SERIES_STATISTICS_SCHEMA_ID},
)


def _normalise_zero(value: float) -> float:
    """Folds `-0.0` to `0.0`. Other floats pass through unchanged."""
    return value + 0.0


def _compute_change(
    *, first_value: float, latest_value: float
) -> tuple[float | None, float | None]:
    """Returns absolute and percentage change from first to latest value.

    Absolute change subtracts `Decimal(str(value))` operands at
    `_CHANGE_DECIMAL_PRECISION` precision to avoid binary-float error. An
    overflow returns `(None, None)`. Percentage change is unrounded and is
    `None` for a non-positive baseline or overflow.
    """
    with decimal.localcontext() as ctx:
        ctx.prec = _CHANGE_DECIMAL_PRECISION
        absolute = _normalise_zero(float(Decimal(str(latest_value)) - Decimal(str(first_value))))
    if not math.isfinite(absolute):
        return None, None
    percent = None if first_value <= 0 else absolute / abs(first_value) * 100
    if percent is not None and not math.isfinite(percent):
        percent = None
    return absolute, percent


def _contiguous(array: pa.Array | pa.ChunkedArray) -> pa.Array:
    """`array` as one Arrow array."""
    if isinstance(array, pa.ChunkedArray):
        return pa.concat_arrays(array.chunks)
    return array


def _int64(value: int) -> pa.Int64Scalar:
    return pa.scalar(value, type=pa.int64())


def _dense_codes(array: pa.Array) -> tuple[pa.Array, int]:
    """Int64 codes of `array`'s values, numbered from 0, and how many there are."""
    encoded = _as_dictionary_array(pc.dictionary_encode(array))
    return pc.cast(encoded.indices, pa.int64()), len(encoded.dictionary)


def _key_codes(array: pa.Array | pa.ChunkedArray) -> tuple[pa.Array, int]:
    """Dense codes of one grain column, and how many there are.

    Two cells share a code exactly when their string casts are equal, a null cell
    counting as `_NULL_SENTINEL`. Only the column's distinct values are cast and filled.
    """
    if array.type != pa.string():
        array = pc.cast(array, pa.string())
    encoded = _as_dictionary_array(pc.dictionary_encode(_contiguous(array), null_encoding="encode"))
    filled = cast(
        "pa.Array",
        pc.fill_null(encoded.dictionary, pa.scalar(_NULL_SENTINEL, type=pa.string())),
    )
    remap, count = _dense_codes(filled)
    return pc.take(remap, encoded.indices), count


def _series_ids(keys: Sequence[tuple[pa.Array, int]]) -> pa.Array:
    """Each row's observation group as a dense number, from its grain codes.

    The codes combine into one integer per row, re-coded densely whenever the next
    column would include the combined code past `_SERIES_KEY_LIMIT`.
    """
    combined, size = keys[0]
    for codes, count in keys[1:]:
        if size * count > _SERIES_KEY_LIMIT:
            combined, size = _dense_codes(combined)
        scaled = cast("pa.Array", pc.multiply(combined, _int64(count)))
        combined = cast("pa.Array", pc.add(scaled, codes))
        size *= count
    return _dense_codes(combined)[0]


def _period_ranks(time_period: pa.Array) -> tuple[pa.Array, pa.Array]:
    """Each row's period as its rank among the frame's distinct periods in ascending
    order, null for a null period, and the distinct periods in that order."""
    encoded = _as_dictionary_array(pc.dictionary_encode(time_period))
    periods = encoded.dictionary
    order = pc.sort_indices(periods)
    ranks = cast(
        "pa.Array",
        pc.subtract(pc.cast(pc.rank(periods, sort_keys="ascending"), pa.int64()), _int64(1)),
    )
    return pc.take(ranks, encoded.indices), pc.take(periods, order)


def _series_aggregates(
    keys: pa.Table,
    sort_keys: Sequence[tuple[str, Literal["ascending", "descending"]]],
    aggregates: Sequence[_Aggregate],
) -> pa.Table:
    """Apply `aggregates` to rows by the `series` key, ordered by `sort_keys` within each group.

    `keys` has the `series`, `period`, and `value` columns. An aggregate may also read
    `row`, each row's position in `keys`. Arrow's stable sort keeps frame order for ties,
    places NaN after numbers, and places nulls last. The result is sorted by the `series` key.
    """
    rows = pc.sort_indices(keys, sort_keys=[("series", "ascending"), *sort_keys])
    return (
        keys.take(rows)
        .append_column("row", rows)
        .group_by("series", use_threads=False)
        .aggregate(aggregates)
        .sort_by("series")
    )


def compute_series_statistics_table(frame: Frame) -> pa.Table:
    """Return one `SERIES_STATISTICS_SCHEMA` row per distinct `series` key.

    The key excludes `time_period`, `value`, and `status`. `_key_codes` encodes its columns
    as dense integers, using `_NULL_SENTINEL` for nulls. `_series_ids` combines those codes.
    `_period_ranks` ranks the distinct periods. Stable sorting by key, period, and original
    row position preserves frame order for ties. Min/max ties use the earliest period, then
    frame order. First/latest/min/max skip null cells, as Arrow's corresponding aggregates do.

    The `unit` key uses `unit_codes`, so refs, converted units, composed units, and empty
    cells remain distinct. Output values come from each key's first row. Python builds
    `entities` and canonical JSON `facet` once per key, converting the facet's `unit` through
    `unit_cell_to_json`. An empty frame returns an empty schema table.
    """
    columns = frame.columns
    table = frame.table
    row_count = table.num_rows

    if row_count == 0:
        return SERIES_STATISTICS_SCHEMA.empty_table()

    role_columns = tuple(c for c in columns if c not in _FIXED_COLUMNS)

    unit_column = table.column(_UNIT_COLUMN)
    codes = unit_codes(unit_column)
    units = unit_cells(unit_column, codes)

    series = _series_ids(
        [
            _key_codes(table.column(_STAT_VAR_COLUMN)),
            *(_key_codes(table.column(role)) for role in role_columns),
            _key_codes(codes.codes),
            _key_codes(table.column(_MEASUREMENT_METHOD_COLUMN)),
            _key_codes(table.column(PROVENANCE_COLUMN)),
        ]
    )
    period_ranks, periods = _period_ranks(_contiguous(table.column(_TIME_PERIOD_COLUMN)))
    keys = pa.table(
        {
            "series": series,
            "period": period_ranks,
            "value": _contiguous(table.column(_VALUE_COLUMN)),
        }
    )
    first_latest = _series_aggregates(
        keys,
        (("period", "ascending"),),
        (
            ("value", "first"),
            ("period", "first"),
            ("value", "last"),
            ("period", "last"),
            ("value", "count"),
            ("row", "min"),
        ),
    )
    firsts = (("value", "first"), ("period", "first"))
    minimum = _series_aggregates(keys, (("value", "ascending"), ("period", "ascending")), firsts)
    maximum = _series_aggregates(keys, (("value", "descending"), ("period", "ascending")), firsts)

    in_frame_order = pc.sort_indices(first_latest.column("row_min"))
    first_latest = first_latest.take(in_frame_order)
    minimum = minimum.take(in_frame_order)
    maximum = maximum.take(in_frame_order)

    representatives = first_latest.column("row_min")
    group_count = first_latest.num_rows

    def _column(name: str) -> pa.Array:
        return _contiguous(pc.take(table.column(name), representatives))

    def _values(aggregated: pa.Table, column: str) -> pa.Array:
        # Adding 0.0 folds `-0.0` to `0.0`, as `_normalise_zero` does.
        return pc.add(_contiguous(aggregated.column(column)), 0.0)

    def _periods(aggregated: pa.Table, column: str) -> pa.Array:
        return pc.cast(pc.take(periods, _contiguous(aggregated.column(column))), pa.string())

    # Arrow stubs mark `to_pylist()` values nullable. These casts reflect the frame's
    # sparse facet fields.
    rep_unit_code = cast("list[int]", pc.take(codes.codes, representatives).to_pylist())
    rep_measurement_method = cast(
        "list[str | None]", _column(_MEASUREMENT_METHOD_COLUMN).to_pylist()
    )
    rep_provenance = cast("list[str | None]", _column(PROVENANCE_COLUMN).to_pylist())

    facet_column: list[str] = []
    facets: dict[tuple[int, str | None, str | None], str] = {}
    for facet_key in zip(rep_unit_code, rep_measurement_method, rep_provenance, strict=True):
        if (facet_text := facets.get(facet_key)) is None:
            facet_text = facets[facet_key] = _facet_text(
                unit=units[facet_key[0]], method=facet_key[1], provenance=facet_key[2]
            )
        facet_column.append(facet_text)

    first_values = _values(first_latest, "value_first")
    latest_values = _values(first_latest, "value_last")
    observations = _contiguous(first_latest.column("value_count"))
    change_absolute, change_percent = _changes(
        first_values=cast("list[float]", first_values.to_pylist()),
        latest_values=cast("list[float]", latest_values.to_pylist()),
        observations=cast("list[int]", observations.to_pylist()),
    )

    return pa.Table.from_arrays(
        [
            pc.cast(_column(_STAT_VAR_COLUMN), pa.string()),
            _entities(
                [pc.cast(_column(role), pa.string()) for role in role_columns],
                roles=role_columns,
                group_count=group_count,
            ),
            pa.array(facet_column, type=pa.string()),
            pc.cast(observations, pa.int64()),
            first_values,
            latest_values,
            _values(minimum, "value_first"),
            _values(maximum, "value_first"),
            _periods(first_latest, "period_first"),
            _periods(first_latest, "period_last"),
            _periods(minimum, "period_first"),
            _periods(maximum, "period_first"),
            pa.array(change_absolute, type=pa.float64()),
            pa.array(change_percent, type=pa.float64()),
        ],
        schema=SERIES_STATISTICS_SCHEMA,
    )


def _entities(refs: Sequence[pa.Array], *, roles: Sequence[str], group_count: int) -> pa.Array:
    """The `entities` column: each observation group's `{role, ref}` items in `roles` order, `refs`
    with each role's ref per observation group."""
    width = len(roles)
    # Observation group `i`'s item for role `r` sits at `i * width + r` and reads `refs[r][i]`.
    items = pa.StructArray.from_arrays(
        [
            pa.array(list(roles) * group_count, type=pa.string()),
            pc.take(
                pa.concat_arrays([*refs, pa.array([], type=pa.string())]),
                pa.array(
                    [r * group_count + i for i in range(group_count) for r in range(width)],
                    type=pa.int64(),
                ),
            ),
        ],
        fields=list(_ENTITY_TYPE),
    )
    return pa.ListArray.from_arrays(
        pa.array([i * width for i in range(group_count + 1)], type=pa.int32()),
        items,
        type=SERIES_STATISTICS_SCHEMA.field("entities").type,
    )


def _facet_text(*, unit: UnitCell | None, method: str | None, provenance: str | None) -> str:
    """An observation group's canonical JSON facet: its unit through `unit_cell_to_json`, method and
    provenance, each present only when set."""
    facet: dict[str, object] = {}
    projected_unit = unit_cell_to_json(unit)
    if projected_unit is not None:
        facet["unit"] = projected_unit
    if method is not None:
        facet["measurementMethod"] = method
    if provenance is not None:
        facet["provenance"] = provenance
    return json.dumps(facet, sort_keys=True, separators=(",", ":"))


def _changes(
    *, first_values: list[float], latest_values: list[float], observations: list[int]
) -> tuple[list[float | None], list[float | None]]:
    """Each observation group's absolute and percentage change (`_compute_change`), both `None` when the
    group contains one observation."""
    change_absolute: list[float | None] = []
    change_percent: list[float | None] = []
    for first, latest, count in zip(first_values, latest_values, observations, strict=True):
        if count == 1:
            change_absolute.append(None)
            change_percent.append(None)
            continue
        absolute, percent = _compute_change(first_value=first, latest_value=latest)
        change_absolute.append(absolute)
        change_percent.append(percent)
    return change_absolute, change_percent


@dataclass(frozen=True, slots=True)
class StatusFigures:
    """How many values are estimated and how many provisional. Both are `None` unless
    every observation group's status is known (`count_statuses`)."""

    estimated: int | None
    provisional: int | None


def count_statuses(
    values_by_facet: Mapping[tuple[str | None, str | None], int],
    *,
    classes: Mapping[str, StatusClass],
    reported: frozenset[str],
) -> StatusFigures:
    """Counts estimated and provisional values from the values each `(measurementMethod,
    provenance)` pair produced.

    A method's status is its class in `classes`. A pair with no method is reported when
    its provenance is in `reported` (`member_folds.reported_sources`). A count is known only when
    every pair's status is: one unclassed method, or one method-less pair under another
    provenance, makes both counts `None`, so an unknown status never reads as 0.
    """
    totals: Counter[StatusClass] = Counter()
    for (method, provenance), values in values_by_facet.items():
        if method is None:
            status: StatusClass | None = "reported" if provenance in reported else None
        else:
            status = classes.get(method)
        if status is None:
            return StatusFigures(estimated=None, provisional=None)
        totals[status] += values
    return StatusFigures(estimated=totals["estimated"], provisional=totals["provisional"])


@dataclass(frozen=True, slots=True)
class EntityFigure:
    """One entity filling a role, and how many distinct variables have data for it."""

    ref: str
    variables: int


@dataclass(frozen=True, slots=True)
class RoleFigure:
    """The distinct entities filling one role column, in first-appearance order."""

    role: str
    values: tuple[EntityFigure, ...]

    @property
    def entities(self) -> int:
        """How many distinct entities fill the role."""
        return len(self.values)


@dataclass(frozen=True, slots=True)
class SourceUnitFigure:
    """The observation-group count for one source and unit.

    `source` is the observation group's `provenance` cell and `unit` its cell's JSON form
    (`unit_cell_to_json`). Each is `None` where the frame has none.
    """

    source: str | None
    unit: str | dict[str, object] | None
    series: int


@dataclass(frozen=True, slots=True)
class SeriesFigures:
    """A version's observation group numbers, folded from its statistics tables.

    `span` runs from the earliest first period's start to the latest period's end, at
    `grain` ("year", "month" or "day"). `latest_period` is the latest end any observation group
    reaches and `series_reaching_latest` how many reach it. These four are `None` when
    the version has no observation groups or their first and latest periods mix
    grains and cannot be ordered. `entities_by_role` and `by_source_unit` keep first-appearance
    order. Each entity counts distinct variables with data for it. `latest_by_source` maps each `(provenance cell, stat_var)` pair to the latest end
    any of its observation groups reaches across all grains. `actual_by_source`
    maps each pair with a non-projected row to its latest non-projected end.
    `projected_by_source` maps each pair with a projected row to its earliest
    projected start (`member_folds.is_projection`). A row is judged a projection by its
    source (`held_back.source_of`), the composite component serving its variable in a
    composite's frame, whose rows all include the composite's provenance.
    """

    series: int
    span: tuple[str, str] | None
    grain: str | None
    latest_period: str | None
    series_reaching_latest: int | None
    entities_by_role: tuple[RoleFigure, ...]
    by_source_unit: tuple[SourceUnitFigure, ...]
    status: StatusFigures
    latest_by_source: Mapping[tuple[str | None, str], str] = field(default_factory=dict)
    actual_by_source: Mapping[tuple[str | None, str], str] = field(default_factory=dict)
    projected_by_source: Mapping[tuple[str | None, str], str] = field(default_factory=dict)


def _series_identity(
    stat_var: str, entities: list[dict[str, str]], facet: Mapping[str, object]
) -> str:
    """A statistics row's observation group apart from its method: its variable, entities and facet
    without `measurementMethod`."""
    rest = {key: value for key, value in facet.items() if key != "measurementMethod"}
    return json.dumps([stat_var, entities, rest], sort_keys=True, separators=(",", ":"))


@dataclass
class _FiguresFold:
    """Running state for `SeriesFigures` across a version's statistics tables.

    A `series` key never spans tables, so its counts add. Variables and entities can recur
    across tables. Each role therefore tracks the variables with data for each ref. When
    `continuing` admits a row, `continued_series.continuation_leads` merges its values and
    latest period into the matching key from the method it continues. A row with no match
    starts a new key. `component_of` maps a composite member's variable to its component's
    provenance.
    """

    continuing: Sequence[ContinuedSeries]
    component_of: Mapping[str, str] = field(default_factory=dict)
    series: int = 0
    grains: set[str] = field(default_factory=set)
    start: str | None = None
    end: str | None = None
    reaching_end: int = 0
    entities: dict[str, dict[str, set[str]]] = field(default_factory=dict)
    source_units: Counter[tuple[str | None, str]] = field(default_factory=Counter)
    source_ends: dict[tuple[str | None, str], str] = field(default_factory=dict)
    actual_ends: dict[tuple[str | None, str], str] = field(default_factory=dict)
    projected_starts: dict[tuple[str | None, str], str] = field(default_factory=dict)
    units: dict[str, str | dict[str, object] | None] = field(default_factory=dict)
    values_by_facet: Counter[tuple[str | None, str | None]] = field(default_factory=Counter)

    def add(self, table: pa.Table) -> None:
        if not table.num_rows:
            return
        self._add_entities(table)
        periods: dict[str, TimePeriod] = {}

        def _period(text: str) -> TimePeriod:
            if (period := periods.get(text)) is None:
                period = periods[text] = parse_time_period(text)
            return period

        # Rows sharing a variable, facet, first and latest period, and observation group end add
        # alike, so each such group is folded once, in order of its first row. Arrow's
        # `group_by` does not keep its keys' order, so the groups are sorted by first row.
        groups = (
            pa.table(
                {
                    "stat_var": table.column("stat_var"),
                    "facet": table.column("facet"),
                    "first_period": table.column("first_period"),
                    "latest_period": table.column("latest_period"),
                    "end": self._series_ends(table, _period),
                    "observations": table.column("observations"),
                    "row": row_positions(table.num_rows),
                }
            )
            .group_by(
                ["stat_var", "facet", "first_period", "latest_period", "end"],
                use_threads=False,
            )
            .aggregate((("observations", "sum"), ("row", "count"), ("row", "min")))
            .sort_by("row_min")
        )
        facets: dict[str, dict[str, object]] = {}
        for stat_var, facet_text, first_text, latest_text, end, values, rows in zip(
            *(
                group_column.to_pylist()
                for group_column in (
                    groups.column("stat_var"),
                    groups.column("facet"),
                    groups.column("first_period"),
                    groups.column("latest_period"),
                    groups.column("end"),
                    groups.column("observations_sum"),
                    groups.column("row_count"),
                )
            ),
            strict=True,
        ):
            if (facet := facets.get(facet_text)) is None:
                facet = facets[facet_text] = cast("dict[str, object]", json.loads(facet_text))
            first, latest = _period(first_text), _period(latest_text)
            self.grains.update((first.grain, latest.grain))
            if self.start is None or first.start < self.start:
                self.start = first.start

            provenance = cast("str | None", facet.get("provenance"))
            method = cast("str | None", facet.get("measurementMethod"))
            self.values_by_facet[(method, provenance)] += values
            pair = (provenance, stat_var)
            source = (
                None
                if provenance is None
                else source_of(provenance, stat_var, component_of=self.component_of)
            )
            if is_projection(source, method):
                if (start := self.projected_starts.get(pair)) is None or first.start < start:
                    self.projected_starts[pair] = first.start
            elif (actual := self.actual_ends.get(pair)) is None or latest.end > actual:
                self.actual_ends[pair] = latest.end

            if end is None:
                continue
            self.series += rows
            if self.end is None or end > self.end:
                self.end, self.reaching_end = end, 0
            if end == self.end:
                self.reaching_end += rows
            if (held := self.source_ends.get(pair)) is None or end > held:
                self.source_ends[pair] = end
            unit = cast("str | dict[str, object] | None", facet.get("unit"))
            unit_key = json.dumps(unit, sort_keys=True, separators=(",", ":"))
            self.units.setdefault(unit_key, unit)
            self.source_units[(provenance, unit_key)] += rows

    def _add_entities(self, table: pa.Table) -> None:
        """Adds each row's variable to every entity its `entities` items name, reading
        each distinct (role, ref, variable) triple once, in order of its first item."""
        entities = table.column("entities").combine_chunks()
        items = cast("pa.StructArray", pc.list_flatten(entities))
        triples = (
            pa.table(
                {
                    "role": items.field("role"),
                    "ref": items.field("ref"),
                    "stat_var": pc.take(table.column("stat_var"), pc.list_parent_indices(entities)),
                    "item": row_positions(len(items)),
                }
            )
            .group_by(["role", "ref", "stat_var"], use_threads=False)
            .aggregate((("item", "min"),))
            .sort_by("item_min")
        )
        for role, ref, stat_var in zip(
            triples.column("role").to_pylist(),
            triples.column("ref").to_pylist(),
            triples.column("stat_var").to_pylist(),
            strict=True,
        ):
            held = self.entities.setdefault(cast("str", role), {})
            held.setdefault(cast("str", ref), set()).add(cast("str", stat_var))

    def _series_ends(self, table: pa.Table, period: Callable[[str], TimePeriod]) -> pa.Array:
        """Each row's observation group end, the end of its latest period, null for a row
        `continuing` folds into another row's observation group, whose end is the later of the two.
        """
        latest = _as_dictionary_array(
            pc.dictionary_encode(_contiguous(table.column("latest_period")))
        )
        latest_ends = pc.take(
            pa.array(
                [period(text).end for text in cast("list[str]", latest.dictionary.to_pylist())],
                type=pa.string(),
            ),
            latest.indices,
        )
        if not self.continuing:
            return latest_ends
        stat_vars = cast("list[str]", table.column("stat_var").to_pylist())
        facets = [
            cast("dict[str, object]", json.loads(text))
            for text in cast("list[str]", table.column("facet").to_pylist())
        ]
        entities = cast("list[list[dict[str, str]]]", table.column("entities").to_pylist())
        series_ends: list[str | None] = latest_ends.to_pylist()
        leads = continuation_leads(
            self.continuing,
            identities=[
                _series_identity(stat_vars[i], entities[i], facet) for i, facet in enumerate(facets)
            ],
            methods=[facet.get("measurementMethod") for facet in facets],
            provenances=[facet.get("provenance") for facet in facets],
        )
        for i, lead in enumerate(leads):
            if lead is not None:
                series_ends[lead] = max(cast("str", series_ends[lead]), cast("str", series_ends[i]))
                series_ends[i] = None
        return pa.array(series_ends, type=pa.string())

    def figures(self) -> SeriesFigures:
        span = (
            (self.start, self.end)
            if len(self.grains) == 1 and self.start is not None and self.end is not None
            else None
        )
        return SeriesFigures(
            series=self.series,
            span=span,
            grain=next(iter(self.grains)) if span else None,
            latest_period=span[1] if span else None,
            series_reaching_latest=self.reaching_end if span else None,
            entities_by_role=tuple(
                RoleFigure(
                    role=role,
                    values=tuple(
                        EntityFigure(ref=ref, variables=len(stat_vars))
                        for ref, stat_vars in held.items()
                    ),
                )
                for role, held in self.entities.items()
            ),
            by_source_unit=tuple(
                SourceUnitFigure(source=source, unit=self.units[unit_key], series=series)
                for (source, unit_key), series in self.source_units.items()
            ),
            status=count_statuses(
                self.values_by_facet,
                classes=method_status_classes(),
                reported=reported_sources(),
            ),
            latest_by_source=dict(self.source_ends),
            actual_by_source=dict(self.actual_ends),
            projected_by_source=dict(self.projected_starts),
        )


@dataclass(frozen=True)
class SeriesStatisticsFile:
    """A closed `series-statistics/1` Parquet file and its folded counts.

    `series_count` is `figures.series`. A key and its estimate continuation count once, though
    the file has a row for each method.

    Empty results have zero rows in a valid file.
    """

    data: bytes
    series_count: int
    figures: SeriesFigures


def fold_series_figures(
    tables: Iterable[pa.Table],
    *,
    continuing: Sequence[ContinuedSeries],
    component_of: Mapping[str, str] | None = None,
) -> SeriesFigures:
    """The `SeriesFigures` of consecutive statistics tables, folded without the Parquet file
    `SeriesStatisticsSink` writes; the numbers equal those of a sink given the same tables.
    `continuing` and `component_of` are the sink's."""
    fold = _FiguresFold(continuing=continuing, component_of=component_of or {})
    for table in tables:
        fold.add(table)
        # The loop name would keep this table alive while the next slice computes.
        del table
    return fold.figures()


@dataclass(frozen=True, slots=True)
class RoleEntities:
    """How many distinct entities fill one role column."""

    role: str
    entities: int


@dataclass(frozen=True, slots=True)
class SeriesCounts:
    """The `SeriesFigures` fields a description record stores, for one set of continuations:
    each field equals the same field of `fold_series_figures` over the same tables, with
    `entities_by_role` with each role's entity count (`RoleFigure.entities`)."""

    series: int
    span: tuple[str, str] | None
    grain: str | None
    latest_period: str | None
    series_reaching_latest: int | None
    entities_by_role: tuple[RoleEntities, ...]
    by_source_unit: tuple[SourceUnitFigure, ...]
    status: StatusFigures


@dataclass(frozen=True, slots=True)
class SeriesSignature:
    """What a continuation can change about one observation group identity: its provenance, its unit
    key, and its rows in statistics order, each as its method and whether it reaches the
    latest end of the tables. `identities` counts the identities sharing the signature, and
    `first_rows` gives the lowest corresponding statistics row index for each row."""

    provenance: str | None
    unit_key: str
    rows: tuple[tuple[str | None, bool], ...]
    identities: int
    first_rows: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class SeriesSummary:
    """Summarised statistics tables for continuation-dependent counts (`counted`).

    A continuation merges rows with the same variable, entities, unit, and provenance across
    methods. It changes the group count, count reaching the latest end, and group counts per
    source and unit. Other folded values remain unchanged: earliest start, latest end, grain,
    entity counts per role, and values per `(measurementMethod, provenance)`. `signatures` has
    one entry per distinct `SeriesSignature`, so size follows distinct provenance, unit, and
    method combinations rather than every row or entity.
    """

    start: str | None
    end: str | None
    grains: frozenset[str]
    entities_by_role: tuple[RoleEntities, ...]
    values_by_facet: tuple[tuple[tuple[str | None, str | None], int], ...]
    units: tuple[tuple[str, str | dict[str, object] | None], ...]
    signatures: tuple[SeriesSignature, ...]

    def counted(self, continuing: Sequence[ContinuedSeries]) -> SeriesCounts:
        """Return the counts from `fold_series_figures(tables, continuing=continuing)` for the summarised tables."""
        series = 0
        reaching = 0
        # Per (provenance, unit key): the observation groups and their first statistics row.
        by_key: dict[tuple[str | None, str], list[int]] = {}
        for signature in self.signatures:
            methods = [method for method, _ in signature.rows]
            leads = continuation_leads(
                continuing,
                identities=[0] * len(methods),
                methods=methods,
                provenances=[signature.provenance] * len(methods),
            )
            reaches = [reach for _, reach in signature.rows]
            for row, lead in enumerate(leads):
                if lead is not None:
                    reaches[lead] = reaches[lead] or reaches[row]
            kept = [row for row, lead in enumerate(leads) if lead is None]
            series += signature.identities * len(kept)
            reaching += signature.identities * sum(reaches[row] for row in kept)
            first = min(signature.first_rows[row] for row in kept)
            held = by_key.setdefault((signature.provenance, signature.unit_key), [0, first])
            held[0] += signature.identities * len(kept)
            held[1] = min(held[1], first)

        span = (
            (self.start, self.end)
            if len(self.grains) == 1 and self.start is not None and self.end is not None
            else None
        )
        units = dict(self.units)
        ordered = sorted(by_key.items(), key=lambda item: item[1][1])
        return SeriesCounts(
            series=series,
            span=span,
            grain=next(iter(self.grains)) if span else None,
            latest_period=span[1] if span else None,
            series_reaching_latest=reaching if span else None,
            entities_by_role=self.entities_by_role,
            by_source_unit=tuple(
                SourceUnitFigure(source=source, unit=units[unit_key], series=count)
                for (source, unit_key), (count, _) in ordered
            ),
            status=count_statuses(
                dict(self.values_by_facet),
                classes=method_status_classes(),
                reported=reported_sources(),
            ),
        )


@dataclass
class _SummaryFold:
    """Running state for `SeriesSummary`. The latest end is known only once every table is
    folded, so each pending signature keys on its rows' ends and `finish` collapses them to
    whether each reaches the latest end. Identities are grouped within a table, as
    `continuation_leads` groups them in `_FiguresFold`."""

    rows_seen: int = 0
    grains: set[str] = field(default_factory=set)
    start: str | None = None
    end: str | None = None
    entities: dict[str, set[str]] = field(default_factory=dict)
    units: dict[str, str | dict[str, object] | None] = field(default_factory=dict)
    values_by_facet: Counter[tuple[str | None, str | None]] = field(default_factory=Counter)
    # (provenance, unit key, ((method, end), ...)) -> [identities, first row per row].
    pending: dict[
        tuple[str | None, str, tuple[tuple[str | None, str], ...]], tuple[int, list[int]]
    ] = field(default_factory=dict)

    def add(self, table: pa.Table) -> None:
        stat_vars = cast("list[str]", table.column("stat_var").to_pylist())
        facets = [
            cast("dict[str, object]", json.loads(text))
            for text in cast("list[str]", table.column("facet").to_pylist())
        ]
        entities = cast("list[list[dict[str, str]]]", table.column("entities").to_pylist())
        observations = cast("list[int]", table.column("observations").to_pylist())
        first_periods = cast("list[str]", table.column("first_period").to_pylist())
        latest_periods = cast("list[str]", table.column("latest_period").to_pylist())

        identities: dict[str, list[tuple[int, str | None, str]]] = {}
        for i, (stat_var, facet, refs, values) in enumerate(
            zip(stat_vars, facets, entities, observations, strict=True)
        ):
            first, latest = (
                parse_time_period(first_periods[i]),
                parse_time_period(latest_periods[i]),
            )
            self.grains.update((first.grain, latest.grain))
            if self.start is None or first.start < self.start:
                self.start = first.start
            if self.end is None or latest.end > self.end:
                self.end = latest.end
            for entity in refs:
                self.entities.setdefault(entity["role"], set()).add(entity["ref"])
            method = cast("str | None", facet.get("measurementMethod"))
            self.values_by_facet[(method, cast("str | None", facet.get("provenance")))] += values
            identity = _series_identity(stat_var, refs, facet)
            identities.setdefault(identity, []).append((self.rows_seen + i, method, latest.end))

        for identity_rows in identities.values():
            facet = facets[identity_rows[0][0] - self.rows_seen]
            unit = cast("str | dict[str, object] | None", facet.get("unit"))
            unit_key = json.dumps(unit, sort_keys=True, separators=(",", ":"))
            self.units.setdefault(unit_key, unit)
            key = (
                cast("str | None", facet.get("provenance")),
                unit_key,
                tuple((method, end) for _, method, end in identity_rows),
            )
            positions = [position for position, _, _ in identity_rows]
            if (held := self.pending.get(key)) is None:
                self.pending[key] = (1, positions)
            else:
                self.pending[key] = (held[0] + 1, [*map(min, held[1], positions)])
        self.rows_seen += table.num_rows

    def finish(self) -> SeriesSummary:
        signatures: dict[
            tuple[str | None, str, tuple[tuple[str | None, bool], ...]], tuple[int, list[int]]
        ] = {}
        for (provenance, unit_key, rows), (count, positions) in self.pending.items():
            key = (
                provenance,
                unit_key,
                tuple((method, end == self.end) for method, end in rows),
            )
            if (held := signatures.get(key)) is None:
                signatures[key] = (count, positions)
            else:
                signatures[key] = (held[0] + count, [*map(min, held[1], positions)])
        return SeriesSummary(
            start=self.start,
            end=self.end,
            grains=frozenset(self.grains),
            entities_by_role=tuple(
                RoleEntities(role=role, entities=len(refs)) for role, refs in self.entities.items()
            ),
            values_by_facet=tuple(self.values_by_facet.items()),
            units=tuple(self.units.items()),
            signatures=tuple(
                SeriesSignature(
                    provenance=provenance,
                    unit_key=unit_key,
                    rows=rows,
                    identities=count,
                    first_rows=tuple(positions),
                )
                for (provenance, unit_key, rows), (count, positions) in signatures.items()
            ),
        )


def summarise_series(tables: Iterable[pa.Table]) -> SeriesSummary:
    """The `SeriesSummary` of consecutive statistics tables, the tables `fold_series_figures`
    takes. For every `continuing`, `summarise_series(tables).counted(continuing)` equals the
    same fields of `fold_series_figures(tables, continuing=continuing)`."""
    fold = _SummaryFold()
    for table in tables:
        fold.add(table)
        # The loop name would keep this table alive while the next slice computes.
        del table
    return fold.finish()


class SeriesStatisticsSink:
    """Write statistics row groups to one in-memory Parquet file and fold them into `SeriesFigures`.

    Each key includes `stat_var` and stays within one chunk, so appending row groups preserves
    first-appearance order. `finish()` creates a valid zero-row file with schema metadata
    when nothing was written.

    `continuing` describes which methods continue earlier rows. A dataset version gets this
    from its selections or trace (`facets.selected_continued_series`,
    `continued_series.continued_series_of_trace`); a computed version reads it from stored
    entries. Continuations count once in the aggregates, though the file keeps a row per method.
    `component_of` maps each member variable to its component's provenance, so projected rows
    are attributed to the component (`SeriesFigures.projected_by_source`).
    """

    def __init__(
        self,
        *,
        continuing: Sequence[ContinuedSeries],
        component_of: Mapping[str, str] | None = None,
    ) -> None:
        self._sink = io.BytesIO()
        self._writer: pq.ParquetWriter | None = None
        self._figures = _FiguresFold(continuing=continuing, component_of=component_of or {})

    def write(self, table: pa.Table) -> None:
        if self._writer is None:
            self._writer = pq.ParquetWriter(self._sink, SERIES_STATISTICS_SCHEMA)
        if table.num_rows:
            self._writer.write_table(table)
        self._figures.add(table)

    def finish(self) -> SeriesStatisticsFile:
        if self._writer is None:
            self._writer = pq.ParquetWriter(self._sink, SERIES_STATISTICS_SCHEMA)
        self._writer.close()
        figures = self._figures.figures()
        return SeriesStatisticsFile(
            data=bytes(self._sink.getbuffer()), series_count=figures.series, figures=figures
        )
