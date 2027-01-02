"""Builds the frame's structural view: dimensions, period grain, coverage and series count."""

from __future__ import annotations

from collections.abc import Mapping, Sequence, Set
from typing import cast

from dfo_frame_grammar import (
    FACET_IDENTITY_COLUMNS,
    STATUS_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
    parse_time_period,
)

from dfo_data_tools.assembler.catalogue.limits import LABEL_MAX, PER_DIMENSION_LISTING_CAP
from dfo_data_tools.assembler.core.errors import BindingInvalid
from dfo_data_tools.assembler.core.ports import Continuation, DimensionView, StructuralView
from dfo_data_tools.assembler.core.series_id import Coordinates
from dfo_data_tools.materialise.download.bundle_columns import MEASUREMENT_METHOD_COLUMN
from dfo_data_tools.materialise.output.unit_cells import shared_unit_key, unit_key_text
from dfo_data_tools.materialise.vocabulary.continued_series import (
    continuation_leads,
    continued_series_of_entries,
    continued_series_of_trace,
)
from dfo_data_tools.platform.vocabulary.columns import (
    PROVENANCE_COLUMN,
    REPORTING_ORGANISATION_COLUMN,
)

__all__ = [
    "compute_structural_view",
    "continuation_known",
    "dimension_columns",
    "facet_dimension_names",
    "frame_continuation",
    "hashable_cell",
    "series_keys",
]

# `reporting_organisation` is an attribute of each observation, so it splits no series.
_NON_DIMENSION_COLUMNS = frozenset(
    {TIME_PERIOD_COLUMN, VALUE_COLUMN, STATUS_COLUMN, REPORTING_ORGANISATION_COLUMN}
)


def dimension_columns(*, columns: Sequence[str]) -> tuple[str, ...]:
    return tuple(column for column in columns if column not in _NON_DIMENSION_COLUMNS)


def facet_dimension_names() -> frozenset[str]:
    return frozenset({UNIT_COLUMN, *FACET_IDENTITY_COLUMNS})


def frame_continuation(*, manifest: Mapping[str, object]) -> Continuation | None:
    """A frame's continuation, or `None`. Read from its stored manifest, so later description
    records do not change what the frame loads.
    """
    trace = manifest.get("trace")
    series = (
        continued_series_of_trace(cast("Mapping[str, object]", trace))
        if isinstance(trace, Mapping)
        else continued_series_of_entries(manifest.get("continuations"))
    )
    return Continuation(series=series) if series else None


def continuation_known(*, manifest: Mapping[str, object]) -> bool:
    """False for a computed version stored with `continuations: null`, which a caching reader then
    reads again.
    """
    return "trace" in manifest or manifest.get("continuations", ()) is not None


def series_keys(
    *,
    columns: Sequence[str],
    rows: Sequence[Sequence[object]],
    continuation: Continuation | None,
) -> tuple[Coordinates, ...]:
    """Each row's series key, its dimension cells.

    A row that `continuation` admits takes the key of the row it continues, so a series and its
    continuing estimates count as one.
    """
    index = {column: position for position, column in enumerate(columns)}
    names = dimension_columns(columns=columns)
    keys = [
        cast(
            "Coordinates",
            tuple(sorted((name, hashable_cell(row[index[name]])) for name in names)),
        )
        for row in rows
    ]
    if continuation is None or MEASUREMENT_METHOD_COLUMN not in index:
        return tuple(keys)
    axis = index[MEASUREMENT_METHOD_COLUMN]
    source = index.get(PROVENANCE_COLUMN)
    leads = continuation_leads(
        continuation.series,
        identities=[
            tuple(item for item in key if item[0] != MEASUREMENT_METHOD_COLUMN) for key in keys
        ],
        methods=[row[axis] for row in rows],
        provenances=None if source is None else [row[source] for row in rows],
    )
    return tuple(key if lead is None else keys[lead] for key, lead in zip(keys, leads, strict=True))


def compute_structural_view(
    *, frame: Mapping[str, object], continuation: Continuation | None
) -> StructuralView:
    """A continuing method neither counts a series nor makes the method axis plural, though it stays
    a value a select may bind.

    Raises:
        FrameError: A `time_period` cell cannot be parsed.
        BindingInvalid: The units do not read apart, or the periods bind no one grain.
    """
    columns = tuple(cast("Sequence[str]", frame["columns"]))
    rows = tuple(cast("Sequence[Sequence[object]]", frame["rows"]))
    index_by_column = {column: position for position, column in enumerate(columns)}
    if UNIT_COLUMN in index_by_column:
        unit_index = index_by_column[UNIT_COLUMN]
        shared = shared_unit_key(cells=tuple(row[unit_index] for row in rows))
        if shared is not None:
            # Grouping would put one cell's rows under the other's unit.
            raise BindingInvalid(
                pointer="/frame_ref",
                dimension="",
                legal_values=(),
                truncated=False,
                detail=(
                    f"this frame holds the unit ref {shared[:LABEL_MAX]!r} beside a structured "
                    "unit that reads as the same text; a frame's units must read apart"
                ),
            )

    series = set(series_keys(columns=columns, rows=rows, continuation=continuation))
    dimensions = tuple(
        _dimension_view(name=name, index=index_by_column[name], rows=rows, series=series)
        for name in dimension_columns(columns=columns)
    )

    period_index = index_by_column.get(TIME_PERIOD_COLUMN)
    periods = (
        sorted(cast("set[str]", {row[period_index] for row in rows}))
        if period_index is not None and rows
        else []
    )
    coverage = (periods[0], periods[-1]) if periods else None
    # Window resolution refuses zero observations later.
    grain, span = _period_grain_and_span(periods=periods) if periods else ("year", None)

    series_count = len(series)

    return StructuralView(
        dimensions=dimensions,
        period_grain=grain,
        coverage=coverage,
        span=span,
        series_count=series_count,
    )


def _dimension_view(
    *, name: str, index: int, rows: Sequence[Sequence[object]], series: Set[Coordinates]
) -> DimensionView:
    """`plural` counts a null as a value, so `{USDollar, None}` is plural."""
    distinct = sorted({_cell_text(row[index]) for row in rows if row[index] is not None})
    total_count = len(distinct)
    capped = tuple(distinct[:PER_DIMENSION_LISTING_CAP])
    return DimensionView(
        name=name,
        values=capped,
        total_count=total_count,
        truncated=total_count > len(capped),
        plural=len({dict(key)[name] for key in series}) > 1,
        holds_null=any(row[index] is None for row in rows),
    )


def _cell_text(value: object) -> str:
    return cast("str", hashable_cell(value))


def hashable_cell(value: object) -> object:
    """Make a cell hashable. The display form is for grouping only: binding keeps the raw unit
    object.
    """
    if isinstance(value, Mapping):
        return unit_key_text(cast("Mapping[str, object]", value))
    return value


def _period_grain_and_span(*, periods: Sequence[str]) -> tuple[str, str | None]:
    """The frame's one grain and its span.

    A span beside another period, or points of different grains, refuses `binding_invalid`, since a
    window binds periods at one grain.
    """
    parsed = [parse_time_period(period) for period in periods]
    spans = [period for period, one in zip(periods, parsed, strict=True) if one.start != one.end]
    if spans and len(periods) > 1:
        others = [period for period in periods if period != spans[0]]
        raise BindingInvalid(
            pointer="/frame_ref",
            dimension="",
            legal_values=(),
            truncated=False,
            detail=(
                f"this frame mixes the span {spans[0]!r} with {len(others)} other "
                f"period(s), first {others[0]!r}; a frame binds one span or points only"
            ),
        )
    grains: dict[str, str] = {}
    for period, one in zip(periods, parsed, strict=True):
        grains.setdefault(one.grain, period)
    if len(grains) > 1:
        raise BindingInvalid(
            pointer="/frame_ref",
            dimension="",
            legal_values=(),
            truncated=False,
            detail=(
                f"this frame mixes {' and '.join(grains)} periods, first "
                f"{', '.join(repr(period) for period in grains.values())}; a frame binds "
                "periods at one grain"
            ),
        )
    return parsed[0].grain, spans[0] if spans else None
