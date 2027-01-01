"""Binds each resolved series over the intent window at the frame's grain. A missing row becomes
`status: "missing"`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Final, cast

from dfo_frame_grammar import (
    FACET_IDENTITY_COLUMNS,
    STAT_VAR_COLUMN,
    STATUS_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
    period_sequence,
)
from dfo_frame_grammar.grammar import STAT_VAR_REF_PREFIX
from pydantic import MISSING

from dfo_data_tools.assembler.catalogue.limits import LABEL_MAX, joined_label
from dfo_data_tools.assembler.core.cited_sources import cited_sources
from dfo_data_tools.assembler.core.ports import ResolvedFrame
from dfo_data_tools.assembler.intents.resolve import ResolvedSeries
from dfo_data_tools.description.records.steps import Step
from dfo_data_tools.materialise.output.unit_cells import composed_unit_sides
from dfo_data_tools.platform.vocabulary.columns import (
    PROVENANCE_COLUMN,
    REPORTING_ORGANISATION_COLUMN,
)

__all__ = [
    "BoundSeries",
    "bind_all",
    "bind_series",
    "count_selected_points",
    "frame_periods",
    "role_columns",
    "selects_per_period",
    "without_unselected_points",
]

_RESERVED_COLUMNS = frozenset(
    {
        STAT_VAR_COLUMN,
        TIME_PERIOD_COLUMN,
        VALUE_COLUMN,
        UNIT_COLUMN,
        STATUS_COLUMN,
        REPORTING_ORGANISATION_COLUMN,
    }
)
# Must cover the columns `place_type.enrichment_role` names.
_ENRICHMENT_SUFFIXES = ("_type", "_party_kind", "_party_class", "_party_whole")


@dataclass(frozen=True)
class BoundSeries:
    """A bound series before catalogue-specific minting. No unit conversion happens here."""

    id: str
    label: str
    unit: object | None
    source_refs: tuple[str, ...]
    points: tuple[Mapping[str, object], ...]

    @property
    def source_ref(self) -> str | None:
        return self.source_refs[0] if self.source_refs else None


def bind_series(
    *, resolved_frame: ResolvedFrame, series: ResolvedSeries, window: Mapping[str, object]
) -> BoundSeries:
    coordinates = dict(series.coordinates)
    rows_by_period = {row[TIME_PERIOD_COLUMN]: row for row in series.rows}
    periods = _window_periods(resolved_frame=resolved_frame, window=window)

    points: list[Mapping[str, object]] = []
    for period in periods:
        row = rows_by_period.get(period)
        if row is None:
            points.append({"period": period, "status": "missing"})
            continue
        status = row.get(STATUS_COLUMN)
        if status is not None:
            points.append({"period": period, "status": status})
        else:
            points.append({"period": period, "value": row[VALUE_COLUMN]})

    return BoundSeries(
        id=series.id,
        label=label(resolved_frame=resolved_frame, coordinates=coordinates),
        unit=_unit(resolved_frame=resolved_frame, rows=series.rows),
        source_refs=cited_sources(
            resolved_frame.manifest,
            provenance=coordinates.get(PROVENANCE_COLUMN),
            stat_var=coordinates.get(STAT_VAR_COLUMN),
        ),
        points=tuple(points),
    )


# The input roles a multi-input step takes its output's rows from. A sum or comparison writes a new
# key, so it has none.
_ROW_SOURCE_ROLES: Final[Mapping[str, tuple[str, ...]]] = {
    "share": ("numerator",),
    "quotient": ("numerator",),
    "join": ("left", "right"),
}
_KEYED_DENOMINATOR_OPS: Final = frozenset({"share", "quotient"})


def selects_per_period(*, resolved_frame: ResolvedFrame) -> bool:
    """Whether the frame keeps a selection of entities in each period: a `rank` with `per_period`
    and `limit` is on the path its rows come from.
    """
    record = resolved_frame.description_record
    known = record.known_steps if record is not None else []
    if not known:
        return False
    by_id = {step.id: step for step in known}
    pending = [known[-1].id]
    seen: set[str] = set()
    while pending:
        step = by_id.get(pending.pop())
        if step is None or step.id in seen:
            continue
        seen.add(step.id)
        if (
            step.op == "rank"
            and step.params is not MISSING
            and step.params.get("per_period") is True
            and "limit" in step.params
        ):
            return True
        pending.extend(_row_sources(step))
    return False


def _row_sources(step: Step) -> list[str]:
    if isinstance(step.input, str):
        return [step.input]
    if step.inputs is MISSING:
        return []
    roles = _ROW_SOURCE_ROLES.get(step.op, ())
    if _keyed_denominator(step):
        roles = (*roles, "denominator")
    return [one for role, one in step.inputs.items() if role in roles and isinstance(one, str)]


def _keyed_denominator(step: Step) -> bool:
    return (
        step.op in _KEYED_DENOMINATOR_OPS
        and step.params is not MISSING
        and bool(step.params.get("denominator_by"))
    )


def count_selected_points(
    *, resolved_frame: ResolvedFrame, series: Sequence[ResolvedSeries], window: Mapping[str, object]
) -> int:
    periods = frozenset(_window_periods(resolved_frame=resolved_frame, window=window))
    gaps = len(periods - frame_periods(resolved_frame=resolved_frame))
    return sum(
        len(periods.intersection(row[TIME_PERIOD_COLUMN] for row in one.rows)) + gaps
        for one in series
    )


def without_unselected_points(
    *,
    resolved_frame: ResolvedFrame,
    series: Sequence[ResolvedSeries],
    bound_series: Sequence[BoundSeries],
) -> tuple[tuple[ResolvedSeries, ...], tuple[BoundSeries, ...]]:
    """Drops the missing points a per-period selection left out, and any series left with none.

    A period where the frame has no row at all is a gap in the data, and its missing point stays.
    """
    held = frame_periods(resolved_frame=resolved_frame)
    kept: list[tuple[ResolvedSeries, BoundSeries]] = []
    for one, bound in zip(series, bound_series, strict=True):
        own = {row[TIME_PERIOD_COLUMN] for row in one.rows}
        points = tuple(
            point for point in bound.points if point["period"] in own or point["period"] not in held
        )
        if points:
            kept.append((one, replace(bound, points=points)))
    return tuple(one for one, _ in kept), tuple(bound for _, bound in kept)


def _window_periods(
    *, resolved_frame: ResolvedFrame, window: Mapping[str, object]
) -> tuple[str, ...]:
    grain = resolved_frame.structural_view.period_grain
    return period_sequence(
        start=str(window["start"]),
        end=str(window["end"]),
        grain=grain,
        observed=frame_periods(resolved_frame=resolved_frame) if grain == "day" else frozenset(),
        span=resolved_frame.structural_view.span,
    )


def _unit(*, resolved_frame: ResolvedFrame, rows: Sequence[Mapping[str, object]]) -> object | None:
    """The first row's unit, as coordinate groups have one unit."""
    unit = rows[0].get(UNIT_COLUMN) if rows else None
    labels = resolved_frame.labels
    priced_unit = resolved_frame.priced_unit if rows else None
    if priced_unit is not None:
        priced = priced_unit(unit, rows[0].get(STAT_VAR_COLUMN))
        if priced is not None and not composed_unit_sides(priced):
            return priced
        unit = priced or unit
    if sides := composed_unit_sides(unit):
        numerator, denominator = sides
        return {
            "numerator": _unit_part(part=numerator, labels=labels),
            "denominator": _unit_part(part=denominator, labels=labels),
        }
    return labels.get(unit, unit)[:LABEL_MAX] if isinstance(unit, str) else unit


def _unit_part(*, part: object, labels: Mapping[str, str]) -> object:
    if isinstance(part, str):
        return labels.get(part, part)[:LABEL_MAX]
    if isinstance(part, Mapping) and "stat_var" in part:
        ref = cast("Mapping[str, str]", part)["stat_var"]
        label = labels.get(ref, ref.removeprefix(STAT_VAR_REF_PREFIX))
        return {"stat_var": ref, "label": label[:LABEL_MAX]}
    return part


def bind_all(
    *, resolved_frame: ResolvedFrame, series: Sequence[ResolvedSeries], window: Mapping[str, object]
) -> tuple[BoundSeries, ...]:
    return tuple(
        bind_series(resolved_frame=resolved_frame, series=one, window=window) for one in series
    )


def label(*, resolved_frame: ResolvedFrame, coordinates: Mapping[str, str | None]) -> str:
    return series_label(
        coordinates=coordinates,
        columns=cast("Sequence[str]", resolved_frame.frame["columns"]),
        labels=resolved_frame.labels,
    )


def series_label(
    *,
    coordinates: Mapping[str, str | None],
    columns: Sequence[str],
    labels: Mapping[str, str],
) -> str:
    parts = series_label_parts(coordinates=coordinates, columns=columns, labels=labels)
    return joined_label(*parts, joiner=" / ")


def series_label_parts(
    *,
    coordinates: Mapping[str, str | None],
    columns: Sequence[str],
    labels: Mapping[str, str],
) -> tuple[str, ...]:
    """Without an entity role, the stat-var label or ref."""
    roles = role_columns(columns=tuple(columns))
    refs = [coordinates[column] for column in roles if coordinates.get(column) is not None]
    if not refs:
        refs = [coordinates[STAT_VAR_COLUMN]]
    ref_strings = cast("list[str]", refs)
    return tuple(labels.get(ref, ref) for ref in ref_strings)


def role_columns(*, columns: Sequence[str]) -> tuple[str, ...]:
    """Entity-role columns in frame order, for series labels and table-row dimensions."""
    present = frozenset(columns)
    return tuple(
        column
        for column in columns
        if column not in _RESERVED_COLUMNS
        and column not in FACET_IDENTITY_COLUMNS
        and not _describes_a_role(column, columns=present)
    )


def _describes_a_role(column: str, *, columns: frozenset[str]) -> bool:
    """Such a column is a function of that entity, so it splits no series."""
    return any(
        column.endswith(suffix) and column.removesuffix(suffix) in columns
        for suffix in _ENRICHMENT_SUFFIXES
    )


def frame_periods(*, resolved_frame: ResolvedFrame) -> frozenset[str]:
    columns = tuple(cast("Sequence[str]", resolved_frame.frame["columns"]))
    index = columns.index(TIME_PERIOD_COLUMN)
    rows = cast("Sequence[Sequence[object]]", resolved_frame.frame["rows"])
    return frozenset(cast(str, row[index]) for row in rows)
