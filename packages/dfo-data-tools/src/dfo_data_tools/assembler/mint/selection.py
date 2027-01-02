"""Compute a card's selection facts: its window and each observation group it draws.

Dimension totals cannot give these, since they do not say which values pair or where a group ends
inside the card's window, so they come from the bound groups the card draws. A `StatVar` is named by
its bare dcid, as the description record and code index name it.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from typing import cast

import pyarrow as pa
from dfo_frame_grammar import STAT_VAR_COLUMN, TIME_PERIOD_COLUMN, UNIT_COLUMN, DeflationBasis
from dfo_frame_grammar.grammar import STAT_VAR_REF_PREFIX
from pydantic import MISSING

from dfo_analysis_engine.kernel.columnar import named_reporters
from dfo_data_tools.assembler.catalogue.limits import LABEL_MAX
from dfo_data_tools.assembler.core.frame_view import dimension_columns
from dfo_data_tools.assembler.core.ports import ResolvedFrame
from dfo_data_tools.assembler.intents.bind import BoundSeries, role_columns
from dfo_data_tools.assembler.intents.resolve import ResolvedSeries
from dfo_data_tools.assembler.mint.builders import complete_window
from dfo_data_tools.assembler.mint.provenance import drawn_partial_entries
from dfo_data_tools.description.records.facts import (
    Coordinate,
    DrawnSeries,
    ReportedValue,
    SelectionFacts,
    Span,
    StatusCounts,
)
from dfo_data_tools.description.records.steps import ComposedUnit, SimpleUnit, Unit, VariableSide
from dfo_data_tools.indexes.source_facts.member_folds import is_projection, reported_sources
from dfo_data_tools.indexes.source_facts.method_status import method_status_classes
from dfo_data_tools.materialise.frames.statistics import count_statuses
from dfo_data_tools.materialise.output.unit_cells import composed_unit_sides
from dfo_data_tools.platform.vocabulary.columns import (
    PROVENANCE_COLUMN,
    REPORTING_ORGANISATION_COLUMN,
)

__all__ = ["selection_facts"]

_METHOD_COLUMN = "measurementMethod"


def selection_facts(
    *,
    merged_intent: Mapping[str, object],
    resolved_frame: ResolvedFrame,
    series: Sequence[ResolvedSeries],
    bound_series: Sequence[BoundSeries],
    drawn_periods: Mapping[str, Collection[str]],
) -> SelectionFacts:
    """The card's window and one `DrawnSeries` per drawn observation group, in drawing order.

    `merged_intent` must have relative periods resolved. `drawn_periods` are the periods the card
    draws of each group (`MintedComponent.drawn_periods`).

    Raises:
        ValueError: the card draws no observation group, as a source card or note narration.
    """
    if not bound_series:
        raise ValueError("a card that draws no series has no selection facts")
    window = complete_window(
        window=cast("Mapping[str, object] | None", merged_intent.get("window")),
        resolved_frame=resolved_frame,
    )
    frame_columns = cast("Sequence[str]", resolved_frame.frame["columns"])
    columns = [
        column
        for column in dimension_columns(columns=frame_columns)
        if column not in (UNIT_COLUMN, PROVENANCE_COLUMN)
    ]
    return SelectionFacts(
        window=Span(start=str(window["start"]), end=str(window["end"])),
        series=[
            _drawn_series(
                resolved=resolved,
                bound=bound,
                columns=columns,
                resolved_frame=resolved_frame,
                drawn=drawn_periods.get(bound.id, ()),
            )
            for resolved, bound in zip(series, bound_series, strict=True)
        ],
        entity_columns=list(role_columns(columns=frame_columns)),
        reporting_organisations=(
            _drawn_reporters(
                series,
                bound_series,
                drawn_periods=drawn_periods,
                overlapping=resolved_frame.overlapping_reporters,
                null_reads_several=_null_reads_several(resolved_frame),
            )
            if REPORTING_ORGANISATION_COLUMN in frame_columns
            else None
        ),
    )


_AMOUNT_ALONE = ("Ratio", "Constant prices", "Current prices")


def in_stated_units(
    selection: SelectionFacts, *, series: Sequence[ResolvedSeries], resolved_frame: ResolvedFrame
) -> SelectionFacts:
    """`selection` with each unit as the drawing states it, naming the currency and prices."""
    if (priced_unit := resolved_frame.priced_unit) is None:
        return selection
    stated: list[DrawnSeries] = []
    for one, resolved in zip(selection.series, series, strict=True):
        row = resolved.rows[0] if resolved.rows else {}
        unit = priced_unit(row.get(UNIT_COLUMN), row.get(STAT_VAR_COLUMN))
        if unit is not None:
            # The words of an amount in no currency with a code stand for its unit.
            words = {
                each: each
                for each in (composed_unit_sides(unit) or (unit,))
                if isinstance(each, str)
            }
            made = (
                None
                if unit in _AMOUNT_ALONE
                else _unit(cell=unit, labels={**words, **resolved_frame.labels})
            )
            one = one.model_copy(update={"unit": made})
        stated.append(one)
    return selection.model_copy(update={"series": stated})


_DERIVED_SPEC_PREFIX = "ops_"  # a computed frame's spec id
_GROUPBY_KEY = "groupby"  # a collapse's key in `ResolvedFrame.rendering`


def _null_reads_several(resolved_frame: ResolvedFrame) -> bool:
    """Whether a null `reporting_organisation` cell stands for several reporters, not for none."""
    rendering = resolved_frame.rendering
    return resolved_frame.frame_ref.spec_id.startswith(_DERIVED_SPEC_PREFIX) or (
        rendering is not None and rendering.get(_GROUPBY_KEY) is not None
    )


def _drawn_reporters(
    series: Sequence[ResolvedSeries],
    bound_series: Sequence[BoundSeries],
    *,
    drawn_periods: Mapping[str, Collection[str]],
    overlapping: frozenset[str],
    null_reads_several: bool,
) -> int | None:
    """How many `overlapping` reporters the drawn rows name.

    `None` keeps the version's count: on a computed frame or dataset collapse a null cell can hide
    several reporters, so the stored column cannot say which the row read.
    """
    cells: list[str] = []
    for resolved, bound in zip(series, bound_series, strict=True):
        drawn = drawn_periods.get(bound.id, ())
        periods = {
            point["period"]
            for point in bound.points
            if point.get("value") is not None and point["period"] in drawn
        }
        drawn_rows = [row for row in resolved.rows if row.get(TIME_PERIOD_COLUMN) in periods]
        if null_reads_several and any(
            row.get(REPORTING_ORGANISATION_COLUMN) is None for row in drawn_rows
        ):
            return None
        cells.extend(
            cast("str", row[REPORTING_ORGANISATION_COLUMN])
            for row in drawn_rows
            if row.get(REPORTING_ORGANISATION_COLUMN) is not None
        )
    return len(named_reporters(pa.array(cells, type=pa.string()), overlapping))


def _drawn_series(
    *,
    resolved: ResolvedSeries,
    bound: BoundSeries,
    columns: Sequence[str],
    resolved_frame: ResolvedFrame,
    drawn: Collection[str],
) -> DrawnSeries:
    coordinates = dict(resolved.coordinates)
    valued = [
        cast("str", point["period"]) for point in bound.points if point.get("value") is not None
    ]
    unit_cell = resolved.rows[0].get(UNIT_COLUMN) if resolved.rows else None
    labels = resolved_frame.labels
    return DrawnSeries(
        id=bound.id,
        coordinates=[
            Coordinate(
                column=column, value=_coordinate(column=column, value=coordinates.get(column))
            )
            for column in columns
        ],
        sources=list(bound.source_refs),
        unit=_unit(cell=unit_cell, labels=labels),
        first_period=min(valued, default=None),
        last_period=max(valued, default=None),
        values=len(valued),
        missing=len(bound.points) - len(valued),
        status=_status(rows=resolved.rows, periods=valued),
        latest=_latest_reported(
            bound=bound, drawn=drawn, rows=resolved.rows, resolved_frame=resolved_frame
        ),
    )


def _latest_reported(
    *,
    bound: BoundSeries,
    drawn: Collection[str],
    rows: Sequence[Mapping[str, object]],
    resolved_frame: ResolvedFrame,
) -> ReportedValue | None:
    """The last drawn valued point that is no projection, and whether a partial period reaches it."""
    rows_by_period = {row[TIME_PERIOD_COLUMN]: row for row in rows}
    for point in sorted(bound.points, key=lambda point: cast("str", point["period"]), reverse=True):
        value = point.get("value")
        if value is None or point["period"] not in drawn:
            continue
        row = rows_by_period[point["period"]]
        if is_projection(
            cast("str | None", row.get(PROVENANCE_COLUMN)),
            cast("str | None", row.get(_METHOD_COLUMN)),
        ):
            continue
        return ReportedValue(
            period=cast("str", point["period"]),
            value=float(cast("float", value)),
            partial=bool(drawn_partial_entries(resolved_frame=resolved_frame, rows=[row])),
        )
    return None


def _status(*, rows: Sequence[Mapping[str, object]], periods: Sequence[str]) -> StatusCounts:
    rows_by_period = {row[TIME_PERIOD_COLUMN]: row for row in rows}
    values_by_facet: Counter[tuple[str | None, str | None]] = Counter(
        (
            cast("str | None", rows_by_period[period].get(_METHOD_COLUMN)),
            cast("str | None", rows_by_period[period].get(PROVENANCE_COLUMN)),
        )
        for period in periods
    )
    figures = count_statuses(
        values_by_facet, classes=method_status_classes(), reported=reported_sources()
    )
    return StatusCounts(estimated=figures.estimated, provisional=figures.provisional)


def _coordinate(*, column: str, value: str | None) -> str | None:
    if column == STAT_VAR_COLUMN and value is not None:
        return value.removeprefix(STAT_VAR_REF_PREFIX)
    return value


def _unit(*, cell: object, labels: Mapping[str, str]) -> Unit:
    if cell is None:
        return None
    if sides := composed_unit_sides(cell):
        numerator, denominator = sides
        return ComposedUnit(
            numerator=_unit_side(part=numerator, labels=labels),
            denominator=_unit_side(part=denominator, labels=labels),
        )
    return _simple_unit(part=cell, labels=labels)


def _unit_side(*, part: object, labels: Mapping[str, str]) -> SimpleUnit | VariableSide:
    if isinstance(part, Mapping) and "stat_var" in part:
        ref = cast("str", cast("Mapping[str, object]", part)["stat_var"])
        return VariableSide(
            stat_var=ref.removeprefix(STAT_VAR_REF_PREFIX), label=_label(ref=ref, labels=labels)
        )
    return _simple_unit(part=part, labels=labels)


def _simple_unit(*, part: object, labels: Mapping[str, str]) -> SimpleUnit:
    if isinstance(part, str):
        return SimpleUnit(ref=part, label=_label(ref=part, labels=labels))
    unit = cast("Mapping[str, object]", part)
    base_year = unit.get("base_year")
    deflation_basis = unit.get("deflation_basis")
    return SimpleUnit(
        currency=cast("str", unit["currency"]),
        prices=cast("str", unit["prices"]),
        base_year=MISSING if base_year is None else cast("int", base_year),
        deflation_basis=MISSING
        if deflation_basis is None
        else cast("DeflationBasis", deflation_basis),
    )


def _label(*, ref: str, labels: Mapping[str, str]) -> str | MISSING:
    label = labels.get(ref)
    return label[:LABEL_MAX] if label else MISSING
