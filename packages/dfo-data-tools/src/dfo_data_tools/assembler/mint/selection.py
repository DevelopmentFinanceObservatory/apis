"""Computes a card's selection facts: its window and each observation group it draws.

Dimension totals cannot give these. One health and one education variable crossed with one
grant and one loan can pair either way, and an observation group that reaches 2024 says nothing of its
last value inside a card that ends in 2020. So the facts come from the resolved and bound
observation group the card draws.

A line chart, bar chart, table and stat card draw observation group and have selection facts. A source
card and a note narration draw none and have none: the caller computes facts only for a card
with bound observation group, and `selection_facts` refuses an empty draw.

Each drawn observation group includes:

- its coordinates in frame column order, without `unit` and `provenance`, which `unit` and
  `sources` include;
- its sources, the refs its version cites its rows by (`BoundSeries.source_refs`);
- its unit, read from the frame's `unit` cell so a unit keeps its ref, with the frame's label
  where it has one. A converted unit identifies its currency, and a composed unit's `StatVar` side
  is a variable.
- the first and last period with a value, and the counts of points with and without one,
  over the points bound inside the card's window.
- its estimated and provisional counts over those valued points, from each point's
  `measurementMethod` and `provenance` cells under the rule a version's record counts by
  (`dfo_data_tools.materialise.frames.statistics.count_statuses`), so a point whose status is unknown makes both
  counts `null`.
- its latest reported value: the last valued point the card draws that is no projection
  (`dfo_data_tools.indexes.source_facts.member_folds.is_projection`), with whether a partial period the version
  recorded for the row reaches it (`dfo_data_tools.assembler.mint.provenance.drawn_partial_entries`). The
  points the card draws are the periods its builder drew for the observation group
  (`dfo_data_tools.assembler.mint.dispatch.MintedComponent.drawn_periods`), the same the card shows and its
  export includes, such as an entity-mode bar chart's one shared period. For a stat card they
  narrow to its headline period (`with_card_description`), so its lead states the headline
  figure or none. An observation group with no drawn point, such as a line chart's group with
  no value in its window, has none.

The facts also name the frame's entity-role columns (`dfo_data_tools.assembler.intents.bind.role_columns`), whose
values name an observation group as the card's legend does, and count the overlap policy's reporting
organisations the drawn rows name (`ResolvedFrame.overlapping_reporters`), which a
`reporters_combined` caveat on the card states.

A variable is named by its bare dcid, as the description record and the code index name it,
so the frame's `dcid:` prefix comes off a `stat_var` coordinate and a `StatVar` unit side.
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
    """Returns the selection facts of a card that draws observation group.

    Args:
        merged_intent: the intent the card is minted from, its relative periods resolved.
            Its `window`, completed from the frame's coverage, is the card's window.
        resolved_frame: the frame the card draws from.
        observation group: the resolved observation group, in the order the card draws them.
        bound_series: the same observation group bound over the card's window, in the same order.
        drawn_periods: the periods the card draws of each bound observation group, keyed by its id
            (`MintedComponent.drawn_periods`. A stat card's are narrowed to its headline
            period). Each observation group's latest reported value is chosen from these, and the
            reporting organisations counted from their rows.

    Returns:
        The card's window and one `DrawnSeries` per drawn observation group, in drawing order.

    Raises:
        ValueError: the card draws no observation group, as a source card and a note narration do.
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
"""What a drawing states for an amount in no unit, or in one that is not known."""


def in_stated_units(
    selection: SelectionFacts, *, series: Sequence[ResolvedSeries], resolved_frame: ResolvedFrame
) -> SelectionFacts:
    """`selection`, drawn from `series`, with the unit of each series as the drawing states it
    (`ResolvedFrame.priced_unit`), so that a sentence of its figures names the currency and prices
    they are in. The same where the frame knows no more of a unit than its cell."""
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
    """Whether a null `reporting_organisation` cell of `resolved_frame` stands for several
    reporters: on a computed frame, and on a dataset collapse. A raw dataset frame's null cell
    is a row that reads no reporter."""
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
    """How many members of `overlapping`, the overlap policy's reporters, the `reporting_
    organisation` cells of the rows the card draws name: each observation group's rows at the valued
    points of `bound_series` among its `drawn_periods`, counted by the rule every serving
    point counts by (`dfo_analysis_engine.kernel.columnar.named_reporters`).

    `None`, keeping the version's count, when `null_reads_several` and a drawn row names no
    reporter: the stored frame's column shows only the reporter every row behind a value
    shares, so it cannot say which the row read. On a computed frame such a row's value reads
    several reporters, as a compare's row sets one side's figure beside the other's. On a
    dataset collapse it is a total whose rows differ in reporter, a row naming none counting
    as one (`dfo_data_tools.materialise.output.groupby_codes`), which can add a reporter's rows to rows naming none,
    so the version can warn over it while its cell is null. On a raw dataset frame a null
    cell is a row that reads no reporter, which counts none. A frame whose version states no
    `reporters_combined` has no count for this to keep."""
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
    """The last valued point of `bound` at a period of `drawn` whose row is no projection,
    and whether a partial period the version recorded for the row reaches it. `None` when
    there is none."""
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
    """The estimated and provisional counts of the valued points at `periods`, each point
    counted under its row's `(measurementMethod, provenance)`."""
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
    """A coordinate's value, a `stat_var` cell's ref as its bare dcid."""
    if column == STAT_VAR_COLUMN and value is not None:
        return value.removeprefix(STAT_VAR_REF_PREFIX)
    return value


def _unit(*, cell: object, labels: Mapping[str, str]) -> Unit:
    """Maps a frame `unit` cell to the kit's unit: `None` stays `None`, a composed unit keeps
    its two sides, and any other cell is one `SimpleUnit`."""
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
    """Maps one side of a composed unit. A `StatVar` side `{stat_var}` is a `VariableSide`
    named by its bare dcid, with the frame's label for its prefixed ref."""
    if isinstance(part, Mapping) and "stat_var" in part:
        ref = cast("str", cast("Mapping[str, object]", part)["stat_var"])
        return VariableSide(
            stat_var=ref.removeprefix(STAT_VAR_REF_PREFIX), label=_label(ref=ref, labels=labels)
        )
    return _simple_unit(part=part, labels=labels)


def _simple_unit(*, part: object, labels: Mapping[str, str]) -> SimpleUnit:
    """Maps a unit ref or a converted unit `{currency, prices, base_year?, deflation_basis?}`
    to a `SimpleUnit`. A ref uses the frame's label where available. A converted unit specifies
    its ISO 4217 `currency`, and keeps `prices` and any `base_year` and `deflation_basis`."""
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
