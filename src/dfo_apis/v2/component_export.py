"""Represent component rows as CSV or a published component as PNG."""

from __future__ import annotations

import csv
import io
import itertools
import json
import math
import re
import textwrap
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from os.path import commonprefix
from pathlib import Path
from typing import Any

from dfo_frame_grammar import (
    FACET_IDENTITY_COLUMNS,
    STAT_VAR_COLUMN,
    STATUS_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
    parse_time_period,
)
from PIL import Image, ImageDraw, ImageFont

from dfo_apis.datasets.analysis.builds.variable_names import CALCULATED, is_calculated
from dfo_apis.datasets.render.unit_labels import unit_label
from dfo_apis.datasets.serving.builds.files import enrichment_requests
from dfo_apis.datasets.serving.builds.native_units import PER, RATIO
from dfo_apis.v2.component_render import encoded
from dfo_data_tools.assembler.core.ports import Continuation
from dfo_data_tools.assembler.intents.bind import role_columns
from dfo_data_tools.description.text.steps_text import plural_label, singular_label
from dfo_data_tools.materialise.output.formats import sanitize_csv_cell
from dfo_data_tools.materialise.output.projection import UnitParts
from dfo_data_tools.materialise.output.reshape import MEASUREMENT_METHOD_COLUMN
from dfo_data_tools.materialise.output.unit_cells import unit_key_text, units_by_identity
from dfo_data_tools.materialise.vocabulary.continued_series import continuation_leads
from dfo_data_tools.platform.vocabulary.columns import PROVENANCE_COLUMN

_SERIES_ID_COLUMN = "series_id"
"""The column of a resolved chart's rows (`_resolved_chart_rows`) that keeps its series apart. It
groups points and is no label."""
_SERIES_COLUMN = "series"
"""The column of those rows that holds the series' label, which each drawing reads by name."""


def _enrichment_columns(columns: Sequence[str]) -> frozenset[str]:
    """Every column the rows can add beside `stat_var`, the roles and the facets in `columns`,
    named as the rows' writer names them (`files.enrichment_requests`)."""
    return frozenset(f"{column}_{field}" for column, field in enrichment_requests(columns))


def _roles(*, columns: Sequence[str]) -> tuple[str, ...]:
    """The entity-role columns of a component's served rows (`role_columns`), leaving out the
    enrichment columns (`_enrichment_columns`) and the two columns of a resolved chart's
    series."""
    beside = _enrichment_columns(columns) | {_SERIES_ID_COLUMN, _SERIES_COLUMN}
    return tuple(role for role in role_columns(columns=columns) if role not in beside)


def component_csv(rows: Sequence[Mapping[str, Any]]) -> bytes:
    """Export the component's displayed rows in the same order and with the same cells."""
    columns = list(dict.fromkeys(key for row in rows for key in row))
    if not columns:
        return b""
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=columns)
    writer.writeheader()
    writer.writerows(
        {
            key: encoded(value).decode()
            if isinstance(value, (dict, list))
            else sanitize_csv_cell(value)
            for key, value in row.items()
        }
        for row in rows
    )
    return out.getvalue().encode()


_SIZE = (800, 420)
_BACKGROUND = "#ffffff"
_DARK = "#17263a"
_ACCENT = "#156866"
_GRID = "#acb8c5"
_COLOURS = (_ACCENT, "#2858ab", "#a8402d", "#68509c", "#875c16", "#576e26")
_PLOT = (82, 102, 766, 314)
_NAMED_PLOT = (290, 102, 766, 350)
_TABLE_ROWS = 8
_TABLE_COLUMNS = 6
_BAR_MAX = 16
_CELL_TEXT = 14
_TICK_TEXT = 22
_BAR_TEXT = 32
_LEGEND_TEXT = 28
"""The most characters a table cell, an axis tick, a bar's name and a legend entry print."""
_FONT_FILE = Path(__file__).with_name("fonts") / "DejaVuSans.ttf"

type _Font = ImageFont.FreeTypeFont | ImageFont.ImageFont


def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(_FONT_FILE, size=size)


def _clip(text: object, size: int) -> str:
    value = str(text)
    return value if len(value) <= size else value[: size - 1] + "…"


def _short_labels(labels: Sequence[str], *, size: int) -> list[str]:
    """`labels` within `size` characters each and all different. Labels that read the same once cut
    lose the words they share instead ("Official…net disbursements"), and one that repeats another
    has its position after it."""
    alike: dict[str, set[str]] = {}
    for label in labels:
        alike.setdefault(_clip(label, size), set()).add(label)
    short: list[str] = []
    for number, label in enumerate(labels, start=1):
        cut = _clip(label, size)
        if len(group := alike[cut]) > 1:
            cut = _from_difference(label, group, size=size)
        base, suffixes = cut, itertools.count(number)
        while cut in short:
            suffix = f" ({next(suffixes)})"
            cut = _clip(base, size - len(suffix)) + suffix
        short.append(cut)
    return short


def _from_difference(label: str, group: Collection[str], *, size: int) -> str:
    """The start of `label` and, from the first word in which the labels of `group` differ, the
    rest."""
    shared = re.sub(r"\w+$", "", commonprefix(list(group)))  # noqa: RUF071 (words, no path)
    rest = _clip(label[len(shared) :], size - size // 3 - 1)
    return f"{label[: size - len(rest) - 1].rstrip()}…{rest}"


def _number(value: object) -> float | None:
    if not isinstance(value, (int, float, Decimal)) or isinstance(value, bool):
        return None
    converted = float(value)
    return converted if math.isfinite(converted) else None


@dataclass(frozen=True, slots=True)
class _Point:
    label: str
    tick: int
    value: float | None


def _period(label: object) -> tuple[str, int] | None:
    if not isinstance(label, str):
        return None
    if re.fullmatch(r"[0-9]{4}-Q[1-4]", label):
        return "quarter", int(label[:4]) * 4 + int(label[-1]) - 1
    try:
        period = parse_time_period(label)
        if period.grain == "year":
            return period.grain, int(period.end)
        if period.grain == "month":
            return period.grain, int(period.end[:4]) * 12 + int(period.end[-2:]) - 1
        return period.grain, date.fromisoformat(period.end).toordinal()
    except ValueError:
        return None


def _unit_cell(unit: object) -> object:
    """The logical unit behind a served row's unit text (`files.served_unit_text`: a ref as
    it is, a converted or composed unit as its JCS object), a Parquet struct, or a resolved
    chart's JSON cell."""
    if isinstance(unit, str) and unit.startswith("{"):
        try:
            return json.loads(unit)
        except json.JSONDecodeError:
            return unit
    if not isinstance(unit, Mapping):
        return unit
    if "ref" in unit and (ref := unit["ref"]) is not None:
        return unit.get("label") or ref
    if isinstance(request := unit.get("request"), Mapping):
        return {key: value for key, value in request.items() if value is not None}
    if isinstance(composed := unit.get("composed"), str):
        try:
            return json.loads(composed)
        except json.JSONDecodeError:
            return composed
    return unit


def _variable_text(ref: str) -> str:
    """The words for the variable `ref` of a unit that has no label: a general one for the id of a
    calculation, which says nothing to a reader."""
    return CALCULATED if is_calculated(ref) else ref.removeprefix("dcid:")


def _unit_text(unit: object, *, one: bool = False) -> str:
    """A unit in words, a countable noun in the plural ("Years", "Deaths per Person"), or in the
    singular after the number 1 ("Year", "Death per Person")."""
    cell = _unit_cell(unit)
    if isinstance(cell, Mapping):
        if "numerator" in cell and "denominator" in cell:
            numerator = _unit_text(cell["numerator"], one=one)
            return f"{numerator} per {_unit_text(cell['denominator'], one=True)}"
        if isinstance(variable := cell.get("stat_var"), str):
            return str(cell.get("label") or _variable_text(variable))
        if "currency" in cell and "prices" in cell:
            return (
                unit_label(
                    UnitParts(
                        unit=cell["currency"],
                        currency=cell["currency"],
                        price_basis=cell["prices"],
                        base_year=cell.get("base_year"),
                        deflated_by=cell.get("deflation_basis"),
                    ),
                    None,
                )
                or ""
            )
        return ""
    if cell is None:
        return ""
    return singular_label(str(cell)) if one else plural_label(str(cell))


def _cell_text(row: Mapping[str, Any], column: str) -> str:
    """The words of a row's cell: the label served beside it, else the cell itself, and "" for a
    cell with neither. A converted unit is short ("USD/current") so that a table's narrow column
    has its currency and prices, and a quotient has its label only where that names both units
    (`quotient_label`)."""
    value = row.get(column)
    if column == UNIT_COLUMN:
        stated = row.get(f"{UNIT_COLUMN}_label")
        cell = _unit_cell(value)
        if not isinstance(cell, Mapping):
            return _unit_text(stated or cell)
        if "numerator" in cell and stated and _names_both(stated):
            return str(stated)
        if "currency" in cell and "prices" in cell:
            return unit_key_text(cell) if stated in (None, _unit_text(cell)) else str(stated)
        return _unit_text(cell)
    if value is None:
        return ""
    return str(row.get(f"{column}_label") or value)


def _display_number(value: float, *, significant_digits: int | None = None) -> str:
    number = str(value) if significant_digits is None else format(value, f".{significant_digits}g")
    text = f"{Decimal(number):,f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def _axis_number(value: float) -> str:
    for scale, suffix in ((1e12, "tn"), (1e9, "bn"), (1e6, "m")):
        if abs(value) >= scale:
            return _display_number(value / scale, significant_digits=4) + suffix
    return _display_number(value, significant_digits=4)


def _series(
    rows: Sequence[Mapping[str, Any]],
    *,
    selected: str | None,
    continuation: Continuation | None = None,
) -> dict[str, list[_Point]]:
    """Group observation grains and join only the estimates recorded as continuations."""
    columns = tuple(dict.fromkeys(key for row in rows for key in row))
    roles = _roles(columns=columns)
    coordinates = tuple(
        dict.fromkeys(
            column
            for column in (
                selected,
                _SERIES_ID_COLUMN,
                _SERIES_COLUMN,
                *roles,
                STAT_VAR_COLUMN,
                UNIT_COLUMN,
                *(FACET_IDENTITY_COLUMNS if _SERIES_COLUMN not in columns else ()),
            )
            if column in columns
        )
    )
    grouped: dict[tuple[bytes, ...], list[_Point]] = {}
    representatives: dict[tuple[bytes, ...], Mapping[str, Any]] = {}
    for row in rows:
        period = _period(row.get(TIME_PERIOD_COLUMN))
        if period is None:
            continue
        key = tuple(encoded(row.get(column)) for column in coordinates)
        representatives[key] = row
        grouped.setdefault(key, []).append(
            _Point(
                str(row[TIME_PERIOD_COLUMN]),
                period[1],
                _number(row.get(VALUE_COLUMN)) if row.get(STATUS_COLUMN) is None else None,
            )
        )

    if continuation is not None and MEASUREMENT_METHOD_COLUMN in coordinates:
        keys = list(grouped)
        method = coordinates.index(MEASUREMENT_METHOD_COLUMN)
        leads = continuation_leads(
            continuation.series,
            identities=[key[:method] + key[method + 1 :] for key in keys],
            methods=[representatives[key].get(MEASUREMENT_METHOD_COLUMN) for key in keys],
            provenances=[representatives[key].get(PROVENANCE_COLUMN) for key in keys],
        )
        last_reported = {
            key: max((point.tick for point in points if point.value is not None), default=-1)
            for key, points in grouped.items()
        }
        for key, lead in zip(keys, leads, strict=True):
            if lead is not None:
                base = keys[lead]
                grouped[base].extend(
                    point for point in grouped.pop(key) if point.tick > last_reported[base]
                )
                representatives.pop(key)

    varying = _varying_columns(
        list(representatives.values()), (c for c in coordinates if c != _SERIES_ID_COLUMN)
    )
    labels: list[str] = []
    for key in grouped:
        row = representatives[key]
        label = row.get(_SERIES_COLUMN) or " / ".join(
            text for column in varying if (text := _cell_text(row, column))
        )
        if not label:
            label = " / ".join(text for role in roles if (text := _cell_text(row, role)))
        labels.append(
            label
            or _cell_text(row, selected or _SERIES_COLUMN)
            or _cell_text(row, STAT_VAR_COLUMN)
            or "Values"
        )
    return {
        label: sorted(points, key=lambda point: point.tick)
        for label, points in zip(
            _short_labels(labels, size=_LEGEND_TEXT), grouped.values(), strict=True
        )
    }


def _step(points: Sequence[_Point], *, chart: Iterable[Sequence[_Point]]) -> int:
    """The periods between two neighbouring reports of a series, its shortest gap. Two reports tell
    no gap from a step, so a series with fewer than three takes the shortest gap on the `chart`."""
    ticks = {point.tick for point in points}
    series = [ticks] if len(ticks) > 2 else [{point.tick for point in each} for each in chart]
    return min(
        (end - start for each in series for start, end in itertools.pairwise(sorted(each))),
        default=1,
    )


def _segments(points: Sequence[_Point], *, step: int) -> list[list[_Point]]:
    """Break a line at an absent observation or where a report `step` periods on is missing."""
    lines: list[list[_Point]] = []
    last: _Point | None = None
    for point in points:
        if point.value is None:
            last = None
            continue
        if last is None or point.tick != last.tick + step:
            lines.append([point])
        else:
            lines[-1].append(point)
        last = point
    return lines


def _varying_columns(rows: Sequence[Mapping[str, Any]], columns: Iterable[str]) -> list[str]:
    return [column for column in columns if len({encoded(row.get(column)) for row in rows}) > 1]


def _table(
    draw: ImageDraw.ImageDraw,
    rows: Sequence[Mapping[str, Any]],
    font: _Font,
    *,
    show_values: bool = False,
) -> str:
    """Draw the first rows, each cell in words (`_cell_text`). The columns that describe another
    one are left out, and the period, the value and the unit always have a place. With
    `show_values`, a chart's rows, the other columns are the ones that tell its series apart."""
    served = tuple(dict.fromkeys(key for row in rows for key in row))
    beside = _enrichment_columns(served) | {_SERIES_ID_COLUMN}
    columns = [column for column in served if column not in beside]
    values = [
        column for column in (TIME_PERIOD_COLUMN, VALUE_COLUMN, UNIT_COLUMN) if column in columns
    ]
    room = _TABLE_COLUMNS - len(values)
    names: dict[object, str] = {}
    if show_values:
        labels = _varying_columns(rows, (*_roles(columns=served), STAT_VAR_COLUMN))
        if _varying_columns(rows, (_SERIES_ID_COLUMN, _SERIES_COLUMN)):
            labels.insert(0, _SERIES_COLUMN)
            for row in rows:
                if (series := row.get(_SERIES_ID_COLUMN)) is not None:
                    names.setdefault(series, _cell_text(row, _SERIES_COLUMN) or "Values")
            short = _short_labels(list(names.values()), size=_CELL_TEXT)
            names = dict(zip(names, short, strict=True))
        shown_columns = labels[:room] + values
    else:
        shown = {*[column for column in columns if column not in values][:room], *values}
        shown_columns = [column for column in columns if column in shown]
    if not shown_columns:
        return "No values to preview."
    width = 740 // len(shown_columns)
    for col, field in enumerate(shown_columns):
        x = 30 + col * width
        draw.text((x, 85), _clip(field, _CELL_TEXT), fill=_ACCENT, font=font)
        for i, row in enumerate(rows[:_TABLE_ROWS]):
            text = names.get(row.get(_SERIES_ID_COLUMN)) if field == _SERIES_COLUMN else None
            draw.text(
                (x, 117 + i * 27),
                _clip(text or _cell_text(row, field), _CELL_TEXT),
                fill=_DARK,
                font=font,
            )
    return (
        f"Showing {min(len(rows), _TABLE_ROWS)} of {len(rows)} rows and "
        f"{len(shown_columns)} of {len(columns)} columns."
    )


@dataclass(frozen=True, slots=True)
class _ValueAxis:
    """The scale and the bounds a chart states for its values, `None` for a bound that follows the
    data."""

    log: bool = False
    low: float | None = None
    high: float | None = None


def _value_axis(chart: Mapping[str, Any]) -> _ValueAxis:
    stated = chart.get("y_axis") or chart.get("value_axis") or {}
    bounds = stated.get("range") or {}
    return _ValueAxis(
        log=stated.get("scale") == "log",
        low=_number(bounds.get("min")),
        high=_number(bounds.get("max")),
    )


def _value_scale(
    values: Sequence[float], *, axis: _ValueAxis
) -> tuple[Callable[[float], float], list[float]]:
    """Where a value lies along `axis`, 0 at its low end and 1 at its high end, and the values of
    its grid lines. An end that follows the data has every one of `values` and zero inside it."""
    if axis.log:
        return _log_scale(values, axis=axis)
    ends = [
        min(0.0, *values) if axis.low is None else axis.low,
        max(0.0, *values) if axis.high is None else axis.high,
    ]
    scale = max(map(abs, ends)) or 1.0
    low, high = (end / scale for end in ends)
    span = high - low or 1.0
    grid = [(low + span * number / 4) * scale for number in range(5)]
    return lambda value: (value / scale - low) / span, grid


def _log_scale(
    values: Sequence[float], *, axis: _ValueAxis
) -> tuple[Callable[[float], float], list[float]]:
    """`_value_scale` for a logarithmic axis of `values`, which are all positive, as the drawing
    requires. An end that follows the data is the power of ten beyond it, and zero lies below every
    one."""
    low = math.log10(axis.low) if axis.low else math.floor(math.log10(min(values)))
    high = math.log10(axis.high) if axis.high else math.ceil(math.log10(max(values)))
    if high <= low:
        low, high = low - 1, high + 1
    powers = range(math.ceil(low), math.floor(high) + 1)
    grid = [10.0**power for power in powers[:: math.ceil(len(powers) / 6) or 1]]
    if len(grid) < 3:
        grid = [10 ** (low + (high - low) * number / 4) for number in range(5)]

    def place(value: float) -> float:
        return (math.log10(value) - low) / (high - low) if value > 0 else -math.inf

    return place, grid


def _axes(
    draw: ImageDraw.ImageDraw, values: Sequence[float], font: _Font, *, axis: _ValueAxis
) -> Callable[[float], float]:
    left, top, right, bottom = _PLOT
    place, grid = _value_scale(values, axis=axis)

    def y(value: float) -> float:
        return bottom - (bottom - top) * place(value)

    for value in grid:
        draw.line((left, y(value), right, y(value)), fill=_GRID)
        draw.text((left - 7, y(value)), _axis_number(value), fill=_DARK, font=font, anchor="rm")
    if 0 < place(0.0) <= 1:
        draw.line((left, y(0.0), right, y(0.0)), fill=_DARK)
    draw.line((left, top, left, bottom, right, bottom), fill=_DARK)
    return y


def _rank_axis(
    draw: ImageDraw.ImageDraw, values: list[float], font: _Font
) -> Callable[[float], float]:
    """The value axis of ranks, with 1 at the top and whole numbers beside it."""
    left, top, right, bottom = _PLOT
    last = max(2, math.ceil(max(values)))

    def y(rank: float) -> float:
        return top + (bottom - top) * (rank - 1) / (last - 1)

    for rank in dict.fromkeys(round(1 + (last - 1) * number / 4) for number in range(5)):
        draw.line((left, y(rank), right, y(rank)), fill=_GRID)
        draw.text((left - 7, y(rank)), str(rank), fill=_DARK, font=font, anchor="rm")
    draw.line((left, top, left, bottom, right, bottom), fill=_DARK)
    return y


def _ticks(draw: ImageDraw.ImageDraw, ticks: list[tuple[float, str]], font: _Font) -> None:
    if not ticks:
        return
    _, _, _, bottom = _PLOT
    last = len(ticks) - 1
    indexes = dict.fromkeys((0, last, last // 2))
    ranges: list[tuple[float, float]] = []
    for index in indexes:
        x, label = ticks[index]
        draw.line((x, bottom, x, bottom + 5), fill=_DARK)
        anchor = "mt" if last == 0 else "lt" if index == 0 else "rt" if index == last else "mt"
        xy = (x, bottom + 7)
        label = _clip(label, _TICK_TEXT)
        left, _, right, _ = draw.textbbox(xy, label, font=font, anchor=anchor)
        if any(left < end + 6 and start - 6 < right for start, end in ranges):
            continue
        ranges.append((left, right))
        draw.text(xy, label, fill=_DARK, font=font, anchor=anchor)


def _lines(
    draw: ImageDraw.ImageDraw,
    rows: Sequence[Mapping[str, Any]],
    selected: str | None,
    font: _Font,
    *,
    continuation: Continuation | None,
    axis: _ValueAxis,
    ordinal: bool = False,
) -> str:
    periods = {_period(row.get(TIME_PERIOD_COLUMN)) for row in rows}
    if None in periods:
        return "Some reporting periods cannot be plotted. " + _table(
            draw, rows, font, show_values=True
        )
    if len({period[0] for period in periods if period is not None}) > 1:
        return "Mixed reporting periods. " + _table(draw, rows, font, show_values=True)
    grouped = {
        label: points
        for label, points in _series(rows, selected=selected, continuation=continuation).items()
        if any(p.value is not None for p in points)
    }
    visible = list(grouped.items())[: len(_COLOURS)]
    dated = {point.tick: point.label for _, points in visible for point in points}
    values = [point.value for _, points in visible for point in points if point.value is not None]
    if not values:
        return "No dated values to plot."
    y = _rank_axis(draw, values, font) if ordinal else _axes(draw, values, font, axis=axis)
    left, _, right, _ = _PLOT
    first, last = min(dated), max(dated)

    def x(tick: int) -> float:
        return (
            (left + right) / 2
            if first == last
            else left + (right - left) * (tick - first) / (last - first)
        )

    _ticks(draw, [(x(tick), label) for tick, label in sorted(dated.items())], font)
    for index, (label, points) in enumerate(visible):
        colour = _COLOURS[index]
        for series in _segments(points, step=_step(points, chart=grouped.values())):
            coords = [(x(p.tick), y(p.value)) for p in series if p.value is not None]
            if len(coords) > 1:
                draw.line(coords, fill=colour, width=3)
            for px, py in coords:
                draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill=colour)
        lx, ly = 32 + 255 * (index % 3), 348 + 20 * (index // 3)
        draw.line((lx, ly + 7, lx + 16, ly + 7), fill=colour, width=3)
        draw.text((lx + 22, ly), _clip(label, _LEGEND_TEXT), fill=_DARK, font=font)
    return (
        f"Showing {len(visible)} of {len(grouped)} series." if len(visible) < len(grouped) else ""
    )


def _bars(
    draw: ImageDraw.ImageDraw,
    rows: Sequence[Mapping[str, Any]],
    selected: str | None,
    font: _Font,
    *,
    axis: _ValueAxis,
    ordinal: bool = False,
) -> str:
    values = [
        (row, value)
        for row in rows
        if row.get(STATUS_COLUMN) is None and (value := _number(row.get(VALUE_COLUMN))) is not None
    ]
    if ordinal and len({row.get(TIME_PERIOD_COLUMN) for row, _ in values}) == 1:
        values.sort(key=lambda each: each[1])
    shown = values[:_BAR_MAX]
    if not shown:
        return "No values to plot."
    roles = _roles(columns=tuple(rows[0]))
    dimensions = (selected,) if selected is not None else (_SERIES_COLUMN, *roles, STAT_VAR_COLUMN)
    varying = _varying_columns(rows, (*dimensions, TIME_PERIOD_COLUMN))
    dated = varying == [TIME_PERIOD_COLUMN]
    labels = [
        " · ".join(text for key in varying if (text := _cell_text(row, key)))
        or _cell_text(row, selected or _SERIES_COLUMN)
        or _cell_text(row, TIME_PERIOD_COLUMN)
        or str(number)
        for number, (row, _) in enumerate(shown, start=1)
    ]
    names = _short_labels(labels, size=_TICK_TEXT if dated else _BAR_TEXT)
    bars = [(name, value) for name, (_, value) in zip(names, shown, strict=True)]
    (_dated_bars if dated else _named_bars)(draw, bars, font, axis=axis)
    return (
        f"Showing {len(shown)} of {len(values)} observations." if len(shown) < len(values) else ""
    )


def _dated_bars(
    draw: ImageDraw.ImageDraw,
    bars: Sequence[tuple[str, float]],
    font: _Font,
    *,
    axis: _ValueAxis,
) -> None:
    """Draw one bar per period, over a time axis. Bars start at zero, or at the end of the value
    axis nearest to it where a stated range leaves zero out."""
    y = _axes(draw, [value for _, value in bars], font, axis=axis)
    left, top, right, bottom = _PLOT
    start = min(max(y(0.0), top), bottom)
    step = (right - left) / len(bars)
    ticks: list[tuple[float, str]] = []
    for index, (period, value) in enumerate(bars):
        center = left + step * (index + 0.5)
        near, far = sorted((start, y(value)))
        draw.rectangle((center - step * 0.3, near, center + step * 0.3, far), fill=_ACCENT)
        ticks.append((center, period))
    _ticks(draw, ticks, font)


def _named_bars(
    draw: ImageDraw.ImageDraw,
    bars: Sequence[tuple[str, float]],
    font: _Font,
    *,
    axis: _ValueAxis,
) -> None:
    """Draw one bar per line, with its name beside it, from where `_dated_bars` starts them."""
    left, top, right, bottom = _NAMED_PLOT
    place, grid = _value_scale([value for _, value in bars], axis=axis)

    def x(value: float) -> float:
        return left + (right - left) * place(value)

    for value in grid:
        draw.line((x(value), top, x(value), bottom), fill=_GRID)
        draw.text((x(value), bottom + 7), _axis_number(value), fill=_DARK, font=font, anchor="mt")
    start = min(max(x(0.0), left), right)
    step = (bottom - top) / len(bars)
    half = min(step * 0.3, 18)
    for index, (name, value) in enumerate(bars):
        center = top + step * (index + 0.5)
        near, far = sorted((start, x(value)))
        draw.rectangle((near, center - half, far, center + half), fill=_ACCENT)
        draw.text((left - 7, center), name, fill=_DARK, font=font, anchor="rm")
    draw.line((start, top, start, bottom), fill=_DARK)


def _resolved_chart_rows(chart: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            _SERIES_ID_COLUMN: series["id"],
            _SERIES_COLUMN: series["label"],
            TIME_PERIOD_COLUMN: point["period"],
            VALUE_COLUMN: point.get("value"),
            UNIT_COLUMN: series.get("unit"),
        }
        for series in chart.get("series", ())
        for point in series["points"]
    ]


_PERCENT = "Percent"
_RELATIVE_CHANGE = frozenset({"RelativeChange", "Relative change"})


def _unit_name(row: Mapping[str, Any]) -> object:
    cell = row.get(UNIT_COLUMN)
    return cell.get("ref") if isinstance(cell, Mapping) else cell


def _as_percent(row: Mapping[str, Any]) -> Mapping[str, Any]:
    """`row` with a relative change, which is stored as a fraction of its start value, in per
    cent. A difference between two of them is in the unit of the figure."""
    if _unit_name(row) not in _RELATIVE_CHANGE:
        return row
    read = {**row, UNIT_COLUMN: _PERCENT, f"{UNIT_COLUMN}_label": None}
    if (value := _number(row.get(VALUE_COLUMN))) is not None:
        read[VALUE_COLUMN] = _hundredfold(value)
    change = row.get("change") or {}
    delta = _number(change.get("value"))
    if delta is not None and change["derivation"] != "percent_change":
        read["change"] = {**change, "value": _hundredfold(delta)}
    return read


def _hundredfold(value: float) -> float:
    """`value` times 100 with no digit that the product of two floats adds."""
    return float(f"{value * 100:.12g}")


def _key_number(
    draw: ImageDraw.ImageDraw,
    row: Mapping[str, Any],
    font: _Font,
    *,
    of: str,
) -> None:
    """Draw the figure of `row` with its year and unit, then its change, then what it is the figure
    `of`."""
    value = _number(row.get(VALUE_COLUMN))
    headline = _display_number(value) if value is not None else "No value"
    headline_font = _font(min(54, 1400 // max(len(headline), 1)))
    draw.text((30, 95), headline, fill=_ACCENT, font=headline_font)
    unit = _unit_of(row, one=value == 1)
    detail = " · ".join(part for part in (str(row.get(TIME_PERIOD_COLUMN) or ""), unit) if part)
    draw.text((31, 170), detail, fill=_DARK, font=font)
    change = row.get("change")
    if change and (delta := _number(change.get("value"))) is not None:
        # A percentage of a total is labelled by it: "Percent of GNI".
        points = " pts" if str(_unit_name(row)).startswith(_PERCENT) else ""
        unit = "%" if change["derivation"] == "percent_change" else points
        difference = (
            ("+" if delta > 0 else "") + _display_number(delta, significant_digits=6) + unit
        )
        draw.text(
            (31, 204), f"{difference} · {' to '.join(change['basis'])}", fill=_DARK, font=font
        )
    lines = textwrap.wrap(of, width=_FIGURE_TEXT, max_lines=5, placeholder=" …")
    draw.multiline_text((31, 250), "\n".join(lines), fill=_DARK, font=font)


_FIGURE_TEXT = 82
"""The most characters of a line under a key number."""


def _figure_of(row: Mapping[str, Any]) -> str:
    """The measure, the parties and the codes of the one figure `row`, which its dataset can have
    beside those of other parties: "Gross ODA · Germany · Ethiopia"."""
    columns = [STAT_VAR_COLUMN, *_roles(columns=tuple(row))]
    return " · ".join(
        dict.fromkeys(text for column in columns if (text := _cell_text(row, column)))
    )


def _stated_unit(row: Mapping[str, Any]) -> str | None:
    """The unit of `row` in the words of its label, `None` for a row without one or whose label
    states the prices of a quotient alone."""
    stated = row.get(f"{UNIT_COLUMN}_label")
    cell = _unit_cell(row.get(UNIT_COLUMN))
    if not stated or (
        isinstance(cell, Mapping) and "numerator" in cell and not _names_both(stated)
    ):
        return None
    return str(stated)


def _unit_of(row: Mapping[str, Any], *, one: bool = False) -> str:
    """The unit of `row` in the words of its label, else of its cell."""
    stated, cell = _stated_unit(row), row.get(UNIT_COLUMN)
    if stated is not None and isinstance(_unit_cell(cell), Mapping):
        return stated
    return _unit_text(stated or cell, one=one)


def _names_both(label: str) -> bool:
    """Whether the `label` of a quotient names both units, where any other states its prices."""
    return label == RATIO or PER in label


_SOURCE_HEIGHT = 50
_CITE_AS_TOP = 366


def _sources(draw: ImageDraw.ImageDraw, component: Mapping[str, Any], *, top: int) -> str:
    """Draw each source of a source card or a citation from `top` down, its name over its licence,
    and the citation link under them."""
    name_font, small_font = _font(16), _font(13)
    named = list(
        dict.fromkeys(
            (each["source"], each.get("licence") or "Licence not stated")
            for each in component.get("citation", ())
        )
    )
    shown = named[: (_CITE_AS_TOP - top) // _SOURCE_HEIGHT]
    for place, (name, licence) in enumerate(shown):
        y = top + place * _SOURCE_HEIGHT
        draw.text((30, y), _clip(name, 76), fill=_ACCENT, font=name_font)
        draw.text((30, y + 22), _clip(licence, 92), fill=_DARK, font=small_font)
    draw.text((30, _CITE_AS_TOP), component["cite_as"], fill=_DARK, font=small_font)
    return f"Showing {len(shown)} of {len(named)} sources." if len(shown) < len(named) else ""


def component_png(
    component: Mapping[str, Any],
    *,
    continuation: Continuation | None = None,
    dataset_title: str | None = None,
) -> bytes:
    """Draw a labelled, bounded PNG preview of the component's displayed data, under its own title
    or else that of its dataset."""
    image = Image.new("RGB", _SIZE, _BACKGROUND)
    draw = ImageDraw.Draw(image)
    title_font = _font(24)
    text_font = _font(16)
    small_font = _font(13)
    payload = component.get("payload") or {}
    chart = ((payload.get("chart") or {}).get("resolved_payload") or {}).get("component") or {}
    kind = component["kind"]
    title = component.get("title") or (chart.get("title") or {}).get("text") or dataset_title
    draw.text(
        (30, 25),
        _clip(title or kind.replace("_", " ").capitalize(), 58),
        font=title_font,
        fill=_DARK,
    )
    rows = payload.get("rows", [])
    ordinal = payload.get("ordinal") is True
    selected = (component.get("select") or {}).get("series")
    footer = ""
    if kind == "table" and rows:
        footer = _table(draw, rows, small_font)
    elif kind == "key_number" and (chart or rows):
        point = {**chart, TIME_PERIOD_COLUMN: chart.get("period")} if chart else rows[0]
        # A drawn chart has the label of its figure, and the dataset the parties of its one row.
        of = _figure_of(rows[0]) if len(rows) == 1 or not chart else str(chart.get("label") or "")
        _key_number(draw, _as_percent(point), text_font, of=of)
    elif kind in {"bar", "line"} and (chart or rows):
        if chart:
            rows = _resolved_chart_rows(chart)
        units = units_by_identity(
            entries=((index, _unit_cell(row.get(UNIT_COLUMN))) for index, row in enumerate(rows)),
            frame_unit_keys=None,
        )
        if len(units) > 1:
            footer = "Mixed units. " + _table(draw, rows, small_font, show_values=True)
        else:
            stated = {_unit_of(row): None for row in rows}
            unit = " · ".join(filter(None, stated))
            roles = _roles(columns=tuple(rows[0])) if rows and kind == "bar" and not chart else ()
            varying_roles = _varying_columns(rows, roles)
            constants = [
                text
                for role in roles
                if role not in varying_roles and (text := _cell_text(rows[0], role))
            ]
            # A line names its periods on its axis. Bars at one period name it here, since the
            # title may say "latest year" and the image outlives the data it was drawn from.
            periods = {_cell_text(row, TIME_PERIOD_COLUMN) for row in rows}
            period = periods.pop() if kind == "bar" and len(periods) == 1 else ""
            axis = _value_axis(chart)
            scale = "log scale" if axis.log and not ordinal else ""
            detail = " · ".join(part for part in (period, unit, scale, *constants) if part)
            if detail:
                draw.text((82, 76), _clip(detail, 60), fill=_DARK, font=small_font)
            footer = (
                _bars(
                    draw,
                    rows,
                    selected,
                    small_font,
                    axis=axis,
                    ordinal=ordinal and not chart,
                )
                if kind == "bar"
                else _lines(
                    draw,
                    rows,
                    selected,
                    small_font,
                    continuation=continuation,
                    axis=axis,
                    ordinal=ordinal,
                )
            )
    else:
        cited = "cite_as" in component
        room = 3 if cited else 12
        lines = textwrap.wrap(component.get("text", ""), width=70)
        draw.multiline_text((30, 88), "\n".join(lines[:room]), font=text_font, fill=_DARK)
        if len(lines) > room:
            footer = "Text continues in the component."
        if cited:
            top = 88 + 24 * min(len(lines), room) + (16 if lines else 0)
            footer = " ".join(filter(None, (_sources(draw, component, top=top), footer)))
    if footer:
        draw.text((30, 397), footer, fill=_DARK, font=small_font)
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()
