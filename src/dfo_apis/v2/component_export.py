"""Represent component rows as CSV or a published component as PNG."""

from __future__ import annotations

import csv
import io
import math
import re
import textwrap
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Any

from dfo_frame_grammar import (
    FACET_IDENTITY_COLUMNS,
    STAT_VAR_COLUMN,
    STATUS_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
)
from PIL import Image, ImageDraw, ImageFont

from dfo_apis.v2.component_render import encoded
from dfo_data_tools.assembler.intents.bind import role_columns
from dfo_data_tools.materialise.output.formats import sanitize_csv_cell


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
_TABLE_ROWS = 8
_TABLE_COLUMNS = 6
_BAR_MAX = 16

type _Font = ImageFont.FreeTypeFont | ImageFont.ImageFont


def _clip(text: object, size: int) -> str:
    value = str(text)
    return value if len(value) <= size else value[: size - 1] + "…"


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
    value = str(label)
    if re.fullmatch(r"[0-9]{4}", value):
        return "year", int(value)
    if re.fullmatch(r"[0-9]{4}-Q[1-4]", value):
        return "quarter", int(value[:4]) * 4 + int(value[-1]) - 1
    if re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", value):
        return "month", int(value[:4]) * 12 + int(value[-2:]) - 1
    try:
        return "day", date.fromisoformat(value).toordinal()
    except ValueError:
        return None


def _series(rows: Sequence[Mapping[str, Any]], *, selected: str | None) -> dict[str, list[_Point]]:
    """Group observation grains without joining distinct roles, units or sources."""
    columns = tuple(dict.fromkeys(key for row in rows for key in row))
    roles = role_columns(columns=columns)
    coordinates = tuple(
        dict.fromkeys(
            column
            for column in (
                selected,
                "series",
                *roles,
                STAT_VAR_COLUMN,
                UNIT_COLUMN,
                *FACET_IDENTITY_COLUMNS,
            )
            if column in columns
        )
    )
    varying = {column for column in coordinates if len({str(row.get(column)) for row in rows}) > 1}
    grouped: dict[tuple[str, ...], list[_Point]] = {}
    labels: dict[tuple[str, ...], str] = {}
    for row in rows:
        period = _period(row.get(TIME_PERIOD_COLUMN))
        if period is None:
            continue
        key = tuple(str(row.get(column)) for column in coordinates)
        label = " / ".join(
            str(row[column])
            for column in coordinates
            if column in varying and row.get(column) is not None
        )
        if not label:
            label = str(row.get(selected or "series") or row.get(STAT_VAR_COLUMN) or "Values")
        labels[key] = label
        grouped.setdefault(key, []).append(
            _Point(
                str(row[TIME_PERIOD_COLUMN]),
                period[1],
                _number(row.get(VALUE_COLUMN)) if row.get(STATUS_COLUMN) is None else None,
            )
        )
    results: dict[str, list[_Point]] = {}
    for key, points in grouped.items():
        label = labels[key]
        if label in results:
            label = f"{label} ({len(results) + 1})"
        results[label] = sorted(points, key=lambda point: point.tick)
    return results


def _segments(points: Sequence[_Point]) -> list[list[_Point]]:
    """Break a line at an absent observation or a gap in its reporting periods."""
    lines: list[list[_Point]] = []
    for point in points:
        if point.value is None:
            continue
        if not lines or point.tick != lines[-1][-1].tick + 1:
            lines.append([point])
        else:
            lines[-1].append(point)
    return lines


def _table(draw: ImageDraw.ImageDraw, rows: Sequence[Mapping[str, Any]], font: _Font) -> str:
    columns = list(dict.fromkeys(key for row in rows for key in row))
    shown_columns = columns[:_TABLE_COLUMNS]
    if not shown_columns:
        return "No values to preview."
    width = 740 // len(shown_columns)
    for col, field in enumerate(shown_columns):
        x = 30 + col * width
        draw.text((x, 85), _clip(field, 14), fill=_ACCENT, font=font)
        for i, row in enumerate(rows[:_TABLE_ROWS]):
            value = row.get(field)
            draw.text(
                (x, 117 + i * 27),
                _clip(value if value is not None else "", 14),
                fill=_DARK,
                font=font,
            )
    return (
        f"Showing {min(len(rows), _TABLE_ROWS)} of {len(rows)} rows and "
        f"{len(shown_columns)} of {len(columns)} columns."
    )


def _axes(draw: ImageDraw.ImageDraw, values: list[float], font: _Font) -> Callable[[float], float]:
    left, top, right, bottom = _PLOT
    scale = max(map(abs, values)) or 1.0
    low, high = min(0.0, min(values) / scale), max(0.0, max(values) / scale)
    span = high - low or 1.0
    for number in range(5):
        fraction = number / 4
        y = bottom - (bottom - top) * fraction
        draw.line((left, y, right, y), fill=_GRID)
        draw.text(
            (left - 7, y),
            f"{(low + span * fraction) * scale:.3g}",
            fill=_DARK,
            font=font,
            anchor="rm",
        )
    draw.line((left, top, left, bottom, right, bottom), fill=_DARK)
    return lambda value: bottom - (bottom - top) * (value / scale - low) / span


def _ticks(draw: ImageDraw.ImageDraw, ticks: list[tuple[float, str]], font: _Font) -> None:
    if not ticks:
        return
    _, _, _, bottom = _PLOT
    indexes = {0, (len(ticks) - 1) // 2, len(ticks) - 1}
    for index in sorted(indexes):
        x, label = ticks[index]
        draw.line((x, bottom, x, bottom + 5), fill=_DARK)
        anchor = "lt" if index == 0 else "rt" if index == len(ticks) - 1 else "mt"
        draw.text((x, bottom + 7), _clip(label, 22), fill=_DARK, font=font, anchor=anchor)


def _lines(
    draw: ImageDraw.ImageDraw,
    rows: Sequence[Mapping[str, Any]],
    selected: str | None,
    font: _Font,
) -> str:
    grains = {period[0] for row in rows if (period := _period(row.get(TIME_PERIOD_COLUMN)))}
    if len(grains) > 1:
        return "Mixed reporting periods. " + _table(draw, rows, font)
    grouped = {
        label: points
        for label, points in _series(rows, selected=selected).items()
        if any(p.value is not None for p in points)
    }
    visible = list(grouped.items())[: len(_COLOURS)]
    dated = {point.tick: point.label for _, points in visible for point in points}
    values = [point.value for _, points in visible for point in points if point.value is not None]
    if not values:
        return "No dated values to plot."
    y = _axes(draw, values, font)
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
        for series in _segments(points):
            coords = [(x(p.tick), y(p.value)) for p in series if p.value is not None]
            if len(coords) > 1:
                draw.line(coords, fill=colour, width=3)
            for px, py in coords:
                draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill=colour)
        lx, ly = 32 + 255 * (index % 3), 348 + 20 * (index // 3)
        draw.line((lx, ly + 7, lx + 16, ly + 7), fill=colour, width=3)
        draw.text((lx + 22, ly), _clip(label, 28), fill=_DARK, font=font)
    return (
        f"Showing {len(visible)} of {len(grouped)} series." if len(visible) < len(grouped) else ""
    )


def _bars(
    draw: ImageDraw.ImageDraw,
    rows: Sequence[Mapping[str, Any]],
    selected: str | None,
    font: _Font,
) -> str:
    values = [
        (row, value)
        for row in rows
        if row.get(STATUS_COLUMN) is None and (value := _number(row.get(VALUE_COLUMN))) is not None
    ]
    shown = values[:_BAR_MAX]
    if not shown:
        return "No values to plot."
    y = _axes(draw, [value for _, value in shown], font)
    left, _, right, _ = _PLOT
    step = (right - left) / len(shown)
    ticks = []
    roles = role_columns(columns=tuple(rows[0]))
    for index, (row, value) in enumerate(shown):
        center = left + step * (index + 0.5)
        baseline, tip = y(0.0), y(value)
        draw.rectangle(
            (center - step * 0.3, min(tip, baseline), center + step * 0.3, max(tip, baseline)),
            fill=_ACCENT,
        )
        label = row.get(selected or "series") or " / ".join(
            str(row[key]) for key in roles if row.get(key) is not None
        )
        period = row.get(TIME_PERIOD_COLUMN)
        label = " · ".join(str(part) for part in (label, period) if part) or str(index + 1)
        ticks.append((center, label))
    _ticks(draw, ticks, font)
    return (
        f"Showing {len(shown)} of {len(values)} observations." if len(shown) < len(values) else ""
    )


def component_png(component: Mapping[str, Any]) -> bytes:
    """Draw a labelled, bounded PNG preview of the component's displayed data."""
    image = Image.new("RGB", _SIZE, _BACKGROUND)
    draw = ImageDraw.Draw(image)
    title_font = ImageFont.load_default(size=24)
    text_font = ImageFont.load_default(size=16)
    small_font = ImageFont.load_default(size=13)
    title = component.get("title") or component["kind"].replace("_", " ").capitalize()
    draw.text((30, 25), _clip(title, 58), font=title_font, fill=_DARK)
    rows = (component.get("payload") or {}).get("rows", [])
    kind = component["kind"]
    selected = (component.get("select") or {}).get("series")
    units = {row.get(UNIT_COLUMN) for row in rows}
    footer = ""
    if kind == "table" and rows:
        footer = _table(draw, rows, small_font)
    elif kind == "key_number" and rows:
        value = _number(rows[0].get(VALUE_COLUMN))
        draw.text(
            (30, 95),
            f"{value:.8g}" if value is not None else "No value",
            fill=_ACCENT,
            font=ImageFont.load_default(size=54),
        )
        detail = " · ".join(
            str(rows[0][field])
            for field in (TIME_PERIOD_COLUMN, UNIT_COLUMN)
            if rows[0].get(field) is not None
        )
        draw.text((31, 170), detail, fill=_DARK, font=text_font)
    elif kind in {"bar", "line"} and rows:
        if len(units) > 1:
            footer = "Mixed units. " + _table(draw, rows, small_font)
        else:
            unit = next(iter(units), None)
            if unit is not None:
                draw.text((82, 76), _clip(unit, 60), fill=_DARK, font=small_font)
            footer = (
                _bars(draw, rows, selected, small_font)
                if kind == "bar"
                else _lines(draw, rows, selected, small_font)
            )
    else:
        text = component.get("text", "")
        if kind == "page" and not text:
            text = f"{len(component.get('items', []))} items"
        lines = textwrap.wrap(text, width=70)
        draw.multiline_text((30, 88), "\n".join(lines[:12]), font=text_font, fill=_DARK)
        if len(lines) > 12:
            footer = "Text continues in the component."
    if footer:
        draw.text((30, 397), footer, fill=_DARK, font=small_font)
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()
