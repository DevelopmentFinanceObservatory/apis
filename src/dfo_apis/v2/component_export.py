"""Represent component rows as CSV or a published component as PNG."""

from __future__ import annotations

import csv
import io
import math
import textwrap
from collections.abc import Mapping, Sequence
from typing import Any

from dfo_frame_grammar import VALUE_COLUMN
from PIL import Image, ImageDraw, ImageFont

from dfo_apis.v2.component_render import encoded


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
            key: encoded(value).decode() if isinstance(value, (dict, list)) else value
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


def component_png(component: Mapping[str, Any]) -> bytes:
    """Draw a compact preview from canonical text and the same values exposed in JSON."""
    image = Image.new("RGB", _SIZE, _BACKGROUND)
    draw = ImageDraw.Draw(image)
    title_font = ImageFont.load_default(size=24)
    text_font = ImageFont.load_default(size=17)
    title = component.get("title") or component["kind"].replace("_", " ").capitalize()
    draw.text((30, 25), textwrap.shorten(title, width=58), font=title_font, fill=_DARK)
    rows = (component.get("payload") or {}).get("rows", [])
    kind = component["kind"]
    if kind == "table" and rows:
        columns = list(rows[0])[:6]
        width = 740 // len(columns)
        for col, field in enumerate(columns):
            draw.text(
                (30 + col * width, 80),
                textwrap.shorten(field, width=15),
                fill=_ACCENT,
                font=text_font,
            )
            for i, row in enumerate(rows[:10]):
                value = row.get(field)
                draw.text(
                    (30 + col * width, 109 + i * 27),
                    textwrap.shorten(str(value) if value is not None else "", width=15),
                    fill=_DARK,
                    font=text_font,
                )
    elif kind == "key_number" and rows:
        draw.text(
            (30, 95), str(rows[0][VALUE_COLUMN]), fill=_ACCENT, font=ImageFont.load_default(size=54)
        )
    elif kind in {"bar", "line"} and rows:
        values = [float(row[VALUE_COLUMN]) for row in rows]
        values = [value for value in values if math.isfinite(value)]
        if values:
            _plot(draw, values, bars=kind == "bar")
    else:
        text = component.get("text", "")
        if kind == "page" and not text:
            text = f"{len(component.get('items', []))} items"
        draw.multiline_text((30, 88), textwrap.fill(text, width=68), font=text_font, fill=_DARK)
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def _plot(draw: ImageDraw.ImageDraw, values: list[float], *, bars: bool) -> None:
    scale = max(map(abs, values)) or 1.0
    values = [value / scale for value in values]
    lower, upper = min(0.0, min(values)), max(0.0, max(values))
    span = upper - lower or 1.0
    left, top, width, height = 30, 82, 740, 290
    baseline = top + height * upper / span
    draw.line((left, baseline, left + width, baseline), fill=_GRID)
    step = width / len(values)
    points = [
        (left + step * (i + 0.5), top + height * (upper - value) / span)
        for i, value in enumerate(values)
    ]
    if bars:
        for x, y in points:
            draw.rectangle(
                (x - step * 0.32, min(baseline, y), x + step * 0.32, max(baseline, y)), fill=_ACCENT
            )
    elif len(points) > 1:
        draw.line(points, fill=_ACCENT, width=3)
    else:
        x, y = points[0]
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=_ACCENT)
