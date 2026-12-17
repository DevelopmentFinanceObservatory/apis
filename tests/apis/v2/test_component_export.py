"""Component CSV and PNG use the same observations and preserve the series grain."""

import csv
import io

from PIL import Image, ImageDraw, ImageFont

from dfo_apis.v2.component_export import _segments, _series, _table, component_csv, component_png


def test_a_line_breaks_at_an_absent_period_and_keeps_distinct_series():
    rows = [
        {"recipient": "Kenya", "time_period": "2020", "value": 10.0, "unit": "USD"},
        {"recipient": "Kenya", "time_period": "2021", "value": 14.0, "unit": "USD"},
        {"recipient": "Kenya", "time_period": "2023", "value": 20.0, "unit": "USD"},
        {"recipient": "Kenya", "time_period": "2024", "value": None, "unit": "USD"},
        {"recipient": "Kenya", "time_period": "2025", "value": 4.0, "unit": "USD"},
        {"recipient": "Uganda", "time_period": "2020", "value": 40.0, "unit": "USD"},
        {"recipient": "Uganda", "time_period": "2021", "value": 31.0, "unit": "USD"},
    ]
    series = _series(rows, selected="recipient")
    assert list(series) == ["Kenya", "Uganda"]
    assert [[point.label for point in line] for line in _segments(series["Kenya"])] == [
        ["2020", "2021"],
        ["2023"],
        ["2025"],
    ]
    image = component_png({"kind": "line", "payload": {"rows": rows}})
    different = component_png({"kind": "line", "payload": {"rows": rows[:-1]}})
    assert image != different
    with Image.open(io.BytesIO(image)) as png:
        assert png.getpixel((40, 355)) == (21, 104, 102)
        assert png.getpixel((295, 355)) == (40, 88, 171)


def test_png_table_reports_preview_truncation_and_csv_uses_all_rows():
    sample = [{f"column {cell}": i * cell for cell in range(8)} for i in range(12)]
    draw = ImageDraw.Draw(Image.new("RGB", (800, 420), "white"))
    footer = _table(draw, sample, ImageFont.load_default(size=13))
    assert footer == "Showing 8 of 12 rows and 6 of 8 columns."
    exported = list(csv.DictReader(io.StringIO(component_csv(sample).decode())))
    assert len(exported) == 12 and len(exported[-1]) == 8
    assert exported[-1]["column 7"] == "77"


def test_csv_reuses_the_spreadsheet_safe_cell_encoding():
    rows = [{"period": "2020", "label": '=HYPERLINK("https://example.test")', "value": -1}]
    result = list(csv.DictReader(io.StringIO(component_csv(rows).decode())))
    assert result[0]["label"] == "'" + rows[0]["label"]
    assert result[0]["value"] == "-1"
