"""Component CSV and PNG use the same observations and preserve the series grain."""

import csv
import io

from PIL import Image, ImageDraw, ImageFont

from dfo_apis.v2.component_export import (
    _font,
    _roles,
    _segments,
    _series,
    _table,
    component_csv,
    component_png,
)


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


def test_png_mixed_units_table_keeps_values_and_units(monkeypatch):
    rows = [
        {
            "series": "Aid to Côte d'Ivoire",
            "stat_var": "Aid",
            "stat_var_label": "Official development assistance",
            "provider": "France",
            "provider_label": "French Republic",
            "recipient": "Côte d'Ivoire",
            "time_period": "2023",
            "unit": unit,
            "value": value,
        }
        for unit, value in (({"currency": "USD", "prices": "current"}, 125), ("EUR", 25))
    ]
    text = []
    draw_text = ImageDraw.ImageDraw.text

    def record_text(self, xy, value, *args, **kwargs):
        text.append(value)
        return draw_text(self, xy, value, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", record_text)
    png = component_png({"kind": "bar", "payload": {"rows": rows}})

    with Image.open(io.BytesIO(png)) as image:
        assert image.format == "PNG"
    assert {"125", "25", "USD/current", "EUR"} <= set(text)


def test_export_font_draws_accented_letters_and_currency_symbols():
    font = _font(24)
    missing = font.getmask("\U0010ffff")
    for char in "ôüİşğ€£\u2013":
        glyph = font.getmask(char)
        assert (glyph.size, bytes(glyph)) != (missing.size, bytes(missing))


def test_line_segments_follow_coarser_grain_and_keep_interval_endpoints():
    rows = [
        {"series": "Observations", "time_period": period, "value": value}
        for period, value in (("2023-03", 12), ("2023-06", 15), ("2023-09", 17), ("2024-03", 20))
    ]
    (points,) = _series(rows, selected=None).values()
    assert [[point.label for point in line] for line in _segments(points)] == [
        ["2023-03", "2023-06", "2023-09"],
        ["2024-03"],
    ]
    intervals = [
        {"series": "Observations", "time_period": period, "value": value}
        for period, value in (("2018/2022", 12), ("2019/2023", 15))
    ]
    (points,) = _series(intervals, selected=None).values()
    assert [point.tick for point in points] == [2022, 2023]
    png = component_png({"kind": "line", "payload": {"rows": intervals}})
    with Image.open(io.BytesIO(png)) as image:
        assert image.getpixel((40, 355)) == (21, 104, 102)


def test_native_line_preview_joins_a_recorded_estimate_continuation():
    from dfo_data_tools.assembler.core.ports import Continuation
    from dfo_data_tools.materialise.vocabulary.continued_series import ContinuedSeries

    rows = [
        {
            "recipient": "Kenya",
            "stat_var": "Aid",
            "unit": "USD",
            "time_period": period,
            "value": value,
            "measurementMethod": method,
        }
        for period, value, method in (("2020", 12, "Reported"), ("2021", 15, "Estimated"))
    ]
    assert len(_series(rows, selected=None)) == 2
    continuation = Continuation((ContinuedSeries("Estimated", "Reported", None),))
    joined = _series(rows, selected=None, continuation=continuation)
    assert list(joined) == ["Kenya"]
    assert [point.value for point in joined["Kenya"]] == [12, 15]
    png = component_png({"kind": "line", "payload": {"rows": rows}}, continuation=continuation)
    with Image.open(io.BytesIO(png)) as image:
        assert image.getpixel((40, 355)) == (21, 104, 102)
        assert image.getpixel((295, 355)) == (255, 255, 255)


def test_the_enrichment_columns_of_served_rows_are_not_roles():
    """`stat_var_label`, each role's label, code and party columns and each facet's label sit beside the columns
    they describe and are not roles of their own."""
    columns = (
        "stat_var",
        "provider",
        "recipient",
        "time_period",
        "value",
        "stat_var_label",
        "provider_label",
        "provider_code",
        "provider_code_system",
        "provider_party_kind",
        "recipient_label",
        "unit",
        "measurementMethod",
        "provenance",
        "unit_label",
        "measurementMethod_label",
        "provenance_label",
    )
    assert _roles(columns=columns) == ("provider", "recipient")
