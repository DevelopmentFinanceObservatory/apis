"""Component CSV and PNG use the same observations and preserve the series grain."""

import csv
import io
from itertools import pairwise

import pytest
from PIL import Image, ImageDraw, ImageFont

from dfo_apis.v2.component_export import (
    _font,
    _Point,
    _roles,
    _segments,
    _series,
    _short_labels,
    _step,
    _table,
    component_csv,
    component_png,
)


def _drawn_text(monkeypatch) -> list[str]:
    """Each text the PNGs drawn from now on print, in order."""
    text: list[str] = []
    draw_text = ImageDraw.ImageDraw.text

    def record_text(self, xy, value, *args, **kwargs):
        text.append(value)
        return draw_text(self, xy, value, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", record_text)
    return text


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
    assert [[point.label for point in line] for line in _segments(series["Kenya"], step=1)] == [
        ["2020", "2021"],
        ["2023"],
        ["2025"],
    ]
    apart = [
        [_Point(label=str(year), tick=year, value=1.0) for year in years]
        for years in ((2018, 2019), (2018, 2023), (2013, 2018, 2023))
    ]
    lines = [_segments(points, step=_step(points, chart=apart)) for points in apart]
    assert [len(line) for line in lines] == [1, 2, 1]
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
    text = _drawn_text(monkeypatch)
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
    assert [
        [point.label for point in line]
        for line in _segments(points, step=_step(points, chart=[points]))
    ] == [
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
    """`stat_var_label`, each role's label, code and party columns and each facet's label sit beside
    the columns they describe and are not roles of their own."""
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


@pytest.mark.parametrize("kind", ["bar", "line"])
@pytest.mark.parametrize(
    ("names", "units", "expected"),
    [
        (("Ghana", "Kenya"), ("Year", "Year"), {"Years", "Ghana", "Kenya"}),
        (("Ghana", "Ghana"), ("Year", "Year"), {"Years", "Ghana", "Ghana (2)"}),
        (("Ghana", "Kenya"), ("Year", "Death"), {"Years", "Deaths", "Ghana", "Kenya"}),
        (("Congo", "Congo"), ("Year", "Death"), {"Congo", "Congo (2)"}),
        (("", ""), ("Year", "Year"), {"Years"}),
    ],
)
def test_a_resolved_chart_is_labelled_by_its_series_names_and_never_their_ids(
    monkeypatch, kind, names, units, expected
):
    series = [
        {
            "id": f"s_{index}723c6e03fe",
            "label": name,
            "unit": unit,
            "points": [{"period": "2024", "value": 60 + index}],
        }
        for index, (name, unit) in enumerate(zip(names, units, strict=True))
    ]
    chart = {"resolved_payload": {"component": {"series": series}}}
    text = _drawn_text(monkeypatch)
    component_png({"kind": kind, "payload": {"rows": [], "chart": chart}})
    # The line under the title joins the one period of the bars to their unit.
    assert expected <= {part for one in text for part in one.split(" · ")}
    assert not [one for one in text if "s_" in one or "series_id" in one]
    assert text.count("series") <= 1


@pytest.mark.parametrize("kind", ["bar", "line"])
def test_served_rows_are_labelled_by_the_names_beside_their_ids(monkeypatch, kind):
    rows = [
        {
            "recipient": f"country/{code}",
            "recipient_label": name,
            "provider": "country/FRA",
            "provider_label": "France",
            "time_period": "2024",
            "unit": "Person",
            "value": 5,
        }
        for code, name in (("GHA", "Ghana"), ("KEN", "Kenya"))
    ]
    text = _drawn_text(monkeypatch)
    component_png({"kind": kind, "payload": {"rows": rows}})
    assert {"Ghana", "Kenya"} <= set(text)
    assert not [one for one in text if "country/" in one]


@pytest.mark.parametrize(
    ("unit", "value", "expected"),
    [
        ("Year", 65, "2024 · Years"),
        ("Year", 1, "2024 · Year"),
        ({"numerator": "Death", "denominator": "Person"}, 3, "2024 · Deaths per Person"),
        ({"numerator": "Death", "denominator": "Person"}, 1, "2024 · Death per Person"),
        (
            {"currency": "USD", "prices": "constant", "base_year": 2015},
            1,
            "2024 · Constant 2015 US dollars",
        ),
        ({"currency": "KES", "prices": "constant"}, 3, "2024 · Constant Kenyan shillings"),
    ],
)
def test_a_countable_unit_agrees_with_its_number(monkeypatch, unit, value, expected):
    text = _drawn_text(monkeypatch)
    rows = [{"time_period": "2024", "unit": unit, "value": value}]
    component_png({"kind": "key_number", "payload": {"rows": rows}})
    assert expected in text


def test_a_key_number_says_what_it_is_the_figure_of(monkeypatch):
    """The dataset of the figure can have those of other donors."""
    text = _drawn_text(monkeypatch)
    row = {
        "stat_var": "dcid:Aid",
        "stat_var_label": "Gross ODA",
        "financingProvider": "country/DEU",
        "financingProvider_label": "Germany",
        "financingRecipient": "country/ETH",
        "financingRecipient_label": "Ethiopia",
        "time_period": "2023",
        "value": 289_000_000,
        "unit": "CurrencyUSD",
        "unit_label": "Current US dollars",
    }

    component_png({"kind": "key_number", "payload": {"rows": [row]}})

    assert "Gross ODA · Germany · Ethiopia" in text
    assert "2023 · Current US dollars" in text


def test_a_key_number_of_a_chart_draws_the_label_of_its_figure_alone(monkeypatch):
    text = _drawn_text(monkeypatch)
    card = {
        "type": "stat_card",
        "label": "ODA to Kenya",
        "value": 5,
        "unit": "Percent",
        "period": "2023",
        "change": {"derivation": "percent_change", "value": 3, "basis": ["2022", "2023"]},
    }

    payload = {"chart": {"resolved_payload": {"component": card}}, "rows": []}
    component_png({"kind": "key_number", "payload": payload})

    assert "ODA to Kenya" in text
    assert not any("stat_card" in each or "derivation" in each for each in text)


@pytest.mark.parametrize(
    ("unit", "value", "derivation", "expected"),
    [
        ("RelativeChange", -0.0512, "difference", ["-5.12", "2023 · Percent", "+15 pts"]),
        ("RelativeChange", -0.0512, "percent_change", ["-5.12", "2023 · Percent", "+0.15%"]),
        ("Percent", 2.0, "difference", ["2", "2023 · Percent", "+0.15 pts"]),
        ("Percent of GNI", 2.0, "difference", ["2", "2023 · Percent of GNI", "+0.15 pts"]),
        ("CurrencyUSD", 2.0, "difference", ["2", "+0.15 · 2022 to 2023"]),
    ],
)
def test_a_key_number_reads_a_change_in_per_cent(monkeypatch, unit, value, derivation, expected):
    text = _drawn_text(monkeypatch)
    change = {"derivation": derivation, "value": 0.15, "basis": ["2022", "2023"]}
    card = {"period": "2023", "unit": unit, "value": value, "change": change}

    payload = {"chart": {"resolved_payload": {"component": card}}, "rows": []}
    component_png({"kind": "key_number", "payload": payload})

    assert all(any(each.startswith(part) for each in text) for part in expected), text


@pytest.mark.parametrize(("value", "expected"), [(60, "2020 · Years"), (1, "2020 · Year")])
def test_the_label_of_a_countable_unit_agrees_with_its_number(monkeypatch, value, expected):
    text = _drawn_text(monkeypatch)
    row = {"time_period": "2020", "unit": "Year", "unit_label": "Year", "value": value}

    component_png({"kind": "key_number", "payload": {"rows": [row]}})

    assert expected in text


def test_a_table_names_a_unit_that_no_conversion_made_as_its_rows_do(monkeypatch):
    text = _drawn_text(monkeypatch)
    converted = '{"currency":"USD","prices":"current"}'
    for unit, label, cell in (
        (converted, "Local currency", "Local currency"),
        (converted, "Current US dollars", "USD/current"),
        ("USDollar", "Current PPP dollars", "Current PPP dollars"),
        ("USDollar", None, "USDollar"),
        # The graph states no unit for some series whose prices are known.
        (None, "Constant 2015 US dollars", "Constant 2015 US dollars"),
    ):
        text.clear()
        row = {"time_period": "2024", "unit": unit, "value": 2.5, "unit_label": label}
        component_png({"kind": "table", "payload": {"rows": [row]}})
        # A narrow cell is cut short.
        assert any(cell.startswith(each.rstrip("…")) and len(each) > 7 for each in text)


def test_a_table_names_a_ratio_of_money_as_its_rows_do(monkeypatch):
    text = _drawn_text(monkeypatch)
    unit = '{"denominator":"USDollar","numerator":"USDollar"}'
    row = {"time_period": "2024", "unit": unit, "value": 2.5}
    component_png({"kind": "table", "payload": {"rows": [{**row, "unit_label": "Ratio"}]}})
    assert "Ratio" in text
    text.clear()
    component_png({"kind": "table", "payload": {"rows": [{**row, "unit_label": None}]}})
    assert "Ratio" not in text


@pytest.mark.parametrize(
    ("label", "shown"),
    [
        ("Current PPP dollars per Person", "Current PPP dollars per Person"),
        # The label of a quotient whose cell names its units states its prices alone.
        ("In current prices", "USDollar per Person"),
        (None, "USDollar per Person"),
    ],
)
def test_a_table_names_the_units_of_a_quotient_as_its_rows_do(monkeypatch, label, shown):
    text = _drawn_text(monkeypatch)
    unit = '{"denominator":"Person","numerator":"USDollar"}'
    row = {"time_period": "2024", "unit": unit, "value": 2.5, "unit_label": label}
    component_png({"kind": "table", "payload": {"rows": [row]}})
    # A narrow cell is cut short.
    assert any(shown.startswith(each.rstrip("…")) and len(each) > 10 for each in text)


def test_every_bar_is_named_and_an_axis_of_periods_thins_its_labels(monkeypatch):
    names = [f"Country number {number:02}" for number in range(16)]
    text = _drawn_text(monkeypatch)
    rows = [{"recipient": name, "time_period": "2023", "value": 5} for name in names]
    component_png({"kind": "bar", "payload": {"rows": rows}})
    assert [one for one in text if one in names] == names

    text.clear()
    years = [str(year) for year in range(2008, 2024)]
    rows = [{"recipient": "Ghana", "time_period": year, "value": 5} for year in years]
    component_png({"kind": "bar", "payload": {"rows": rows}})
    assert sorted(one for one in text if one in years) == ["2008", "2015", "2023"]


@pytest.mark.parametrize(("kind", "size"), [("bar", 32), ("line", 28)])
def test_two_series_of_one_long_name_print_different_labels(monkeypatch, kind, size):
    name = "Official development assistance disbursements"
    series = [
        {"id": f"s_{index}", "label": name, "points": [{"period": "2024", "value": 5}]}
        for index in range(2)
    ]
    chart = {"resolved_payload": {"component": {"series": series}}}
    text = _drawn_text(monkeypatch)
    component_png({"kind": kind, "payload": {"rows": [], "chart": chart}})
    first, second = (one for one in text if one.startswith("Official"))
    assert first == name[: size - 1] + "…"
    assert second.endswith("… (2)") and len(second) == size


def test_a_numbered_name_is_not_one_that_another_series_has():
    assert len({*_short_labels(["Fund (3)", "Fund", "Fund"], size=22)}) == 3


@pytest.mark.parametrize("kind", ["bar", "line"])
def test_two_long_names_that_differ_late_print_the_words_that_differ(monkeypatch, kind):
    name = "Official development assistance, {} disbursements"
    rows = [
        {"stat_var": f"SV_{flow}", "stat_var_label": name.format(flow), "time_period": "2024"}
        | {"value": 5, "unit": "CurrencyUSD", "unit_label": "Current US dollars"}
        for flow in ("gross", "net")
    ]
    text = _drawn_text(monkeypatch)

    component_png({"kind": kind, "payload": {"rows": rows}}, dataset_title="Aid to Kenya")

    series = [each for each in text if each.startswith("Off")]
    assert ["gross" in each for each in series] == [True, False]
    assert ["net" in each for each in series] == [False, True]
    # With no title of its own, the image has the dataset's, and the unit is the one its rows state.
    assert text[0] == "Aid to Kenya"
    assert "Current US dollars" in {part for each in text for part in each.split(" · ")}


def test_a_table_shows_names_values_and_units_and_leaves_out_what_describes_a_column(monkeypatch):
    roles = ("provider", "recipient", "sector", "channel")
    row = {"stat_var": "dcid/Aid", "stat_var_label": "Aid"}
    for role in roles:
        row |= {role: f"id/{role}", f"{role}_label": role.upper(), f"{role}_code": "007"}
    row |= {"time_period": "2024", "value": 1.5, "unit": "Year"}
    text = _drawn_text(monkeypatch)
    component_png({"kind": "table", "payload": {"rows": [row]}})
    assert text == [
        "Table",
        *("stat_var", "Aid", "provider", "PROVIDER", "recipient", "RECIPIENT"),
        *("time_period", "2024", "value", "1.5", "unit", "Years"),
        "Showing 1 of 1 rows and 6 of 8 columns.",
    ]


def test_a_line_of_ranks_has_rank_1_at_the_top(monkeypatch):
    rows = [
        {"recipient": "Kenya", "time_period": year, "value": value}
        for year, value in (("2020", 5.0), ("2021", 1.0))
    ]
    printed, lines = {}, []
    draw_text, draw_line = ImageDraw.ImageDraw.text, ImageDraw.ImageDraw.line

    def text(self, xy, value, *args, **kwargs):
        printed[value] = xy[1]
        return draw_text(self, xy, value, *args, **kwargs)

    def line(self, xy, *args, **kwargs):
        if kwargs.get("width") == 3 and isinstance(xy, list):
            lines.append([y for _, y in xy])
        return draw_line(self, xy, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", text)
    monkeypatch.setattr(ImageDraw.ImageDraw, "line", line)

    component_png({"kind": "line", "payload": {"rows": rows, "ordinal": True}})

    assert [printed[each] for each in "12345"] == sorted(printed[each] for each in "12345")
    assert "0" not in printed
    assert lines == [[printed["5"], printed["1"]]]

    component_png({"kind": "line", "payload": {"rows": rows}})

    assert lines[1][0] < lines[1][1]


def test_bars_of_ranks_drawn_from_rows_have_rank_1_first(monkeypatch):
    rows = [
        {"recipient": name, "time_period": "2023", "value": value}
        for name, value in (("Ghana", 3.0), ("Kenya", 1.0), ("Uganda", 2.0))
    ]
    placed = {}
    draw_text = ImageDraw.ImageDraw.text

    def text(self, xy, value, *args, **kwargs):
        placed[value] = xy[1]
        return draw_text(self, xy, value, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", text)
    selected = {"kind": "bar", "select": {"series": "recipient"}}

    component_png({**selected, "payload": {"rows": rows, "ordinal": True}})

    assert placed["Kenya"] < placed["Uganda"] < placed["Ghana"]


def _marks(monkeypatch, axis, values, *, kind="line"):
    """The height of each number of the value axis, and of each point of the line, drawn with
    `axis`."""
    printed, points = {}, []
    draw_text, draw_line = ImageDraw.ImageDraw.text, ImageDraw.ImageDraw.line

    def text(self, xy, value, *args, **kwargs):
        if kwargs.get("anchor") == "rm":
            printed[value] = xy[1]
        return draw_text(self, xy, value, *args, **kwargs)

    def line(self, xy, *args, **kwargs):
        if kwargs.get("width") == 3 and isinstance(xy, list):
            points.extend(y for _, y in xy)
        return draw_line(self, xy, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", text)
    monkeypatch.setattr(ImageDraw.ImageDraw, "line", line)
    series = {
        "id": "s_1",
        "label": "Kenya",
        "points": [{"period": str(2020 + at), "value": value} for at, value in enumerate(values)],
    }
    drawn = {"series": [series], "y_axis" if kind == "line" else "value_axis": axis}
    chart = {"resolved_payload": {"component": drawn}}
    component_png({"kind": kind, "payload": {"rows": [], "chart": chart}})
    return printed, points


def test_a_line_on_a_log_scale_has_powers_of_ten_at_equal_distances(monkeypatch):
    printed, points = _marks(
        monkeypatch, {"scale": "log", "range": {"min": None, "max": None}}, [10, 100, 1000, 10000]
    )
    assert list(printed) == ["10", "100", "1,000", "10,000"]
    assert points == pytest.approx(list(printed.values()))
    steps = [low - high for low, high in pairwise(printed.values())]
    assert steps == pytest.approx([steps[0]] * 3) and steps[0] > 0


@pytest.mark.parametrize(
    ("scale", "bounds", "ends"),
    [
        ("linear", (None, None), ("0", "80")),
        ("linear", (20, 100), ("20", "100")),
        ("linear", (40, None), ("40", "80")),
        ("log", (20, 200), ("20", "200")),
    ],
)
def test_the_value_axis_of_a_line_ends_at_its_stated_range(monkeypatch, scale, bounds, ends):
    axis = {"scale": scale, "range": dict(zip(("min", "max"), bounds, strict=True))}
    printed, points = _marks(monkeypatch, axis, [40, 80])
    bottom, top = 314, 102
    assert (next(iter(printed)), list(printed)[-1]) == ends
    assert (printed[ends[0]], printed[ends[1]]) == pytest.approx((bottom, top))
    assert all(top <= y <= bottom for y in points)


@pytest.mark.parametrize("named", [True, False])
@pytest.mark.parametrize(
    ("scale", "bounds", "lengths"),
    [
        ("linear", (None, None), (0.5, 1)),
        ("linear", (20, 100), (0.25, 0.75)),
        ("linear", (-80, 80), (0.25, 0.5)),
        ("log", (4, 400), (0.5, 0.651)),
    ],
)
def test_bars_start_at_zero_or_at_the_edge_of_a_range_without_it(
    monkeypatch, scale, bounds, lengths, named
):
    """The length of the bars of 40 and 80, as a share of the value axis. Bars with names lie
    across the image, and bars of periods stand."""
    bars = []
    draw_bar = ImageDraw.ImageDraw.rectangle

    def rectangle(self, xy, *args, **kwargs):
        bars.append((xy[2] - xy[0]) / (766 - 290) if named else (xy[3] - xy[1]) / (314 - 102))
        return draw_bar(self, xy, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "rectangle", rectangle)
    series = [
        {
            "id": f"s_{at if named else 0}",
            "label": f"Country {at}" if named else "Kenya",
            "points": [{"period": "2020" if named else str(2020 + at), "value": value}],
        }
        for at, value in enumerate((40, 80))
    ]
    axis = {"scale": scale, "range": dict(zip(("min", "max"), bounds, strict=True))}
    chart = {"resolved_payload": {"component": {"series": series, "value_axis": axis}}}

    component_png({"kind": "bar", "payload": {"rows": [], "chart": chart}})

    assert bars == pytest.approx(lengths, abs=0.001)


def test_a_source_card_names_its_sources_their_licences_and_its_citation_link(monkeypatch):
    text = _drawn_text(monkeypatch)
    sources = [{"source": f"Source {n}", "licence": f"Licence {n}"} for n in range(7)]
    link = "https://developmentfinance.org/v/cv_1"
    component_png({"kind": "source", "citation": sources[:2], "cite_as": link})
    assert {"Source 0", "Licence 0", "Source 1", "Licence 1", link} <= set(text)
    text.clear()
    component_png({"kind": "source", "citation": sources, "cite_as": link})
    assert text[-1] == "Showing 5 of 7 sources."
