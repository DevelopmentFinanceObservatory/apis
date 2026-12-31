"""Baked chart intents resolved from a native Datasets version's canonical Parquet."""

from __future__ import annotations

import hashlib
from contextlib import nullcontext
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from functools import partial
from io import BytesIO

import pyarrow as pa
import pytest
from dfo_frame_grammar import Frame
from PIL import Image, ImageChops, ImageDraw

from dfo_apis.datasets.analysis.builds.held_versions import HeldVersions
from dfo_apis.datasets.serving.builds.price_basis import (
    NativePrices,
    priced_unit,
    stored_amounts,
)
from dfo_apis.datasets.serving.builds.version_units import VersionUnits
from dfo_apis.presentation.components import chart
from dfo_apis.presentation.components.chart import draw_chart, frame_view
from dfo_apis.presentation.components.row_projection import served_rows, stored_rows
from dfo_apis.presentation.components.selection import SelectionRejected, read_rows
from dfo_apis.presentation.store.v2_component_reads import SavedDrawing
from dfo_apis.stores.database.stored_facts import BuildFacts
from dfo_apis.stores.database.v2_versions import Lineage, RecordedFile, Version, Withdrawal
from dfo_apis.v2.component_export import component_png
from dfo_apis.v2.component_render import (
    attach_saved_history,
    component_draw_scope,
    marked_history,
)
from dfo_data_tools.assembler.core.ports import Continuation
from dfo_data_tools.indexes.code_index.model.declarations import DAC2A, DAC2A_BILATERAL
from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import declared_amount
from dfo_data_tools.materialise.frames.frame_build import build_frame
from dfo_data_tools.materialise.output.formats import write_canonical_frame
from dfo_data_tools.materialise.vocabulary.continued_series import ContinuedSeries
from tests.apis.v2.support import facts_of

_DATASET = "spec_" + "1" * 32
_VERSION = "cv_" + "2" * 32
_COMPONENT = "comp_" + "3" * 26
_TIME = datetime(2026, 12, 12, tzinfo=UTC)
_VAR = "dcid:Count_Person"
_ETH = "country/ETH"
_GHA = "country/GHA"
_KEN = "country/KEN"


def source(
    *values: tuple[str, str, float],
    variables: tuple[str, ...] = (_VAR,),
    methods: dict[str, str] | None = None,
    unit: object = "Person",
    provenance: str = "provenance/test",
) -> tuple[BytesIO, Version]:
    frame = build_frame(
        role_keys=["recipient"],
        rows=[
            {
                "stat_var": variable,
                "recipient": recipient,
                "time_period": period,
                "unit": unit,
                "value": value,
                "provenance": provenance,
                **({"measurementMethod": methods[period]} if methods else {}),
            }
            for recipient, period, value in values
            for variable in variables
        ],
    )
    return _stored(frame)


def _stored(frame: Frame) -> tuple[BytesIO, Version]:
    """`frame` as a version of a dataset stores it."""
    stream = BytesIO()
    write_canonical_frame((frame,), sink=stream)
    data = stream.getvalue()
    stream.seek(0)
    return stream, Version(
        version_id=_VERSION,
        dataset_id=_DATASET,
        built_at=_TIME,
        read_at=_TIME,
        release=None,
        release_read_at=_TIME,
        facts=facts_of(),
        files={
            "parquet": RecordedFile("frame.parquet", len(data), hashlib.sha256(data).hexdigest())
        },
    )


def test_line_draws_only_filtered_rows_in_the_exact_window() -> None:
    stream, version = source(
        (_ETH, "2020", 10), (_ETH, "2021", 15), (_ETH, "2022", 30), (_KEN, "2021", 120)
    )
    drawing = draw_chart(
        stream,
        version=version,
        kind="line",
        intent={
            "select": {"recipient": _ETH},
            "window": {"start": "2021", "end": "2022"},
        },
    ).at_revision(component_id=_COMPONENT, revision=2)

    public = drawing.public()
    assert public["period_mode"] == "fixed"
    assert (public["period_start"], public["period_end"]) == ("2021", "2022")
    assert public["period_grain"] == "year"
    assert public["stored_intent"]["frame_ref"] == {
        "spec_id": _DATASET,
        "content_version": _VERSION,
    }
    assert public["stored_intent"]["select"] == {"recipient": _ETH, "stat_var": _VAR}
    payload = public["resolved_payload"]
    assert (payload["component_id"], payload["revision"]) == (_COMPONENT, 2)
    assert payload["catalog_version"] == public["catalog_version"]
    (series,) = payload["component"]["series"]
    assert [point["value"] for point in series["points"]] == [15, 30]
    assert [row["time_period"] for row in drawing.rows] == ["2021", "2022"]
    assert {row["recipient"] for row in drawing.rows} == {_ETH}
    assert public["fact_summary"]["series"][0]["coordinates"]["recipient"] == _ETH


def test_latest_window_follows_the_provided_version() -> None:
    stream, version = source((_ETH, "2020", 10), (_ETH, "2021", 15), (_ETH, "2022", 30))
    reply = draw_chart(
        stream,
        version=version,
        kind="line",
        intent={
            "window": {
                "start": {"anchor": "latest", "offset": -1},
                "end": {"anchor": "latest", "offset": 0},
            }
        },
    ).at_revision(component_id=_COMPONENT, revision=1)
    public = reply.public()

    assert public["period_mode"] == "rolling"
    assert (public["period_start"], public["period_end"], public["latest_periods"]) == (
        "2021",
        "2022",
        2,
    )
    assert [row["value"] for row in reply.rows] == [15, 30]
    assert public["stored_intent"]["window"]["start"] == {"anchor": "latest", "offset": -1}


def test_key_number_is_latest_without_a_window() -> None:
    stream, version = source((_ETH, "2020", 10), (_ETH, "2021", 15), (_ETH, "2022", 30))

    reply = draw_chart(stream, version=version, kind="key_number", intent={}).at_revision(
        component_id=_COMPONENT, revision=1
    )

    assert [row["value"] for row in reply.rows] == [30]
    assert reply.public()["resolved_payload"]["component"]["period"] == "2022"
    assert reply.public()["period_mode"] == "rolling"


def test_key_number_comparison_selects_both_basis_rows_and_reports_percent_change() -> None:
    stream, version = source((_ETH, "2020", 10), (_ETH, "2021", 15), (_ETH, "2022", 30))

    reply = draw_chart(
        stream,
        version=version,
        kind="key_number",
        intent={"change": {"basis": ["2020", "2022"], "derivation": "percent_change"}},
    ).at_revision(component_id=_COMPONENT, revision=1)
    public = reply.public()

    assert [row["value"] for row in reply.rows] == [10, 30]
    assert public["period_mode"] == "fixed"
    assert public["resolved_payload"]["component"]["change"]["basis"] == ["2020", "2022"]
    assert public["fact_summary"]["change"]["value"] == pytest.approx(200)
    assert reply.change == {
        "value": pytest.approx(200),
        "derivation": "percent_change",
        "basis": ["2020", "2022"],
    }


def test_frame_view_reads_matching_dimensions_and_refuses_unknown_dimensions() -> None:
    stream, version = source((_ETH, "2020", 10), (_KEN, "2020", 120))

    assert frame_view(stream, version=version, dimension="recipient", query="eth") == {
        "dimension": "recipient",
        "values": [_ETH],
        "total_count": 1,
        "labels": {},
    }
    stream.seek(0)
    with pytest.raises(SelectionRejected) as refused:
        frame_view(stream, version=version, dimension="url")

    assert refused.value.pointer == "/dimension"


@pytest.mark.parametrize("name", ["type", "frame_ref", "component_id", "links", "resolved_payload"])
def test_intent_cannot_supply_identity_or_drawing(name: str) -> None:
    stream, version = source((_ETH, "2020", 10))

    with pytest.raises(SelectionRejected) as refused:
        draw_chart(stream, version=version, kind="table", intent={name: "caller"})

    assert refused.value.reason == "version_incompatible"


def test_parquet_must_match_the_recorded_object() -> None:
    stream, version = source((_ETH, "2020", 10))
    version = replace(
        version, files={"parquet": replace(version.files["parquet"], sha256="0" * 64)}
    )

    with pytest.raises(SelectionRejected, match="does not match"):
        draw_chart(stream, version=version, kind="table", intent={})


def test_key_number_accepts_a_period_of_time_from_the_source_frame() -> None:
    stream, version = source((_ETH, "2018/2022", 175))

    reply = draw_chart(stream, version=version, kind="key_number", intent={}).at_revision(
        component_id=_COMPONENT, revision=1
    )

    assert [row["time_period"] for row in reply.rows] == ["2018/2022"]
    assert reply.public()["resolved_payload"]["component"]["period"] == "2018/2022"


def test_rolling_window_uses_the_version_anchor_when_recorded() -> None:
    stream, version = source((_ETH, "2020", 10), (_ETH, "2021", 15), (_ETH, "2022", 30))
    version = replace(version, resolved_periods={"period": "2021", "rule": "half1"})
    window = {"start": "2020", "end": {"anchor": "latest", "offset": 0}}

    reply = draw_chart(stream, version=version, kind="line", intent={"window": window})

    assert [row["time_period"] for row in reply.rows] == ["2020", "2021"]


def test_chart_and_rows_share_the_public_response_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    stream, version = source((_ETH, "2020", 10), (_ETH, "2021", 15))
    monkeypatch.setattr(chart, "CHART_PAYLOAD_BYTES", 512)

    with pytest.raises(SelectionRejected, match="chart and its rows") as refused:
        draw_chart(stream, version=version, kind="line", intent={})

    assert refused.value.reason == "limit_exceeded"


def test_public_chart_uses_only_a_persisted_v2_component_id() -> None:
    stream, version = source((_ETH, "2020", 10))
    drawing = draw_chart(stream, version=version, kind="table", intent={})

    with pytest.raises(SelectionRejected, match="stored revision"):
        drawing.public()
    with pytest.raises(SelectionRejected, match="invalid stored"):
        drawing.at_revision(component_id="cmp_12345678", revision=1)
    result = drawing.at_revision(component_id=_COMPONENT, revision=3).public()

    assert result["resolved_payload"]["component_id"] == _COMPONENT
    assert result["resolved_payload"]["revision"] == 3


def test_simple_selection_refuses_malformed_parquet() -> None:
    with pytest.raises(SelectionRejected, match="could not be read") as refused:
        read_rows(BytesIO(b"missing Parquet footer"), kind="table", select={})

    assert refused.value.reason == "version_incompatible"


def test_bar_retains_the_groups_its_selection_names() -> None:
    stream, version = source(
        (_ETH, "2021", 15),
        (_ETH, "2022", 30),
        (_KEN, "2022", 120),
        ("country/GHA", "2022", 35),
    )
    reply = draw_chart(
        stream,
        version=version,
        kind="bar",
        intent={
            "select": {"recipient": [_KEN, _ETH]},
            "window": {"start": "2022", "end": "2022"},
        },
    ).at_revision(component_id=_COMPONENT, revision=1)

    assert {row["recipient"] for row in reply.rows} == {_ETH, _KEN}
    assert [row["time_period"] for row in reply.rows] == ["2022", "2022"]
    assert reply.public()["resolved_payload"]["component"]["type"] == "bar_chart"


def test_rejects_a_large_frame_from_its_footer(monkeypatch: pytest.MonkeyPatch) -> None:
    stream, version = source((_ETH, "2020", 10), (_ETH, "2021", 15))
    monkeypatch.setattr(chart, "PUBLISH_MAX_ROWS", 1)

    with pytest.raises(SelectionRejected, match="at most 1 rows") as refused:
        draw_chart(stream, version=version, kind="line", intent={})

    assert refused.value.reason == "limit_exceeded"


def test_plain_key_number_draws_the_latest_period() -> None:
    stream, _ = source((_ETH, "2024", 24), (_ETH, "2023", 23))

    (row,) = read_rows(stream, kind="key_number", select={})

    assert (row["time_period"], row["value"]) == ("2024", 24)


@pytest.mark.parametrize("select", [{}, {"limit": 3}, {"series": "recipient"}])
def test_a_plain_key_number_refuses_several_series(select) -> None:
    stream, _ = source((_ETH, "2024", 24), (_KEN, "2024", 10))

    with pytest.raises(SelectionRejected) as refused:
        read_rows(stream, kind="key_number", select=select)
    assert refused.value.reason == "value_unmatched"


def test_a_plain_key_number_reads_a_series_with_the_estimates_that_continue_it() -> None:
    stream, _ = source(
        (_ETH, "2020", 10), (_ETH, "2021", 20), methods={"2020": "Reported", "2021": "Estimated"}
    )
    continued = Continuation((ContinuedSeries("Estimated", "Reported", None),))

    (row,) = read_rows(stream, kind="key_number", select={}, continuation=lambda: continued)

    assert row["value"] == 20
    with pytest.raises(SelectionRejected):
        read_rows(stream, kind="key_number", select={})


def test_png_headline_uses_the_resolved_change_period(monkeypatch: pytest.MonkeyPatch) -> None:
    stream, version = source((_ETH, "2020", 10), (_ETH, "2022", 30), (_ETH, "2024", 200))
    drawing = draw_chart(
        stream,
        version=version,
        kind="key_number",
        intent={"change": {"basis": ["2020", "2022"], "derivation": "percent_change"}},
    ).at_revision(component_id=_COMPONENT, revision=1)
    text: list[str] = []
    draw_text = ImageDraw.ImageDraw.text

    def record_text(self, xy, value, *args, **kwargs):
        text.append(value)
        return draw_text(self, xy, value, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", record_text)
    png = component_png(
        {"kind": "key_number", "payload": {"rows": drawing.rows, "chart": drawing.public()}}
    )

    with Image.open(BytesIO(png)) as image:
        assert image.format == "PNG"
        headline = image.crop((30, 95, 250, 169))
        assert ImageChops.difference(headline, Image.new("RGB", headline.size, "white")).getbbox()
    assert "30" in text
    assert any(value.startswith("2022") for value in text)
    assert "10" not in text
    assert "+200% · 2020 to 2022" in text


@pytest.mark.parametrize(
    ("rows", "shown"),
    [
        (((_ETH, "2022", 30), (_KEN, "2022", 20)), True),
        (((_ETH, "2022", 30),), True),
        (((_ETH, "2021", 10), (_ETH, "2022", 30)), False),
    ],
    ids=["one-bar-per-member", "one-bar", "one-bar-per-year"],
)
def test_png_bars_at_one_period_name_it_under_the_title(
    monkeypatch: pytest.MonkeyPatch, rows: tuple[tuple[str, str, float], ...], shown: bool
) -> None:
    stream, version = source(*rows)
    drawing = draw_chart(stream, version=version, kind="bar", intent={}).at_revision(
        component_id=_COMPONENT, revision=1
    )
    text: dict[str, tuple[float, float]] = {}
    draw_text = ImageDraw.ImageDraw.text

    def record_text(self, xy, value, *args, **kwargs):
        text[value] = xy
        return draw_text(self, xy, value, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", record_text)
    component_png(
        {
            "kind": "bar",
            "title": "Aid, latest year",
            "payload": {"rows": drawing.rows, "chart": drawing.public()},
        }
    )

    assert "Aid, latest year" in text
    under_title = " ".join(value for value, (_, y) in text.items() if y == 76)
    assert ("2022" in under_title) is shown


def test_png_bars_follow_the_resolved_value_order() -> None:
    countries = [
        "AUS",
        "BEL",
        "BRA",
        "CAN",
        "CHL",
        "COL",
        "DEU",
        "ESP",
        "ETH",
        "FIN",
        "FRA",
        "GBR",
        "GHA",
        "IND",
        "IRL",
        "JPN",
        "KEN",
        "NOR",
    ]
    stream, version = source(
        *((f"country/{country}", "2023", value) for value, country in enumerate(countries, 1))
    )
    drawing = draw_chart(
        stream,
        version=version,
        kind="bar",
        intent={"order": {"by": "value", "direction": "descending"}},
    ).at_revision(component_id=_COMPONENT, revision=1)
    public = drawing.public()
    series = public["resolved_payload"]["component"]["series"]
    assert [item["points"][0]["value"] for item in series] == list(range(18, 0, -1))
    png = component_png({"kind": "bar", "payload": {"rows": drawing.rows, "chart": public}})

    with Image.open(BytesIO(png)) as image:
        assert image.getpixel((103, 140)) == (21, 104, 102)
        assert image.getpixel((744, 140)) != (21, 104, 102)


@pytest.mark.parametrize(
    ("intent", "ordinal", "drawn"),
    [
        ({}, True, [1, 2, 3]),
        ({"select": {"recipient": [_ETH, _GHA, _KEN]}}, True, [1, 2, 3]),
        ({"order": {"by": "value", "direction": "descending"}}, True, [3, 2, 1]),
        ({}, False, [3, 2, 1]),
        ({"select": {"recipient": [_ETH, _GHA, _KEN]}}, False, [2, 3, 1]),
    ],
)
def test_a_bar_chart_of_ranks_has_rank_1_first_unless_it_states_an_order(intent, ordinal, drawn):
    stream, version = source((_ETH, "2023", 2), (_GHA, "2023", 3), (_KEN, "2023", 1))

    drawing = draw_chart(stream, version=version, kind="bar", intent=intent, ordinal=ordinal)

    public = drawing.at_revision(component_id=_COMPONENT, revision=1).public()
    series = public["resolved_payload"]["component"]["series"]
    assert [each["points"][0]["value"] for each in series] == drawn
    assert [row["value"] for row in drawing.rows] == drawn
    if not intent:
        [default] = public["fact_summary"]["defaults"]
        assert ("rank 1 first" in default["detail"]) == ordinal
        assert ("largest first" in default["detail"]) != ordinal


def test_the_rows_of_a_ranked_table_follow_its_order() -> None:
    stream, version = source(
        *((_ETH, "2022", 9), (_ETH, "2023", 2)),
        *((_GHA, "2022", 1), (_GHA, "2023", 3)),
        *((_KEN, "2022", 4), (_KEN, "2023", 7)),
    )
    intent = {"order": {"by": "value", "direction": "descending", "period": "2023"}}

    drawing = draw_chart(stream, version=version, kind="table", intent=intent)

    public = drawing.at_revision(component_id=_COMPONENT, revision=1).public()
    drawn = [row["value"] for row in public["resolved_payload"]["component"]["rows"]]
    assert [row["value"] for row in drawing.rows] == drawn == [4, 7, 1, 3, 9, 2]


def test_a_line_can_list_recipients_in_a_frame_with_two_variables() -> None:
    stream, version = source(
        (_ETH, "2020", 10), (_KEN, "2020", 20), variables=(_VAR, "dcid:Count_Household")
    )
    drawing = draw_chart(
        stream, version=version, kind="line", intent={"select": {"recipient": [_ETH, _KEN]}}
    ).at_revision(component_id=_COMPONENT, revision=1)

    points = drawing.public()["resolved_payload"]["component"]["series"]
    assert len(points) == 4
    assert {row["recipient"] for row in drawing.rows} == {_ETH, _KEN}
    assert {row["stat_var"] for row in drawing.rows} == {_VAR, "dcid:Count_Household"}


def test_component_draw_scope_decodes_a_shared_frame_once(monkeypatch: pytest.MonkeyPatch) -> None:
    stream, version = source((_ETH, "2020", 10), (_KEN, "2020", 20))
    decode = chart._read_frame
    decoded = []

    def count_decode(stream, *, version, **options):
        decoded.append(version.version_id)
        return decode(stream, version=version, **options)

    monkeypatch.setattr(chart, "_read_frame", count_decode)
    with component_draw_scope():
        for recipient in (_ETH, _KEN):
            drawing = draw_chart(
                stream, version=version, kind="line", intent={"select": {"recipient": recipient}}
            )
            assert {row["recipient"] for row in drawing.rows} == {recipient}
    assert decoded == [_VERSION]
    draw_chart(stream, version=version, kind="line", intent={})
    assert decoded == [_VERSION, _VERSION]


def test_chart_read_leaves_memory_errors_retryable(monkeypatch: pytest.MonkeyPatch) -> None:
    stream, version = source((_ETH, "2020", 10), (_KEN, "2020", 20))

    def out_of_memory(*args, **kwargs):
        raise pa.ArrowMemoryError("not enough memory")

    monkeypatch.setattr(chart.pq, "ParquetFile", out_of_memory)
    with pytest.raises(MemoryError):
        read_rows(stream, kind="key_number", select={})
    with pytest.raises(MemoryError):
        draw_chart(stream, version=version, kind="line", intent={})


def test_a_whole_number_limit_has_the_same_meaning_as_an_integer() -> None:
    stream, _ = source((_ETH, "2020", 10), (_ETH, "2022", 20))
    assert len(read_rows(stream, kind="table", select={"limit": 1.0})) == 1
    with pytest.raises(SelectionRejected) as refused:
        read_rows(stream, kind="table", select={"limit": 1.5})
    assert refused.value.pointer == "/select/limit"


def test_derived_chart_draws_continuations_and_cites_the_input_release() -> None:
    stream, version = source(
        (_ETH, "2020", 10), (_ETH, "2021", 20), methods={"2020": "Reported", "2021": "Estimated"}
    )
    parent = "cv_" + "4" * 32
    root = "cv_" + "5" * 32
    version = replace(
        version, inputs={"input": parent}, facts=facts_of(data_built_at="2020-01-02T00:00:00+00:00")
    )

    borrowed = []

    class Inputs:
        def transaction(self, *, deadline: float | None = None):
            borrowed.append(self)
            return nullcontext(self)

        def fetch_all(self, query, parameters):
            (ids,) = parameters
            if "AS has_manifest" in query and ids == [parent]:
                return [
                    {"id": parent, "has_manifest": False, "trace": None, "inputs": {"root": root}}
                ]
            if "AS has_manifest" in query and ids == [root]:
                return [
                    {
                        "id": root,
                        "has_manifest": True,
                        "trace": {
                            "facets": [{"axis": "measurementMethod", "ref": "Reported"}],
                            "continuations": [{"method": "Estimated"}],
                        },
                        "inputs": {},
                    }
                ]
            if "AS citation" in query and ids == [root]:
                return [
                    {
                        "id": root,
                        "citation": {
                            "sources": [
                                {
                                    "ref": "provenance/test",
                                    "label": "Source Organisation",
                                    "url": "https://example.com/aid",
                                    "license": "CC BY 4.0",
                                }
                            ]
                        },
                    }
                ]
            raise AssertionError((query, ids))

    reply = (
        draw_chart(
            stream,
            version=version,
            kind="line",
            intent={"select": {"recipient": _ETH}},
            datasets=Inputs(),
        )
        .at_revision(component_id=_COMPONENT, revision=1)
        .public()["resolved_payload"]
    )

    (series,) = reply["component"]["series"]
    assert [point["value"] for point in series["points"]] == [10, 20]
    (citation,) = reply["provenance"]["sources"]
    assert (citation["name"], citation["url"], citation["licence"]) == (
        "Source Organisation",
        "https://example.com/aid",
        "CC BY 4.0",
    )
    assert citation["retrieved"] == "2020-01-02"
    # The lineage read alone: the facts state the date.
    assert len(borrowed) == 1
    assert "processed by the Development Finance Observatory" in reply["provenance"]["citation"]


def test_a_chart_lists_the_sources_of_its_inputs_as_its_version_cites_them() -> None:
    first, second = "cv_" + "4" * 32, "cv_" + "5" * 32
    _, version = source((_ETH, "2020", 10))
    cited = [{"source": "Aid, second table", "ref": "p/b"}, {"source": "Loans", "ref": "p/a"}]
    version = replace(version, inputs={"x": first, "y": second}, facts=facts_of(citation=cited))
    recorded = {
        first: {"citation": {"sources": [{"ref": "p/a", "label": "Loans", "url": "https://a"}]}},
        second: {
            "citation": {"sources": [{"ref": "p/b", "label": "Aid"}, {"ref": "p/c", "label": "C"}]}
        },
    }
    lineages = {each: Lineage(each, True, None, {}) for each in recorded}
    held = HeldVersions({}, lineages, recorded)

    manifest = chart.chart_manifest(version, datasets=None, held=held)

    assert manifest["citation"]["sources"] == [
        {"ref": "p/b", "label": "Aid, second table"},
        {"ref": "p/a", "label": "Loans", "url": "https://a"},
        {"ref": "p/c", "label": "C"},
    ]


@pytest.mark.parametrize("kind", ["line", "table"])
def test_a_chart_over_a_composite_cites_the_table_its_version_cites(kind: str) -> None:
    """The manifest is a version of `provenance/ONEDAC2aBilateral` as the store records it: the
    rows and the provenance facet name the composite, the citation its component table."""
    stream, version = source(
        (_KEN, "2023", 60105898.0), (_KEN, "2024", 94393367.0), provenance=DAC2A_BILATERAL
    )
    manifest = {
        "schema_version": 1,
        "trace": {
            "facets": [{"axis": "provenance", "ref": DAC2A_BILATERAL, "basis": "bound"}],
            "components": [{"role": "bilateral", "provenance": DAC2A, "stat_vars": [_VAR]}],
        },
        "citation": {
            "sources": [
                {
                    "ref": DAC2A,
                    "label": "OECD DAC2A",
                    "license": "OECD Terms and Conditions",
                    "url": "https://data-explorer.oecd.org/vis?tm=dac2a",
                }
            ]
        },
    }
    payload = (
        draw_chart(
            stream,
            version=replace(version, manifest=manifest),
            kind=kind,
            intent={"select": {"provenance": DAC2A_BILATERAL}},
        )
        .at_revision(component_id=_COMPONENT, revision=1)
        .public()["resolved_payload"]
    )

    (cited,) = payload["provenance"]["sources"]
    assert (cited["ref"], cited["name"], cited["licence"]) == (
        DAC2A,
        "OECD DAC2A",
        "OECD Terms and Conditions",
    )
    assert payload["provenance"]["citation"] == (
        "OECD DAC2A (2026), via the Development Finance Observatory"
    )
    if kind == "table":
        rows = payload["component"]["rows"]
        assert {row["dimensions"]["provenance"] for row in rows} == {"OECD DAC2A"}


def test_rolling_chart_names_a_series_missing_from_its_recorded_latest_period() -> None:
    stream, version = source((_ETH, "2020", 10), (_ETH, "2021", 20), (_KEN, "2020", 3))
    version = replace(version, resolved_periods={"period": "2021", "rule": "half1"})
    reply = (
        draw_chart(
            stream,
            version=version,
            kind="line",
            intent={"window": {"start": "2020", "end": {"anchor": "latest", "offset": 0}}},
        )
        .at_revision(component_id=_COMPONENT, revision=1)
        .public()["resolved_payload"]
    )

    (warning,) = reply["provenance"]["warnings"]
    assert "2021" in warning["detail"] and _KEN in warning["detail"]


@pytest.mark.parametrize("truncated", [True, False])
def test_saved_history_adds_the_start_only_for_an_uncut_source(truncated: bool) -> None:
    body = {"source": {"dataset": _DATASET}, "drawn_on": {"version": _VERSION}, "revision": 1}
    later = "cv_" + "9" * 32
    drawing = SavedDrawing(
        frame_spec_id=_DATASET,
        frame_content_version=later,
        since=_TIME + timedelta(minutes=10),
        truncated=truncated,
    )
    attach_saved_history(
        body,
        [drawing],
        start=_TIME,
        versions={(_DATASET, later): (_DATASET, later)},
    )

    assert [entry["version"] for entry in body["history"]] == (
        [later] if truncated else [later, _VERSION]
    )


@pytest.mark.parametrize("replaced_by", [None, "cv_" + "7" * 32], ids=["withdrawn", "replaced"])
def test_marked_history_marks_a_withdrawn_entry_in_its_place(replaced_by: str | None) -> None:
    gone, kept = "cv_" + "8" * 32, "cv_" + "9" * 32
    since = _TIME.isoformat()
    history = [
        {"version": kept, "since": since, "revision": 2},
        {"version": gone, "since": since, "revision": 1},
    ]
    withdrawal = Withdrawal(gone, "operator", "takedown", _TIME, replaced_by)

    entries = marked_history(history, [withdrawal])

    assert entries[0] == {"version": kept, "since": since, "revision": 2}
    assert entries[1] == {"version": gone, "since": since, "revision": 1, "withdrawn": True}


def test_marked_history_without_a_withdrawal_reads_as_before() -> None:
    history = [{"version": _VERSION, "since": _TIME.isoformat(), "revision": 1}]

    assert marked_history(history, []) == history


def test_the_rows_of_a_chart_have_the_names_its_drawing_gives_their_codes(monkeypatch) -> None:
    """The amounts recorded on a code itself are named apart from the total of the code."""
    code, named = "CRSPurposeCode110", "Education, no further detail given"
    row = {"stat_var": _VAR, "recipient": _ETH, "time_period": "2021", "unit": "Person"}
    row |= {"provenance": "provenance/test", "stat_var_crsPurpose": code, "value": 4.0}
    frame = build_frame(role_keys=["recipient", "stat_var_crsPurpose"], rows=[row])
    stream, version = _stored(frame)

    class _Labels:
        def lookup(self, refs, *, deadline=None):
            return {ref: {"label": "Education"} for ref in refs if ref == code}

    monkeypatch.setattr(
        chart, "variable_labels", lambda _refs, *, codes, **_: dict.fromkeys(codes, named)
    )

    drawing = draw_chart(stream, version=version, kind="line", intent={}, enrichment=_Labels())

    assert drawing.names[code] == named


def test_charts_and_dimension_pickers_resolve_graph_labels() -> None:
    stream, version = source((_ETH, "2020", 10))

    class LocalLabels:
        def lookup(self, refs, *, deadline):
            assert {_ETH, "Count_Person", "Person"} <= set(refs)
            return {
                _ETH: {"label": "Ethiopia"},
                "Count_Person": {"label": "Population"},
                "Person": {"label": "People"},
            }

    rendered = draw_chart(stream, version=version, kind="line", intent={}, enrichment=LocalLabels())
    component = rendered.at_revision(component_id=_COMPONENT, revision=1).public()[
        "resolved_payload"
    ]["component"]
    assert component["y_axis"]["label"] == "Population"
    assert component["series"][0]["label"] == "Ethiopia"
    assert component["series"][0]["unit"] == "People"
    stream.seek(0)
    picker = frame_view(stream, version=version, dimension="recipient", enrichment=LocalLabels())
    assert picker["values"] == [_ETH]
    assert picker["labels"] == {_ETH: "Ethiopia"}


_IN_DOLLARS = {"numerator": "USDollar", "denominator": "USDollar"}
_DECLARED = {
    "declared": "worldBank/NY_GDP_MKTP_KD",
    "international": "worldBank/NY_GDP_MKTP_PP_CD",
}
_ASKED = {"currency": "USD", "prices": "current"}
_PER_HEAD = {"numerator": "USDollar", "denominator": "Person"}


@pytest.mark.parametrize("kind", ["line", "bar", "table", "key_number"])
@pytest.mark.parametrize(
    ("unit", "prices", "stated"),
    [
        ("USDollar", "current", {"currency": "USD", "prices": "current"}),
        (
            "ConstantPriceUSDollar2015",
            None,
            {"currency": "USD", "prices": "constant", "base_year": 2015},
        ),
        ("USDollar", None, "USDollar"),
        ("Person", "current", "Person"),
        (None, "current", None),
        (_IN_DOLLARS, "current", "Ratio"),
        (_IN_DOLLARS, None, _IN_DOLLARS),
        (_PER_HEAD, "current", _PER_HEAD),
        (_ASKED, "current", _ASKED),
        (_ASKED, "declared", {"currency": "USD", "prices": "constant", "base_year": 2015}),
        ("USDollar", "international", "Current PPP international dollars"),
        (_ASKED, "international", "Current PPP international dollars"),
        (
            _PER_HEAD,
            "international",
            {"numerator": "Current PPP international dollars", "denominator": "Person"},
        ),
        (None, "declared", {"currency": "USD", "prices": "constant", "base_year": 2015}),
    ],
)
def test_a_card_states_the_prices_it_is_told_and_no_others(kind, unit, prices, stated) -> None:
    def drawn(**told):
        stream, version = source((_ETH, "2020", 10), unit=unit)
        chart = draw_chart(stream, version=version, kind=kind, intent={}, **told)
        public = chart.at_revision(component_id=_COMPONENT, revision=1).public()
        component = public["resolved_payload"]["component"]
        [held] = component.get("series") or component.get("rows") or [component]
        assert held["unit"] == public["fact_summary"]["unit"]
        return held["unit"]

    told = NativePrices(prices=frozenset({prices}))
    if series := _DECLARED.get(prices):
        amount = declared_amount([series])
        told = NativePrices(
            prices=frozenset({amount.prices}), amounts=frozenset({amount}), unnamed=True
        )
    assert drawn(priced_unit=partial(priced_unit, prices=told)) == stated
    # The doors of /api and the check of a saved card against v1 pass nothing.
    assert drawn() == unit


@pytest.mark.parametrize(
    ("unit", "prices", "label"),
    [
        ("CurrencyUSD", "current", "Current US dollars"),
        ("CurrencyUSD", None, "US dollars"),
        (
            {
                "currency": "USD",
                "prices": "constant",
                "base_year": 2022,
                "deflation_basis": "donor",
            },
            None,
            "Constant 2022 US dollars, donor prices",
        ),
        (_IN_DOLLARS, "current", "Ratio"),
        ("Person", None, "People"),
    ],
)
def test_a_picker_and_a_table_name_a_unit_as_the_rows_do(unit, prices, label) -> None:
    names = {"CurrencyUSD": "US Dollar", "Person": "People"}

    class Labels:
        def lookup(self, refs, *, deadline):
            return {ref: {"label": names[ref]} for ref in refs if ref in names}

    def named(units=None, **drawing):
        stream, version = source((_ETH, "2020", 10), unit=unit)
        view = frame_view(stream, version=version, enrichment=Labels(), units=units)
        [text] = next(one["values"] for one in view["dimensions"] if one["name"] == "unit")
        stream.seek(0)
        intent = {"select": {"unit": text}}
        chart = draw_chart(
            stream,
            version=version,
            kind="table",
            intent=intent,
            enrichment=Labels(),
            units=units,
            **drawing,
        )
        public = chart.at_revision(component_id=_COMPONENT, revision=1).public()
        [row] = public["resolved_payload"]["component"]["rows"]
        return view["labels"].get(text), row["dimensions"]["unit"]

    told = NativePrices(prices=frozenset({prices}))
    read = named(
        VersionUnits(basis_of=told.basis_of), priced_unit=partial(priced_unit, prices=told)
    )
    assert read == (label, label)
    # The check of a saved card against v1 passes no basis and compares the graph's name.
    if isinstance(unit, str):
        assert named() == (names[unit], names[unit])


def test_a_card_and_its_rows_name_both_sides_of_a_quotients_unit() -> None:
    unit = {"numerator": "USDollar", "denominator": {"stat_var": "dcid:Count_Person"}}
    stream, version = source((_ETH, "2020", 10), unit=unit, variables=("dcid:ops_1",))
    amount = declared_amount([_DECLARED["international"]])
    told = NativePrices(prices=frozenset({"current"}), amounts=frozenset({amount}))
    names = {"Count_Person": "Total population", "USDollar": "US dollars"}

    class Labels:
        def lookup(self, refs, *, deadline):
            return {ref: {"label": names[ref]} for ref in refs if ref in names}

    chart = draw_chart(
        stream,
        version=version,
        kind="line",
        intent={},
        enrichment=Labels(),
        priced_unit=partial(priced_unit, prices=told),
    )
    facts = facts_of(build=BuildFacts(amounts=stored_amounts(told)))
    over = replace(version, inputs={"in0": version.version_id}, facts=facts)
    rows = served_rows(Labels(), None, stored_rows(chart.rows), version=over, deadline=None)

    payload = chart.at_revision(component_id=_COMPONENT, revision=1).public()["resolved_payload"]
    assert payload["component"]["series"][0]["unit"] == {
        "numerator": "Current PPP international dollars",
        "denominator": {"stat_var": "dcid:Count_Person", "label": "Total population"},
    }
    assert {row["unit_label"] for row in rows} == {"Current PPP international dollars per person"}


@pytest.mark.parametrize(
    "whole", [21_000_000_000_000_000, 10**20], ids=["past-2**53", "past-int64"]
)
def test_a_card_serves_a_very_large_figure_beside_a_fraction(whole) -> None:
    """GDP in rupiah is of this size, and its other years have a fraction."""

    class Labels:
        def lookup(self, refs, *, deadline):
            return {}

    stream, version = source((_ETH, "2020", 0.5), (_ETH, "2021", whole))
    chart = draw_chart(stream, version=version, kind="line", intent={})
    rows = served_rows(Labels(), None, stored_rows(chart.rows), version=version, deadline=None)
    assert [row["value"] for row in rows] == [0.5, float(whole)]


@pytest.mark.parametrize("kind", ["line", "bar", "table"])
def test_each_series_of_a_card_is_in_its_own_unit(kind) -> None:
    """Both cells are `USDollar`, and the card names no one unit for the two."""
    series = ("worldBank/NY_GDP_MKTP_PP_CD", "worldBank/NY_GDP_MKTP_CD")
    amounts = {each: declared_amount([each]) for each in series}
    told = NativePrices(
        prices=frozenset({"current"}),
        amounts=frozenset(amounts.values()),
        by_variable=frozenset(amounts.items()),  # ty: ignore[invalid-argument-type]
    )
    stream, version = source(
        (_ETH, "2020", 10), unit="USDollar", variables=tuple(f"dcid:{each}" for each in series)
    )

    chart = draw_chart(
        stream,
        version=version,
        kind=kind,
        intent={"select": {"stat_var": [f"dcid:{each}" for each in series]}},
        priced_unit=partial(priced_unit, prices=told),
    )

    drawn = chart.at_revision(component_id=_COMPONENT, revision=1).public()
    component = drawn["resolved_payload"]["component"]
    units = [each["unit"] for each in component["rows" if kind == "table" else "series"]]
    assert len(units) == 2
    assert drawn["fact_summary"]["unit"] is None
    assert "Current PPP international dollars" in units
    assert {"currency": "USD", "prices": "current"} in units


def test_drawing_an_existing_selection_uses_the_render_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dfo_data_tools.assembler.catalogue.limits import Limit
    from dfo_data_tools.assembler.pipeline import candidate

    monkeypatch.setattr(candidate, "line_chart_limit", lambda _: Limit("MAX_LINE_CHART_SERIES", 1))
    stream, version = source((_ETH, "2020", 10), (_KEN, "2020", 20))
    intent = {"select": {"recipient": [_ETH, _KEN]}}
    with pytest.raises(SelectionRejected) as refused:
        draw_chart(stream, version=version, kind="line", intent=intent)
    assert refused.value.reason == "limit_exceeded"

    stream.seek(0)
    drawing = draw_chart(stream, version=version, kind="line", intent=intent, stored_selection=True)
    assert {row["recipient"] for row in drawing.rows} == {_ETH, _KEN}


@pytest.mark.parametrize(
    ("unit", "label"),
    [
        ("People", "People"),
        ({"currency": "USD", "prices": "current"}, "Current US dollars"),
        ({"numerator": "USDollar", "denominator": "Person"}, "USDollar per Person"),
        (
            {"numerator": "USDollar", "denominator": {"stat_var": "dcid:Count_Person"}},
            "USDollar per Count_Person",
        ),
        (
            {"numerator": "USDollar", "denominator": {"stat_var": f"dcid:ops_{'a' * 32}"}},
            "USDollar per Calculated value",
        ),
    ],
)
def test_plain_png_prints_the_unit_from_its_recorded_parquet(monkeypatch, unit, label):
    stream, _ = source((_ETH, "2023", 10), unit=unit)
    rows = read_rows(stream, kind="key_number", select={})
    messages = []
    draw_text = ImageDraw.ImageDraw.text

    def record_text(self, xy, value, *args, **kwargs):
        messages.append(value)
        return draw_text(self, xy, value, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", record_text)
    png = component_png({"kind": "key_number", "payload": {"rows": rows}})

    with Image.open(BytesIO(png)) as image:
        assert image.format == "PNG"
    assert f"2023 · {label}" in messages
