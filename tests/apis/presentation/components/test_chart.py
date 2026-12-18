"""Baked chart intents resolved from a native Datasets version's canonical Parquet."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from datetime import UTC, datetime
from io import BytesIO

import pytest

from dfo_apis.presentation.components import chart
from dfo_apis.presentation.components.chart import draw_chart, frame_view
from dfo_apis.presentation.components.selection import SelectionRejected, read_rows
from dfo_apis.stores.database.v2_versions import RecordedFile, Version
from dfo_data_tools.materialise.frames.frame_build import build_frame
from dfo_data_tools.materialise.output.formats import write_canonical_frame

_DATASET = "spec_" + "1" * 32
_VERSION = "cv_" + "2" * 32
_COMPONENT = "comp_" + "3" * 26
_TIME = datetime(2026, 12, 12, tzinfo=UTC)
_VAR = "dcid:Count_Person"
_ETH = "country/ETH"
_KEN = "country/KEN"


def source(*values: tuple[str, str, float]) -> tuple[BytesIO, Version]:
    frame = build_frame(
        role_keys=["recipient"],
        rows=[
            {
                "stat_var": _VAR,
                "recipient": recipient,
                "time_period": period,
                "unit": "Person",
                "value": value,
                "provenance": "provenance/test",
            }
            for recipient, period, value in values
        ],
    )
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
        facts={},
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
    monkeypatch.setattr(chart, "ROW_ENVELOPE_BYTES", chart._RESPONSE_OVERHEAD_BYTES + 512)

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
