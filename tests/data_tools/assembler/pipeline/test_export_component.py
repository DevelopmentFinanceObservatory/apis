"""Checks that a component export serves exactly the frame rows behind the values the card
shows, renders them through the Datasets writers, and bundles their citation, codes and column
meanings as a valid Frictionless package and CFF citation, named and dated by the revision."""

from __future__ import annotations

import csv
import dataclasses
import io
import json
import zipfile
from collections.abc import Mapping
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import frictionless
import jsonschema
import openpyxl
import pyarrow.parquet as pq
import pytest
import yaml
from dfo_frame_grammar import Frame, canonical_frame_bytes

from dfo_analysis_engine.vocabulary.place_type import UNTYPED
from dfo_data_tools.assembler.core.errors import RevisionNotFound
from dfo_data_tools.assembler.core.frame_view import compute_structural_view
from dfo_data_tools.assembler.core.ports import FrameRef, ResolvedFrame
from dfo_data_tools.assembler.pipeline.export_component import (
    ComponentExportMismatch,
    ComponentHoldsNoData,
    ComponentPredatesRowIdentities,
    component_shown_rows,
    export_component_data,
)
from dfo_data_tools.assembler.testing.fakes import FakeRevisionStore
from dfo_data_tools.assembler.testing.frames import FIXTURE_RETRIEVED_ON, build_resolved_frame
from dfo_data_tools.indexes.code_index.model.composites import DECLARED_COMPOSITES
from dfo_data_tools.indexes.code_index.model.declarations import CRS, CRS_INCLUSIVE, DAC2A_BILATERAL
from dfo_data_tools.materialise.download.bundle_naming import card_slug
from tests.apis.presentation.frames.test_frame_store import (
    FakeGraphReader,
    build_store,
    thin_spec_fixture,
)
from tests.stored_components import create_component

_FRAME_REF = FrameRef(
    spec_id="spec_9f2e41a7c03b58d2a4c1f6b2e8d35790",
    content_version="cv_f4a81c22d9075e3ba61c2ee98f83b405",
)
_OPS_FRAME_REF = FrameRef(spec_id="ops_" + "c" * 32, content_version="ocv_" + "d" * 32)
_STAT_VAR = "dcid:MalariaGrantDisbursements"
_SITE_URL = "https://site.example"
# 23:30 on 4 October at UTC-5 is 5 October in UTC, the date file names carry.
_CREATED_AT = datetime(2026, 10, 4, 23, 30, tzinfo=timezone(timedelta(hours=-5)))
_CFF_SCHEMA = json.loads(
    (
        Path(__file__).parents[2] / "materialise/fixtures/bundle-citation-cff-1.2.0-schema.json"
    ).read_text()
)
_OECD_ATTRIBUTION = "OECD (2026), Creditor Reporting System, OECD Data Explorer."
_FORMULA_LABEL = '=HYPERLINK("http://example.test","Kenya")'


def _row(*, recipient, period, value, provenance="src_oecd_dac", stat_var=_STAT_VAR):
    return {
        "stat_var": stat_var,
        "recipient": recipient,
        "time_period": period,
        "value": value,
        "unit": None,
        "measurementMethod": None,
        "provenance": provenance,
    }


def _frame(frame_ref: FrameRef = _FRAME_REF) -> ResolvedFrame:
    """Three recipients over 2019-2023, GHA from a second source, ETH missing 2021, and rows of
    another stat var and outside every window that no card shows."""
    rows = [
        _row(recipient=recipient, period=str(year), value=float(base + year - 2019))
        for recipient, base in (("country/ETH", 100), ("country/KEN", 300))
        for year in range(2019, 2024)
        if not (recipient == "country/ETH" and year == 2021)
    ]
    rows += [
        _row(recipient="country/GHA", period=str(year), value=200.0 + year, provenance="src_imf")
        for year in range(2019, 2024)
    ]
    rows += [_row(recipient="country/ETH", period="2020", value=9.0, stat_var="dcid:Other")]
    return build_resolved_frame(
        frame_ref=frame_ref,
        role_keys=("recipient",),
        rows=rows,
        labels={
            "country/ETH": "Ethiopia",
            "country/GHA": "Ghana",
            "country/KEN": _FORMULA_LABEL,
            _STAT_VAR: "Malaria grant disbursements",
        },
        manifest={
            "schema_version": 1,
            "citation": {
                "text": "exemplar",
                "sources": [
                    {
                        "ref": "src_oecd_dac",
                        "label": "OECD DAC",
                        "license": "CC0",
                        "license_type": "CreativeCommons0",
                        "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                        "url": "https://oecd.example/dac",
                        "source": {"ref": "OECD", "label": "OECD"},
                        "documentation": {
                            "publisher": None,
                            "attribution": _OECD_ATTRIBUTION,
                            "last_update": "2026-10-02",
                            "currencies": ["USD"],
                            "transformation_log": [
                                {"transformation": "Aggregate totals", "description": "Sums."}
                            ],
                            "version_history": [
                                {
                                    "date": "2026-09-01",
                                    "title": "First release",
                                    "changes": [{"kind": "added", "note": "The source."}],
                                }
                            ],
                        },
                    },
                    {
                        "ref": "src_imf",
                        "label": "IMF",
                        "license": "IMF terms",
                        "license_url": "https://imf.example/terms",
                    },
                ],
            },
        },
    )


@pytest.fixture
def revision_store() -> FakeRevisionStore:
    return FakeRevisionStore(clock=lambda: _CREATED_AT)


def _frame_ref_body(frame_ref: FrameRef) -> dict[str, str]:
    return {"spec_id": frame_ref.spec_id, "content_version": frame_ref.content_version}


_INTENTS: Mapping[str, Mapping[str, object]] = {
    "line_chart": {
        "type": "line_chart",
        "select": {
            "stat_var": _STAT_VAR,
            "recipient": ["country/ETH", "country/KEN"],
            "provenance": "src_oecd_dac",
        },
        "window": {"start": "2020", "end": "2022"},
    },
    "bar_chart": {
        "type": "bar_chart",
        "select": {
            "stat_var": _STAT_VAR,
            "recipient": ["country/ETH", "country/KEN"],
            "provenance": "src_oecd_dac",
        },
        "window": {"start": "2019", "end": "2023"},
    },
    "table": {
        "type": "table",
        "select": {
            "stat_var": _STAT_VAR,
            "recipient": ["country/ETH", "country/GHA"],
            "provenance": ["src_oecd_dac", "src_imf"],
        },
        "window": {"start": "2020", "end": "2022"},
    },
    "stat_card": {
        "type": "stat_card",
        "select": {"stat_var": _STAT_VAR, "recipient": "country/KEN", "provenance": "src_oecd_dac"},
        "change": {"basis": ["2019", "2022"], "derivation": "percent_change"},
    },
}


def _create(
    *, member, frame_store, revision_store, release_registry, frame_ref: FrameRef = _FRAME_REF
):
    frame_store.put(resolved_frame=_frame(frame_ref))
    intent = {**_INTENTS[member], "frame_ref": _frame_ref_body(frame_ref)}
    return create_component(
        intent=intent,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )


def _export(created, *, frame_store, revision_store, format="csv", bundle=False, linked=True):
    return export_component_data(
        component_id=created.component_id,
        revision=created.revision,
        format=format,
        bundle=bundle,
        revision_store=revision_store,
        frame_store=frame_store,
        site_url=_SITE_URL,
        linked=linked,
    )


def _unzip(data: bytes) -> dict[str, bytes]:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        return {name: zf.read(name) for name in zf.namelist()}


def _validated(tmp_path: Path, files: Mapping[str, bytes]) -> dict:
    """The bundle's descriptor, after frictionless validates the unzipped package and its
    CITATION.cff validates against the CFF 1.2.0 schema."""
    for name, data in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    report = frictionless.validate(str(tmp_path / "datapackage.json"))
    assert report.valid, report.flatten(["type", "note"])
    jsonschema.validate(instance=yaml.safe_load(files["CITATION.cff"]), schema=_CFF_SCHEMA)
    return json.loads(files["datapackage.json"])


def _field_titles(descriptor: dict) -> dict[str, str]:
    (resource, _codes) = descriptor["resources"]
    return {field["name"]: field["title"] for field in resource["schema"]["fields"]}


def _csv_rows(data: bytes) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"))))


def _neutralised(text: str) -> str:
    return "'" + text if text.startswith("=") else text


def _shown(component: Mapping[str, object]) -> list[tuple[str, str]]:
    """The `(series label, period)` of every value the card shows, in card order, with labels
    as the CSV writer neutralises them."""
    if component["type"] == "table":
        return [
            (_neutralised(" / ".join(row["dimensions"].values())), row["period"])
            for row in component["rows"]
            if "value" in row
        ]
    if component["type"] == "stat_card":
        periods = dict.fromkeys([component["period"], *component["change"]["basis"]])
        return [(_neutralised(component["label"]), period) for period in periods]
    return [
        (_neutralised(series["label"]), point["period"])
        for series in component["series"]
        for point in series["points"]
        if "value" in point
    ]


@pytest.mark.parametrize("member", ["line_chart", "bar_chart", "table", "stat_card"])
def test_export_holds_one_frame_row_per_value_the_card_shows(
    member, frame_store, revision_store, release_registry
):
    created = _create(
        member=member,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    component = created.resolved_payload["component"]

    exported = _export(created, frame_store=frame_store, revision_store=revision_store)
    rows = _csv_rows(exported.data)

    assert [(row["series"], row["time_period"]) for row in rows] == _shown(component)
    assert {row["stat_var"] for row in rows} == {_STAT_VAR}
    assert exported.media_type == "text/csv"
    assert exported.file_name == (f"dfo_{card_slug(component['title']['text'])}_2026-10-05_r1.csv")


def test_entity_bar_exports_one_row_per_bar_at_the_shared_period(
    frame_store, revision_store, release_registry
):
    created = _create(
        member="bar_chart",
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    rows = _csv_rows(_export(created, frame_store=frame_store, revision_store=revision_store).data)

    assert [(row["recipient"], row["time_period"], row["value"]) for row in rows] == [
        ("country/ETH", "2023", "104.0"),
        ("country/KEN", "2023", "304.0"),
    ]


@pytest.mark.parametrize(
    ("member", "recipient", "shown"),
    [
        ("bar_chart", ["country/ETH", "country/KEN"], 2),
        ("table", ["country/ETH", "country/KEN"], 2),
        ("stat_card", "country/KEN", 1),
    ],
)
def test_a_span_frame_exports_the_span_as_each_row_s_period(
    member, recipient, shown, frame_store, revision_store, release_registry
):
    frame = build_resolved_frame(
        frame_ref=_FRAME_REF,
        role_keys=("recipient",),
        rows=[
            _row(recipient="country/ETH", period="2018/2022", value=500.0),
            _row(recipient="country/KEN", period="2018/2022", value=300.0),
        ],
    )
    frame_store.put(resolved_frame=frame)
    created = create_component(
        intent={
            "type": member,
            "frame_ref": _frame_ref_body(_FRAME_REF),
            "select": {"stat_var": _STAT_VAR, "recipient": recipient},
        },
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    rows = _csv_rows(_export(created, frame_store=frame_store, revision_store=revision_store).data)

    assert [row["time_period"] for row in rows] == ["2018/2022"] * shown


def test_export_columns_follow_the_frame_with_labels_beside_their_refs(
    frame_store, revision_store, release_registry
):
    created = _create(
        member="stat_card",
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    data = _export(created, frame_store=frame_store, revision_store=revision_store).data
    header = next(csv.reader(io.StringIO(data.decode("utf-8"))))

    assert header == [
        "series",
        "stat_var",
        "stat_var_label",
        "recipient",
        "recipient_label",
        "time_period",
        "value",
        "unit",
        "measurementMethod",
        "provenance",
        "provenance_label",
        "status",
    ]


def test_a_label_starting_with_a_formula_trigger_is_neutralised_in_csv_and_literal_in_xlsx(
    frame_store, revision_store, release_registry
):
    created = _create(
        member="stat_card",
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    csv_rows = _csv_rows(
        _export(created, frame_store=frame_store, revision_store=revision_store).data
    )
    xlsx = _export(created, frame_store=frame_store, revision_store=revision_store, format="xlsx")
    sheet = openpyxl.load_workbook(io.BytesIO(xlsx.data)).active
    header = [cell.value for cell in sheet[1]]
    label_cell = sheet.cell(row=2, column=header.index("recipient_label") + 1)

    assert {row["recipient_label"] for row in csv_rows} == {"'" + _FORMULA_LABEL}
    assert {row["series"] for row in csv_rows} == {"'" + _FORMULA_LABEL}
    assert label_cell.data_type == "s"
    assert label_cell.value == "'" + _FORMULA_LABEL


def test_parquet_export_carries_the_same_rows(frame_store, revision_store, release_registry):
    created = _create(
        member="line_chart",
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    exported = _export(
        created, frame_store=frame_store, revision_store=revision_store, format="parquet"
    )
    table = pq.read_table(io.BytesIO(exported.data))

    assert table.column("time_period").to_pylist() == [2020, 2022, 2020, 2021, 2022]
    assert table.schema.field("time_period").type == "int64"
    assert table.schema.field("value").type == "double"

    shown = component_shown_rows(
        component_id=created.component_id,
        revision=created.revision,
        revision_store=revision_store,
        frame_store=frame_store,
    )
    frame = _frame()
    assert shown.columns == tuple(frame.frame["columns"])
    assert all(row in frame.frame["rows"] for row in shown.rows)
    period = shown.columns.index("time_period")
    assert [row[period] for row in shown.rows] == ["2020", "2022", "2020", "2021", "2022"]
    exported_rows = table.select(list(shown.columns)).to_pylist()
    assert [row["value"] for row in exported_rows] == [
        row[shown.columns.index("value")] for row in shown.rows
    ]


def test_bundle_validates_and_documents_its_sources_columns_and_codes(
    tmp_path, frame_store, revision_store, release_registry
):
    created = _create(
        member="table",
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    exported = _export(created, frame_store=frame_store, revision_store=revision_store, bundle=True)
    files = _unzip(exported.data)
    descriptor = _validated(tmp_path, files)
    citation = yaml.safe_load(files["CITATION.cff"])
    readme = files["README.md"].decode("utf-8")
    sources_md = files["SOURCES.md"].decode("utf-8")
    codes = {row["code"]: (row["label"], row["kind"]) for row in _csv_rows(files["data/codes.csv"])}
    resource, _codes = descriptor["resources"]
    route = f"{_SITE_URL}/v2/components/{created.component_id}?revision=1&format=csv"

    assert exported.media_type == "application/zip"
    assert exported.file_name == "dfo_malaria-grant-disbursements_2026-10-05_csv_r1.zip"
    assert sorted(files) == [
        "CITATION.cff",
        "README.md",
        "SOURCES.md",
        "data/codes.csv",
        "data/malaria-grant-disbursements.csv",
        "datapackage.json",
    ]
    assert len(_csv_rows(files["data/malaria-grant-disbursements.csv"])) == len(
        _shown(created.resolved_payload["component"])
    )
    assert descriptor["created"] == "2026-10-05T04:30:00Z"
    assert citation["date-released"] == "2026-10-05"
    assert descriptor["id"] == route
    assert descriptor["dfo"]["links"]["version"] == route
    assert "reproducing_call" not in descriptor["dfo"]
    assert f'`curl -LOJ "{route}"`' in readme
    assert "/api/" not in "".join(text.decode("utf-8") for text in files.values())
    assert resource["licenses"] == [
        {
            "name": "CC0-1.0",
            "path": "https://creativecommons.org/publicdomain/zero/1.0/",
            "title": "CC0",
        },
        {"path": "https://imf.example/terms", "title": "IMF terms"},
    ]
    assert [reference["title"] for reference in citation["references"]] == ["OECD DAC", "IMF"]
    assert citation["references"][0]["notes"] == _OECD_ATTRIBUTION
    assert "Aggregate totals" in sources_md and "First release" in sources_md
    assert codes["country/ETH"] == ("Ethiopia", "entity")
    assert codes[_STAT_VAR] == ("Malaria grant disbursements", "variable")
    assert codes["src_oecd_dac"] == ("OECD DAC", "source")
    assert sorted(key["fields"][0] for key in resource["schema"]["foreignKeys"]) == [
        "provenance",
        "recipient",
        "stat_var",
    ]
    assert _field_titles(descriptor) == {
        "series": "Series",
        "stat_var": "Variable",
        "stat_var_label": "Variable name",
        "recipient": "Recipient",
        "recipient_label": "Recipient name",
        "time_period": "Period",
        "value": "Value",
        "unit": "Unit",
        "measurementMethod": "Measurement method",
        "provenance": "Source dataset",
        "provenance_label": "Source dataset name",
        "status": "Status",
    }
    assert descriptor["dfo"]["component"] == {
        "component_id": created.component_id,
        "revision": 1,
        "frame_ref": _frame_ref_body(_FRAME_REF),
        # The stored select lists each dimension's values in one order.
        "select": {
            "stat_var": _STAT_VAR,
            "recipient": ["country/ETH", "country/GHA"],
            "provenance": ["src_imf", "src_oecd_dac"],
        },
        "window": _INTENTS["table"]["window"],
    }
    assert _FRAME_REF.spec_id in readme and _FRAME_REF.content_version in readme


_MEMBERS = tuple(f"country/C{number:02d}" for number in range(45))


@pytest.mark.parametrize(
    "second_method",
    [
        pytest.param(frozenset(), id="one-method"),
        pytest.param(frozenset(_MEMBERS[-3:]), id="shown-members-under-a-second-method"),
        pytest.param(frozenset(_MEMBERS[:5]), id="cut-members-under-a-second-method"),
    ],
)
def test_a_cut_bar_chart_bundles_every_member_of_its_frame_beside_the_shown_rows(
    second_method, tmp_path, frame_store, revision_store, release_registry
):
    """A bar chart listing 24 of the 45 recipients its frame holds in 2024 bundles the 24 rows
    it shows and a second file of all 45, leaving out the frame's 2023 rows and another
    variable's, which differ from the card in a dimension its select binds. A recipient served
    under a second measurement method, shown or cut, is one of the 45, since the select
    leaves the method free."""
    rows = [
        _row(recipient=recipient, period=period, value=float(number))
        | {"measurementMethod": "dcid:SecondMethod" if recipient in second_method else None}
        for number, recipient in enumerate(_MEMBERS)
        for period in ("2023", "2024")
    ]
    rows.append(_row(recipient=_MEMBERS[0], period="2024", value=1.0, stat_var="dcid:Other"))
    frame_store.put(
        resolved_frame=build_resolved_frame(
            frame_ref=_FRAME_REF, role_keys=("recipient",), rows=rows
        )
    )
    created = create_component(
        intent={
            "type": "bar_chart",
            "frame_ref": _frame_ref_body(_FRAME_REF),
            "title": "Largest recipients",
            "select": {"stat_var": _STAT_VAR, "recipient": list(_MEMBERS[-24:])},
            "window": {"start": "2024", "end": "2024"},
        },
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    files = _unzip(
        _export(created, frame_store=frame_store, revision_store=revision_store, bundle=True).data
    )
    descriptor = _validated(tmp_path, files)
    shown = _csv_rows(files["data/largest-recipients.csv"])
    every = _csv_rows(files["data/largest-recipients-all-members.csv"])
    bare = _csv_rows(_export(created, frame_store=frame_store, revision_store=revision_store).data)

    assert len(shown) == 24
    assert len(every) == 45
    assert bare == shown
    assert {row["recipient"] for row in every} == set(_MEMBERS)
    assert {(row["stat_var"], row["time_period"]) for row in every} == {(_STAT_VAR, "2024")}
    assert {row["recipient"]: row["series"] for row in every if row["series"]} == {
        row["recipient"]: row["series"] for row in shown
    }
    descriptions = {
        resource["path"]: resource["description"]
        for resource in descriptor["resources"]
        if "description" in resource
    }
    assert (
        "The card shows 24 of 45; data/largest-recipients-all-members.csv holds all 45."
        in (descriptions["data/largest-recipients.csv"])
    )
    assert "all 45 recipient values" in descriptions["data/largest-recipients-all-members.csv"]
    assert "The card shows 24 of 45" in files["README.md"].decode("utf-8")
    series_docs = {
        resource["path"]: field["description"]
        for resource in descriptor["resources"]
        if "schema" in resource
        for field in resource["schema"]["fields"]
        if field["name"] == "series"
    }
    assert series_docs == {
        "data/largest-recipients.csv": "The card's own label for the row's series.",
        "data/largest-recipients-all-members.csv": (
            "The card's own label for the row's series, empty on a row the card does not show."
        ),
    }


_TOTALS = "marks which rows are totals."
_PLACE_TYPE = "gives each row's place type."


def test_a_card_leaving_stat_var_unbound_keeps_the_all_members_file_to_its_measures(
    frame_store, revision_store, release_registry
):
    """A bar chart listing 2 of 12 recipients with `stat_var` unbound shows the one StatVar
    those recipients hold. The all-members file holds that StatVar for all 12 and leaves out
    a second StatVar the frame holds only for a 13th recipient the card does not list."""
    members = tuple(f"country/C{number:02d}" for number in range(12))
    rows = [
        *(
            _row(recipient=member, period="2024", value=float(n))
            for n, member in enumerate(members)
        ),
        _row(recipient="country/D00", period="2024", value=5.0, stat_var="dcid:Other"),
    ]
    frame_store.put(
        resolved_frame=build_resolved_frame(
            frame_ref=_FRAME_REF, role_keys=("recipient",), rows=rows
        )
    )
    created = create_component(
        intent={
            "type": "bar_chart",
            "frame_ref": _frame_ref_body(_FRAME_REF),
            "title": "Largest members",
            "select": {"recipient": list(members[:2])},
            "window": {"start": "2024", "end": "2024"},
        },
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    files = _unzip(
        _export(created, frame_store=frame_store, revision_store=revision_store, bundle=True).data
    )
    every = _csv_rows(files["data/largest-members-all-members.csv"])

    assert {row["stat_var"] for row in every} == {_STAT_VAR}
    assert {row["recipient"] for row in every} == set(members)
    assert "The card shows 2 of 12" in files["README.md"].decode("utf-8")


@pytest.mark.parametrize(
    ("role", "cell_column", "member_cell", "aggregate", "aggregate_cell", "counted", "note"),
    [
        pytest.param(
            "financingRecipient",
            "financingRecipient_party_kind",
            "party",
            "dac/AfricaTotal",
            "total",
            13,
            _TOTALS,
            id="party-total",
        ),
        # An aggregate with no row at the shown period holds no row of either file, so no
        # kept row is a total.
        pytest.param(
            "financingRecipient",
            "financingRecipient_party_kind",
            "party",
            "dac/AfricaTotal@2023",
            "total",
            12,
            None,
            id="party-total-at-another-period",
        ),
        # A kind column whose cells name no kind marks no total.
        pytest.param(
            "financingRecipient",
            "financingRecipient_party_kind",
            UNTYPED,
            "dac/Unkinded",
            UNTYPED,
            13,
            None,
            id="no-member-with-a-kind",
        ),
        pytest.param(
            "observationAbout",
            "observationAbout_type",
            "Country",
            "wb/LowIncome",
            "ProvisionalNode",
            13,
            _PLACE_TYPE,
            id="place-aggregate",
        ),
        # Places sharing one type need no column to tell them apart.
        pytest.param(
            "observationAbout",
            "observationAbout_type",
            "Country",
            "country/D00",
            "Country",
            13,
            None,
            id="place-countries",
        ),
        # Countries typed apart still share the Country level, so no type tells them apart.
        pytest.param(
            "observationAbout",
            "observationAbout_type",
            "Country",
            "country/D00",
            "Country,Place",
            13,
            None,
            id="place-countries-typed-apart",
        ),
        pytest.param(
            "financingRecipient",
            "financingRecipient_type",
            "Country",
            "dac/AfricaTotal",
            "Place",
            13,
            None,
            id="party-type-column-alone",
        ),
    ],
)
def test_a_cut_card_counts_every_member_with_a_value_at_its_periods(
    role,
    cell_column,
    member_cell,
    aggregate,
    aggregate_cell,
    counted,
    note,
    tmp_path,
    frame_store,
    revision_store,
    release_registry,
):
    """A card showing 8 of a frame's 12 members beside an aggregate larger than any of them
    counts every member with a value at the shown period, the aggregate included, and the
    all-members file's description names a party kind column where a kept row holds
    `total`, and a place type column where the kept rows' places sit at more than one
    level. An aggregate `@`-suffixed with a period holds its one row there, outside the
    card's window."""
    members = tuple(f"country/C{number:02d}" for number in range(12))
    aggregate, _, aggregate_period = aggregate.partition("@")
    rows = [
        {
            "stat_var": _STAT_VAR,
            role: member,
            cell_column: cell,
            "time_period": period,
            "value": value,
            "unit": None,
            "measurementMethod": None,
            "provenance": "src_oecd_dac",
        }
        for member, cell, value, period in (
            *(
                (member, member_cell, float(number), "2024")
                for number, member in enumerate(members)
            ),
            (aggregate, aggregate_cell, 1000.0, aggregate_period or "2024"),
        )
    ]
    frame_store.put(
        resolved_frame=build_resolved_frame(
            frame_ref=_FRAME_REF, role_keys=(role, cell_column), rows=rows
        )
    )
    created = create_component(
        intent={
            "type": "bar_chart",
            "frame_ref": _frame_ref_body(_FRAME_REF),
            "title": "Largest members",
            "select": {"stat_var": _STAT_VAR, role: list(members[-8:])},
            "window": {"start": "2024", "end": "2024"},
        },
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    files = _unzip(
        _export(created, frame_store=frame_store, revision_store=revision_store, bundle=True).data
    )
    every = _csv_rows(files["data/largest-members-all-members.csv"])
    (description,) = (
        resource["description"]
        for resource in _validated(tmp_path, files)["resources"]
        if resource["path"] == "data/largest-members-all-members.csv"
    )

    assert len({row[role] for row in every}) == counted
    assert set(members) <= {row[role] for row in every}
    assert f"The card shows 8 of {counted}" in files["README.md"].decode("utf-8")
    if note is None:
        assert f"`{cell_column}`" not in description
    else:
        assert f"The `{cell_column}` column {note}" in description
    assert f"all {counted} {role} values with a value at those periods" in description


@pytest.mark.parametrize("member", ["bar_chart", "table", "stat_card"])
def test_a_card_showing_every_member_it_varies_on_bundles_one_data_file(
    member, frame_store, revision_store, release_registry
):
    """The bar chart lists both recipients its source holds, the table varies on two
    dimensions and the stat card on none, so none names a member the card leaves out."""
    created = _create(
        member=member,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    files = _unzip(
        _export(created, frame_store=frame_store, revision_store=revision_store, bundle=True).data
    )

    assert [name for name in files if name.startswith("data/") and name != "data/codes.csv"] == [
        f"data/{card_slug(created.resolved_payload['component']['title']['text'])}.csv"
    ]


def test_a_card_over_a_thin_root_frame_exports_the_licence_the_live_fill_reads(
    frame_store, revision_store, release_registry
):
    """The stored citation has null licence fields. The frame store fills them from the graph
    on load, so the bundle's descriptor carries a `licenses` entry the stored citation lacks."""
    snapshots, artifacts, frame_ref, thin = thin_spec_fixture()
    graph = FakeGraphReader(
        arcs={
            "src_oecd_dac": {
                "typeOf": ("Provenance",),
                "name": ("OECD Creditor Reporting System",),
                "license": ("https://example.org/terms",),
            }
        }
    )
    resolved = build_store(snapshots=snapshots, artifacts=artifacts, graph=graph).load(
        frame_ref=frame_ref
    )
    frame_store.put(resolved_frame=resolved)
    intent = {
        **_INTENTS["line_chart"],
        "select": {
            "stat_var": _STAT_VAR,
            "recipient": ["country/ETH"],
            "provenance": "src_oecd_dac",
        },
        "frame_ref": _frame_ref_body(frame_ref),
    }
    created = create_component(
        intent=intent,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    exported = _export(created, frame_store=frame_store, revision_store=revision_store, bundle=True)

    descriptor = json.loads(_unzip(exported.data)["datapackage.json"])
    assert thin["sources"][0]["license_url"] is None
    assert descriptor["resources"][0]["licenses"] == [
        {"path": "https://example.org/terms", "title": "CC BY 4.0"}
    ]


@pytest.mark.parametrize("format", ["csv", "xlsx", "parquet"])
@pytest.mark.parametrize("bundle", [True, False])
def test_two_exports_of_one_revision_are_byte_identical_under_one_name(
    format, bundle, frame_store, revision_store, release_registry
):
    created = _create(
        member="line_chart",
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    first, second = (
        _export(
            created,
            frame_store=frame_store,
            revision_store=revision_store,
            format=format,
            bundle=bundle,
        )
        for _ in range(2)
    )

    assert first == second


def test_a_revision_read_without_its_creation_time_refuses(
    frame_store, revision_store, release_registry
):
    created = _create(
        member="line_chart",
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    records = revision_store._revisions[created.component_id]
    records[-1] = dataclasses.replace(records[-1], created_at=None)

    with pytest.raises(RuntimeError) as raised:
        _export(created, frame_store=frame_store, revision_store=revision_store, bundle=True)
    assert created.component_id not in str(raised.value)


def test_an_ops_frame_exports(frame_store, revision_store, release_registry):
    created = _create(
        member="line_chart",
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
        frame_ref=_OPS_FRAME_REF,
    )

    exported = _export(created, frame_store=frame_store, revision_store=revision_store, bundle=True)
    files = _unzip(exported.data)
    descriptor = json.loads(files["datapackage.json"])
    data_path = descriptor["resources"][0]["path"]

    assert len(_csv_rows(files[data_path])) == 5
    assert descriptor["dfo"]["component"]["frame_ref"] == _frame_ref_body(_OPS_FRAME_REF)


def test_a_frame_value_that_differs_from_the_card_refuses(
    frame_store, revision_store, release_registry
):
    created = _create(
        member="line_chart",
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    drifted = _frame()
    columns = drifted.frame["columns"]
    rows = [
        [*row[: columns.index("value")], -1.0, *row[columns.index("value") + 1 :]]
        if row[columns.index("recipient")] == "country/ETH"
        and row[columns.index("time_period")] == "2020"
        and row[columns.index("stat_var")] == _STAT_VAR
        else list(row)
        for row in drifted.frame["rows"]
    ]
    frame_store.put(
        resolved_frame=dataclasses.replace(drifted, frame={**drifted.frame, "rows": rows})
    )

    with pytest.raises(ComponentExportMismatch):
        _export(created, frame_store=frame_store, revision_store=revision_store)


def test_a_frame_missing_a_shown_row_refuses(frame_store, revision_store, release_registry):
    created = _create(
        member="stat_card",
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    frame = _frame()
    columns = frame.frame["columns"]
    kept = [
        row
        for row in frame.frame["rows"]
        if not (
            row[columns.index("recipient")] == "country/KEN"
            and row[columns.index("time_period")] == "2019"
        )
    ]
    frame_store.put(resolved_frame=dataclasses.replace(frame, frame={**frame.frame, "rows": kept}))

    with pytest.raises(ComponentExportMismatch) as refused:
        _export(created, frame_store=frame_store, revision_store=revision_store)
    assert refused.value.component_id == created.component_id
    assert created.component_id not in str(refused.value)


_CONSTANT_USD = {"currency": "USD", "prices": "constant", "base_year": 2024}
_PERSON = {"stat_var": "dcid:Count_Person"}


@pytest.mark.parametrize(
    ("unit", "stored_key", "drawn_key"),
    [
        pytest.param(
            {**_CONSTANT_USD, "deflation_basis": "donor"},
            "USD/constant/2024",
            "USD/constant/2024/donor",
            id="converted",
        ),
        pytest.param(
            {"numerator": {**_CONSTANT_USD, "deflation_basis": "donor"}, "denominator": _PERSON},
            '{"denominator":{"stat_var":"dcid:Count_Person"},'
            '"numerator":{"base_year":2024,"currency":"USD","prices":"constant"}}',
            '{"denominator":{"stat_var":"dcid:Count_Person"},'
            '"numerator":{"base_year":2024,"currency":"USD","deflation_basis":"donor",'
            '"prices":"constant"}}',
            id="composed",
        ),
    ],
)
def test_coordinates_stored_without_a_deflation_basis_match_a_re_minted_frame(
    unit, stored_key, drawn_key, frame_store, revision_store, release_registry
):
    frame = Frame.build(
        role_keys=("recipient",),
        rows=[
            {**_row(recipient=recipient, period=str(year), value=float(year)), "unit": unit}
            for recipient in ("country/ETH", "country/KEN")
            for year in (2020, 2021, 2022)
        ],
    )
    document = json.loads(canonical_frame_bytes(frame))
    frame_store.put(
        resolved_frame=ResolvedFrame(
            frame_ref=_FRAME_REF,
            frame=document,
            structural_view=compute_structural_view(frame=document, continuation=None),
            manifest={"schema_version": 1},
            labels={},
            retrieved_on=FIXTURE_RETRIEVED_ON,
        )
    )
    created = create_component(
        intent={**_INTENTS["line_chart"], "frame_ref": _frame_ref_body(_FRAME_REF)},
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    records = revision_store._revisions[created.component_id]
    stored = [
        {**entry, "coordinates": {**entry["coordinates"], "unit": stored_key}}
        for entry in records[-1].series_coordinates
    ]
    assert {entry["coordinates"]["unit"] for entry in records[-1].series_coordinates} == {drawn_key}
    records[-1] = dataclasses.replace(records[-1], series_coordinates=stored)

    rows = _csv_rows(_export(created, frame_store=frame_store, revision_store=revision_store).data)

    assert [(row["series"], row["time_period"]) for row in rows] == _shown(
        created.resolved_payload["component"]
    )


def test_a_note_holds_no_data(frame_store, revision_store, release_registry):
    created = create_component(
        intent={"type": "note_narration", "text": "Disbursements rose."},
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    with pytest.raises(ComponentHoldsNoData):
        _export(created, frame_store=frame_store, revision_store=revision_store)


_OVERLAP = "A figure here adds up World and Kenya."


@pytest.mark.parametrize(
    ("members", "stated"),
    [
        (
            {
                "provenance": {
                    "warnings": [
                        {"kind": "comparability_break", "detail": _OVERLAP},
                        {"kind": "provisional", "detail": "The catalogue is old."},
                    ]
                }
            },
            [_OVERLAP],
        ),
        (
            {"description": {"caveats": [{"kind": "places_or_donors_overlap", "text": _OVERLAP}]}},
            [_OVERLAP],
        ),
        ({"provenance": {}}, []),
        ({}, []),
    ],
    ids=["warnings", "caveats", "stored-without-warnings", "stored-with-neither"],
)
def test_a_bundle_states_the_warnings_of_its_card(
    frame_store, revision_store, release_registry, members, stated
):
    created = _create(
        member="line_chart",
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    records = revision_store._revisions[created.component_id]
    payload = {
        name: held
        for name, held in records[-1].resolved_payload.items()
        if name not in ("provenance", "description")
    }
    records[-1] = dataclasses.replace(records[-1], resolved_payload={**payload, **members})

    exported = _export(created, frame_store=frame_store, revision_store=revision_store, bundle=True)
    readme = _unzip(exported.data)["README.md"].decode("utf-8")

    _, _, section = readme.partition("## Before you use the figures\n\n")
    lines = section.split("\n\n")[0].splitlines()
    assert lines == [f"- {text}" for text in stated]


def test_a_revision_stored_without_series_coordinates_holds_no_data(
    frame_store, revision_store, release_registry
):
    created = _create(
        member="line_chart",
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    records = revision_store._revisions[created.component_id]
    records[-1] = dataclasses.replace(records[-1], series_coordinates=None)

    with pytest.raises(ComponentHoldsNoData):
        _export(created, frame_store=frame_store, revision_store=revision_store)


def test_a_missing_revision_refuses(frame_store, revision_store, release_registry):
    created = _create(
        member="line_chart",
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    with pytest.raises(RevisionNotFound):
        export_component_data(
            component_id=created.component_id,
            revision=2,
            format="csv",
            bundle=False,
            revision_store=revision_store,
            frame_store=frame_store,
            site_url=_SITE_URL,
        )


def _strip_table_series_ids(revision_store, created, *, positions) -> None:
    """Remove `series_id` from the stored table rows at `positions`, as a revision stored before
    rows carried it holds them."""
    records = revision_store._revisions[created.component_id]
    payload = records[-1].resolved_payload
    rows = [dict(row) for row in payload["component"]["rows"]]
    for position in positions(rows):
        del rows[position]["series_id"]
    stored = {**payload, "component": {**payload["component"], "rows": rows}}
    records[-1] = dataclasses.replace(records[-1], resolved_payload=stored)


@pytest.mark.parametrize(
    ("positions", "refusal"),
    [
        pytest.param(
            lambda rows: range(len(rows)), ComponentPredatesRowIdentities, id="no-row-has-one"
        ),
        pytest.param(lambda rows: range(1), ComponentExportMismatch, id="one-row-lacks-one"),
    ],
)
def test_a_table_revision_without_row_series_ids_refuses(
    positions, refusal, frame_store, revision_store, release_registry
):
    """A table stored before its rows carried `series_id` holds no traceable rows, and one with
    only some rows carrying it disagrees with itself."""
    created = _create(
        member="table",
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    _strip_table_series_ids(revision_store, created, positions=positions)

    with pytest.raises(refusal):
        _export(created, frame_store=frame_store, revision_store=revision_store)


@pytest.mark.parametrize("format", ["csv", "xlsx", "parquet"])
def test_generated_columns_take_a_free_name_beside_frame_columns_holding_theirs(
    format, frame_store, revision_store, release_registry
):
    """Roles named `series` and `stat_var_label` keep their names and meanings, and the
    generated series and label columns move to the first free suffix and keep theirs."""
    rows = [
        {
            "stat_var": _STAT_VAR,
            "series": "country/KEN",
            "stat_var_label": "sector/health",
            "time_period": str(year),
            "value": float(year),
            "unit": None,
            "measurementMethod": None,
            "provenance": "src_oecd_dac",
        }
        for year in (2019, 2022)
    ]
    frame_store.put(
        resolved_frame=build_resolved_frame(
            frame_ref=_FRAME_REF, role_keys=("series", "stat_var_label"), rows=rows
        )
    )
    created = create_component(
        intent={
            "type": "stat_card",
            "frame_ref": _frame_ref_body(_FRAME_REF),
            "select": {
                "stat_var": _STAT_VAR,
                "series": "country/KEN",
                "stat_var_label": "sector/health",
                "provenance": "src_oecd_dac",
            },
            "change": {"basis": ["2019", "2022"], "derivation": "percent_change"},
        },
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    data = _export(
        created, frame_store=frame_store, revision_store=revision_store, format=format
    ).data
    if format == "csv":
        header = next(csv.reader(io.StringIO(data.decode("utf-8"))))
    elif format == "xlsx":
        header = [cell.value for cell in openpyxl.load_workbook(io.BytesIO(data)).active[1]]
    else:
        header = pq.read_table(io.BytesIO(data)).column_names

    assert header == [
        "series_2",
        "stat_var",
        "stat_var_label_2",
        "series",
        "series_label",
        "stat_var_label",
        "stat_var_label_label",
        "time_period",
        "value",
        "unit",
        "measurementMethod",
        "provenance",
        "provenance_label",
        "status",
    ]
    bundled = _unzip(
        _export(
            created,
            frame_store=frame_store,
            revision_store=revision_store,
            format=format,
            bundle=True,
        ).data
    )
    titles = _field_titles(json.loads(bundled["datapackage.json"]))
    assert {name: titles[name] for name in header[:7]} == {
        "series_2": "Series",
        "stat_var": "Variable",
        "stat_var_label_2": "Variable name",
        "series": "Entity",
        "series_label": "Entity name",
        "stat_var_label": "Entity",
        "stat_var_label_label": "Entity name",
    }


def test_a_role_a_spreadsheet_escapes_keeps_its_label_column_title(
    tmp_path, frame_store, revision_store, release_registry
):
    """Roles named `-donor` and `-donor_label` are written as `'-donor` and `'-donor_label`. The
    generated column naming `-donor` takes the free name `-donor_label_2`, written as
    `'-donor_label_2`, and the bundle still titles it as that role's name column."""
    rows = [
        {
            "stat_var": _STAT_VAR,
            "-donor": "country/KEN",
            "-donor_label": "country/TGO",
            "time_period": str(year),
            "value": float(year),
            "unit": None,
            "measurementMethod": None,
            "provenance": "src_oecd_dac",
        }
        for year in (2019, 2022)
    ]
    frame_store.put(
        resolved_frame=build_resolved_frame(
            frame_ref=_FRAME_REF, role_keys=("-donor", "-donor_label"), rows=rows
        )
    )
    created = create_component(
        intent={
            "type": "stat_card",
            "frame_ref": _frame_ref_body(_FRAME_REF),
            "select": {
                "stat_var": _STAT_VAR,
                "-donor": "country/KEN",
                "-donor_label": "country/TGO",
                "provenance": "src_oecd_dac",
            },
            "change": {"basis": ["2019", "2022"], "derivation": "percent_change"},
        },
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    bundled = _unzip(
        _export(created, frame_store=frame_store, revision_store=revision_store, bundle=True).data
    )
    titles = _field_titles(_validated(tmp_path, bundled))
    assert {name: titles[name] for name in ("'-donor", "'-donor_label_2")} == {
        "'-donor": "Entity",
        "'-donor_label_2": "Entity name",
    }


_TARGET_FRAME_REF = FrameRef(spec_id=_FRAME_REF.spec_id, content_version="cv_" + "b" * 32)
_MOVED_BY = 1000.0


def _moved_frame() -> ResolvedFrame:
    """`_frame` under `_TARGET_FRAME_REF`, every value `_MOVED_BY` higher."""
    base = _frame(_TARGET_FRAME_REF)
    value = base.frame["columns"].index("value")
    rows = [[*row[:value], row[value] + _MOVED_BY, *row[value + 1 :]] for row in base.frame["rows"]]
    return dataclasses.replace(base, frame={**base.frame, "rows": rows})


@pytest.mark.parametrize("member", ["line_chart", "bar_chart", "table", "stat_card"])
def test_export_on_a_target_frame_holds_that_frame_s_rows_for_the_rendered_card(
    member, frame_store, revision_store, release_registry
):
    created = _create(
        member=member,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    frame_store.put(resolved_frame=_moved_frame())
    stored = _csv_rows(
        _export(created, frame_store=frame_store, revision_store=revision_store).data
    )

    exported = export_component_data(
        component_id=created.component_id,
        revision=created.revision,
        format="csv",
        bundle=False,
        revision_store=revision_store,
        frame_store=frame_store,
        site_url=_SITE_URL,
        target_frame=_TARGET_FRAME_REF,
        release_registry=release_registry,
    )
    rows = _csv_rows(exported.data)

    assert [(row["series"], row["time_period"]) for row in rows] == _shown(
        created.resolved_payload["component"]
    )
    assert [float(row["value"]) for row in rows] == [
        float(row["value"]) + _MOVED_BY for row in stored
    ]
    assert len(revision_store._revisions[created.component_id]) == 1
    assert (_TARGET_FRAME_REF, created.component_id) not in frame_store.pins
    _assert_shown_rows_are_the_exported_rows(
        created,
        frame_store=frame_store,
        revision_store=revision_store,
        target_frame=_TARGET_FRAME_REF,
        release_registry=release_registry,
    )


def _assert_shown_rows_are_the_exported_rows(created, *, frame_store, revision_store, **target):
    """`component_shown_rows` gives the frame rows the parquet export writes, in its order:
    every frame column the export copies, and each period as the frame states it."""
    common = {
        "component_id": created.component_id,
        "revision": created.revision,
        "revision_store": revision_store,
        "frame_store": frame_store,
        **target,
    }
    shown = component_shown_rows(**common)
    exported = pq.read_table(
        io.BytesIO(
            export_component_data(**common, format="parquet", bundle=False, site_url=_SITE_URL).data
        )
    ).to_pylist()
    copied = [column for column in shown.columns if column not in {"time_period", "unit"}]
    assert [
        {column: row[shown.columns.index(column)] for column in copied} for row in shown.rows
    ] == [{column: row[column] for column in copied} for row in exported]
    period = shown.columns.index("time_period")
    assert [row[period] for row in shown.rows] == [str(row["time_period"]) for row in exported]


_SECTOR = "stat_var_crsPurpose"
_SECTOR_CODES = {
    "Malaria control": "dcid:CRSPurposeCode12262",
    "Basic health care": "dcid:CRSPurposeCode122",
}


def _sector_frame(frame_ref: FrameRef, *, cells: Mapping[str, str]) -> ResolvedFrame:
    """`_frame`'s malaria rows once per sector, each sector's `stat_var_crsPurpose` cell as
    `cells` maps its label, with basic health care's values 500 higher."""
    base = _frame(frame_ref)
    columns = base.frame["columns"]
    rows = [
        {column: cell for column, cell in zip(columns, row, strict=True) if column != "status"}
        for row in base.frame["rows"]
    ]
    return build_resolved_frame(
        frame_ref=frame_ref,
        role_keys=("recipient", _SECTOR),
        rows=[
            {
                **row,
                _SECTOR: cells[label],
                "value": row["value"] + (label == "Basic health care") * 500,
            }
            for label in _SECTOR_CODES
            for row in rows
        ],
        labels=base.labels,
        manifest=base.manifest,
    )


def test_export_on_a_target_frame_of_sector_dcids_traces_a_card_selecting_a_sector_label(
    frame_store, revision_store, release_registry
):
    """A card written on a frame whose `stat_var_crsPurpose` cells held labels exports on a
    frame holding the codes' dcids, each shown point traced to the dcid row its label names
    (`ResolvedFrame.codes_by_label`)."""
    stored = _sector_frame(_FRAME_REF, cells={label: label for label in _SECTOR_CODES})
    frame_store.put(resolved_frame=stored)
    frame_store.put(
        resolved_frame=dataclasses.replace(
            _sector_frame(_TARGET_FRAME_REF, cells=_SECTOR_CODES),
            codes_by_label={_SECTOR: _SECTOR_CODES},
        )
    )
    created = create_component(
        intent={
            **_INTENTS["line_chart"],
            "select": {**_INTENTS["line_chart"]["select"], _SECTOR: "Malaria control"},
            "frame_ref": _frame_ref_body(_FRAME_REF),
        },
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    stored_rows = _csv_rows(
        _export(created, frame_store=frame_store, revision_store=revision_store).data
    )

    exported = export_component_data(
        component_id=created.component_id,
        revision=created.revision,
        format="csv",
        bundle=False,
        revision_store=revision_store,
        frame_store=frame_store,
        site_url=_SITE_URL,
        target_frame=_TARGET_FRAME_REF,
        release_registry=release_registry,
    )
    rows = _csv_rows(exported.data)

    assert {row[_SECTOR] for row in stored_rows} == {"Malaria control"}
    assert {row[_SECTOR] for row in rows} == {_SECTOR_CODES["Malaria control"]}
    assert [(row["time_period"], row["value"]) for row in rows] == [
        (row["time_period"], row["value"]) for row in stored_rows
    ]


def test_a_bundle_of_a_card_that_no_route_serves_names_no_address(
    tmp_path, frame_store, revision_store, release_registry
):
    created = _create(
        member="table",
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    exported = _export(
        created, frame_store=frame_store, revision_store=revision_store, bundle=True, linked=False
    )
    files = _unzip(exported.data)
    descriptor = _validated(tmp_path, files)

    assert "/v2/components/" not in "".join(text.decode("utf-8") for text in files.values())
    assert "id" not in descriptor and "version" not in descriptor["dfo"]["links"]
    assert "url" not in yaml.safe_load(files["CITATION.cff"])
    assert "None" not in files["README.md"].decode("utf-8")


def test_a_bundle_on_a_target_frame_is_dated_by_that_frame_and_links_the_saved_export(
    tmp_path, frame_store, revision_store, release_registry
):
    """The revision was created on 2026-10-05 and the target frame retrieved on 2026-10-06."""
    created = _create(
        member="table",
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    frame_store.put(
        resolved_frame=dataclasses.replace(_moved_frame(), retrieved_on=date(2026, 10, 6))
    )

    exported = export_component_data(
        component_id=created.component_id,
        revision=created.revision,
        format="csv",
        bundle=True,
        revision_store=revision_store,
        frame_store=frame_store,
        site_url=_SITE_URL,
        target_frame=_TARGET_FRAME_REF,
        release_registry=release_registry,
    )
    files = _unzip(exported.data)
    descriptor = _validated(tmp_path, files)

    saved = f"{_SITE_URL}/v2/components/{created.component_id}?revision=1&format=csv"
    assert exported.file_name == "dfo_malaria-grant-disbursements_2026-10-06_csv_r1.zip"
    assert descriptor["dfo"]["prepared_at"] == "2026-10-06T00:00:00Z"
    assert descriptor["dfo"]["component"]["frame_ref"] == _frame_ref_body(_TARGET_FRAME_REF)
    assert "reproducing_call" not in descriptor["dfo"]
    assert descriptor["dfo"]["links"]["version"] == saved
    assert "/render/data" not in files["README.md"].decode("utf-8")


_USD_PER_PERSON = {"numerator": "USDollar", "denominator": {"stat_var": "dcid:Count_Person"}}


_USD_PER_PERSON_TEXT = '{"denominator":{"stat_var":"dcid:Count_Person"},"numerator":"USDollar"}'


def _put_composed_unit_frame(frame_store, *, labels: Mapping[str, str]) -> None:
    frame = Frame.build(
        role_keys=("recipient",),
        rows=[
            {
                **_row(recipient="country/KEN", period=str(year), value=float(year)),
                "unit": _USD_PER_PERSON,
            }
            for year in (2019, 2022)
        ],
    )
    # The stored frame1 document holds a composed unit as a JSON object.
    document = json.loads(canonical_frame_bytes(frame))
    frame_store.put(
        resolved_frame=ResolvedFrame(
            frame_ref=_OPS_FRAME_REF,
            frame=document,
            structural_view=compute_structural_view(frame=document, continuation=None),
            manifest={"schema_version": 1},
            labels=labels,
            retrieved_on=FIXTURE_RETRIEVED_ON,
        )
    )


def test_a_table_export_words_a_composed_unit_in_series_and_keeps_its_json_in_unit(
    frame_store, revision_store, release_registry
):
    _put_composed_unit_frame(
        frame_store, labels={"USDollar": "US Dollar", "dcid:Count_Person": "Total population"}
    )
    created = create_component(
        intent={
            "type": "table",
            "frame_ref": _frame_ref_body(_OPS_FRAME_REF),
            "select": {"recipient": "country/KEN", "unit": _USD_PER_PERSON_TEXT},
        },
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    rows = _csv_rows(_export(created, frame_store=frame_store, revision_store=revision_store).data)

    assert [row["series"] for row in rows] == ["country/KEN / US Dollar per Total population"] * 2
    assert [row["unit"] for row in rows] == [_USD_PER_PERSON_TEXT] * 2


@pytest.mark.parametrize("format", ["csv", "xlsx", "parquet"])
def test_a_composed_unit_exports_as_its_canonical_json(
    format, frame_store, revision_store, release_registry
):
    _put_composed_unit_frame(frame_store, labels={})
    created = create_component(
        intent={
            "type": "stat_card",
            "frame_ref": _frame_ref_body(_OPS_FRAME_REF),
            "select": {"stat_var": _STAT_VAR, "recipient": "country/KEN"},
            "change": {"basis": ["2019", "2022"], "derivation": "percent_change"},
        },
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    data = _export(
        created, frame_store=frame_store, revision_store=revision_store, format=format
    ).data
    if format == "csv":
        units = [row["unit"] for row in _csv_rows(data)]
    elif format == "xlsx":
        sheet = openpyxl.load_workbook(io.BytesIO(data)).active
        column = [cell.value for cell in sheet[1]].index("unit")
        units = [row[column] for row in sheet.iter_rows(min_row=2, values_only=True)]
    else:
        units = pq.read_table(io.BytesIO(data)).column("unit").to_pylist()

    assert units == [_USD_PER_PERSON_TEXT] * 2


def _put_continued_frame(frame_store) -> None:
    """ETH reported for 2019-2021 under a null method and continued by its source's estimates
    for 2022-2023 (`trace.continuations`), beside GHA reported under `Reported`."""
    rows = [
        {
            **_row(recipient="country/ETH", period=str(year), value=float(year)),
            "measurementMethod": "Estimated" if year >= 2022 else None,
        }
        for year in range(2019, 2024)
    ]
    rows += [
        {
            **_row(recipient="country/GHA", period=str(year), value=float(year) + 0.5),
            "measurementMethod": "Reported",
        }
        for year in range(2019, 2024)
    ]
    frame_store.put(
        resolved_frame=build_resolved_frame(
            frame_ref=_FRAME_REF,
            role_keys=("recipient",),
            rows=rows,
            labels={"country/ETH": "Ethiopia", "country/GHA": "Ghana"},
            manifest={
                "schema_version": 1,
                "trace": {
                    "continuations": [
                        {
                            "axis": "measurementMethod",
                            "method": "Estimated",
                            "periods": ["2022", "2023"],
                        }
                    ]
                },
            },
        )
    )


@pytest.mark.parametrize("member", ["line_chart", "table"])
@pytest.mark.parametrize(
    ("bound", "periods"),
    [
        pytest.param({}, ["2019", "2020", "2021", "2022", "2023"], id="continued"),
        pytest.param({"measurementMethod": "Estimated"}, ["2022", "2023"], id="estimates"),
    ],
)
def test_a_continued_series_exports_each_row_the_card_shows(
    member, bound, periods, frame_store, revision_store, release_registry
):
    """A series continued by its source's estimates exports its estimated rows, whether the
    card draws them with the series or alone. Issue: the Zambia chart that drew only
    2025-2026."""
    _put_continued_frame(frame_store)
    created = create_component(
        intent={
            "type": member,
            "frame_ref": _frame_ref_body(_FRAME_REF),
            "select": {"recipient": "country/ETH", **bound},
        },
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    rows = _csv_rows(_export(created, frame_store=frame_store, revision_store=revision_store).data)

    assert [row["time_period"] for row in rows] == periods
    assert [(row["series"], row["time_period"]) for row in rows] == _shown(
        created.resolved_payload["component"]
    )


def test_a_table_row_of_a_continued_series_names_its_own_method(
    frame_store, revision_store, release_registry
):
    """A table whose series differ on method labels each continuing row by its own method."""
    _put_continued_frame(frame_store)
    created = create_component(
        intent={
            "type": "table",
            "frame_ref": _frame_ref_body(_FRAME_REF),
            "select": {"stat_var": _STAT_VAR},
        },
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    table_rows = created.resolved_payload["component"]["rows"]
    assert [
        (row["dimensions"]["recipient"], row["period"], row["dimensions"]["measurementMethod"])
        for row in table_rows
    ] == [
        *(("Ethiopia", str(year), "Not specified") for year in range(2019, 2022)),
        *(("Ethiopia", str(year), "Estimated") for year in range(2022, 2024)),
        *(("Ghana", str(year), "Reported") for year in range(2019, 2024)),
    ]


def test_a_card_over_a_composite_frame_cites_its_tables_and_names_the_composite(
    frame_store, revision_store, release_registry
):
    """A composite's rows carry its own provenance, which its citation does not list: the
    citation names its component tables. The bundle cites those tables by their own label,
    names the composite by its label and measure noun in the codes table, the README,
    SOURCES.md and the datapackage description, so the two read apart, and states there what
    it reads and the destinations it keeps."""
    composite = DECLARED_COMPOSITES[DAC2A_BILATERAL]
    (table,) = {recipe.dataset for recipe in composite.components}
    rows = [
        _row(recipient=recipient, period=str(year), value=float(year), provenance=DAC2A_BILATERAL)
        for recipient in ("country/ETH", "country/KEN")
        for year in range(2019, 2024)
    ]
    resolved = build_resolved_frame(
        frame_ref=_FRAME_REF,
        role_keys=("recipient",),
        rows=rows,
        labels={"country/ETH": "Ethiopia", "country/KEN": "Kenya"},
        manifest={
            "schema_version": 1,
            "citation": {
                "text": "exemplar",
                "sources": [{"ref": table, "label": "OECD DAC2a", "license": "OECD terms"}],
            },
        },
    )
    frame_store.put(resolved_frame=resolved)
    intent = {
        **_INTENTS["line_chart"],
        "select": {
            "stat_var": _STAT_VAR,
            "recipient": ["country/ETH", "country/KEN"],
            "provenance": DAC2A_BILATERAL,
        },
        "frame_ref": _frame_ref_body(_FRAME_REF),
    }
    created = create_component(
        intent=intent,
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    files = _unzip(
        _export(created, frame_store=frame_store, revision_store=revision_store, bundle=True).data
    )

    descriptor = json.loads(files["datapackage.json"])
    assert [source["title"] for source in descriptor["sources"]] == ["OECD DAC2a"]
    codes = {row["code"]: row["label"] for row in _csv_rows(files["data/codes.csv"])}
    assert codes[DAC2A_BILATERAL] == "OECD DAC2a (bilateral flows)"
    cut = "counting bilateral flows to countries and regions, without core contributions"
    for text in (
        files["README.md"].decode("utf-8"),
        files["SOURCES.md"].decode("utf-8"),
        descriptor["description"],
    ):
        assert "OECD DAC2a (bilateral flows)" in text
        assert DAC2A_BILATERAL in text
        assert cut in text


def test_a_bundle_cites_the_component_table_its_card_draws(
    frame_store, revision_store, release_registry
):
    """A card drawing the bilateral variable of a composite over two tables cites the one that
    serves it, and so does its bundle."""
    tables = {CRS: "OECD CRS", "provenance/ONEImputedMultilateralSectors": "ONE Imputed"}
    frame = build_resolved_frame(
        frame_ref=_FRAME_REF,
        role_keys=("recipient",),
        rows=[
            _row(
                recipient=recipient,
                period=str(year),
                value=float(year),
                stat_var=stat_var,
                provenance=CRS_INCLUSIVE,
            )
            for stat_var in (_STAT_VAR, "dcid:Imputed")
            for recipient in ("country/ETH", "country/KEN")
            for year in range(2019, 2024)
        ],
        labels={"country/ETH": "Ethiopia", "country/KEN": "Kenya"},
        manifest={
            "schema_version": 1,
            "trace": {
                "components": [
                    {"provenance": table, "stat_vars": [stat_var]}
                    for table, stat_var in zip(tables, (_STAT_VAR, "dcid:Imputed"), strict=True)
                ]
            },
            "citation": {
                "text": "exemplar",
                "sources": [{"ref": ref, "label": name} for ref, name in tables.items()],
            },
        },
    )
    frame_store.put(resolved_frame=frame)
    created = create_component(
        intent={
            **_INTENTS["line_chart"],
            "select": {"stat_var": _STAT_VAR, "recipient": ["country/ETH", "country/KEN"]},
            "frame_ref": _frame_ref_body(_FRAME_REF),
        },
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )

    files = _unzip(
        _export(created, frame_store=frame_store, revision_store=revision_store, bundle=True).data
    )

    bundled = [one["title"] for one in json.loads(files["datapackage.json"])["sources"]]
    carded = [one["name"] for one in created.resolved_payload["provenance"]["sources"]]
    assert bundled == carded == ["OECD CRS"]


def _no_registry(created, revision_store, frame_store):
    return {"target_frame": _TARGET_FRAME_REF, "release_registry": None}


def _note(frame_store, revision_store, release_registry):
    return create_component(
        intent={"type": "note_narration", "text": "Disbursements rose."},
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )


def _without_coordinates(created, revision_store, frame_store):
    records = revision_store._revisions[created.component_id]
    records[-1] = dataclasses.replace(records[-1], series_coordinates=None)
    return {}


def _without_row_ids(created, revision_store, frame_store):
    _strip_table_series_ids(revision_store, created, positions=lambda rows: range(len(rows)))
    return {}


def _drifted_value(created, revision_store, frame_store):
    frame = _frame()
    value = frame.frame["columns"].index("value")
    rows = [[*row[:value], -1.0, *row[value + 1 :]] for row in frame.frame["rows"]]
    frame_store.put(resolved_frame=dataclasses.replace(frame, frame={**frame.frame, "rows": rows}))
    return {}


def _missing_revision(created, revision_store, frame_store):
    return {"revision": created.revision + 1}


@pytest.mark.parametrize(
    ("member", "spoil", "refusal"),
    [
        pytest.param("note", None, ComponentHoldsNoData, id="note"),
        pytest.param("line_chart", _without_coordinates, ComponentHoldsNoData, id="no-coordinates"),
        pytest.param("table", _without_row_ids, ComponentPredatesRowIdentities, id="no-row-ids"),
        pytest.param("line_chart", _drifted_value, ComponentExportMismatch, id="value-mismatch"),
        pytest.param("line_chart", _missing_revision, RevisionNotFound, id="missing-revision"),
        pytest.param("line_chart", _no_registry, TypeError, id="target-without-registry"),
    ],
)
def test_the_shown_rows_refuse_a_card_as_its_export_does(
    member, spoil, refusal, frame_store, revision_store, release_registry
):
    if member == "note":
        created = _note(frame_store, revision_store, release_registry)
        options = {}
    else:
        created = _create(
            member=member,
            frame_store=frame_store,
            revision_store=revision_store,
            release_registry=release_registry,
        )
        options = spoil(created, revision_store, frame_store)
    common = {
        "component_id": created.component_id,
        "revision": created.revision,
        "revision_store": revision_store,
        "frame_store": frame_store,
        **options,
    }

    with pytest.raises(refusal) as shown:
        component_shown_rows(**common)
    with pytest.raises(refusal) as exported:
        export_component_data(**common, format="parquet", bundle=False, site_url=_SITE_URL)

    assert (type(shown.value), str(shown.value)) == (type(exported.value), str(exported.value))
    detail = getattr(exported.value, "detail", None)
    assert getattr(shown.value, "detail", None) == detail
    assert created.component_id not in str(exported.value)
    if spoil in (_without_coordinates, _without_row_ids):
        assert created.component_id in detail


@pytest.mark.parametrize("target", [False, True], ids=["stored-frame", "target-frame"])
@pytest.mark.parametrize("read", ["shown", "export"])
def test_a_card_read_takes_one_revision_read_and_one_frame_load(
    read, target, frame_store, revision_store, release_registry, monkeypatch
):
    """The stored path loads the card's own frame; the target path loads only the target."""
    created = _create(
        member="line_chart",
        frame_store=frame_store,
        revision_store=revision_store,
        release_registry=release_registry,
    )
    frame_store.put(resolved_frame=_moved_frame())
    revisions: list[int] = []
    loads: list[FrameRef] = []
    read_revision, load = revision_store.read_revision, frame_store.load

    def counted_read(*, component_id, revision):
        revisions.append(revision)
        return read_revision(component_id=component_id, revision=revision)

    def counted_load(*, frame_ref):
        loads.append(frame_ref)
        return load(frame_ref=frame_ref)

    monkeypatch.setattr(revision_store, "read_revision", counted_read)
    monkeypatch.setattr(frame_store, "load", counted_load)
    common = {
        "component_id": created.component_id,
        "revision": created.revision,
        "revision_store": revision_store,
        "frame_store": frame_store,
        **(
            {"target_frame": _TARGET_FRAME_REF, "release_registry": release_registry}
            if target
            else {}
        ),
    }

    if read == "shown":
        component_shown_rows(**common)
    else:
        export_component_data(**common, format="parquet", bundle=False, site_url=_SITE_URL)

    assert (revisions, loads) == (
        [created.revision],
        [_TARGET_FRAME_REF if target else _FRAME_REF],
    )
