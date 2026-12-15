"""Checks the release document, schema validation, and health response."""

from __future__ import annotations

import datetime
import json
import math

import jsonschema
import pytest
from fastapi.testclient import TestClient

from dfo_apis.presentation.version import compute_presentation_capability_version
from dfo_apis.presentation.wire.codes import CODE_RETRY_MODE
from dfo_data_tools.assembler.catalogue import CatalogueRelease
from dfo_data_tools.assembler.core.ports import FrameRef
from dfo_data_tools.assembler.testing.fakes import FakeFrameStore, FakeRevisionStore
from dfo_data_tools.assembler.testing.frames import build_resolved_frame
from dfo_data_tools.platform.runtime.build import build_commit


def _schema_registry_from_release_body(component_schemas: dict[str, dict]):
    """Resolve the served envelope schema's references using its component schemas."""
    from referencing import Registry, Resource
    from referencing.jsonschema import DRAFT202012

    resources = [
        Resource.from_contents(schema, default_specification=DRAFT202012)
        for schema in component_schemas.values()
    ]
    return Registry().with_resources(
        (resource.id(), resource) for resource in resources if resource.id() is not None
    )


def test_release_document_shape(client: TestClient):
    resp = client.get("/api/presentation/release")
    assert resp.status_code == 200
    body = resp.json()
    assert body["catalog_version"] == "2026.12.5"
    assert body["schema_version"] == 1
    _all_members = {
        "line_chart",
        "bar_chart",
        "table",
        "stat_card",
        "note_narration",
        "source_card",
    }
    assert set(body["member_types"]) == _all_members
    assert "log_scale_requires_positive_values" in body["constraint_ids"]
    assert body["retry_modes"] == CODE_RETRY_MODE
    assert set(body["intent_schemas_tolerant"]) == _all_members
    assert set(body["minimal_intents"]) == _all_members
    assert body["intent_schemas_tolerant"]["stat_card"]["type"] == "object"
    assert body["minimal_intents"]["stat_card"]["type"] == "stat_card"


def test_release_document_carries_the_envelope_schema_and_component_schemas_mint_validates_against(
    client: TestClient, release: CatalogueRelease
):
    resp = client.get("/api/presentation/release")
    assert resp.status_code == 200
    body = resp.json()
    assert body["envelope_schema"] == release.envelope_schema
    assert body["envelope_schema"]["$id"] == (
        "https://developmentfinance.org/presentation/schema/v1/envelope.schema.json"
    )
    assert body["component_schemas"] == dict(release.component_schemas)
    assert set(body["component_schemas"]) == set(body["member_types"])
    assert body["component_schemas"]["stat_card"]["$id"] == (
        "https://developmentfinance.org/presentation/schema/v1/component/stat_card.schema.json"
    )


_FIRST_DAY = datetime.date(2020, 1, 1)


def _write(client: TestClient, frame_store: FakeFrameStore, *, member: str, series: int, days: int):
    """Creates a `member` over a daily frame of `series` recipients, each holding one row on
    `_FIRST_DAY`, with a window `days` long from that day."""
    ref = FrameRef(spec_id="spec_" + "6" * 32, content_version=f"cv_{series:032d}")
    frame_store.put(
        resolved_frame=build_resolved_frame(
            frame_ref=ref,
            role_keys=("recipient",),
            rows=[
                {
                    "stat_var": "dcid:X",
                    "recipient": f"country/C{index:03d}",
                    "time_period": _FIRST_DAY.isoformat(),
                    "value": 1.0,
                    "unit": None,
                    "measurementMethod": None,
                    "provenance": "src_a",
                }
                for index in range(series)
            ],
        )
    )
    last_day = _FIRST_DAY + datetime.timedelta(days=days - 1)
    intent = {
        "type": member,
        "frame_ref": {"spec_id": ref.spec_id, "content_version": ref.content_version},
        "select": {"stat_var": "dcid:X"},
        "window": {"start": _FIRST_DAY.isoformat(), "end": last_day.isoformat()},
    }
    return client.post("/api/presentation/components", json={"intent": intent})


def _table_shape(rows: int, limits: dict[str, int], *, exact: bool) -> tuple[int, int]:
    """Series and days within both caps whose product is `rows`, or with `exact` false the
    fewest days past `rows - 1` at the most series."""
    for series in range(limits["MAX_SERIES_PER_COMPONENT"], 0, -1):
        days = math.ceil(rows / series)
        if days <= limits["MAX_POINTS_PER_SERIES"] and (not exact or series * days == rows):
            return series, days
    raise AssertionError(f"no series and window shape within both caps gives {rows} rows")


def _shape(limit_name: str, member: str, count: int, limits: dict[str, int]) -> dict[str, object]:
    """A `member` write reaching `count` on `limit_name`: exactly at its cap, past it
    otherwise."""
    if limit_name in ("MAX_LINE_CHART_SERIES", "MAX_SERIES_PER_COMPONENT"):
        return {"member": member, "series": count, "days": 1}
    if limit_name == "MAX_POINTS_PER_SERIES":
        return {"member": member, "series": 1, "days": count}
    series, days = _table_shape(count, limits, exact=count == limits[limit_name])
    return {"member": member, "series": series, "days": days}


@pytest.mark.parametrize(
    ("limit_name", "member"),
    [
        ("MAX_LINE_CHART_SERIES", "line_chart"),
        ("MAX_SERIES_PER_COMPONENT", "table"),
        ("MAX_TABLE_ROWS", "table"),
        ("MAX_POINTS_PER_SERIES", "line_chart"),
        ("MAX_POINTS_PER_SERIES", "table"),
    ],
)
def test_each_published_limit_is_the_cap_the_assembler_refuses_past(
    client: TestClient, frame_store: FakeFrameStore, limit_name: str, member: str
):
    limits = client.get("/api/presentation/release").json()["limits"]
    cap = limits[limit_name]

    at_cap = _write(client, frame_store, **_shape(limit_name, member, cap, limits))
    over_cap = _write(client, frame_store, **_shape(limit_name, member, cap + 1, limits))

    assert at_cap.status_code == 201, at_cap.json()
    assert over_cap.json().get("limit_name") == limit_name


def test_a_created_resolved_payload_validates_against_the_served_envelope_schema(
    client: TestClient, frame_ref: FrameRef, revision_store: FakeRevisionStore
):
    resp = client.post(
        "/api/presentation/components",
        json={
            "intent": {
                "type": "stat_card",
                "frame_ref": {
                    "spec_id": frame_ref.spec_id,
                    "content_version": frame_ref.content_version,
                },
                "select": {
                    "stat_var": "dcid:MalariaGrantDisbursements",
                    "recipient": "country/ETH",
                },
            }
        },
    )
    assert resp.status_code == 201
    resolved_payload = resp.json()["resolved_payload"]

    release_body = client.get("/api/presentation/release").json()
    registry = _schema_registry_from_release_body(release_body["component_schemas"])
    jsonschema.Draft202012Validator(release_body["envelope_schema"], registry=registry).validate(
        resolved_payload
    )

    record = revision_store.read_current(component_id=resp.json()["component_id"])
    assert record is not None
    assert record.resolved_payload == resolved_payload


def test_healthz(client: TestClient, release: CatalogueRelease):
    resp = client.get("/api/presentation/healthz")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/json"
    expected_body = {
        "status": "ok",
        "build": build_commit(),
        "capability_version": compute_presentation_capability_version(release=release),
    }
    assert resp.content == json.dumps(expected_body, separators=(",", ":")).encode()
