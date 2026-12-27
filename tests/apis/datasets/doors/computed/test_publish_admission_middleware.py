"""Tests `dfo_apis.datasets.doors.computed.publish.admit_publish_body_size` through HTTP. Middleware
admission runs before the door reads and decodes the body.
"""

from __future__ import annotations

import contextvars
from collections.abc import Iterator

import pytest
from fastapi import Request
from fastapi.testclient import TestClient

from dfo_apis.datasets.admission.ledger import CallerClass
from dfo_apis.datasets.doors.computed.publish import (
    PublishContentLengthRequired,
    admit_publish_body_size,
    build_publish_door,
    classify_publish_exception,
    publish_body_over_cap,
    publish_decoded_cap,
)
from dfo_apis.datasets.doors.surface import datasets_surface
from dfo_apis.datasets.execution.deps import build_ledger
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.operations.store import classify_operation_store_exception
from dfo_apis.datasets.store_errors import classify_store_exception
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from dfo_apis.datasets.wire.codes.catalogue import DATASETS_CODE_CATALOGUE
from dfo_apis.datasets.wire.records.versions import NullVersionRecordWriter
from dfo_apis.datasets.wire.version import DATASETS_CAPABILITY_VERSION
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.artifacts.store import LiveArtifactStore, Tier
from dfo_apis.stores.dataset_records.snapshot import EVERY_FACTS_ROW, LiveSnapshotReader
from dfo_data_tools.datacommons.sdmx.errors import SdmxTransportError
from dfo_data_tools.platform.web.doors import check_endpoint_exemplars, combine_classifiers
from dfo_data_tools.platform.wire.codes import PLATFORM_CODE_CATALOGUE, merge_catalogues
from dfo_data_tools.platform.wire.problem import Envelope
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._deps_doubles import fake_deps_cell
from tests.apis.datasets._snapshot_doubles import FakeSnapshotReader, make_client_for_door
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.stores.artifacts.conftest import FakeGCSClient

# The admission check runs before the request scope binds a release, so the tests bind none of their own.
pytestmark = pytest.mark.usefixtures("release_from_request_scope")

_PUBLISH_ROUTE = "/api/datasets/frames/publish"
_PRINCIPAL = "publisher-principal"
_AUTH_HEADERS = {"x-dfo-principal": _PRINCIPAL}

# The cap every client here gets, since its ledger is built from the default settings.
_CAP = publish_decoded_cap(
    build_ledger(DatasetsBuildSettings.from_env()), caller=CallerClass.outside
)
# Any Content-Length strictly above the cap trips the check. +1 is the tightest such value, so
# it is the strongest test of the boundary itself.
_OVER_LIMIT_CONTENT_LENGTH = _CAP + 1
_UNDER_LIMIT_CONTENT_LENGTH = _CAP - 1


def _client(*, ceiling: int | None = None) -> TestClient:
    door = build_publish_door(
        deps=fake_deps_cell(
            artifact_store=FakeArtifactStore(),
            snapshot_reader=FakeSnapshotReader(),
            version_writer=NullVersionRecordWriter(),
        ),
        settings=DatasetsBuildSettings.from_env(),
        allowed_principals=frozenset({_PRINCIPAL}),
        **({} if ceiling is None else {"ceiling": ceiling}),
    )
    return make_client_for_door(door)


def _real_publish_client() -> TestClient:
    """Wires shared SQLite stores for a successful publish."""
    store = FakeVersionRecordDatasetStore()
    artifact_store = LiveArtifactStore(
        buckets={Tier.working: "working-bucket", Tier.pinned: "pinned-bucket"},
        inventory=LiveArtifactInventory(store=store),
        client=FakeGCSClient(),
    )
    door = build_publish_door(
        deps=fake_deps_cell(
            artifact_store=artifact_store,
            snapshot_reader=LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW),
            version_writer=LiveVersionRecordWriter(store=store),
        ),
        settings=DatasetsBuildSettings.from_env(),
        allowed_principals=frozenset({_PRINCIPAL}),
    )
    return make_client_for_door(door)


def _valid_publish_body() -> dict[str, object]:
    return {
        "schema_version": 1,
        "spec_id": "ops_abc123",
        "content_version": "ocv_abc123",
        "role_keys": ["recipient"],
        "rows": [
            {
                "stat_var": "dcid:Exemplar",
                "time_period": "2020",
                "value": 1.0,
                "recipient": "country/KEN",
            }
        ],
        "input_content_versions": ["cv_00000000000000000000000000abc123"],
    }


def _chunked_body(payload: bytes) -> Iterator[bytes]:
    """Makes httpx send chunked transfer encoding without a `Content-Length` header (#894)."""
    yield payload


def test_publish_does_not_classify_upstream_mint_failures() -> None:
    assert classify_publish_exception(SdmxTransportError("mint SDMX read")) is None


def test_publish_registers_its_refusals_independently_of_the_other_doors() -> None:
    door = build_publish_door(deps=fake_deps_cell(), settings=DatasetsBuildSettings.from_env())
    classify = combine_classifiers(
        door.classify, classify_store_exception, classify_operation_store_exception
    )

    assert door.registry_endpoints == {("POST", _PUBLISH_ROUTE): "datasets.publish"}
    check_endpoint_exemplars((door,), classify)


def test_datasets_surface_registers_only_the_granted_publisher() -> None:
    surface = datasets_surface()
    assert [route.path for route in surface.router.routes] == [_PUBLISH_ROUTE]
    assert surface.middleware


def test_oversized_content_length_with_malformed_json_refuses_before_decode() -> None:
    """An oversized malformed body gets the admission refusal before JSON decoding."""
    client = _client()

    response = client.post(
        _PUBLISH_ROUTE,
        content=b"{not valid json at all",
        headers={
            "content-length": str(_OVER_LIMIT_CONTENT_LENGTH),
            "content-type": "application/json",
        },
    )

    assert response.status_code == 422
    body = response.json()
    assert body["code"] == "over_ceiling"
    assert body["ceiling_kind"] == "publish_body_decoded_bytes"
    assert (body["count"], body["cap"]) == (_OVER_LIMIT_CONTENT_LENGTH, _CAP)


def test_under_limit_malformed_json_reaches_the_ordinary_decode_failure() -> None:
    """The same malformed body below the limit reaches the JSON decoder."""
    client = _client()

    response = client.post(
        _PUBLISH_ROUTE,
        content=b"{not valid json at all",
        headers={
            "content-length": str(_UNDER_LIMIT_CONTENT_LENGTH),
            "content-type": "application/json",
            **_AUTH_HEADERS,
        },
    )

    assert response.status_code == 400
    body = response.json()
    assert body["code"] == "request_invalid"
    assert body["detail"].startswith("JSON decode error")


def test_response_matches_a_door_raised_over_ceiling_refusal_field_by_field() -> None:
    """The middleware and route exception paths render the same envelope apart from `trace_id`."""
    client = _client()

    response = client.post(
        _PUBLISH_ROUTE,
        content=b"irrelevant -- never read",
        headers={
            "content-length": str(_OVER_LIMIT_CONTENT_LENGTH),
            "content-type": "application/json",
        },
    )
    assert response.status_code == 422

    spec = classify_publish_exception(
        publish_body_over_cap(count=_OVER_LIMIT_CONTENT_LENGTH, cap=_CAP, measured=False)
    )
    assert spec is not None
    envelope = Envelope(
        catalogue=merge_catalogues(PLATFORM_CODE_CATALOGUE, DATASETS_CODE_CATALOGUE),
        capability_version=DATASETS_CAPABILITY_VERSION,
    )
    expected = envelope.details(
        status=spec.status,
        code=spec.code,
        detail=spec.detail,
        retryable=spec.retryable,
        ceiling_kind=spec.ceiling_kind,
        count=spec.count,
        cap=spec.cap,
    )

    body = response.json()
    for field in (
        "type",
        "title",
        "status",
        "detail",
        "code",
        "capability_version",
        "retryable",
        "ceiling_kind",
        "count",
        "cap",
    ):
        assert body[field] == getattr(expected, field), field

    assert response.headers["content-type"] == "application/problem+json"
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-dfo-trace-id"] == body["trace_id"]
    assert "x-dfo-commit" in response.headers
    assert "Strict-Transport-Security" in response.headers


def test_response_matches_a_genuinely_door_raised_refusal_over_the_wire() -> None:
    """Compares middleware output with the door's own row-ceiling `over_ceiling` response."""
    client = _client(ceiling=1)

    row = {
        "stat_var": "dcid:Exemplar",
        "time_period": "2020",
        "value": 1.0,
        "recipient": "country/KEN",
    }
    door_raised = client.post(
        _PUBLISH_ROUTE,
        json={
            "schema_version": 1,
            "spec_id": "ops_abc123",
            "content_version": "ocv_abc123",
            "role_keys": ["recipient"],
            "rows": [row, {**row, "time_period": "2021"}],  # two rows past a ceiling of one
            "input_content_versions": ["cv_00000000000000000000000000abc123"],
        },
        headers={"x-dfo-principal": _PRINCIPAL},
    )
    assert door_raised.status_code == 422
    door_raised_body = door_raised.json()
    assert door_raised_body["code"] == "over_ceiling"
    assert door_raised_body["ceiling_kind"] == "rows"

    admission_refused = client.post(
        _PUBLISH_ROUTE,
        content=b"irrelevant -- never read",
        headers={
            "content-length": str(_OVER_LIMIT_CONTENT_LENGTH),
            "content-type": "application/json",
        },
    )
    assert admission_refused.status_code == 422
    admission_body = admission_refused.json()
    assert admission_body["code"] == "over_ceiling"

    for field in ("type", "title", "status", "code", "capability_version", "retryable"):
        assert admission_body[field] == door_raised_body[field], field
    # Each refusal has its own detail text.

    for header in ("content-type", "cache-control"):
        assert admission_refused.headers[header] == door_raised.headers[header]
    assert "x-dfo-trace-id" in admission_refused.headers
    assert "x-dfo-trace-id" in door_raised.headers


def test_admission_check_ignores_a_request_to_another_route() -> None:
    """The admission middleware applies only to `_PUBLISH_ROUTE`."""
    client = _client()

    response = client.post(
        "/api/datasets/frames/publish/not-a-real-path",
        content=b"irrelevant",
        headers={"content-length": str(_OVER_LIMIT_CONTENT_LENGTH)},
    )

    assert response.status_code == 404


def test_chunked_request_with_no_content_length_refuses_before_reaching_the_route() -> None:
    """A chunked request without `Content-Length` hits the #894 admission guard before auth.

    The request omits `x-dfo-principal`; `publish_not_permitted` would mean it reached auth.
    """
    client = _client()

    response = client.post(
        _PUBLISH_ROUTE,
        content=_chunked_body(b'{"irrelevant": "never read"}'),
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 400
    body = response.json()
    assert body["code"] == "request_invalid"
    assert body["code"] != "publish_not_permitted"
    assert "Content-Length" in body["detail"]


@pytest.mark.parametrize("content_length", ["not-a-number", "-5", " 12 ", "1_000", "+5"])
def test_unparseable_content_length_refuses_the_same_way_as_absent(content_length: str) -> None:
    """A `Content-Length` that is not ASCII digits receives the same 400 refusal as a missing
    header, a negative or padded one included."""
    client = _client()

    response = client.post(
        _PUBLISH_ROUTE,
        content=b"irrelevant -- never read",
        headers={"content-length": content_length, "content-type": "application/json"},
    )

    assert response.status_code == 400
    body = response.json()
    assert body["code"] == "request_invalid"
    assert "Content-Length" in body["detail"]

    spec = classify_publish_exception(
        PublishContentLengthRequired(content_length_header=content_length)
    )
    assert spec is not None
    assert body["detail"] == spec.detail


def test_normal_request_with_valid_content_length_under_the_limit_still_publishes() -> None:
    """A valid under-limit request succeeds through the publish path with a live version writer."""
    client = _real_publish_client()

    response = client.post(_PUBLISH_ROUTE, json=_valid_publish_body(), headers=_AUTH_HEADERS)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["published"]["created"] is True
    assert body["published"]["spec_id"] == "ops_abc123"


def test_the_size_check_refuses_with_no_release_bound() -> None:
    """Surface middleware runs before the request scope binds a release, so the size check
    reads the bundle as it stands and refuses an oversized length in a context holding no
    release."""
    admit = admit_publish_body_size(fake_deps_cell())
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": _PUBLISH_ROUTE,
            "headers": [(b"content-length", str(_OVER_LIMIT_CONTENT_LENGTH).encode())],
        }
    )

    refusal = contextvars.Context().run(admit, request)

    assert refusal == classify_publish_exception(
        publish_body_over_cap(count=_OVER_LIMIT_CONTENT_LENGTH, cap=_CAP, measured=False)
    )
