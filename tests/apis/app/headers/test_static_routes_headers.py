"""Exercise cache validators and tracing through the native service composition."""

import pytest
from fastapi.testclient import TestClient

from dfo_apis.app import create_v2_app
from dfo_apis.v2.service import STABILITY
from dfo_data_tools.platform.telemetry.trace import TRACE_ID_HEADER


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("DFO_V2_MOUNT_SERVICE", "true")
    return TestClient(create_v2_app())


def test_a_native_cached_response_revalidates_without_a_body_or_trace(client: TestClient):
    response = client.get("/v2", headers={"accept-encoding": "identity"})
    assert response.status_code == 200, response.text
    assert response.json()["stability"] == STABILITY
    assert response.headers["cache-control"].startswith("public")
    etag = response.headers["etag"]
    assert etag.startswith('"') and etag.endswith('"')
    assert TRACE_ID_HEADER not in response.headers

    repeated = client.get("/v2", headers={"if-none-match": etag, "accept-encoding": "identity"})
    assert repeated.status_code == 304
    assert repeated.headers["etag"] == etag
    assert repeated.content == b""
    assert "content-length" not in repeated.headers
    assert TRACE_ID_HEADER not in repeated.headers


def test_ordinary_route_still_carries_a_distinct_trace_id_per_request(client: TestClient):
    first = client.get("/codes/request_invalid")
    second = client.get("/codes/request_invalid")

    assert first.status_code == second.status_code == 200
    assert "cache-control" not in first.headers
    assert first.headers[TRACE_ID_HEADER] != second.headers[TRACE_ID_HEADER]
