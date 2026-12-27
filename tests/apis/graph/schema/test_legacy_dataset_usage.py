"""The public dataset usage response retains its caching and refusal contract."""

from __future__ import annotations

import threading

import pytest

from dfo_apis.graph.operations import schema as schema_door
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from tests.apis.graph.conftest import FakeGraphNodeReader, wait_until
from tests.apis.graph.doors.support import make_client
from tests.apis.graph.schema.test_dataset_usage import (
    _IDENTITY,
    _coverage_of,
    _FailingReader,
    _FakeCoverage,
    _units,
)

pytestmark = pytest.mark.usefixtures("_register_dfo_graph_pack")


_ROUTE = "/api/graph/schema/usage"


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        pytest.param(
            GraphReadError("unavailable", upstream_status=503),
            503,
            "service_unavailable",
            id="read-error",
        ),
        pytest.param(
            GraphReadError("bad request", upstream_status=400),
            502,
            "upstream_error",
            id="upstream-4xx",
        ),
    ],
)
def test_a_failed_node_read_answers_the_read_problem_and_is_not_kept(
    error: GraphReadError, status: int, code: str
) -> None:
    graph = _FailingReader(error)

    with make_client(graph=graph, coverage=_FakeCoverage(_coverage_of("CurrencyUSD"))) as client:
        responses = [client.get(_ROUTE, headers=_IDENTITY) for _ in range(2)]

    for response in responses:
        assert response.status_code == status, response.text
        assert response.json()["code"] == code
        assert response.json()["retryable"] is True
    assert graph.calls["node_arcs_many"] == 2


def test_the_route_answers_from_the_indexes_with_an_etag() -> None:
    graph = FakeGraphNodeReader()
    coverage = _FakeCoverage(_coverage_of("CurrencyUSD"))

    with make_client(graph=graph, coverage=coverage) as client:
        first = client.get(_ROUTE, headers=_IDENTITY)
        etag = first.headers["ETag"]
        again = client.get(_ROUTE, headers={**_IDENTITY, "If-None-Match": etag})
        gzipped = client.get(_ROUTE, headers={"Accept-Encoding": "gzip"})

    assert first.status_code == 200, first.text
    assert first.headers["Cache-Control"].startswith("public, max-age=")
    assert again.status_code == 304
    assert again.headers["ETag"] == etag
    assert gzipped.headers["Content-Encoding"] == "gzip"
    assert gzipped.json() == first.json()
    assert ["CurrencyUSD"] in _units(first)
    assert graph.calls["node_arcs_many"] == 1


def test_a_build_slower_than_the_request_answers_503_with_retry_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = threading.Event()
    real = schema_door.build_usage

    def blocked(**kwargs):
        release.wait(timeout=5.0)
        return real(**kwargs)

    monkeypatch.setattr(schema_door, "build_usage", blocked)
    monkeypatch.setattr(schema_door, "GRAPH_NODE_TIMEOUT_SECONDS", 0.2)

    with make_client(coverage=_FakeCoverage(_coverage_of("CurrencyUSD"))) as client:
        pending = client.get(_ROUTE, headers=_IDENTITY)
        release.set()
        cache = client.app.state.graph_deps.dataset_usage
        wait_until(lambda: dict(cache.stats())["entries"] == 1)
        landed = client.get(_ROUTE, headers=_IDENTITY)

    assert pending.status_code == 503, pending.text
    assert pending.json()["code"] == "service_unavailable"
    assert pending.json()["retryable"] is True
    assert pending.headers["Retry-After"] == "5"
    assert landed.status_code == 200, landed.text
