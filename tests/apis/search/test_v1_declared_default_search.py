"""Legacy HTTP assertions retained for rollback."""

from unittest.mock import patch

from fastapi.testclient import TestClient

import tests.apis.search.test_declared_default_search as shared
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._search_app import search_app
from tests.apis.search.test_declared_default_search import (
    _FERTILITY_IN_2027,
    _RECORDED_AND_PROJECTED,
    _declaring_graph,
)
from tests.fixtures import FakeGraph, FakeLLM, PinnedDatetime, make_resolver

pytestmark = shared.pytestmark


def test_a_resolve_over_a_declared_default_answers_definite() -> None:
    """The graph declares a default method for the fertility rate, and the resolve answers
    as it does with no declaration."""
    body = {"input": {"kind": "raw_text", "query": "fertility rate in Kenya"}}

    resp = _post(_declaring_graph(), body)

    assert resp.status_code == 200
    assert resp.json()["status"] == "definite"


def test_a_2027_request_over_a_declared_recorded_default_never_serves_the_projection() -> None:
    """Undeclared, 2027 elects the other provenance's Estimated projection, the one facet
    with a point that year. Declared, the variable's default method is the recorded facet's,
    ending in 2000, which a mint serves whatever the window, so the answer holds no 2027
    point and answers no data: no coverage or preview names the projection."""
    control = _post(FakeGraph(obs=_RECORDED_AND_PROJECTED), _FERTILITY_IN_2027)
    assert control.status_code == 200
    assert "ProjectionSource" in control.text

    resp = _post(_declaring_graph(obs=_RECORDED_AND_PROJECTED), _FERTILITY_IN_2027)

    assert resp.status_code == 200
    assert resp.json()["parts"][0]["status"] == "no_data"
    assert "ProjectionSource" not in resp.text


def _post(graph: FakeGraph, body: dict):
    app = search_app(
        graph=graph,
        resolver=make_resolver(graph),
        llm=FakeLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    with patch("dfo_apis.search.runtime.durable_memo.datetime", PinnedDatetime):
        return TestClient(app, raise_server_exceptions=False).post("/api/search/resolve", json=body)
