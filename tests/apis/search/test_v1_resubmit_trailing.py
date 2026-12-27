"""Legacy HTTP assertions retained for rollback."""

from fastapi.testclient import TestClient

import tests.apis.search.test_resubmit_trailing as shared
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import member_walk_reader
from tests.apis.search.support._search_app import search_app
from tests.apis.search.test_resubmit_trailing import (
    _no_data_resubmit_payload,
    _parse_sse,
)
from tests.fixtures import FakeGraph, FakeLLM, make_resolver

pytestmark = shared.pytestmark


def test_no_data_resubmit_sse_emits_response_and_done_only():
    app = search_app(
        graph=FakeGraph(),
        resolver=make_resolver(FakeGraph()),
        llm=FakeLLM(),
        sdmx=FakeSdmxClient(),
        materialise_graph=member_walk_reader(FakeGraph()),
    )
    client = TestClient(app, raise_server_exceptions=False)
    payload = _no_data_resubmit_payload()
    resp = client.post(
        "/api/search/resolve",
        json={
            "input": {
                "kind": "dataset_resubmit",
                "entries": [
                    {
                        "entry_kind": "identity",
                        "variable_text": "a resubmitted identity",
                        "identity": payload.identity.model_dump(mode="json"),
                    }
                ],
            },
            "response_options": {"include_option_coverage": True},
        },
        headers={"Accept": "text/event-stream"},
    )
    assert resp.status_code == 200
    event_types = [ev for ev, _ in _parse_sse(resp.text)]
    assert event_types == ["response", "done"]

    response_payload = next(data for ev, data in _parse_sse(resp.text) if ev == "response")
    assert response_payload["response"]["status"] == "no_data"
