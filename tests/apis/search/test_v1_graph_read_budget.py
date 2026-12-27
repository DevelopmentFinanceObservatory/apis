"""Legacy HTTP assertions retained for rollback."""

import pytest

from tests.apis.search.support._reading import HEALTH_ODA, script_readings
from tests.apis.search.test_graph_read_budget import (
    _cut,
)
from tests.apis.search.test_v1_app import make_client
from tests.fixtures import FakeGraph


@pytest.mark.parametrize("stream", [False, True])
def test_required_detection_cut_refuses_instead_of_claiming_no_data(stream, monkeypatch):
    class CutGraph(FakeGraph):
        def detect_svs(self, query):
            raise _cut()

    script_readings(monkeypatch, {"health ODA grants from USA to Ethiopia": HEALTH_ODA})
    client = make_client(graph=CutGraph())
    response = client.post(
        "/api/search/resolve",
        headers={"accept": "text/event-stream" if stream else "application/json"},
        json={"input": {"kind": "raw_text", "query": "health ODA grants from USA to Ethiopia"}},
    )
    if stream:
        assert "event: error\n" in response.text
        assert "service_unavailable" in response.text
        assert "event: response\n" not in response.text
    else:
        assert response.status_code == 503
        assert response.json()["code"] == "service_unavailable"
