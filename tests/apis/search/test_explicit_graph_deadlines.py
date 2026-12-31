"""A graph read takes the earlier of its own deadline and the request's, and no other limit."""

import gc
import json
import time
import weakref

import httpx
import pytest

from dfo_apis.search.models.parts.asked import AskedSet
from dfo_apis.search.retrieval.clients.graph_client import LiveGraphClient
from dfo_data_tools.datacommons.graph.client import GraphClient
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.platform.runtime.request_deadline import request_deadline
from dfo_data_tools.platform.telemetry.request_metrics import RequestMetrics, current_metrics
from search.engine.region.resubmit_request import confirmed_named_sets, resubmit_named_groups
from tests.apis.search.test_graph_client_node_subjects import _group_payload, _subjects_post


@pytest.mark.parametrize("kind", ["group", "set", "observation", "capped"])
def test_a_read_gets_all_the_time_its_deadlines_leave(kind, monkeypatch):
    posts = []
    node = _subjects_post(posts)
    seen = []

    def respond(request):
        if request.url.path.endswith("/node"):
            payload = json.loads(request.read())
            data = node(None, request.url.path, payload)
            if payload["property"] != "<-containedInPlace":
                return httpx.Response(200, json=data)
        else:
            assert request.url.path.endswith("/observation")
            data = {"byVariable": {}}
        seen.append(request.extensions["timeout"]["read"])
        return httpx.Response(200, json=data)

    with LiveGraphClient(base="https://graph.invalid") as client:
        monkeypatch.setattr(
            client._client._ours._transport._client._transport, "handle_request", respond
        )
        payload = _group_payload()
        deadline = time.monotonic() + 12
        with request_deadline(time.monotonic() + 9):
            if kind == "group":
                assert resubmit_named_groups(payload, graph=client, deadline=deadline)
            elif kind == "set":
                asked = AskedSet(
                    role="observationAbout",
                    group=payload.entity_groups["observationAbout"],
                    members=["a"],
                )
                assert confirmed_named_sets([asked], graph=client, deadline=deadline)[0] is not None
            else:
                client.observation_facets_batch(
                    ["Count_Person"],
                    ["country/KEN"],
                    deadline=deadline,
                    max_bytes=1024 if kind == "capped" else None,
                )
    assert len(seen) == 1
    assert 5 < seen[0] <= 9


def test_a_failed_read_is_freed_without_a_garbage_collection():
    client = GraphClient(base_url="https://graph.invalid")
    token = current_metrics.set(RequestMetrics())

    def failed_read() -> weakref.ref:
        def read(_end):
            raise GraphReadError("failed", upstream_status=503)

        try:
            client._transport._timed("/v2/node", time.monotonic() + 5, read)
        except GraphReadError:
            return weakref.ref(read)
        pytest.fail("the read did not fail")

    gc.disable()
    try:
        assert failed_read()() is None
    finally:
        gc.enable()
        current_metrics.reset(token)
        client.close()


def test_required_standard_retrieval_uses_request_budget(monkeypatch):
    from dfo_apis.search.retrieval.materialise.standard import facets_at_own_places

    timeouts = []

    def respond(request):
        timeouts.append(request.extensions["timeout"]["read"])
        return httpx.Response(200, json={"byVariable": {}})

    with LiveGraphClient(base="https://graph.invalid") as client:
        transport = client._client._ours._transport._client._transport
        monkeypatch.setattr(transport, "handle_request", respond)
        with request_deadline(time.monotonic() + 8):
            facets_at_own_places(client, {"Count_Person": ["country/KEN"]}, needs_dates=False)
    assert len(timeouts) == 1
    assert 5 < timeouts[0] <= 8
