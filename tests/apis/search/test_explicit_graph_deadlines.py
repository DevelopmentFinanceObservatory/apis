"""Large required reads must survive the default interactive read timeout."""

import gc
import json
import time
import weakref

import httpx
import pytest

from dfo_apis.search.models.parts.asked import AskedSet
from dfo_apis.search.retrieval.clients.graph_client import LiveGraphClient
from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError, GraphReadError
from dfo_data_tools.datacommons.graph.read_policy import ReadPolicy, interactive_graph_reads
from dfo_data_tools.platform.runtime.request_deadline import request_deadline
from search.engine.region.resubmit_request import confirmed_named_sets, resubmit_named_groups
from tests.apis.search.test_graph_client_node_subjects import _group_payload, _subjects_post


@pytest.mark.parametrize("kind", ["group", "set", "observation", "capped"])
def test_slow_interactive_read_keeps_explicit_deadline(kind, monkeypatch):
    monkeypatch.setenv("DFO_GRAPH_BOUND_READS", "true")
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
            data = {"byVariable": {"Count_Person": {}}}
        seen.append(request.extensions["timeout"]["read"])
        time.sleep(2.7)
        return httpx.Response(200, json=data)

    with LiveGraphClient(base="https://graph.invalid") as client, interactive_graph_reads():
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
    assert 2.7 < seen[0] <= 9


def test_only_reads_without_a_deadline_get_the_default_and_hedges_share_it():
    policy = ReadPolicy(bound_reads=True, hedge_p90_ms={"/v2/node": 5})
    try:
        for explicit in [None, 0.75, 12.0]:
            start = time.monotonic()
            deadline = start + explicit if explicit else None
            ends = []

            def read(end, ends=ends):
                ends.append(end)
                if len(ends) == 1:
                    time.sleep(0.1)
                return end

            with request_deadline(start + 20):
                end = policy.run("/v2/node", deadline, read, GraphDeadlineExceededError)
            assert ends == [end, end]
            if deadline is None:
                assert end - start == pytest.approx(2.5, abs=0.1)
            else:
                assert end == deadline
    finally:
        policy.close()


@pytest.mark.parametrize("status", [404, 503])
def test_a_failed_read_is_freed_without_a_garbage_collection(status):
    """A 404 is raised as soon as it lands, and a 503 once no attempt is left."""
    policy = ReadPolicy(bound_reads=True)

    def failed_read() -> weakref.ref:
        def read(_end):
            raise GraphReadError("failed", upstream_status=status)

        try:
            policy.run("/v2/node", time.monotonic() + 5, read, GraphDeadlineExceededError)
        except GraphReadError:
            # The worker lets go of the read as it ends.
            policy._pool.shutdown(wait=True)
            return weakref.ref(read)
        pytest.fail("the read did not fail")

    gc.disable()
    try:
        assert failed_read()() is None
    finally:
        gc.enable()
        policy.close()


def test_required_standard_retrieval_uses_request_budget(monkeypatch):
    from dfo_apis.search.retrieval.materialise.standard import facets_at_own_places

    monkeypatch.setenv("DFO_GRAPH_BOUND_READS", "true")
    timeouts = []

    def respond(request):
        timeouts.append(request.extensions["timeout"]["read"])
        return httpx.Response(200, json={"byVariable": {"Count_Person": {}}})

    with LiveGraphClient(base="https://graph.invalid") as client, interactive_graph_reads():
        transport = client._client._ours._transport._client._transport
        monkeypatch.setattr(transport, "handle_request", respond)
        with request_deadline(time.monotonic() + 8):
            facets_at_own_places(client, {"Count_Person": ["country/KEN"]}, needs_dates=False)
    assert len(timeouts) == 1
    assert 2.5 < timeouts[0] <= 8
