"""Only foreground Search graph reads may spend the interactive read budget."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic
from typing import cast

import httpx
import pytest

from dfo_apis.search.models.parts.asked import AskedSet
from dfo_apis.search.resolve.grounding.resubmit_request import (
    confirmed_named_sets,
    resubmit_named_groups,
)
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.graph_client import LiveGraphClient
from dfo_apis.search.runtime.degraded_reads import recording_degraded_reads
from dfo_apis.search.runtime.errors import GraphDeadlineFailure
from dfo_data_tools.datacommons.graph.client import GraphClient
from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError, GraphReadError
from dfo_data_tools.datacommons.graph.read_policy import ReadPolicy, interactive_graph_reads
from dfo_data_tools.datacommons.graph.transport import FrontDoorRefused
from tests.apis.search.resolve.grounding.test_graph_client_node_subjects import (
    _group_payload,
    _GroupGraph,
)


def test_search_client_only_bounds_interactive_reads(monkeypatch) -> None:
    monkeypatch.setenv("DFO_GRAPH_BOUND_READS", "true")
    timeouts = []

    def respond(request):
        timeouts.append(request.extensions["timeout"]["read"])
        return httpx.Response(200, json={"data": {}})

    search = LiveGraphClient(base="https://graph.invalid")
    other = GraphClient(base_url="https://graph.invalid", transport=httpx.MockTransport(respond))
    try:
        # The same client serves Search and the skills and conversion builds.
        graph = search._client._ours._transport
        monkeypatch.setattr(graph._client._transport, "handle_request", respond)
        graph.post("/v2/node", {})
        with interactive_graph_reads():
            graph.post("/v2/node", {})
            other._transport.post("/v2/node", {})
        graph.post("/v2/node", {})
    finally:
        search.close()
        other.close()
    assert timeouts[0] == timeouts[2] == timeouts[3] == 30
    assert 0 < timeouts[1] <= 2.5


def test_other_clients_ignore_search_rollout_settings(monkeypatch) -> None:
    monkeypatch.setenv("DFO_GRAPH_HEDGE_P90_MS", "malformed")
    graph = GraphClient(base_url="https://graph.invalid")
    graph.close()


def test_primary_slots_are_per_client_and_queue_time_is_not_a_transport_cut() -> None:
    one = ReadPolicy(bound_reads=True, slots=1)
    two = ReadPolicy(bound_reads=True, slots=1)
    release, started = Event(), Event()

    def hold(end):
        started.set()
        release.wait(5)
        return "held"

    try:
        with ThreadPoolExecutor(max_workers=1) as callers:
            pending = callers.submit(one.run, "/v2/node", None, hold, GraphDeadlineExceededError)
            try:
                assert started.wait(2)
                assert (
                    two.run(
                        "/v2/node", monotonic() + 1, lambda end: "other", GraphDeadlineExceededError
                    )
                    == "other"
                )
                with pytest.raises(GraphDeadlineExceededError, match="admission") as error:
                    one.run(
                        "/v2/node",
                        monotonic() + 0.01,
                        lambda end: "queued",
                        GraphDeadlineExceededError,
                    )
                assert not error.value.read_budget_exhausted
            finally:
                release.set()
            assert pending.result() == "held"
    finally:
        one.close()
        two.close()


@pytest.mark.parametrize(
    "error", [GraphReadError("missing", upstream_status=404), FrontDoorRefused("/v2/node")]
)
def test_definitive_primary_error_ends_a_hedged_read(error) -> None:
    policy = ReadPolicy(bound_reads=True, hedge_p90_ms={"/v2/node": 10})
    sent, release = Event(), Event()
    calls = []

    def read(end):
        calls.append(end)
        if len(calls) == 1:
            assert sent.wait(1)
            raise error
        sent.set()
        release.wait(2)
        return "late"

    try:
        with pytest.raises(type(error)) as raised:
            policy.run("/v2/node", monotonic() + 1.5, read, GraphDeadlineExceededError)
        assert raised.value is error
    finally:
        release.set()
        policy.close()


def test_unavailable_primary_leaves_a_live_hedge_in_play() -> None:
    policy = ReadPolicy(bound_reads=True, hedge_p90_ms={"/v2/node": 10})
    sent = Event()
    calls = []

    def read(end):
        calls.append(end)
        if len(calls) == 1:
            assert sent.wait(1)
            raise GraphReadError("unavailable", upstream_status=503)
        sent.set()
        return "healthy"

    try:
        assert policy.run("/v2/node", None, read, GraphDeadlineExceededError) == "healthy"
    finally:
        policy.close()


def test_transport_cut_on_required_members_warns_on_both_resubmit_doors() -> None:
    failure = GraphDeadlineFailure("graph budget expired")
    failure.read_budget_exhausted = True
    graph = cast(EngineGraphClient, _GroupGraph(("a",), fail="members", error=failure))
    payload = _group_payload()
    recorded = AskedSet(
        role="observationAbout", group=payload.entity_groups["observationAbout"], members=["a"]
    )
    with recording_degraded_reads() as lost:
        assert resubmit_named_groups(payload, graph=graph, deadline=None) == ()
        assert confirmed_named_sets([recorded], graph=graph, deadline=None) == [None]
    assert lost.reads == ["named group members", "named set members"]
    assert lost.degraded and not lost.storable


def test_admission_without_deadline_expires_and_close_wakes_waiters() -> None:
    policy = ReadPolicy(bound_reads=True, slots=1)
    release, started = Event(), Event()

    def hold(end):
        started.set()
        release.wait(5)
        return "held"

    with ThreadPoolExecutor(max_workers=2) as callers:
        pending = callers.submit(policy.run, "/v2/node", None, hold, GraphDeadlineExceededError)
        try:
            assert started.wait(2)
            with pytest.raises(GraphDeadlineExceededError, match="admission") as error:
                policy.run(
                    "/v2/node", None, hold, GraphDeadlineExceededError, admission_timeout=0.01
                )
            assert not error.value.read_budget_exhausted
            waiter = callers.submit(policy.run, "/v2/node", None, hold, GraphDeadlineExceededError)
            policy.close()
            with pytest.raises(RuntimeError, match="closed"):
                waiter.result(timeout=1)
        finally:
            release.set()
            policy.close()
        assert pending.result() == "held"


@pytest.mark.parametrize("capped", [False, True])
def test_losing_attempt_stops_on_next_chunk(monkeypatch, capped) -> None:
    monkeypatch.setenv("DFO_GRAPH_BOUND_READS", "true")
    monkeypatch.setenv("DFO_GRAPH_HEDGE_P90_MS", '{"/v2/node":50}')
    release, closed, extra = Event(), Event(), Event()
    calls = []

    class Slow(httpx.SyncByteStream):
        def __iter__(self):
            yield b"{"
            release.wait(3)
            yield b"}"
            extra.set()

        def close(self):
            closed.set()

    def respond(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(200, stream=Slow())
        return httpx.Response(200, json={"fast": True})

    graph = GraphClient(
        base_url="https://graph.invalid",
        interactive_reads=True,
        transport=httpx.MockTransport(respond),
    )
    try:
        with interactive_graph_reads():
            result = graph._transport.post_node(
                {}, deadline=monotonic() + 1, max_bytes=100 if capped else None
            )
        assert result == {"fast": True}
        release.set()
        assert closed.wait(1)
        assert not extra.is_set()
    finally:
        release.set()
        graph.close()


@pytest.mark.parametrize("parts", [1, 2])
def test_posted_set_cut_marks_resubmit_done(monkeypatch, parts) -> None:
    from dfo_apis.search.models.doors.request import ResubmitIdentityEntry
    from dfo_apis.search.models.parts.asked import AskedQuestion, PartAsked
    from dfo_apis.search.resolve.grounding import resubmit_request
    from tests.apis.search.service.entry import test_dataset_resubmit_trailing as trailing

    recorded = AskedSet(
        role="observationAbout",
        group=_group_payload().entity_groups["observationAbout"],
        members=["a"],
    )

    def entry(**kwargs):
        asked = PartAsked(window="all", question=AskedQuestion(named_sets=[recorded]))
        return ResubmitIdentityEntry(
            **kwargs, asked=asked if kwargs["variable_text"] == "GDP 0" else None
        )

    def cut(*args, **kwargs):
        failure = GraphDeadlineFailure("graph budget expired")
        failure.read_budget_exhausted = True
        raise failure

    monkeypatch.setattr(trailing, "ResubmitIdentityEntry", entry)
    monkeypatch.setattr(resubmit_request, "_graph_members", cut)
    regions = [trailing.stub_region(None) for _ in range(parts)]
    _, done = trailing._run(regions, deadline=monotonic() + 30, stream=True)
    assert [event.degraded_leg for event in done] == [True]
