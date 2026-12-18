"""Graph read caps must never turn missing evidence into cached answers."""

import asyncio
from unittest.mock import MagicMock, patch

import pytest

from dfo_apis.search.retrieval.clients.materialise_bridge import observation_facets_via_materialise
from dfo_apis.search.runtime.degraded_reads import (
    ReadBudget,
    fail_open_reads,
    recording_degraded_reads,
)
from dfo_apis.search.runtime.errors import GraphDeadlineFailure, graph_read_cut
from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError
from search.engine.region.phase_rank_bind import _read_denominators
from tests.apis.search.support._reading import HEALTH_ODA, script_readings
from tests.apis.search.test_app import make_client
from tests.fixtures import FakeGraph

# Whole answers compare equal only when each has its related measures, and a read past its
# deadline is dropped with no flag. A loaded runner can spend over the default second on it.
_RELATED_DEADLINE_S = 30.0


def _cut() -> GraphDeadlineExceededError:
    error = GraphDeadlineExceededError("graph cap elapsed")
    error.read_budget_exhausted = True
    return error


def test_graph_cap_inside_longer_optional_scope_keeps_answer_unwarned_and_unstorable():
    budget = ReadBudget.from_now(30, request_deadline=None)
    error = _cut()
    assert budget.ran_out(error)
    assert not budget.ran_out(GraphDeadlineExceededError())
    with (
        recording_degraded_reads() as lost,
        fail_open_reads("nearest-real suggestions", budget_s=3),
    ):
        raise error
    assert lost.cut == ["nearest-real suggestions"]
    assert not lost.degraded
    assert not lost.storable


def test_facet_bridge_preserves_graph_cut_as_search_failure():
    graph = MagicMock()
    graph.observation_facets_batch_many.side_effect = _cut()
    with pytest.raises(GraphDeadlineFailure) as raised:
        observation_facets_via_materialise(
            stat_vars=["Count_Person"], entities=["country/KEN"], materialise_graph=graph
        )
    assert graph_read_cut(raised.value)
    assert raised.value.__cause__ is graph.observation_facets_batch_many.side_effect


def test_optional_denominator_cut_disallows_cache_even_if_no_denominator_is_selected():
    state = MagicMock()
    state.quantity_requirement.named = False
    failure = GraphDeadlineFailure.from_cut(_cut())
    with (
        recording_degraded_reads() as lost,
        patch("search.engine.region.phase_rank_bind.read_denominators", side_effect=failure),
    ):
        asyncio.run(_read_denominators(state, []))
    assert state.denominator_read_failure is failure
    assert not lost.degraded
    assert not lost.storable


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


def test_optional_transport_cut_preserves_the_answer_and_bypasses_both_cache_layers(
    search_settings,
):
    from dfo_apis.search.runtime.response_cache import ResponseCache
    from tests.apis.search.test_response_cache_e2e import _buffered

    search_settings(related_measures_timeout_s=_RELATED_DEADLINE_S)

    async def capped(result, graph, *, deadline):
        with fail_open_reads("withheld re-read", budget_s=3):
            raise _cut()
        return result

    clean, _ = _buffered(None)
    cache = ResponseCache()
    with patch("search.engine.region.pipeline.with_withheld_warning", side_effect=capped) as read:
        for _ in range(2):
            answer, done = _buffered(cache)
            assert answer == clean
            assert not done.degraded_leg and not done.timed_out
            assert not done.warnings
    assert read.await_count == 2
    assert cache.stats().entries == 0


def test_required_cut_before_fanout_is_retryable():
    from dfo_apis.search.runtime.errors import served_problem

    problem = served_problem(_cut())
    assert problem.status == 503
    assert problem.retryable
    assert problem.code == "service_unavailable"
