"""A read the engine lost behind an answer makes its part `partial` in a version 2 answer."""

from __future__ import annotations

import datetime

import pytest

from dfo_apis.search.models.request import ParsedEntity, ParsedInput, ParsedPart, ResolveRequest
from dfo_apis.search.runtime.errors import GraphInfraError
from dfo_apis.v2.answer.projection import ProjectionContext, project
from search.engine.events import DoneEvent, ResponseEvent
from tests.apis.search.support._harness import member_walk_reader, offline_events
from tests.apis.search.test_pool_election import OURS, QUERY, ElectLLM, _graph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


@pytest.mark.parametrize(
    ("status", "partial", "degraded"),
    [(None, False, False), (503, True, True), (403, False, True)],
    ids=["whole", "down", "refused"],
)
def test_a_part_whose_place_availability_read_was_lost_is_partial_when_it_may_answer_later(
    monkeypatch: pytest.MonkeyPatch, status: int | None, partial: bool, degraded: bool
) -> None:
    graph = _graph(data=(OURS,), un=())
    if status is not None:
        served = graph.observation_facets_batch
        failures = [GraphInfraError("the read failed", upstream_status=status)]

        def failing_once(*args, **kwargs):
            if failures:
                raise failures.pop()
            return served(*args, **kwargs)

        monkeypatch.setattr(graph, "observation_facets_batch", failing_once)

    part = ParsedPart(variable_text=QUERY, entities=[ParsedEntity(text="Kenya")])
    events = offline_events(
        ResolveRequest(input=ParsedInput(parts=[part])),
        graph=graph,
        llm=ElectLLM(OURS),
        materialise_graph=member_walk_reader(graph),
    )
    (response,) = [event.response for event in events if isinstance(event, ResponseEvent)]
    (done,) = [event for event in events if isinstance(event, DoneEvent)]
    context = ProjectionContext(release="r", as_of=datetime.date(2026, 12, 14))
    (projected,) = project(response, context=context)["parts"]

    assert projected["status"] == "definite"
    assert projected.get("partial", False) is partial
    assert done.degraded_leg is degraded
