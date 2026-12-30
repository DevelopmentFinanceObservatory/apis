"""A same-shape merge reads the graph once for its facet options: it judges them over the
merged probe, after the legs.

The labels, currency and price basis of its facets come from its parts, and a read of one no
part holds that is lost marks the answer degraded.
"""

from __future__ import annotations

import dataclasses

import pytest

from dfo_apis.search.models.request import (
    ParsedEntity,
    ParsedInput,
    ParsedPart,
    ResolveOptions,
    ResolveRequest,
)
from dfo_apis.search.runtime.response_cache import ResponseCache
from search.engine import same_shape
from search.engine.events import DoneEvent, ResponseEvent
from search.engine.region import option_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import member_walk_reader, offline_events, offline_resolve
from tests.fixtures import FakeGraph, FakeLLM

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def _request() -> ResolveRequest:
    return ResolveRequest(
        input=ParsedInput(
            parts=[
                ParsedPart(variable_text="fertility rate", entities=[ParsedEntity(text=place)])
                for place in ("Kenya", "Ethiopia")
            ]
        ),
        response_options=ResolveOptions(include_option_coverage=True),
    )


def test_the_merge_reads_facet_options_once(monkeypatch):
    reads: list[object] = []
    build = option_coverage._maybe_build_facet_options

    def _counted(probe, **kwargs):
        reads.append(probe)
        return build(probe, **kwargs)

    monkeypatch.setattr("search.engine.entry.multi._maybe_build_facet_options", _counted)

    response = offline_resolve(_request(), graph=FakeGraph(), llm=FakeLLM(), sdmx=FakeSdmxClient())

    first, second = response.parts
    assert first.spec.spec_id == second.spec.spec_id
    assert len(reads) == 1
    assert first.spec.resolved.facet_options


_UNIT = "dc/u/GraphOnlyCurrency"
"""A unit only the graph's currency units type as money."""


@pytest.mark.parametrize("held", [True, False], ids=["parts-hold-them", "no-part-holds-them"])
def test_a_merge_reads_only_the_facet_labels_no_part_holds(monkeypatch, held):
    """The graph fails from the merge on. The parts' labels, currency and price basis stand
    where they hold them. Where none does, the answer is degraded and no cache stores it."""
    graph = FakeGraph(currency_units={_UNIT: "EUR"})
    for key, facets in graph._obs.items():
        if key.startswith("FertilityRate"):
            graph._obs[key] = [{**facet, "unit": _UNIT} for facet in facets]
    graph._nodes[_UNIT] = {"label": "Graph-only currency", "type": "UnitOfMeasure"}
    stated = same_shape._with_plan_facets

    def over_a_failing_graph(*args, reads, **kwargs):
        down = dataclasses.replace(reads, graph=FakeGraph(raise_on_call=True))
        return stated(*args, reads=down, **kwargs)

    monkeypatch.setattr(same_shape, "_with_plan_facets", over_a_failing_graph)
    if not held:
        monkeypatch.setattr(
            same_shape, "_held_facets", lambda _group: same_shape._HeldFacets({}, {})
        )
    cache = ResponseCache()

    request = _request().model_copy(update={"response_options": ResolveOptions()})
    events = offline_events(
        request,
        graph=graph,
        materialise_graph=member_walk_reader(graph),
        sdmx=FakeSdmxClient(),
        response_cache=cache,
    )

    (response,) = [event.response for event in events if isinstance(event, ResponseEvent)]
    first, second = response.parts
    assert first.spec.spec_id == second.spec.spec_id
    unit = first.spec.resolved.facets["unit"]
    assert unit.ref == _UNIT
    assert (unit.label, unit.currency, unit.prices) == (
        ("Graph-only currency", "EUR", ["current"]) if held else (None, None, None)
    )
    (done,) = [event for event in events if isinstance(event, DoneEvent)]
    assert done.degraded_leg is not held
    assert (cache.stats().entries > 0) is held
