from __future__ import annotations

import threading

import pytest

from dfo_apis.search.models.request import (
    RawTextInput,
    ResolveOptions,
    ResolveRequest,
)
from dfo_apis.search.models.spec.coverage import (
    CoverageExact,
)
from dfo_apis.search.retrieval.materialise.standard import standard_option_coverage
from search.engine.core import resolve_async
from search.engine.region import materialise_step as region_materialise_step
from search.engine.region import phase_answer as region_phase_answer
from search.engine.region.observations import dispatch as preview_dispatch
from tests.apis.search.support._axis_doubles import (
    TOTAL_POPULATION_INDIA_FAMILY,
    axis_confirming_reader,
)
from tests.apis.search.support._described import describe_request
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    materialise_double_from_obs,
    run_pinned,
    with_member_arcs,
)
from tests.fixtures import FakeGraph, FakeLLM

pytestmark = pytest.mark.usefixtures(
    "common_readings",
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_IND_OBS = {
    "Count_Person|country/IND": [
        {
            "earliestDate": "2020",
            "latestDate": "2022",
            "obsCount": 3,
            "provenanceId": "dc/base/WorldPopulationProspects",
            "observations": [
                {"date": "2020", "value": 100.0},
                {"date": "2021", "value": 101.0},
                {"date": "2022", "value": 102.0},
            ],
        }
    ],
}


def _india_materialise_double():
    return materialise_double_from_obs(_IND_OBS)


def _india_materialise_double_with_axes_confirmed():
    graph, sdmx = _india_materialise_double()
    return axis_confirming_reader(*TOTAL_POPULATION_INDIA_FAMILY, inner=graph), sdmx


def _india_request(options: ResolveOptions | None = None) -> ResolveRequest:
    return ResolveRequest(
        input=RawTextInput(query="total population India"), response_options=options
    )


def test_buffered_definite_spec_gets_inline_observations_matching_coverage():
    graph = FakeGraph(obs=_IND_OBS)
    materialise_graph, materialise_sdmx = _india_materialise_double()
    result = run_pinned(
        resolve_async(
            _india_request(ResolveOptions(include_observations=True)),
            identity_version="spec1",
            graph=graph,
            llm=FakeLLM(),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
        )
    ).parts[0]
    assert result.status == "definite"
    spec = result.spec
    assert spec.resolved.observations is not None
    assert spec.resolved.observations.truncated is False
    assert spec.resolved.observations.total_obs == 3
    series = spec.resolved.observations.series[0]
    assert series.stat_var.ref == spec.resolved.members[0].ref.ref
    assert [e.ref for e in series.entities] == ["country/IND"]
    assert isinstance(spec.resolved.coverage, CoverageExact)
    assert spec.resolved.coverage.observation_count == spec.resolved.observations.total_obs
    values = [p.value for p in series.points]
    assert values == [100.0, 101.0, 102.0]


def test_include_observations_defaults_off_without_extra_fetches(monkeypatch):
    # Facet options read dated facets for every answer, so they are stubbed to count only what
    # observations add.
    monkeypatch.setattr(
        region_phase_answer, "_maybe_build_facet_options", lambda *_args, **_kwargs: ([], None)
    )

    class _CountingGraph(FakeGraph):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.needs_dates_calls = 0

        def observation_facets_batch(self, stat_vars, entities, needs_dates=False, **kwargs):
            if needs_dates:
                self.needs_dates_calls += 1
            return super().observation_facets_batch(
                stat_vars, entities, needs_dates=needs_dates, **kwargs
            )

    graph = _CountingGraph(obs=_IND_OBS)
    materialise_graph, materialise_sdmx = _india_materialise_double()
    result = run_pinned(
        resolve_async(
            _india_request(),
            identity_version="spec1",
            graph=graph,
            llm=FakeLLM(),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
        )
    ).parts[0]
    assert result.status == "definite"
    assert result.spec.resolved.observations is None
    assert graph.needs_dates_calls == 0


def test_include_observations_true_coverage_probe_also_uses_needs_dates_true(monkeypatch):
    """Both fetches must use `needs_dates=True` so the `LiveGraphClient` cache key matches and no
    duplicate POST is sent. Recording starts at `materialise()` to leave out the existence probe.
    """
    from dfo_apis.search.retrieval.clients.graph import force_full_facets_var
    from dfo_apis.search.retrieval.graph_reads.related import NO_RELATED
    from search.engine.region import related_read

    # Related-measures reads fetch other StatVars' facets, which the answer never reads again.
    monkeypatch.setattr(related_read, "read_related", lambda **_kwargs: NO_RELATED)

    class _RecordingGraph(FakeGraph):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.effective_needs_dates_seen: list[bool] = []

        def observation_facets_batch(self, stat_vars, entities, needs_dates=False, **kwargs):
            self.effective_needs_dates_seen.append(needs_dates or force_full_facets_var.get())
            return super().observation_facets_batch(
                stat_vars, entities, needs_dates=needs_dates, **kwargs
            )

    graph = _RecordingGraph(obs=_IND_OBS)
    materialise_graph, materialise_sdmx = _india_materialise_double()

    real_materialise = region_materialise_step.materialise

    def _materialise_from_here(*args, **kwargs):
        graph.effective_needs_dates_seen.clear()
        return real_materialise(*args, **kwargs)

    monkeypatch.setattr(region_materialise_step, "materialise", _materialise_from_here)

    result = run_pinned(
        resolve_async(
            _india_request(ResolveOptions(include_observations=True)),
            identity_version="spec1",
            graph=graph,
            llm=FakeLLM(),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
        )
    ).parts[0]
    assert result.status == "definite"
    assert result.spec.resolved.observations is not None
    assert graph.effective_needs_dates_seen, "expected at least one observation_facets_batch call"
    assert all(graph.effective_needs_dates_seen), (
        "expected every observation_facets_batch call to have an effective "
        "needs_dates=True once include_observations is on for a dateless query; "
        f"got {graph.effective_needs_dates_seen}"
    )


def test_buffered_observations_fetch_overlaps_slot_options_coverage_probe(monkeypatch):
    real_option_coverage = standard_option_coverage
    real_build_observations = preview_dispatch._build_observations
    barrier = threading.Barrier(2, timeout=5)

    def _barrier_option_coverage(*args, **kwargs):
        barrier.wait()
        return real_option_coverage(*args, **kwargs)

    def _barrier_build_observations(*args, **kwargs):
        barrier.wait()
        return real_build_observations(*args, **kwargs)

    monkeypatch.setattr(
        "search.engine.region.option_coverage.standard_option_coverage", _barrier_option_coverage
    )
    monkeypatch.setattr(preview_dispatch, "_build_observations", _barrier_build_observations)

    result = run_pinned(
        resolve_async(
            ResolveRequest(
                input=RawTextInput(query="fertility rate in Kenya"),
                response_options=ResolveOptions(
                    include_observations=True, include_option_coverage=True
                ),
            ),
            identity_version="spec1",
            graph=FakeGraph(),
            llm=FakeLLM(),
            sdmx=FakeSdmxClient(),
        )
    )
    assert result.parts[0].status == "definite"


def test_resubmit_buffered_gets_inline_observations():
    graph = FakeGraph(obs=_IND_OBS)
    materialise_graph, materialise_sdmx = _india_materialise_double_with_axes_confirmed()
    base = run_pinned(
        resolve_async(
            _india_request(),
            identity_version="spec1",
            graph=graph,
            llm=FakeLLM(),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
        )
    ).parts[0]
    assert base.status == "definite"
    spec = base.spec

    resubmit_req = describe_request(
        spec.definition.identity, ResolveOptions(include_observations=True)
    )
    r = run_pinned(
        resolve_async(
            resubmit_req,
            identity_version="spec1",
            graph=graph,
            llm=FakeLLM(),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            materialise_graph=with_member_arcs(materialise_graph, graph),
            materialise_sdmx=materialise_sdmx,
        )
    ).parts[0]
    assert r.status == "definite"
    assert r.spec.resolved.observations is not None
    assert r.spec.resolved.observations.total_obs == 3
