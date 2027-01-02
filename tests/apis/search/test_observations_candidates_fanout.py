"""The candidates fan-out applies bound-unit checks and builds facet options for each surviving
candidate.
"""

from __future__ import annotations

import asyncio
import threading

import pytest

import search.engine.region.candidate_collapse as candidate_collapse
import search.engine.region.candidate_options as candidate_options_module
from dfo_apis.search.runtime.budgets.concurrency import scoped_concurrency
from dfo_apis.search.runtime.errors import GraphInfraError
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.graph import (
    GraphReader,
)
from search.engine.region.pipeline import resolve_variable
from search.engine.region.state import EngineOptions
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    materialise_double_from_obs,
)
from tests.data_tools.materialise.conftest import FakeGraphReader
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def _candidate_unit_std_arcs(label: str, *, pop_type: str, meas_prop: str) -> dict:
    return {
        "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
        "name": {"nodes": [{"value": label}]},
        "populationType": {"nodes": [{"dcid": pop_type}]},
        "measuredProperty": {"nodes": [{"dcid": meas_prop}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
    }


class _CandidateUnitBindLLM:
    def __init__(self, also_plausible: list[int], *, chosen_shape_index: int = 0):
        self._also_plausible = also_plausible
        self._chosen_shape_index = chosen_shape_index

    async def generate_structured(self, *, prompt, system, schema):
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(self._chosen_shape_index, also_plausible=self._also_plausible), None


_UNIT_CAND_SV_A = "Test_CandidateUnit_SV_A"
_UNIT_CAND_SV_B = "Test_CandidateUnit_SV_B"
UNIT_CAND_QUERY = "candidate unit test variable in Kenya"
_UNIT_CAND_NODES = {
    "country/KEN": {"label": "Kenya", "type": "Country"},
    _UNIT_CAND_SV_A: {
        "label": "Candidate unit SV A",
        "type": "StatisticalVariable",
        "arcs": _candidate_unit_std_arcs(
            "Candidate unit test variable A", pop_type="EconomicActivity", meas_prop="amountA"
        ),
    },
    _UNIT_CAND_SV_B: {
        "label": "Candidate unit SV B",
        "type": "StatisticalVariable",
        "arcs": _candidate_unit_std_arcs(
            "Candidate unit test variable B", pop_type="EconomicActivity", meas_prop="amountB"
        ),
    },
}
_UNIT_CAND_DETECT = {
    UNIT_CAND_QUERY: {
        "svs": [_UNIT_CAND_SV_A, _UNIT_CAND_SV_B],
        "cosine_scores": [0.9, 0.88],
    },
}
_BOTH_MATCH_USD_OBS = {
    f"{_UNIT_CAND_SV_A}|country/KEN": [
        {
            "earliestDate": "2020",
            "latestDate": "2020",
            "obsCount": 1,
            "provenanceId": "dc/base/SrcA",
            "unit": "CurrencyUSD",
            "dates": ["2020"],
            "values": [10.0],
        }
    ],
    f"{_UNIT_CAND_SV_B}|country/KEN": [
        {
            "earliestDate": "2020",
            "latestDate": "2020",
            "obsCount": 1,
            "provenanceId": "dc/base/SrcB",
            "unit": "CurrencyUSD",
            "dates": ["2020"],
            "values": [20.0],
        }
    ],
}
# SV_A has data only in EUR, not the bound USD, and SV_B has none, so SV_A is the lone survivor.
_LONE_SURVIVOR_WRONG_UNIT_OBS = {
    f"{_UNIT_CAND_SV_A}|country/KEN": [
        {
            "earliestDate": "2020",
            "latestDate": "2020",
            "obsCount": 1,
            "provenanceId": "dc/base/SrcA",
            "unit": "CurrencyEUR",
            "dates": ["2020"],
            "values": [10.0],
        }
    ],
}
# SV_B has data in Kenya only in EUR, which declares no conversion recipe, so the unit filter drops
# it.
LONE_SURVIVOR_MATCHED_UNIT_OBS = {
    f"{_UNIT_CAND_SV_A}|country/KEN": [
        {
            "earliestDate": "2020",
            "latestDate": "2020",
            "obsCount": 1,
            "provenanceId": "dc/base/SrcA",
            "unit": "CurrencyUSD",
            "dates": ["2020"],
            "values": [10.0],
        }
    ],
    f"{_UNIT_CAND_SV_B}|country/KEN": [
        {
            "earliestDate": "2020",
            "latestDate": "2020",
            "obsCount": 1,
            "provenanceId": "dc/base/SrcB",
            "unit": "CurrencyEUR",
            "dates": ["2020"],
            "values": [20.0],
        }
    ],
}


def run_candidate_unit(
    *,
    obs: dict,
    unit_text: str | None,
    also_plausible: list[int] | None = None,
    include_option_coverage: bool = False,
    include_observations: bool = False,
    graph: FakeGraph | None = None,
    materialise_graph: GraphReader | None = None,
):
    if graph is None:
        graph = FakeGraph(
            nodes=_UNIT_CAND_NODES,
            detect=_UNIT_CAND_DETECT,
            resolve={"Kenya": "country/KEN"},
            obs=obs,
        )
    _materialise_graph, materialise_sdmx = materialise_double_from_obs(obs)
    if materialise_graph is None:
        materialise_graph = _materialise_graph
        # The native currency match reads the unit's arcs, which the auto-built double lacks.
        # `CurrencyEUR` has no `conversionRecipe`, so a EUR facet under a bound USD request refuses.
        materialise_graph._arcs = {
            "CurrencyUSD": {"typeOf": ("CurrencyUnit",)},
            "CurrencyEUR": {"typeOf": ("CurrencyUnit",)},
        }
    return asyncio.run(
        resolve_variable(
            UNIT_CAND_QUERY,
            identity_version="spec1",
            entities=["Kenya"],
            date_request=None,
            detect_query=UNIT_CAND_QUERY,
            role_query=UNIT_CAND_QUERY,
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=_CandidateUnitBindLLM(also_plausible if also_plausible is not None else [1]),
            base_timing={},
            unit_text=unit_text,
            sdmx=FakeSdmxClient(observations={}, availability={}),
            coverage=empty_coverage_snapshot(),
            options=EngineOptions(
                include_option_coverage=include_option_coverage,
                include_observations=include_observations,
                materialise_graph=materialise_graph,
                materialise_sdmx=materialise_sdmx,
                rate_cache=RateTableCache(),
            ),
        )
    )


def test_candidates_bound_unit_carries_facets_unit_in_every_spec_identity():
    result = run_candidate_unit(obs=_BOTH_MATCH_USD_OBS, unit_text="US dollars")
    assert result.status == "candidates"
    assert len(result.specs) == 2

    baseline = run_candidate_unit(obs=_BOTH_MATCH_USD_OBS, unit_text=None)
    assert baseline.status == "candidates"
    bound_ids = {s.spec_id for s in result.specs}
    baseline_ids = {s.spec_id for s in baseline.specs}
    assert bound_ids.isdisjoint(baseline_ids), (
        "a bound unit request must mint different spec_ids than the same "
        "query without it -- facet_bindings feeds spec_id, so the two "
        "identities must never collide"
    )


def test_candidates_bound_unit_stamps_unit_lexicon_version_on_every_spec():
    result = run_candidate_unit(obs=_BOTH_MATCH_USD_OBS, unit_text="US dollars")
    assert result.status == "candidates"
    assert len(result.specs) == 2
    for spec in result.specs:
        assert spec.resolved.unit_lexicon_version is not None, (
            f"spec {spec.spec_id!r} missing unit_lexicon_version"
        )


def test_multi_candidate_response_skips_observations_when_requested():
    result = run_candidate_unit(
        obs=_BOTH_MATCH_USD_OBS,
        unit_text="US dollars",
        include_observations=True,
    )
    assert result.status == "candidates"
    assert all(spec.resolved.observations is None for spec in result.specs)


def test_candidates_lone_survivor_matched_unit_collapses_to_definite_with_facets():
    result = run_candidate_unit(obs=LONE_SURVIVOR_MATCHED_UNIT_OBS, unit_text="US dollars")
    assert result.status == "definite"
    spec = result.specs[0]
    assert spec.resolved.facets["unit"].ref == "CurrencyUSD"
    assert spec.resolved.facets["unit"].basis == "bound"


def test_candidates_lone_survivor_matched_unit_buffered_observations_keep_bound_basis():
    result = run_candidate_unit(
        obs=LONE_SURVIVOR_MATCHED_UNIT_OBS,
        unit_text="US dollars",
        include_observations=True,
    )
    assert result.status == "definite"
    spec = result.specs[0]
    assert spec.resolved.facets["unit"].ref == "CurrencyUSD"
    assert spec.resolved.facets["unit"].basis == "bound"
    assert spec.resolved.facets["unit"].request_basis is not None
    assert spec.resolved.observations is not None


def test_candidates_lone_survivor_wrong_unit_refuses_recipe_not_declared():
    result = run_candidate_unit(obs=_LONE_SURVIVOR_WRONG_UNIT_OBS, unit_text="US dollars")
    assert result.status == "unsupported", result
    assert result.unsupported is not None
    assert result.unsupported.code == "recipe_not_declared"
    assert result.unsupported.cause is not None
    assert result.unsupported.cause.code == "nominal_undeclared"


def test_candidates_bound_unit_graph_failure_raises_infra_error_not_definite():
    class _RaisingGraphReader(FakeGraphReader):
        def variable_facets_batch(
            self, *, stat_var, entities, needs_dates: bool = False, deadline: float | None = None
        ):
            raise GraphInfraError("graph down")

        def default_facet_policy(self, *, stat_var, axis):
            raise GraphInfraError("graph down")

    with pytest.raises(GraphInfraError):
        run_candidate_unit(
            obs=_BOTH_MATCH_USD_OBS,
            unit_text="US dollars",
            materialise_graph=_RaisingGraphReader(),
        )


def test_candidates_include_option_coverage_populates_facet_options_per_candidate():
    result = run_candidate_unit(
        obs=_BOTH_MATCH_USD_OBS,
        unit_text=None,
        include_option_coverage=True,
    )
    assert result.status == "candidates"
    assert len(result.specs) == 2
    for spec in result.specs:
        assert spec.resolved.facet_options, (
            f"expected facet_options for candidate spec {spec.spec_id!r}, got []"
        )
        axes = {fo.axis for fo in spec.resolved.facet_options}
        assert "unit" in axes


def test_a_lone_survivors_facet_options_include_its_unit():
    result = run_candidate_unit(
        obs=LONE_SURVIVOR_MATCHED_UNIT_OBS,
        unit_text="US dollars",
        include_option_coverage=True,
    )
    assert result.status == "definite"
    assert "unit" in {option.axis for option in result.specs[0].resolved.facet_options}


def test_a_lone_survivor_that_does_not_show_its_preview_reads_none(monkeypatch):
    monkeypatch.setattr(candidate_collapse, "shows_preview", lambda _read, _spec: False)

    result = run_candidate_unit(
        obs=LONE_SURVIVOR_MATCHED_UNIT_OBS, unit_text="US dollars", include_observations=True
    )

    assert result.specs[0].resolved.observations is None


def test_candidates_lone_survivor_cancellation_leaves_no_task_running(monkeypatch):
    """The facet probe blocks on an Event, so cancellation lands while it runs."""
    entered = threading.Event()
    release = threading.Event()

    def _blocking_maybe_build_facet_options(*args, **kwargs):
        entered.set()
        release.wait(timeout=5)
        return [], None

    monkeypatch.setattr(
        candidate_options_module, "_maybe_build_facet_options", _blocking_maybe_build_facet_options
    )

    async def _run() -> None:
        graph = FakeGraph(
            nodes=_UNIT_CAND_NODES,
            detect=_UNIT_CAND_DETECT,
            resolve={"Kenya": "country/KEN"},
            obs=LONE_SURVIVOR_MATCHED_UNIT_OBS,
        )
        materialise_graph, materialise_sdmx = materialise_double_from_obs(
            LONE_SURVIVOR_MATCHED_UNIT_OBS
        )
        materialise_graph._arcs = {
            "CurrencyUSD": {"typeOf": ("CurrencyUnit",)},
        }
        resolve_task = asyncio.create_task(
            resolve_variable(
                UNIT_CAND_QUERY,
                identity_version="spec1",
                entities=["Kenya"],
                date_request=None,
                detect_query=UNIT_CAND_QUERY,
                role_query=UNIT_CAND_QUERY,
                pac=True,
                graph=graph,
                resolver=make_resolver(graph),
                llm=_CandidateUnitBindLLM([1]),
                base_timing={},
                unit_text="US dollars",
                sdmx=FakeSdmxClient(observations={}, availability={}),
                coverage=empty_coverage_snapshot(),
                options=EngineOptions(
                    include_observations=True,
                    include_option_coverage=True,
                    materialise_graph=materialise_graph,
                    materialise_sdmx=materialise_sdmx,
                    rate_cache=RateTableCache(),
                ),
            )
        )
        deadline = asyncio.get_running_loop().time() + 5
        while not entered.is_set():
            if asyncio.get_running_loop().time() > deadline:
                raise AssertionError(
                    "the single-survivor branch never entered "
                    "_maybe_build_facet_options -- did the bound USD facet stop "
                    "matching the bound request?"
                )
            await asyncio.sleep(0)
        resolve_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await resolve_task
        release.set()
        assert asyncio.all_tasks() == {asyncio.current_task()}

    asyncio.run(_run())


_PURPOSE = "Test_CandidateUnit_HealthPurpose"
_PURPOSE_LABEL = "Candidate unit health purpose"


def _constrained_survivor_graph() -> FakeGraph:
    arcs = {
        **_candidate_unit_std_arcs(
            "Candidate unit test variable A", pop_type="EconomicActivity", meas_prop="amountA"
        ),
        "constraintProperties": {"nodes": [{"dcid": "crsPurpose"}]},
        "crsPurpose": {"nodes": [{"dcid": _PURPOSE}]},
    }
    return FakeGraph(
        nodes={
            **_UNIT_CAND_NODES,
            _UNIT_CAND_SV_A: {**_UNIT_CAND_NODES[_UNIT_CAND_SV_A], "arcs": arcs},
            _PURPOSE: {"label": _PURPOSE_LABEL},
        },
        detect=_UNIT_CAND_DETECT,
        resolve={"Kenya": "country/KEN"},
        obs=LONE_SURVIVOR_MATCHED_UNIT_OBS,
    )


def test_a_collapsed_survivor_labels_its_preview_from_its_member_facts():
    async def _run():
        graph = _constrained_survivor_graph()
        materialise_graph, materialise_sdmx = materialise_double_from_obs(
            LONE_SURVIVOR_MATCHED_UNIT_OBS
        )
        materialise_graph._arcs = {"CurrencyUSD": {"typeOf": ("CurrencyUnit",)}}
        async with scoped_concurrency():
            result = await resolve_variable(
                UNIT_CAND_QUERY,
                identity_version="spec1",
                entities=["Kenya"],
                date_request=None,
                detect_query=UNIT_CAND_QUERY,
                role_query=UNIT_CAND_QUERY,
                pac=True,
                graph=graph,
                resolver=make_resolver(graph),
                llm=_CandidateUnitBindLLM([1]),
                base_timing={},
                unit_text="US dollars",
                sdmx=FakeSdmxClient(observations={}, availability={}),
                coverage=empty_coverage_snapshot(),
                options=EngineOptions(
                    include_observations=True,
                    materialise_graph=materialise_graph,
                    materialise_sdmx=materialise_sdmx,
                    rate_cache=RateTableCache(),
                ),
            )
            assert result.status == "definite", result.no_data_reason
            return result.specs[0].resolved.observations

    observations = asyncio.run(_run())
    assert observations is not None
    (series,) = observations.series
    assert series.stat_var.label == _PURPOSE_LABEL
