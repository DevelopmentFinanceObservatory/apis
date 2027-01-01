from __future__ import annotations

import asyncio

import pytest

from dfo_apis.search.binding.stated_words_read import StatedWordsOutput
from dfo_apis.search.runtime.config import settings
from search.engine.region.pipeline import resolve_variable
from search.engine.region.result import RegionResult
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._replies import NO_RATING
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_SV_WEAK = "Count_Person_WeakSignalMetric"
_SV_STRONG = "Amount_EconomicActivity_StrongSignalMetric"

_WEAK_LABEL = "Weak Signal Metric"
_STRONG_LABEL = "Strong Signal Metric"

_NODES: dict = {
    _SV_WEAK: {
        "label": _WEAK_LABEL,
        "type": "StatisticalVariable",
        "arcs": {
            "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
            "name": {"nodes": [{"value": _WEAK_LABEL}]},
            "populationType": {"nodes": [{"dcid": "Person"}]},
            "measuredProperty": {"nodes": [{"dcid": "count"}]},
            "statType": {"nodes": [{"dcid": "measuredValue"}]},
        },
    },
    _SV_STRONG: {
        "label": _STRONG_LABEL,
        "type": "StatisticalVariable",
        "arcs": {
            "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
            "name": {"nodes": [{"value": _STRONG_LABEL}]},
            "populationType": {"nodes": [{"dcid": "EconomicActivity"}]},
            "measuredProperty": {"nodes": [{"dcid": "amount"}]},
            "statType": {"nodes": [{"dcid": "measuredValue"}]},
        },
    },
    "country/KEN": {
        "label": "Kenya",
        "type": "Country",
        "arcs": {
            "typeOf": {"nodes": [{"dcid": "Country"}]},
            "name": {"nodes": [{"value": "Kenya"}]},
        },
    },
}

_RESOLVE: dict = {"Kenya": "country/KEN"}

# Derived from `settings().unknown_score_threshold`, so recalibrating it keeps these tests
# meaningful.
_BELOW_THRESHOLD = settings().unknown_score_threshold - 0.1
_ANOTHER_BELOW_THRESHOLD = settings().unknown_score_threshold - 0.2
_AT_OR_ABOVE_THRESHOLD = settings().unknown_score_threshold + 0.1


class _UnreachableLLM:
    async def generate_structured(self, **_kwargs):
        raise AssertionError("bind_universal must not run once the pipeline has already dead-ended")


class _RecordingBindLLM:
    def __init__(self):
        self.prompts: list[str] = []

    async def generate_structured(self, *, prompt, system, schema):
        if schema is StatedWordsOutput:
            return NO_RATING
        assert schema.__name__ == "_UniversalBindOutput"
        self.prompts.append(prompt)
        return elected_reply(0, also_plausible=None), None


def _run_mixed_shapes() -> tuple[RegionResult, _RecordingBindLLM]:
    detect_query = "mixed confidence signal metric"
    detect = {
        detect_query: {
            "svs": [_SV_STRONG, _SV_WEAK],
            "cosine_scores": [_AT_OR_ABOVE_THRESHOLD, _BELOW_THRESHOLD],
        }
    }
    graph = FakeGraph(nodes=_NODES, detect=detect, resolve=_RESOLVE, obs={})
    llm = _RecordingBindLLM()
    result = asyncio.run(
        resolve_variable(
            detect_query,
            identity_version="spec1",
            entities=["Kenya"],
            date_request=None,
            detect_query=detect_query,
            role_query=f"{detect_query} in Kenya",
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=llm,
            base_timing={},
            sdmx=FakeSdmxClient(observations={}, availability={}),
            coverage=empty_coverage_snapshot(),
        )
    )
    return result, llm


class TestMixedShapesEligibilityIsPerShape:
    """Each shape is filtered independently, not gated on the pool's best or first shape."""

    def test_proceeds_past_the_gate(self):
        result, _llm = _run_mixed_shapes()
        assert result.no_data_reason != "variable_not_resolved"

    def test_only_the_qualifying_shape_reaches_bind(self):
        _result, llm = _run_mixed_shapes()
        assert len(llm.prompts) == 1
        prompt = llm.prompts[0]
        assert "CANDIDATE SHAPES (1 total)" in prompt
        assert _STRONG_LABEL in prompt
        assert _WEAK_LABEL not in prompt


def _run_all_below_threshold() -> RegionResult:
    detect_query = "uniformly weak signal metric"
    detect = {
        detect_query: {
            "svs": [_SV_STRONG, _SV_WEAK],
            "cosine_scores": [_BELOW_THRESHOLD, _ANOTHER_BELOW_THRESHOLD],
        }
    }
    graph = FakeGraph(nodes=_NODES, detect=detect, resolve=_RESOLVE, obs={})
    return asyncio.run(
        resolve_variable(
            detect_query,
            identity_version="spec1",
            entities=[],
            date_request=None,
            detect_query=detect_query,
            role_query=detect_query,
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=_UnreachableLLM(),
            base_timing={},
            sdmx=FakeSdmxClient(observations={}, availability={}),
            coverage=empty_coverage_snapshot(),
        )
    )


class TestAllShapesBelowThresholdDeadEnds:
    def test_status_is_no_data_variable_not_resolved(self):
        result = _run_all_below_threshold()
        assert result.status == "no_data"
        assert result.no_data_reason == "variable_not_resolved"
        assert result.status != "candidates"

    def test_bind_and_materialise_never_run(self):
        result = _run_all_below_threshold()
        assert "bind" not in result.timing_by_step
        assert "materialise" not in result.timing_by_step
        assert "answer" not in result.timing_by_step


_BELOW_RECALL_FLOOR = settings().recall_score_floor / 2


def _run_recall_floor_empties_pool() -> RegionResult:
    detect_query = "unresolvable noise metric"
    detect = {detect_query: {"svs": ["sv/PureNoise"], "cosine_scores": [_BELOW_RECALL_FLOOR]}}
    graph = FakeGraph(nodes={}, detect=detect, resolve={}, obs={})
    return asyncio.run(
        resolve_variable(
            detect_query,
            identity_version="spec1",
            entities=[],  # no entity named in this query
            date_request=None,
            detect_query=detect_query,
            role_query=detect_query,
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=_UnreachableLLM(),
            base_timing={},
            sdmx=FakeSdmxClient(observations={}, availability={}),
            coverage=empty_coverage_snapshot(),
        )
    )


class TestRecallFloorEmptiesPoolDeadEnds:
    def test_status_is_no_data_variable_not_resolved(self):
        result = _run_recall_floor_empties_pool()
        assert result.status == "no_data"
        assert result.no_data_reason == "variable_not_resolved"
        assert result.status != "candidates"

    def test_bind_and_materialise_never_run(self):
        result = _run_recall_floor_empties_pool()
        assert "bind" not in result.timing_by_step
        assert "materialise" not in result.timing_by_step
        assert "answer" not in result.timing_by_step
