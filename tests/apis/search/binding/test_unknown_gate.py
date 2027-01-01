from __future__ import annotations

import asyncio

import pytest

from dfo_apis.search.binding.bind import _UniversalBindOutput
from search.engine.region.pipeline import resolve_variable
from search.engine.region.result import RegionResult
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.fixtures import FakeGraph, FakeLLM, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_SV = "Count_Person_LeftHanded"

_NODES: dict = {
    _SV: {
        "label": "Count of left-handed persons",
        "type": "StatisticalVariable",
        "arcs": {
            "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
            "name": {"nodes": [{"value": "Count of left-handed persons"}]},
            "populationType": {"nodes": [{"dcid": "Person"}]},
            "measuredProperty": {"nodes": [{"dcid": "count"}]},
            "statType": {"nodes": [{"dcid": "measuredValue"}]},
        },
    },
    "country/FRA": {"label": "France", "type": "Country"},
}

_RESOLVE: dict = {"France": "country/FRA"}


class _DeclineLLM:
    async def generate_structured(self, *, prompt, system, schema):
        assert schema.__name__ == "_UniversalBindOutput"
        return _UniversalBindOutput(chosen_shape_index=0, ask="no reading is a rate"), None


def _run(cosine_score: float, llm=None) -> RegionResult:
    detect: dict = {"left-handedness rate": {"svs": [_SV], "cosine_scores": [cosine_score]}}
    graph = FakeGraph(nodes=_NODES, detect=detect, resolve=_RESOLVE, obs={})

    return asyncio.run(
        resolve_variable(
            "left-handedness rate",
            identity_version="spec1",
            entities=["France"],
            date_request=None,
            detect_query="left-handedness rate",
            role_query="left-handedness rate in France",
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=llm or FakeLLM(),
            base_timing={},
            sdmx=FakeSdmxClient(observations={}, availability={}),
            coverage=empty_coverage_snapshot(),
        )
    )


def test_below_threshold_returns_variable_not_resolved():
    result = _run(cosine_score=0.60)
    assert result.status == "no_data"
    assert result.no_data_reason == "variable_not_resolved"


def test_below_threshold_skips_materialise():
    result = _run(cosine_score=0.60)
    assert "materialise" not in result.timing_by_step
    assert "answer" not in result.timing_by_step


def test_at_or_above_threshold_refuses_a_rate_without_a_denominator_shape():
    result = _run(cosine_score=0.70, llm=_DeclineLLM())
    assert result.no_data_reason == "denominator_not_available"
    assert not result.flagged_match
