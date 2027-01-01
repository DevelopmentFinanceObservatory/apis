from __future__ import annotations

import asyncio

import pytest

from dfo_apis.search.binding.stated_words_read import StatedWordsOutput
from dfo_apis.search.models.parts.warning_codes import RETRIEVAL_SCORE_WEAK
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


class _FixedBindLLM:
    async def generate_structured(self, *, prompt, system, schema):
        if schema is StatedWordsOutput:
            return NO_RATING
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(0, also_plausible=None), None


_SV = "Count_Person"

_NODES: dict = {
    _SV: {
        "label": "Count Person",
        "type": "StatisticalVariable",
        "arcs": {
            "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
            "name": {"nodes": [{"value": "Count Person"}]},
            "populationType": {"nodes": [{"dcid": "Person"}]},
            "measuredProperty": {"nodes": [{"dcid": "count"}]},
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


def _run(cosine_score: float | None) -> RegionResult:
    detect_entry: dict = {"svs": [_SV]}
    if cosine_score is not None:
        detect_entry["cosine_scores"] = [cosine_score]

    detect: dict = {"exports": detect_entry}
    graph = FakeGraph(nodes=_NODES, detect=detect, resolve=_RESOLVE, obs={})

    return asyncio.run(
        resolve_variable(
            "exports",
            identity_version="spec1",
            entities=["Kenya"],
            date_request=None,
            detect_query="exports",
            role_query="exports Kenya",
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=_FixedBindLLM(),
            base_timing={},
            sdmx=FakeSdmxClient(observations={}, availability={}),
            coverage=empty_coverage_snapshot(),
        )
    )


def test_weak_score_fires():
    result = _run(cosine_score=0.70)
    assert any(w.code == RETRIEVAL_SCORE_WEAK for w in result.warnings)


def test_clean_score_silent():
    result = _run(cosine_score=0.80)
    assert not any(w.code == RETRIEVAL_SCORE_WEAK for w in result.warnings)


def test_sentinel_1_0_silent():
    result = _run(cosine_score=None)
    assert not any(w.code == RETRIEVAL_SCORE_WEAK for w in result.warnings)


_TOPIC = "dc/topic/Exports"
_WEAK_RECALL = "Count_Household"


def _run_expansion(topic_score: float, *, weak_recall_score: float | None = None) -> RegionResult:
    nodes: dict = {
        **_NODES,
        _TOPIC: {
            "arcs": {
                "relevantVariable": {"nodes": [{"dcid": _SV, "types": ["StatisticalVariable"]}]}
            }
        },
        _WEAK_RECALL: {
            "label": "Count Household",
            "type": "StatisticalVariable",
            "arcs": {
                "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
                "name": {"nodes": [{"value": "Count Household"}]},
                "populationType": {"nodes": [{"dcid": "Household"}]},
                "measuredProperty": {"nodes": [{"dcid": "count"}]},
                "statType": {"nodes": [{"dcid": "measuredValue"}]},
            },
        },
    }
    svs, scores = [_TOPIC], [topic_score]
    if weak_recall_score is not None:
        svs.append(_WEAK_RECALL)
        scores.append(weak_recall_score)
    detect: dict = {"exports": {"svs": svs, "cosine_scores": scores}}
    graph = FakeGraph(nodes=nodes, detect=detect, resolve=_RESOLVE, obs={})
    return asyncio.run(
        resolve_variable(
            "exports",
            identity_version="spec1",
            entities=["Kenya"],
            date_request=None,
            detect_query="exports",
            role_query="exports Kenya",
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=_FixedBindLLM(),
            base_timing={},
            sdmx=FakeSdmxClient(observations={}, availability={}),
            coverage=empty_coverage_snapshot(),
        )
    )


def test_weak_expansion_root_fires():
    result = _run_expansion(topic_score=0.70)
    assert any(w.code == RETRIEVAL_SCORE_WEAK for w in result.warnings)


def test_strong_expansion_root_silent():
    result = _run_expansion(topic_score=0.80)
    assert not any(w.code == RETRIEVAL_SCORE_WEAK for w in result.warnings)


def test_weak_root_warns_under_a_capped_rank():
    result = _run_expansion(topic_score=0.70, weak_recall_score=0.60)
    assert result.no_data_reason != "variable_not_resolved"
    assert any(w.code == RETRIEVAL_SCORE_WEAK for w in result.warnings)


def test_strong_root_stays_silent_under_a_capped_rank():
    result = _run_expansion(topic_score=0.80, weak_recall_score=0.60)
    assert result.no_data_reason != "variable_not_resolved"
    assert not any(w.code == RETRIEVAL_SCORE_WEAK for w in result.warnings)
