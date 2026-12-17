"""An unavailable-place carrier must pass through the bound-unit filter so the resolver can return
`NO_MEMBER_HAS_DATA_AT_PLACE`, not the generic `facet_not_available` refusal.

Two distinct shapes drive the candidates path. Neither has data, and the unavailable carrier alone
survives deduplication.
"""

from __future__ import annotations

import asyncio

import pytest

from dfo_apis.search.models.parts.warning_codes import (
    NO_MEMBER_HAS_DATA_AT_PLACE,
    PLACE_SCOPE_DEFAULTED,
)
from dfo_apis.search.reading.model_reads.quantity_read import QuantityOutput
from dfo_apis.search.resolve.grounding.state_records import EngineOptions
from dfo_apis.search.resolve.parts.pipeline import (
    resolve_variable,
)
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import sdmx_double
from tests.apis.search.support._quantity import NO_QUANTITY
from tests.data_tools.materialise.conftest import FakeGraphReader
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_DETECT_QUERY = "population count"
_SV_A = "TEST/AvailAtPlaceUnitFilter_PopulationA"
_SV_B = "TEST/AvailAtPlaceUnitFilter_PopulationB"
_EARTH_CHILDREN = {
    "Earth": {"Country": ["country/A1", "country/A2", "country/A3"]},
}


def _sv_arcs(label: str, *, meas_prop: str) -> dict:
    return {
        "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
        "name": {"nodes": [{"value": label}]},
        "populationType": {"nodes": [{"dcid": "Person"}]},
        "measuredProperty": {"nodes": [{"dcid": meas_prop}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
    }


_NODES: dict = {
    _SV_A: {
        "label": "Test Population A",
        "type": "StatisticalVariable",
        "arcs": _sv_arcs("Population count A", meas_prop="count"),
    },
    _SV_B: {
        "label": "Test Population B",
        "type": "StatisticalVariable",
        "arcs": _sv_arcs("Population count B", meas_prop="countAdult"),
    },
}
_DETECT: dict = {_DETECT_QUERY: {"svs": [_SV_A, _SV_B], "cosine_scores": [0.9, 0.85]}}


class _CandidatesBindLLM:
    """Elect shape 0 and send shape 1 through the candidates path, leaving `unplaced` out."""

    def __init__(self, unplaced: list[str]) -> None:
        self.unplaced = unplaced

    async def generate_structured(self, *, prompt, system, schema):
        if schema is QuantityOutput:
            return NO_QUANTITY
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(0, bindings=[], also_plausible=[1], unplaced=self.unplaced), None


def _run(unplaced: list[str]):
    graph = FakeGraph(
        nodes=_NODES,
        detect=_DETECT,
        resolve={},
        obs={},
        children=_EARTH_CHILDREN,
    )
    return asyncio.run(
        resolve_variable(
            _DETECT_QUERY,
            entities=[],
            date_request=None,
            detect_query=_DETECT_QUERY,
            role_query=_DETECT_QUERY,
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=_CandidatesBindLLM(unplaced),
            base_timing={},
            sdmx=FakeSdmxClient(observations={}, availability={}),
            unit_text="USD",
            coverage=empty_coverage_snapshot(),
            options=EngineOptions(
                # Empty role bindings skip unit selection. The client satisfies the request guard.
                materialise_graph=FakeGraphReader(),
                materialise_sdmx=sdmx_double(),
            ),
        )
    )


@pytest.mark.parametrize(
    ("unplaced", "reason", "gate", "trace"),
    [
        ([], "no_observations", NO_MEMBER_HAS_DATA_AT_PLACE, []),
        (["count"], "qualifier_not_bound", None, [("count", "no_vocabulary")]),
    ],
    ids=["every-word-placed", "unplaced-word"],
)
def test_the_flagged_unavailable_carrier_still_reports_no_member_has_data_at_place(
    unplaced, reason, gate, trace
):
    """The bound-unit filter must preserve the unavailable carrier so its specific refusal
    fires, with the carrier flagged. The refusal is judged on the carrier, and nothing
    departs. A word the carrier leaves unmet refuses `qualifier_not_bound` naming it, with
    no gate: definite assembly judges the answer before its no-data gates
    (`phase_answer._assemble_carve_outs`), as `NO_DATA_RESOLUTION_ORDER` ranks
    `qualifier_not_bound` before `no_observations`."""
    result = _run(unplaced)
    assert result.status == "no_data", result
    assert (result.no_data_reason, result.gate) == (reason, gate)
    assert result.flagged_match is not None and len(result.flagged_match) == 1
    assert any(w.code == PLACE_SCOPE_DEFAULTED for w in result.warnings)
    (carrier,) = result.flagged_match
    assert [(q.text, q.disposition) for q in carrier.resolved.trace.query_qualifiers] == trace
    assert [(q.text, q.disposition) for q in result.unbound_qualifiers] == trace
    assert [
        (fact.code, fact.asked)
        for fact in result.departure_facts.values()
        if fact.code == "measure_not_applied"
    ] == []
