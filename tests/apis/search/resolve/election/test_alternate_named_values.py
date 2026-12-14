"""An alternate reading keeps the concept values of the elected reading.

The model can list a shape of another measure as also plausible: GNI at purchasing power
parity for a question that names GDP. A shape whose every member holds another value on a
concept property the elected reading holds is not offered as a candidate, and a lower
price basis of the elected measure gives way to it once the elected shape has data.
"""

from __future__ import annotations

import asyncio

import pytest

from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.reading.matches.quantity import quantity_requirement
from dfo_apis.search.reading.model_reads.quantity_read import QuantityOutput
from dfo_apis.search.resolve.election.alternate_guard import (
    AlternateJudge,
    offered_alternates,
    query_pins,
)
from dfo_apis.search.resolve.parts.pipeline import resolve_variable
from dfo_apis.search.retrieval.graph_reads.derive import derive_shapes
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._quantity import NO_QUANTITY
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_QUERY = "GDP in Kenya"
_NOMINAL_GDP = "NominalGdpNamedValueGuard"
_REAL_GDP = "RealGdpNamedValueGuard"
_PPP_GNI = "PppGniNamedValueGuard"
_ESTIMATED_GDP = "EstimatedGdpNamedValueGuard"
_OBS = [{"earliestDate": "2015", "latestDate": "2022", "obsCount": 5}]


def _node(label: str, *, qualifier: str, activity: str) -> dict:
    return {
        "label": label,
        "type": "StatisticalVariable",
        "arcs": {
            "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
            "name": {"nodes": [{"value": label}]},
            "populationType": {"nodes": [{"dcid": "EconomicActivity"}]},
            "measuredProperty": {"nodes": [{"dcid": "amount"}]},
            "statType": {"nodes": [{"dcid": "measuredValue"}]},
            "measurementQualifier": {"nodes": [{"dcid": qualifier}]},
            "constraintProperties": {"nodes": [{"dcid": "activitySource"}]},
            "activitySource": {"nodes": [{"dcid": activity}]},
        },
    }


_NODES = {
    "country/KEN": {"label": "Kenya", "type": "Country"},
    _NOMINAL_GDP: _node(
        "Nominal gross domestic product", qualifier="Nominal", activity="GrossDomesticProduction"
    ),
    _REAL_GDP: _node(
        "Real gross domestic product", qualifier="RealValue", activity="GrossDomesticProduction"
    ),
    _PPP_GNI: _node(
        "Gross national income at purchasing power parity",
        qualifier="PurchasingPowerParity",
        activity="GrossNationalIncome",
    ),
    _ESTIMATED_GDP: _node(
        "Estimated gross domestic product",
        qualifier="Estimated",
        activity="GrossDomesticProduction",
    ),
}


class _NamesGdpLLM:
    """Elects shape 0, binds the activity the query names, and lists every other shape as
    also plausible."""

    def __init__(self, *, evidence: str = "mentioned") -> None:
        self._evidence = evidence

    async def generate_structured(self, *, prompt, system, schema):
        if schema is QuantityOutput:
            return NO_QUANTITY
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(
            0,
            bindings=[
                SlotBindingDraft(
                    axis="what",
                    property_dcid="activitySource",
                    kind="value",
                    value_dcids=["GrossDomesticProduction"],
                    evidence=self._evidence,  # ty: ignore[invalid-argument-type]
                )
            ],
            also_plausible=[1, 2],
        ), None


def _run(svs: list[str], *, llm=None):
    graph = FakeGraph(
        nodes=_NODES,
        detect={_QUERY: {"svs": svs, "cosine_scores": [0.9, 0.7, 0.5][: len(svs)]}},
        resolve={"Kenya": "country/KEN"},
        obs={f"{sv}|country/KEN": _OBS for sv in svs},
    )
    return asyncio.run(
        resolve_variable(
            _QUERY,
            entities=["Kenya"],
            date_request=None,
            detect_query=_QUERY,
            role_query=_QUERY,
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=llm or _NamesGdpLLM(),
            base_timing={},
            sdmx=FakeSdmxClient(observations={}, availability={}),
            coverage=empty_coverage_snapshot(),
        )
    )


def _served(result) -> list[list[str]]:
    return [[sv.ref.ref for sv in spec.resolved.members] for spec in result.specs]


def test_an_alternate_of_another_measure_is_not_a_candidate():
    result = _run([_NOMINAL_GDP, _PPP_GNI])

    assert result.status == "definite"
    assert _served(result) == [[_NOMINAL_GDP]]


def test_an_alternate_differing_only_on_a_qualifier_left_at_its_default_is_no_rival():
    """An estimate of GDP holds the named activity and differs from nominal GDP only on the
    measurement qualifier. Nominal GDP holds the declared default reading and the question
    names none, so that axis is closed and the nomination is no rival (status rule 2)."""
    result = _run([_NOMINAL_GDP, _ESTIMATED_GDP, _PPP_GNI])

    assert result.status == "definite"
    assert _served(result) == [[_NOMINAL_GDP]]


def test_a_lower_price_basis_of_the_elected_measure_is_not_a_candidate():
    """Real GDP ranks below nominal GDP, which has data, and the query names no price
    basis, so the default reading answers alone."""
    result = _run([_NOMINAL_GDP, _REAL_GDP, _PPP_GNI])

    assert result.status == "definite"
    assert _served(result) == [[_NOMINAL_GDP]]


def test_a_value_bound_as_the_slots_only_option_rejects_another_measure():
    """The elected reading holds GDP whatever the binding's evidence, so GNI is another
    concept."""
    result = _run([_NOMINAL_GDP, _PPP_GNI], llm=_NamesGdpLLM(evidence="sole_option"))

    assert result.status == "definite"
    assert _served(result) == [[_NOMINAL_GDP]]


def test_an_alternate_passes_on_the_members_holding_the_elected_values_and_is_offered_whole():
    """GNI holds another activity than the elected GDP and no member of it passes; real GDP
    passes on its one member. Neither is a registry twin, so each is offered whole, as a
    question electing it settles its bindings on the whole shape."""
    graph = FakeGraph(nodes=_NODES, obs={}, detect={}, resolve={})
    (gdp,) = derive_shapes(confirmed_svs=[_NOMINAL_GDP], graph=graph)
    (gni,) = derive_shapes(confirmed_svs=[_PPP_GNI], graph=graph)
    (gdp_other_basis,) = derive_shapes(confirmed_svs=[_REAL_GDP], graph=graph)
    pins = query_pins(_QUERY, quantity=quantity_requirement([_QUERY]))
    judge = AlternateJudge(pins, gdp)

    offered = offered_alternates(pins, gdp, {1: gni, 2: gdp_other_basis})

    assert [m.dcid for m in judge.verdict(gni).passing] == []
    assert [m.dcid for m in judge.verdict(gdp_other_basis).passing] == [_REAL_GDP]
    assert (offered[1], offered[2]) == (gni, gdp_other_basis)
