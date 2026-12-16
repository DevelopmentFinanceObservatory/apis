"""#893: an unbound standard answer ships one elected StatVar but measures the
full confirmed population. These tests pin population counts and exactness at
the resolver and response levels, including capped recall samples.
"""

from __future__ import annotations

import asyncio

import pytest

from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.reading.model_reads.quantity_read import QuantityOutput
from dfo_apis.search.resolve.parts.pipeline import resolve_variable
from dfo_apis.search.retrieval.materialise.dispatch import materialise
from dfo_apis.search.retrieval.materialise.results import Materialised
from dfo_apis.search.retrieval.materialise.role_resolve import graph_confirm_resolve
from dfo_data_tools.indexes.series_coverage.schema import RoleNames
from tests.apis.search.resolve.parts.test_standard_resolve import (
    RECIPIENT,
    SET_SV_A,
    SET_SV_B,
    graph_with_data_for,
    two_member_set_shape,
)
from tests.apis.search.retrieval.clients import test_index_sourced_grounding as _idx
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._fake_coverage import (
    FakeCoverageService,
    empty_coverage_snapshot,
    patch_coverage,
)
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._index_slots import index_slot_keys
from tests.apis.search.support._quantity import NO_QUANTITY
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_MEMBER_A = "TestPopulationMember_A"
_MEMBER_B = "TestPopulationMember_B"
_MEMBER_C = "TestPopulationMember_C"


def _three_member_shape() -> ShapeDraft:
    """Three members of one shape, none declaring a constraint property, so
    an entirely unbound query (bindings=[]) excludes none of them."""
    return ShapeDraft(
        shape_id="test_member_population_shape",
        label="test population shape",
        pop_type_dcid="TestPopulationActivity",
        meas_prop_dcid="testPopulationCount",
        stat_type_dcid="measuredValue",
        meas_qual_dcid=None,
        meas_denom_dcid=None,
        slot_keys=(),
        sv_arc_facts={_MEMBER_A: {}, _MEMBER_B: {}, _MEMBER_C: {}},
        representative_score=0.9,
    )


def test_standard_resolve_confirmed_population_exceeds_the_elected_winner():
    """All three unbound members have data, but the single-match branch ships
    only the first. `population.confirmed` counts all three (#893).
    """
    shape = _three_member_shape()
    graph = graph_with_data_for(_MEMBER_A, _MEMBER_B, _MEMBER_C)

    result = materialise(
        shape,
        [],
        {"observationAbout": [RECIPIENT]},
        graph=graph,
        sdmx=FakeSdmxClient(observations={}, availability={}),
        coverage=empty_coverage_snapshot(),
        within=None,
    )

    assert isinstance(result, Materialised)
    assert result.sv_dcids == [_MEMBER_A]
    assert result.population is not None
    assert result.population.admitted == 3
    assert result.population.confirmed == 3
    assert result.population.exact is True


def test_set_binding_collected_count_matches_population_confirmed():
    """A set binding ships every confirmed member, so both counts agree."""
    shape = two_member_set_shape()
    bindings = [
        SlotBindingDraft(
            axis="how",
            property_dcid="financingSource",
            kind="set",
            value_dcids=["SourceA", "SourceB"],
        ),
    ]
    graph = graph_with_data_for(SET_SV_A, SET_SV_B)

    result = materialise(
        shape,
        bindings,
        {"observationAbout": [RECIPIENT]},
        graph=graph,
        sdmx=FakeSdmxClient(observations={}, availability={}),
        coverage=empty_coverage_snapshot(),
        within=None,
    )

    assert isinstance(result, Materialised)
    assert result.sv_dcids == [SET_SV_A, SET_SV_B]
    assert result.population is not None
    assert result.population.confirmed == len(result.sv_dcids) == 2


def _index_sourced_shape() -> ShapeDraft:
    """The fixture index contains this CRS five-tuple. The one-member recall
    pool is incomplete; `declared_roles` are fixture labels and do not affect
    five-tuple matching.
    """
    return ShapeDraft(
        shape_id="test_population_exact_index_sourced_shape",
        label="test index-sourced shape",
        pop_type_dcid=_idx.POP_TYPE,
        meas_prop_dcid=_idx.MEAS_PROP,
        stat_type_dcid=_idx.STAT_TYPE,
        meas_qual_dcid=_idx.MEAS_QUAL,
        meas_denom_dcid=None,
        slot_keys=index_slot_keys(
            population_type=_idx.POP_TYPE,
            measured_property=_idx.MEAS_PROP,
            stat_type=_idx.STAT_TYPE,
            measurement_qualifier=_idx.MEAS_QUAL,
        ),
        sv_arc_facts={_idx.RECALLED_SV: {}},
        sv_arc_facts_complete=False,
        declared_roles=("creditor", "debtor"),
        representative_score=0.9,
    )


def test_index_sourced_population_is_exact(monkeypatch):
    """The fixture index carries this CRS five-tuple, so its full population
    is exact despite an incomplete one-member recall pool (#893).
    """
    shape = _index_sourced_shape()
    bindings = [
        SlotBindingDraft(
            axis="how",
            property_dcid=_idx.PROP_PURPOSE,
            kind="value",
            value_dcids=[_idx.EXTRA_PURPOSE],
        )
    ]
    _auto_coverage_index_1 = patch_coverage(
        monkeypatch,
        [(_idx.EXTRA_SV, "f1", "country/FRA", _idx.KEN_DCID, [2020])],
        role_names={
            _idx.EXTRA_SV: RoleNames(donor="financingProvider", recipient="financingRecipient")
        },
    )

    result = graph_confirm_resolve(
        shape=shape,
        bindings=bindings,
        subject_dcids=[_idx.KEN_DCID],
        origin_dcids=["country/FRA"],
        graph=FakeGraph(raise_on_call=True),
        sdmx=FakeSdmxClient(observations={}),
        coverage_snapshot=FakeCoverageService(_auto_coverage_index_1).snapshot(),
        within=None,
    )

    assert isinstance(result, Materialised)
    assert result.population is not None
    assert result.population.exact is True
    assert result.population.admitted >= 1
    assert result.population.confirmed == 1
    assert result.sv_dcids == [_idx.EXTRA_SV]


_RECALL_MEMBER = "TestRecallPoolMember_A"


def _recall_pool_shape() -> ShapeDraft:
    """A fabricated five-tuple the fixture index does not
    carry, with sv_arc_facts_complete=False -- derive_shapes' own stamp for
    every shape its capped confirm fetch produces, regardless of how many
    members that fetch actually returned."""
    return ShapeDraft(
        shape_id="test_population_exact_recall_pool_shape",
        label="test recall-pool shape",
        pop_type_dcid="TestRecallPoolActivity",
        meas_prop_dcid="testRecallPoolCount",
        stat_type_dcid="measuredValue",
        meas_qual_dcid=None,
        meas_denom_dcid=None,
        slot_keys=(),
        sv_arc_facts={_RECALL_MEMBER: {}},
        sv_arc_facts_complete=False,
        representative_score=0.9,
    )


def test_recall_pool_population_is_inexact():
    """This synthetic five-tuple misses the index, so the capped recall pool
    supplies only a floor and `exact` is false."""
    shape = _recall_pool_shape()
    graph = graph_with_data_for(_RECALL_MEMBER)

    result = materialise(
        shape,
        [],
        {"observationAbout": [RECIPIENT]},
        graph=graph,
        sdmx=FakeSdmxClient(observations={}, availability={}),
        coverage=empty_coverage_snapshot(),
        within=None,
    )

    assert isinstance(result, Materialised)
    assert result.population is not None
    assert result.population.exact is False
    assert result.population.admitted == 1
    assert result.population.confirmed == 1


_QUERY_POP = "population"
_PLACE_TEXT = "Testland"
_PLACE_DCID = "country/TST"

_BARE_SV = "TestCount_Person"
_MALE_SV = "TestCount_Person_Male"
_FEMALE_SV = "TestCount_Person_Female"


def _population_arcs(gender: str | None) -> dict:
    arcs: dict = {
        "populationType": {"nodes": [{"dcid": "TestPerson"}]},
        "measuredProperty": {"nodes": [{"dcid": "testCount"}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
    }
    if gender is None:
        arcs["constraintProperties"] = {"nodes": []}
    else:
        arcs["constraintProperties"] = {"nodes": [{"dcid": "gender"}]}
        arcs["gender"] = {"nodes": [{"dcid": gender}]}
    return arcs


_NODES_POP = {
    _PLACE_DCID: {"label": "Testland", "type": "Country"},
    _BARE_SV: {
        "label": "test bare population",
        "type": "StatisticalVariable",
        "arcs": _population_arcs(None),
    },
    _MALE_SV: {
        "label": "test male population",
        "type": "StatisticalVariable",
        "arcs": _population_arcs("Male"),
    },
    _FEMALE_SV: {
        "label": "test female population",
        "type": "StatisticalVariable",
        "arcs": _population_arcs("Female"),
    },
}
_DETECT_POP = {
    _QUERY_POP: {"svs": [_BARE_SV, _MALE_SV, _FEMALE_SV], "cosine_scores": [0.9, 0.85, 0.8]}
}
_OBS_POP = {
    f"{sv}|{_PLACE_DCID}": [{"earliestDate": "2020", "latestDate": "2020", "obsCount": 1}]
    for sv in (_BARE_SV, _MALE_SV, _FEMALE_SV)
}


class _NoBindingLLM:
    """Returns no bindings, so no member is excluded by a bound value."""

    async def generate_structured(self, *, prompt, system, schema):
        if schema is QuantityOutput:
            return NO_QUANTITY
        assert schema.__name__ == "_UniversalBindOutput"
        return (
            elected_reply(0, bindings=[], also_plausible=None),
            None,
        )


def _run_population_query():
    graph = FakeGraph(
        nodes=_NODES_POP, obs=_OBS_POP, detect=_DETECT_POP, resolve={_PLACE_TEXT: _PLACE_DCID}
    )
    return asyncio.run(
        resolve_variable(
            _QUERY_POP,
            entities=[_PLACE_TEXT],
            date_request=None,
            detect_query=_QUERY_POP,
            role_query=_QUERY_POP,
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            llm=_NoBindingLLM(),
            base_timing={},
            coverage=empty_coverage_snapshot(),
        )
    )


def test_definite_standard_response_reports_the_confirmed_population_not_just_the_elected_winner():
    """Three unbound siblings have data, while the single-match branch ships
    only the bare aggregate. The response counts all three and serves the one,
    reproducing #893.
    """
    result = _run_population_query()

    assert result.status == "definite"
    spec = result.specs[0]
    resolved = spec.resolved

    assert [sv.ref.ref for sv in resolved.members] == [_BARE_SV]
    assert len(resolved.members) == 1
    assert resolved.stat_vars.member_count == 3
    assert resolved.shape.member_count == 3
