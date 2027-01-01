from __future__ import annotations

import asyncio
import dataclasses
from typing import cast

import pytest

from dfo_apis.search.binding.stated_words_read import StatedWordsOutput
from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.retrieval.graph_reads.interpret import Recall
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from search.engine.region.phase_intake import _prune_shapes_by_admission
from search.engine.region.pipeline import resolve_variable
from search.engine.region.place_set import PlaceNode, PlaceSet, PlaceSetKind
from search.engine.region.result import RegionResult
from search.engine.region.state import ResolveState
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import door_roles_for_test_query
from tests.apis.search.support._replies import NO_RATING, NoCallLLM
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
        return elected_reply(0, bindings=[]), None


@pytest.mark.parametrize(
    "entities",
    [["African Development Bank"], ["Kenya", "African Development Bank"]],
    ids=["alone", "beside-an-admitted-country"],
)
def test_population_with_a_bank_entity_refuses_entity_role_not_admitted(entities):
    graph = FakeGraph()
    result: RegionResult = asyncio.run(
        resolve_variable(
            "population",
            identity_version="spec1",
            entities=entities,
            date_request=None,
            detect_query="population",
            role_query=f"population {' '.join(entities)}",
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            llm=_FixedBindLLM(),
            base_timing={},
            coverage=empty_coverage_snapshot(),
        )
    )
    assert result.status == "no_data"
    assert result.no_data_reason == "entity_role_not_admitted"
    assert [e.text for e in result.role_not_admitted_entities] == ["African Development Bank"]
    assert [e.dcid for e in result.role_not_admitted_entities] == ["AfricanDevelopmentBank"]
    assert [e.graph_type for e in result.role_not_admitted_entities] == ["Organization"]


def test_ambiguous_entity_refuses_entity_ambiguous_before_admission_ever_runs():
    graph = FakeGraph()
    result: RegionResult = asyncio.run(
        resolve_variable(
            "zzz nonexistent indicator zzz",
            identity_version="spec1",
            entities=["Congo"],
            date_request=None,
            detect_query="zzz nonexistent indicator zzz",
            role_query="zzz nonexistent indicator zzz Congo",
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            llm=_FixedBindLLM(),
            base_timing={},
            coverage=empty_coverage_snapshot(),
        )
    )
    assert result.status == "no_data"
    assert result.no_data_reason == "entity_ambiguous"
    assert len(result.ambiguous_entities) == 1
    assert result.ambiguous_entities[0].text == "Congo"
    assert sorted(c.dcid for c in result.ambiguous_entities[0].candidates) == [
        "country/COD",
        "country/COG",
    ]


def test_unresolved_entity_alongside_not_admitted_entity_refuses_entity_not_resolved():
    graph = FakeGraph()
    result: RegionResult = asyncio.run(
        resolve_variable(
            "population",
            identity_version="spec1",
            entities=["African Development Bank", "Republic of Atlantis"],
            date_request=None,
            detect_query="population",
            role_query="population African Development Bank Republic of Atlantis",
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            llm=_FixedBindLLM(),
            base_timing={},
            coverage=empty_coverage_snapshot(),
        )
    )
    assert result.status == "no_data"
    assert result.no_data_reason == "entity_not_resolved"
    assert result.role_not_admitted_entities == ()


def test_ambiguous_entity_alongside_not_admitted_entity_refuses_entity_ambiguous():
    graph = FakeGraph()
    result: RegionResult = asyncio.run(
        resolve_variable(
            "population",
            identity_version="spec1",
            entities=["African Development Bank", "Congo"],
            date_request=None,
            detect_query="population",
            role_query="population African Development Bank Congo",
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            llm=_FixedBindLLM(),
            base_timing={},
            coverage=empty_coverage_snapshot(),
        )
    )
    assert result.status == "no_data"
    assert result.no_data_reason == "entity_ambiguous"
    assert len(result.ambiguous_entities) == 1
    assert result.ambiguous_entities[0].text == "Congo"
    assert sorted(c.dcid for c in result.ambiguous_entities[0].candidates) == [
        "country/COD",
        "country/COG",
    ]
    assert result.role_not_admitted_entities == ()


_CRS_SV = "TESTFIXTURE/Admission/FinancingFlow"
_CRS_ARCS = {
    "populationType": {"nodes": [{"dcid": "EconomicActivity"}]},
    "measuredProperty": {"nodes": [{"dcid": "amount"}]},
    "statType": {"nodes": [{"dcid": "measuredValue"}]},
    "observationProperties": {
        "nodes": [{"dcid": "financingProvider"}, {"dcid": "financingRecipient"}]
    },
}


def test_crs_role_bearing_shape_admits_a_bank_on_the_provider_axis():
    graph = FakeGraph(
        nodes={_CRS_SV: {"label": "Test financing flow", "arcs": _CRS_ARCS}},
        detect={"aid": {"svs": [_CRS_SV], "cosine_scores": [0.9]}},
    )
    result: RegionResult = asyncio.run(
        resolve_variable(
            "aid",
            identity_version="spec1",
            entities=["Asian Development Bank"],
            date_request=None,
            detect_query="aid",
            role_query="aid from Asian Development Bank",
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            llm=_FixedBindLLM(),
            base_timing={},
            coverage=empty_coverage_snapshot(),
        )
    )
    assert result.no_data_reason != "entity_role_not_admitted"


def test_income_in_california_reaches_materialise_not_a_resolution_time_refusal():
    graph = FakeGraph(resolve_any={"California": "geoId/06"})
    result: RegionResult = asyncio.run(
        resolve_variable(
            "income",
            identity_version="spec1",
            entities=["California"],
            date_request=None,
            detect_query="income",
            role_query="income of California",
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            llm=_FixedBindLLM(),
            base_timing={},
            coverage=empty_coverage_snapshot(),
        )
    )
    assert result.no_data_reason not in (
        "entity_not_resolved",
        "entity_ambiguous",
        "entity_role_not_admitted",
    )


_SUBJECT_SHAPE = ShapeDraft(
    shape_id="subject-only",
    label="subject-only",
    pop_type_dcid="Person",
    meas_prop_dcid="count",
    stat_type_dcid="measuredValue",
    meas_qual_dcid=None,
    meas_denom_dcid=None,
    slot_keys=(),
    declared_roles=("observationAbout",),
)
_ROLE_BEARING_SHAPE = ShapeDraft(
    shape_id="role-bearing",
    label="role-bearing",
    pop_type_dcid="EconomicActivity",
    meas_prop_dcid="amount",
    stat_type_dcid="measuredValue",
    meas_qual_dcid=None,
    meas_denom_dcid=None,
    slot_keys=(),
    declared_roles=("financingProvider", "financingRecipient"),
)


def pruning_state(place_sets: dict[str, PlaceSet]) -> ResolveState:
    graph = FakeGraph()
    return ResolveState(
        identity_version="spec1",
        variable="aid",
        entities=list(place_sets),
        date_request=None,
        detect_query="aid",
        role_query="aid",
        pac=True,
        graph=graph,
        resolver=make_resolver(graph),
        admission=Admission(graph=graph),
        llm=NoCallLLM(),
        sdmx=cast(EngineSdmxClient, None),
        deadline=None,
        pre_resolved=None,
        variable_index=0,
        include_option_coverage=False,
        include_observations=False,
        unit_text=None,
        materialise_graph=None,
        materialise_sdmx=None,
        timing={},
        warnings=[],
        rcl=Recall(candidates=[], resolutions={}),
        place_sets=place_sets,
        coverage=empty_coverage_snapshot(),
    )


def test_pruning_keeps_only_the_role_bearing_shape():
    state = pruning_state(
        {
            "Asian Development Bank": PlaceSet(
                name="Asian Development Bank",
                kind="place",
                node=PlaceNode(dcid="AsianDevelopmentBank", graph_types=("Organization",)),
            )
        }
    )

    survivors, never_admitted = asyncio.run(
        _prune_shapes_by_admission(state, [_SUBJECT_SHAPE, _ROLE_BEARING_SHAPE])
    )
    assert survivors == [_ROLE_BEARING_SHAPE]
    assert never_admitted == []


def admitted_place_set(
    name: str, node: tuple[str, str] | None, member_type: str | None, kind: PlaceSetKind = "region"
) -> PlaceSet:
    return PlaceSet(
        name=name,
        kind=kind,
        node=None if node is None else PlaceNode(dcid=node[0], graph_types=(node[1],)),
        members=None if member_type is None else (f"{name}/m1", f"{name}/m2"),
        member_type=member_type,
    )


def test_a_flow_shape_admits_a_set_by_its_members_type_and_records_each_answer():
    state = pruning_state(
        {"Africa": admitted_place_set("Africa", ("africa", "Continent"), "Country")}
    )

    survivors, never_admitted = asyncio.run(
        _prune_shapes_by_admission(state, [_ROLE_BEARING_SHAPE])
    )

    assert survivors == [_ROLE_BEARING_SHAPE]
    assert never_admitted == []
    assert state.node_admissions == {
        ("financingProvider", "Continent"): False,
        ("financingProvider", "Country"): True,
        ("financingRecipient", "Continent"): False,
        ("financingRecipient", "Country"): True,
    }


@pytest.mark.parametrize(
    ("place_set", "reported"),
    [
        pytest.param(
            admitted_place_set("Africa", ("africa", "Continent"), "State"),
            ("africa", "Continent"),
            id="region-names-its-node",
        ),
        pytest.param(
            admitted_place_set("Union", ("TestUnion", "ContinentalUnion"), "State", "group"),
            ("TestUnion", "ContinentalUnion"),
            id="group-with-a-node-names-its-node",
        ),
        pytest.param(
            admitted_place_set("States", None, "State", "group"),
            ("States/m1", "State"),
            id="group-with-no-node-names-its-first-member",
        ),
        pytest.param(
            dataclasses.replace(
                admitted_place_set("Untyped", None, "State", "group"), member_type=None
            ),
            ("Untyped/m1", None),
            id="group-with-no-node-and-untyped-members-names-its-first-member",
        ),
    ],
)
def test_a_set_neither_of_whose_types_a_role_admits_is_refused(
    place_set: PlaceSet, reported: tuple[str, str]
):
    state = pruning_state({place_set.name: place_set})

    survivors, never_admitted = asyncio.run(
        _prune_shapes_by_admission(state, [_ROLE_BEARING_SHAPE])
    )

    assert survivors == []
    assert [(e.text, e.dcid, e.graph_type) for e in never_admitted] == [(place_set.name, *reported)]


@pytest.mark.parametrize(
    "recipient",
    [
        PlaceSet(name="Kenya", kind="place", node=PlaceNode("country/KEN", ("Country",))),
        admitted_place_set("Africa", ("africa", "Continent"), "Country", "region"),
    ],
    ids=["country", "region-of-countries"],
)
@pytest.mark.parametrize(
    ("graph_type", "survives"),
    [("Organization", True), ("Continent", False)],
    ids=["admitted", "not-admitted"],
)
def test_the_party_a_word_names_passes_role_admission_like_a_named_set(
    recipient, graph_type, survives
):
    state = pruning_state({recipient.name: recipient})
    state.variable = "multilateral funding"
    state.entity_roles = door_roles_for_test_query(
        f"multilateral funding to {recipient.name}", [recipient.name]
    )
    state.party_sets = {
        "DACMultilaterals": PlaceSet(
            name="multilaterals (DAC)",
            kind="place",
            node=PlaceNode(dcid="DACMultilaterals", graph_types=(graph_type,)),
        )
    }
    shape = dataclasses.replace(_ROLE_BEARING_SHAPE, datasets=("provenance/OECDDAC2A",))

    survivors, never_admitted = asyncio.run(_prune_shapes_by_admission(state, [shape]))

    assert survivors == ([shape] if survives else [])
    assert [(e.text, e.dcid) for e in never_admitted] == (
        [] if survives else [("multilaterals (DAC)", "DACMultilaterals")]
    )


@pytest.mark.parametrize(
    ("reading", "survives"),
    [("default", True), ("members", False)],
    ids=["node-or-members", "members-asked"],
)
def test_a_set_asked_for_its_members_is_admitted_by_their_type_alone(reading, survives):
    place_set = dataclasses.replace(
        admitted_place_set("Bank group", ("TestBank", "Organization"), "State", "group"),
        reading=reading,
    )
    state = pruning_state({place_set.name: place_set})

    survivors, never_admitted = asyncio.run(
        _prune_shapes_by_admission(state, [_ROLE_BEARING_SHAPE])
    )

    assert survivors == ([_ROLE_BEARING_SHAPE] if survives else [])
    assert [e.text for e in never_admitted] == ([] if survives else [place_set.name])


def test_a_group_with_no_node_is_admitted_by_its_registry_members_type():
    """The membership registry types a node-less group's members `Country`, so the role admits them."""
    graph = FakeGraph()
    result: RegionResult = asyncio.run(
        resolve_variable(
            "GDP",
            identity_version="spec1",
            entities=["euro area"],
            date_request=None,
            detect_query="GDP",
            role_query="GDP of the euro area",
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            llm=_FixedBindLLM(),
            base_timing={},
            coverage=empty_coverage_snapshot(),
        )
    )

    assert result.no_data_reason == "no_observations"
    assert result.role_not_admitted_entities == ()
