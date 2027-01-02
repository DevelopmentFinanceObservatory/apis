"""A resubmit must not serve a `StatVar` that fails to assert a bound property."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dfo_apis.search.models.parts.warning_codes import NO_MEMBER_HAS_DATA_AT_PLACE
from dfo_apis.search.models.terms.grammar import (
    BindingSet,
    BindingValue,
    Slot,
    SlotKey,
    SlotValue,
)
from search.engine.region.definition_read import resolve_definition
from search.engine.region.definition_request import DefinitionPayload
from tests.apis.search.support._base_identity import (
    PERSON_COUNT_SHAPE,
    make_identity,
    subject_entity,
)
from tests.apis.search.support._builders import gref as _gref
from tests.apis.search.support._builders import prop_node as _prop_node
from tests.apis.search.support._builders import sv_arcs as _sv_arcs
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import walk_options
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_PROP_GENDER = "gender"
_VAL_FEMALE = "Female"

_SV_BARE = "TEST/GenderIncidence_Bare"
_SV_FEMALE = "TEST/GenderIncidence_Female"

_KEN_DCID = "country/KEN"

_POP_TYPE = "TestIncidenceEvent"
_MEAS_PROP = "testIncidence"
_STAT_TYPE = "measuredValue"
# `resolve_definition` re-derives the shape from the posted StatVars' arcs and requires it to match
# this one.
_SHAPE: dict = {
    "kind": "statvar_schema",
    "population_type": _POP_TYPE,
    "measured_property": _MEAS_PROP,
    "stat_type": _STAT_TYPE,
}


_NODES = {
    _KEN_DCID: {"label": "Kenya", "type": "Country"},
    _SV_BARE: {
        "label": "Test incidence (all genders)",
        "type": "StatisticalVariable",
        "arcs": _sv_arcs(
            pop_type=_POP_TYPE,
            meas_prop=_MEAS_PROP,
            stat_type=_STAT_TYPE,
            label="Test incidence (all genders)",
            gender=None,
        ),
    },
    _SV_FEMALE: {
        "label": "Test incidence, female",
        "type": "StatisticalVariable",
        "arcs": _sv_arcs(
            pop_type=_POP_TYPE,
            meas_prop=_MEAS_PROP,
            stat_type=_STAT_TYPE,
            label="Test incidence, female",
            gender=_VAL_FEMALE,
        ),
    },
    _VAL_FEMALE: {"label": "Female", "type": "GenderType"},
}

_OBS = {
    f"{_SV_BARE}|{_KEN_DCID}": [{"earliestDate": "2015", "latestDate": "2022", "obsCount": 5}],
}


def _guard_graph(*, with_obs: bool = True) -> FakeGraph:
    return FakeGraph(nodes=_NODES, obs=_OBS if with_obs else {})


def _resubmit_input() -> DefinitionPayload:
    entities = [subject_entity(_KEN_DCID)]
    gender_bound_slot = Slot(
        key=SlotKey(axis="how", property=_gref(_PROP_GENDER), label="gender"),
        binding=BindingValue(value=SlotValue(ref=_gref(_VAL_FEMALE), value_kind="enum_value")),
    )
    base_identity = make_identity(
        _SHAPE,
        slots=[gender_bound_slot],
        entities=entities,
    )
    return DefinitionPayload(
        identity=base_identity,
    )


def test_bound_gender_with_only_bare_aggregate_data_returns_no_data():
    region = resolve_definition(
        identity_version="spec1",
        inp=_resubmit_input(),
        graph=_guard_graph(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        coverage=empty_coverage_snapshot(),
        options=walk_options(_guard_graph()),
    )
    assert region.status == "no_data"
    assert region.no_data_reason == "no_observations"
    assert region.specs == ()


def test_no_data_response_flags_the_explicit_member_as_the_match():
    region = resolve_definition(
        identity_version="spec1",
        inp=_resubmit_input(),
        graph=_guard_graph(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        coverage=empty_coverage_snapshot(),
        options=walk_options(_guard_graph()),
    )
    assert region.flagged_match is not None
    flagged_spec = region.flagged_match[0]
    assert [sv.ref.ref for sv in flagged_spec.resolved.members] == [_SV_FEMALE]
    assert flagged_spec.resolved.available_at_place is False
    assert flagged_spec.resolved.confidence == "low"
    assert region.gate == NO_MEMBER_HAS_DATA_AT_PLACE


def test_no_data_anywhere_still_returns_no_data():
    region = resolve_definition(
        identity_version="spec1",
        inp=_resubmit_input(),
        graph=_guard_graph(with_obs=False),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        coverage=empty_coverage_snapshot(),
        options=walk_options(_guard_graph(with_obs=False)),
    )
    assert region.status == "no_data"
    assert region.no_data_reason == "no_observations"
    assert region.specs == ()
    assert region.flagged_match is not None
    flagged_spec = region.flagged_match[0]
    assert [sv.ref.ref for sv in flagged_spec.resolved.members] == [_SV_FEMALE]


_IND_DCID = "country/IND"

_URBAN_SV = "Count_Person_Urban_Female"  # pre-existing fixture: gender=Female, residence=Urban
_RURAL_SV = "Count_Person_Rural_Female"  # pre-existing fixture: gender=Female, residence=Rural
_RURAL_ADULT_SV = "Count_Person_Rural_Female_Adult"  # synthetic: + age=Years18Onwards


def _mixed_presence_graph() -> FakeGraph:
    fixtures_dir = Path(__file__).parents[2] / "fixtures"
    nodes = json.loads((fixtures_dir / "graph_nodes.json").read_text())
    obs = json.loads((fixtures_dir / "graph_obs.json").read_text())

    # `FakeGraph.node_labels_batch` reads the top-level label, which is null on these fixture SVs.
    for dcid in (_URBAN_SV, _RURAL_SV):
        if nodes[dcid].get("label") is None:
            name_nodes = nodes[dcid]["arcs"]["name"]["nodes"]
            nodes[dcid]["label"] = name_nodes[-1]["value"]

    # `Years18Onwards` has no fixture node, and grounding would drop the binding for want of a
    # label.
    nodes["Years18Onwards"] = {"label": "Years18Onwards", "type": None}

    # `age` must be bound in the base identity, asserted by the first posted `StatVar`, while the
    # Rural sibling stays silent on it.
    nodes[_URBAN_SV]["arcs"]["age"] = {"nodes": [_prop_node("Years18Onwards", ["Class"])]}
    nodes[_URBAN_SV]["arcs"]["constraintProperties"]["nodes"].append(
        _prop_node("age", ["Property"])
    )

    nodes[_RURAL_ADULT_SV] = {
        "label": "Adult rural female population",
        "type": "StatisticalVariable",
        "arcs": {
            "statType": {"nodes": [_prop_node("measuredValue", ["Property"])]},
            "typeOf": {"nodes": [_prop_node("StatisticalVariable", ["Class"])]},
            "measuredProperty": {"nodes": [_prop_node("count", ["Property"])]},
            "populationType": {"nodes": [_prop_node("Person", ["Class"])]},
            "gender": {"nodes": [_prop_node("Female", ["GenderType"])]},
            "placeOfResidenceClassification": {
                "nodes": [_prop_node("Rural", ["HumanSettlementClassificationEnum"])]
            },
            "age": {"nodes": [_prop_node("Years18Onwards", ["Class"])]},
            "constraintProperties": {
                "nodes": [
                    _prop_node("gender", ["Property"]),
                    _prop_node("placeOfResidenceClassification", ["Property"]),
                    _prop_node("age", ["Property"]),
                ]
            },
            "name": {
                "nodes": [
                    {
                        "provenanceId": "dc/base/HumanReadableStatVars",
                        "value": "Adult rural female population",
                    }
                ]
            },
        },
    }

    _obs = [
        {
            "earliestDate": "2001",
            "latestDate": "2021",
            "obsCount": 3,
            "provenanceId": "dc/base/test",
        }
    ]
    obs[f"{_URBAN_SV}|{_IND_DCID}"] = _obs
    obs[f"{_RURAL_SV}|{_IND_DCID}"] = _obs
    obs[f"{_RURAL_ADULT_SV}|{_IND_DCID}"] = _obs

    return FakeGraph(nodes=nodes, obs=obs)


def test_mixed_presence_asserting_coanswer_with_data_returns_definite():
    entities = [subject_entity(_IND_DCID)]
    age_slot = Slot(
        key=SlotKey(axis="how", property=_gref("age"), label="age"),
        binding=BindingValue(value=SlotValue(ref=_gref("Years18Onwards"), value_kind="enum_value")),
    )
    gender_slot = Slot(
        key=SlotKey(axis="how", property=_gref("gender"), label="gender"),
        binding=BindingValue(value=SlotValue(ref=_gref("Female"), value_kind="enum_value")),
    )
    residence_slot = Slot(
        key=SlotKey(
            axis="how",
            property=_gref("placeOfResidenceClassification", "place of residence"),
            label="place of residence",
        ),
        binding=BindingSet(
            values=[
                SlotValue(ref=_gref("Urban"), value_kind="enum_value"),
                SlotValue(ref=_gref("Rural"), value_kind="enum_value"),
            ]
        ),
    )
    base_identity = make_identity(
        PERSON_COUNT_SHAPE,
        slots=[age_slot, gender_slot, residence_slot],
        entities=entities,
    )
    inp = DefinitionPayload(
        identity=base_identity,
    )
    region = resolve_definition(
        identity_version="spec1",
        inp=inp,
        graph=_mixed_presence_graph(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        coverage=empty_coverage_snapshot(),
        options=walk_options(_mixed_presence_graph()),
    )
    assert region.status == "definite", region.no_data_reason
    spec = region.specs[0]
    served = {sv.ref.ref for sv in spec.resolved.members}
    assert served == {_URBAN_SV, _RURAL_ADULT_SV}, (
        f"expected the answer backed only by the members asserting every bound "
        f"claim (age + residence), got {served!r}. Count_Person_Rural_Female must "
        "never back the answer despite having real observations: it is silent on "
        "the bound `age` claim."
    )


_PROP_RESIDENCE = "placeOfResidenceClassification"
_PROP_AGE = "age"
_VAL_URBAN = "Urban"
_VAL_ADULT = "Adult"

_SV_HIGH = "TEST/PartialMatch_GenderResidence"  # asserts 2 of 3: gender, residence
_SV_LOW = "TEST/PartialMatch_AgeOnly"  # asserts 1 of 3: age

_PARTIAL_POP_TYPE = "TestPartialIncidenceEvent"
_PARTIAL_MEAS_PROP = "testPartialIncidence"
# `resolve_definition` re-derives the shape from the posted StatVars' arcs and requires it to match
# this one.
_PARTIAL_SHAPE: dict = {
    "kind": "statvar_schema",
    "population_type": _PARTIAL_POP_TYPE,
    "measured_property": _PARTIAL_MEAS_PROP,
    "stat_type": _STAT_TYPE,
}


def _partial_sv_arcs(*, label: str, constraints: dict[str, str]) -> dict:
    return {
        "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
        "name": {"nodes": [{"value": label}]},
        "populationType": {"nodes": [{"dcid": _PARTIAL_POP_TYPE}]},
        "measuredProperty": {"nodes": [{"dcid": _PARTIAL_MEAS_PROP}]},
        "statType": {"nodes": [{"dcid": _STAT_TYPE}]},
        "constraintProperties": {"nodes": [{"dcid": p} for p in constraints]},
        **{prop: {"nodes": [{"dcid": val}]} for prop, val in constraints.items()},
    }


_PARTIAL_NODES = {
    _KEN_DCID: {"label": "Kenya", "type": "Country"},
    _SV_HIGH: {
        "label": "Test partial incidence, female urban",
        "type": "StatisticalVariable",
        "arcs": _partial_sv_arcs(
            label="Test partial incidence, female urban",
            constraints={_PROP_GENDER: _VAL_FEMALE, _PROP_RESIDENCE: _VAL_URBAN},
        ),
    },
    _SV_LOW: {
        "label": "Test partial incidence, adult",
        "type": "StatisticalVariable",
        "arcs": _partial_sv_arcs(
            label="Test partial incidence, adult",
            constraints={_PROP_AGE: _VAL_ADULT},
        ),
    },
    _VAL_FEMALE: {"label": "Female", "type": "GenderType"},
    _VAL_URBAN: {"label": "Urban", "type": "Thing"},
    _VAL_ADULT: {"label": "Adult", "type": "Thing"},
}

# `flagged_match` must be SV_HIGH (two of three bound properties), as a fresh mint ranks it, and not
# SV_LOW, which posted order would pick.
_PARTIAL_OBS = {
    f"{_SV_HIGH}|{_KEN_DCID}": [{"earliestDate": "2015", "latestDate": "2022", "obsCount": 5}],
    f"{_SV_LOW}|{_KEN_DCID}": [{"earliestDate": "2015", "latestDate": "2022", "obsCount": 5}],
}


def test_no_member_asserting_every_bound_property_answers_no_matching_slice():
    entities = [subject_entity(_KEN_DCID)]
    gender_slot = Slot(
        key=SlotKey(axis="how", property=_gref(_PROP_GENDER), label="gender"),
        binding=BindingValue(value=SlotValue(ref=_gref(_VAL_FEMALE), value_kind="enum_value")),
    )
    residence_slot = Slot(
        key=SlotKey(
            axis="how",
            property=_gref(_PROP_RESIDENCE, "place of residence"),
            label="place of residence",
        ),
        binding=BindingValue(value=SlotValue(ref=_gref(_VAL_URBAN), value_kind="enum_value")),
    )
    age_slot = Slot(
        key=SlotKey(axis="how", property=_gref(_PROP_AGE), label="age"),
        binding=BindingValue(value=SlotValue(ref=_gref(_VAL_ADULT), value_kind="enum_value")),
    )
    base_identity = make_identity(
        _PARTIAL_SHAPE,
        slots=[gender_slot, residence_slot, age_slot],
        entities=entities,
    )
    inp = DefinitionPayload(identity=base_identity)
    graph = FakeGraph(nodes=_PARTIAL_NODES, obs=_PARTIAL_OBS)
    region = resolve_definition(
        identity_version="spec1",
        inp=inp,
        graph=graph,
        sdmx=FakeSdmxClient(
            observations={}, availability={}, scope_availability=graph.scope_availability
        ),
        coverage=empty_coverage_snapshot(),
        options=walk_options(graph),
    )

    assert (region.status, region.no_data_reason) == ("no_data", "no_matching_slice")
