from __future__ import annotations

import asyncio

import pytest

from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.parts.warning_codes import (
    NO_MEMBER_ASSERTS_BOUND_PROPERTIES,
    NO_MEMBER_HAS_DATA_AT_PLACE,
)
from search.engine.region.pipeline import resolve_variable
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._builders import sv_arcs as _sv_arcs
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_QUERY = "female test incidence in Kenya"

_PROP_GENDER = "gender"
_VAL_FEMALE = "Female"

_SV_BARE = "TEST/FreshGenderIncidence_Bare"
_SV_FEMALE = "TEST/FreshGenderIncidence_Female"

_KEN_DCID = "country/KEN"

_POP_TYPE = "TestFreshIncidenceEvent"
_MEAS_PROP = "testFreshIncidence"
_STAT_TYPE = "measuredValue"


_NODES = {
    _KEN_DCID: {"label": "Kenya", "type": "Country"},
    _SV_BARE: {
        "label": "Test fresh incidence (all genders)",
        "type": "StatisticalVariable",
        "arcs": _sv_arcs(
            pop_type=_POP_TYPE,
            meas_prop=_MEAS_PROP,
            stat_type=_STAT_TYPE,
            label="Test fresh incidence (all genders)",
            gender=None,
        ),
    },
    _SV_FEMALE: {
        "label": "Test fresh incidence, female",
        "type": "StatisticalVariable",
        "arcs": _sv_arcs(
            pop_type=_POP_TYPE,
            meas_prop=_MEAS_PROP,
            stat_type=_STAT_TYPE,
            label="Test fresh incidence, female",
            gender=_VAL_FEMALE,
        ),
    },
    _VAL_FEMALE: {"label": "Female", "type": "GenderType"},
}

_DETECT = {
    _QUERY: {
        "svs": [_SV_BARE, _SV_FEMALE],
        "cosine_scores": [0.9, 0.85],
    },
}


class _GenderBindLLM:
    async def generate_structured(self, *, prompt, system, schema):
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(
            0,
            bindings=[
                SlotBindingDraft(
                    axis="how",
                    property_dcid=_PROP_GENDER,
                    kind="value",
                    value_dcids=[_VAL_FEMALE],
                ),
            ],
            also_plausible=[],
        ), None


def _run(*, obs: dict) -> object:
    graph = FakeGraph(nodes=_NODES, detect=_DETECT, resolve={"Kenya": _KEN_DCID}, obs=obs)
    return asyncio.run(
        resolve_variable(
            _QUERY,
            identity_version="spec1",
            entities=["Kenya"],
            date_request=None,
            detect_query=_QUERY,
            role_query=_QUERY,
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            llm=_GenderBindLLM(),
            base_timing={},
            coverage=empty_coverage_snapshot(),
        )
    )


def test_silent_sibling_only_has_data_returns_no_data_with_flagged_match():
    obs = {
        f"{_SV_BARE}|{_KEN_DCID}": [{"earliestDate": "2015", "latestDate": "2022", "obsCount": 5}]
    }
    result = _run(obs=obs)

    assert result.status == "no_data"
    assert result.no_data_reason == "no_observations"
    assert result.flagged_match is not None
    flagged_spec = result.flagged_match[0]
    assert [sv.ref.ref for sv in flagged_spec.resolved.members] == [_SV_FEMALE]
    assert flagged_spec.resolved.available_at_place is False
    assert flagged_spec.resolved.confidence == "low"
    assert result.gate == NO_MEMBER_HAS_DATA_AT_PLACE


def test_asserting_member_has_data_returns_definite_with_binding_intact():
    obs = {
        f"{_SV_FEMALE}|{_KEN_DCID}": [{"earliestDate": "2015", "latestDate": "2022", "obsCount": 5}]
    }
    result = _run(obs=obs)

    assert result.status == "definite"
    spec = result.specs[0]
    assert [sv.ref.ref for sv in spec.resolved.members] == [_SV_FEMALE]
    gender_slot = next(
        s
        for s in spec.resolved.slots
        if s.key.property is not None and s.key.property.ref == _PROP_GENDER
    )
    assert gender_slot.binding.kind == "value"


def test_both_have_data_asserting_member_wins():
    obs = {
        f"{_SV_BARE}|{_KEN_DCID}": [{"earliestDate": "2015", "latestDate": "2022", "obsCount": 5}],
        f"{_SV_FEMALE}|{_KEN_DCID}": [
            {"earliestDate": "2015", "latestDate": "2022", "obsCount": 5}
        ],
    }
    result = _run(obs=obs)

    assert result.status == "definite"
    spec = result.specs[0]
    assert [sv.ref.ref for sv in spec.resolved.members] == [_SV_FEMALE]


def test_coherence_invariant_bound_slot_never_inapplicable():
    obs = {
        f"{_SV_FEMALE}|{_KEN_DCID}": [{"earliestDate": "2015", "latestDate": "2022", "obsCount": 5}]
    }
    result = _run(obs=obs)

    assert result.status == "definite"
    spec = result.specs[0]
    assert _PROP_GENDER not in spec.resolved.inapplicable_slots


_PROP_RESIDENCE = "placeOfResidenceClassification"
_VAL_URBAN = "Urban"

_SV_A = "TEST/SplitOwnership_GenderOnly"  # asserts gender=Female only
_SV_B = "TEST/SplitOwnership_ResidenceOnly"  # asserts residence=Urban only

_SPLIT_QUERY = "female urban test incidence in Kenya"


def _split_sv_arcs(*, label: str, prop: str, value: str) -> dict:
    return {
        "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
        "name": {"nodes": [{"value": label}]},
        "populationType": {"nodes": [{"dcid": _POP_TYPE}]},
        "measuredProperty": {"nodes": [{"dcid": _MEAS_PROP}]},
        "statType": {"nodes": [{"dcid": _STAT_TYPE}]},
        "constraintProperties": {"nodes": [{"dcid": prop}]},
        prop: {"nodes": [{"dcid": value}]},
    }


_SPLIT_NODES = {
    _KEN_DCID: {"label": "Kenya", "type": "Country"},
    _SV_A: {
        "label": "Test fresh incidence, female (any residence)",
        "type": "StatisticalVariable",
        "arcs": _split_sv_arcs(
            label="Test fresh incidence, female (any residence)",
            prop=_PROP_GENDER,
            value=_VAL_FEMALE,
        ),
    },
    _SV_B: {
        "label": "Test fresh incidence, urban (any gender)",
        "type": "StatisticalVariable",
        "arcs": _split_sv_arcs(
            label="Test fresh incidence, urban (any gender)",
            prop=_PROP_RESIDENCE,
            value=_VAL_URBAN,
        ),
    },
    _VAL_FEMALE: {"label": "Female", "type": "GenderType"},
    _VAL_URBAN: {"label": "Urban", "type": "HumanSettlementClassificationEnum"},
}

_SPLIT_DETECT = {
    _SPLIT_QUERY: {
        "svs": [_SV_A, _SV_B],
        "cosine_scores": [0.9, 0.85],
    },
}

_SPLIT_OBS = {
    f"{_SV_A}|{_KEN_DCID}": [{"earliestDate": "2015", "latestDate": "2022", "obsCount": 5}],
    f"{_SV_B}|{_KEN_DCID}": [{"earliestDate": "2015", "latestDate": "2022", "obsCount": 5}],
}


class _SplitOwnershipBindLLM:
    async def generate_structured(self, *, prompt, system, schema):
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(
            0,
            bindings=[
                SlotBindingDraft(
                    axis="how",
                    property_dcid=_PROP_GENDER,
                    kind="value",
                    value_dcids=[_VAL_FEMALE],
                ),
                SlotBindingDraft(
                    axis="how",
                    property_dcid=_PROP_RESIDENCE,
                    kind="value",
                    value_dcids=[_VAL_URBAN],
                ),
            ],
            also_plausible=[],
        ), None


def test_split_ownership_neither_partial_asserter_wins():
    graph = FakeGraph(
        nodes=_SPLIT_NODES, detect=_SPLIT_DETECT, resolve={"Kenya": _KEN_DCID}, obs=_SPLIT_OBS
    )
    result = asyncio.run(
        resolve_variable(
            _SPLIT_QUERY,
            identity_version="spec1",
            entities=["Kenya"],
            date_request=None,
            detect_query=_SPLIT_QUERY,
            role_query=_SPLIT_QUERY,
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            llm=_SplitOwnershipBindLLM(),
            base_timing={},
            coverage=empty_coverage_snapshot(),
        )
    )

    assert result.status == "no_data"
    assert result.no_data_reason == "no_observations"
    assert result.flagged_match is not None
    flagged_spec = result.flagged_match[0]
    assert flagged_spec.resolved.available_at_place is False
    assert flagged_spec.resolved.confidence == "low"
    assert result.gate == NO_MEMBER_HAS_DATA_AT_PLACE


_SPLIT_NO_ENTITY_QUERY = "female urban test incidence rate"

_SPLIT_NO_ENTITY_DETECT = {
    _SPLIT_NO_ENTITY_QUERY: {
        "svs": [_SV_A, _SV_B],
        "cosine_scores": [0.9, 0.85],
    },
}


def test_split_ownership_no_entity_neither_partial_asserter_wins():
    graph = FakeGraph(nodes=_SPLIT_NODES, detect=_SPLIT_NO_ENTITY_DETECT, resolve={}, obs={})
    result = asyncio.run(
        resolve_variable(
            _SPLIT_NO_ENTITY_QUERY,
            identity_version="spec1",
            entities=[],
            date_request=None,
            detect_query=_SPLIT_NO_ENTITY_QUERY,
            role_query=_SPLIT_NO_ENTITY_QUERY,
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            llm=_SplitOwnershipBindLLM(),
            base_timing={},
            coverage=empty_coverage_snapshot(),
        )
    )

    assert result.status == "no_data"
    assert result.no_data_reason == "no_matching_slice"
    assert result.flagged_match is not None
    flagged_spec = result.flagged_match[0]
    # With no place there is nothing to be unavailable at, so `available_at_place` and `confidence`
    # stay at their defaults.
    assert flagged_spec.resolved.available_at_place is None
    assert flagged_spec.resolved.confidence is None
    assert result.gate == NO_MEMBER_ASSERTS_BOUND_PROPERTIES
    # Both StatVars match one bound property, so insertion order picks the representative.
    assert flagged_spec.resolved.members[0].ref.ref == _SV_A
