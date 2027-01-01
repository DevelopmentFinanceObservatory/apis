from __future__ import annotations

import pytest

from search.engine.region.definition_read import resolve_definition
from search.engine.region.definition_request import DefinitionPayload
from tests.apis.search.support._base_identity import make_identity
from tests.apis.search.support._builders import value_slot as _value_slot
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


_POP_TYPE = "TestSplitOwnershipEvent"
_MEAS_PROP = "testSplitOwnershipIncidence"
_STAT_TYPE = "measuredValue"
# The resubmit requires this shape to match the posted `StatVar` arcs.
_SHAPE: dict = {
    "kind": "statvar_schema",
    "population_type": _POP_TYPE,
    "measured_property": _MEAS_PROP,
    "stat_type": _STAT_TYPE,
}

_PROP_GENDER = "gender"
_VAL_FEMALE = "Female"
_PROP_RESIDENCE = "placeOfResidenceClassification"
_VAL_URBAN = "Urban"

# Neither asserts both bound properties, so the no-entity branch admits neither.
_SV_A = "TEST/ResubmitSplitOwnership_GenderOnly"
_SV_B = "TEST/ResubmitSplitOwnership_ResidenceOnly"


def _sv_arcs(*, label: str, prop: str, value: str) -> dict:
    return {
        "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
        "name": {"nodes": [{"value": label}]},
        "populationType": {"nodes": [{"dcid": _POP_TYPE}]},
        "measuredProperty": {"nodes": [{"dcid": _MEAS_PROP}]},
        "statType": {"nodes": [{"dcid": _STAT_TYPE}]},
        "constraintProperties": {"nodes": [{"dcid": prop}]},
        prop: {"nodes": [{"dcid": value}]},
    }


_NODES = {
    _SV_A: {
        "label": "Test split-ownership incidence, female (any residence)",
        "type": "StatisticalVariable",
        "arcs": _sv_arcs(
            label="Test split-ownership incidence, female (any residence)",
            prop=_PROP_GENDER,
            value=_VAL_FEMALE,
        ),
    },
    _SV_B: {
        "label": "Test split-ownership incidence, urban (any gender)",
        "type": "StatisticalVariable",
        "arcs": _sv_arcs(
            label="Test split-ownership incidence, urban (any gender)",
            prop=_PROP_RESIDENCE,
            value=_VAL_URBAN,
        ),
    },
}


def test_no_entity_split_ownership_neither_asserter_answers_no_matching_slice():
    gender_slot = _value_slot("how", _PROP_GENDER, "gender", _VAL_FEMALE, "Female")
    residence_slot = _value_slot("how", _PROP_RESIDENCE, "place of residence", _VAL_URBAN, "Urban")

    graph = FakeGraph(nodes=_NODES, resolve={}, obs={})

    inp = DefinitionPayload(identity=make_identity(_SHAPE, [gender_slot, residence_slot]))

    region = resolve_definition(
        identity_version="spec1",
        inp=inp,
        graph=graph,
        sdmx=FakeSdmxClient(observations={}, availability={}),
        coverage=empty_coverage_snapshot(),
        options=walk_options(graph),
    )

    assert (region.status, region.no_data_reason) == ("no_data", "no_matching_slice")
