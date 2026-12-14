"""Each StatVar's wire `slot_values` must reflect its own constraint arcs.

A synthetic two-member set binding exercises values that the recorded query fixtures lack.
"""

from __future__ import annotations

import pytest

from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.doors.request import (
    ParsedEntity,
    ParsedInput,
    ParsedPart,
    ResolveRequest,
)
from dfo_apis.search.reading.model_reads.quantity_read import QuantityOutput
from dfo_data_tools.datacommons.graph.wire.records import SubjectPage
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import materialise_double_from_obs, offline_resolve
from tests.apis.search.support._quantity import NO_QUANTITY
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_PROP = "testSlotValuesSource"
_VAL_A = "SlotValuesSourceA"
_VAL_B = "SlotValuesSourceB"
_QUERY = "arc derived slot values test variable in Kenya"

_SV_A = "Test_SlotValues_SourceA"
_SV_B = "Test_SlotValues_SourceB"

_FIVE_TUPLE_ARCS = {
    "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
    "populationType": {"nodes": [{"dcid": "TestSlotValuesActivity"}]},
    "measuredProperty": {"nodes": [{"dcid": "testSlotValuesExpenditure"}]},
    "statType": {"nodes": [{"dcid": "measuredValue"}]},
}


def _sv_arcs(label: str, value: str) -> dict:
    return {
        **_FIVE_TUPLE_ARCS,
        "name": {"nodes": [{"value": label}]},
        "constraintProperties": {"nodes": [{"dcid": _PROP}]},
        _PROP: {"nodes": [{"dcid": value}]},
    }


_NODES = {
    "country/KEN": {"label": "Kenya", "type": "Country"},
    _VAL_A: {"label": "Slot Values Source A", "type": "TestSlotValuesSourceEnum"},
    _VAL_B: {"label": "Slot Values Source B", "type": "TestSlotValuesSourceEnum"},
    _SV_A: {
        "label": "Slot values SourceA",
        "type": "StatisticalVariable",
        "arcs": _sv_arcs("Arc derived slot values test variable, source A", _VAL_A),
    },
    _SV_B: {
        "label": "Slot values SourceB",
        "type": "StatisticalVariable",
        "arcs": _sv_arcs("Arc derived slot values test variable, source B", _VAL_B),
    },
}


def _member_arcs(node_arcs: dict) -> dict[str, tuple[str, ...]]:
    """This fixture's `{"prop": {"nodes": [{"dcid"|"value": ...}, ...]}}`
    node-arc shape flattened into the `{property: (dcid_or_value, ...)}`
    tuple form the materialise-side FakeGraphReader's own `arcs=` expects."""
    return {
        prop: tuple(n.get("dcid") or n.get("value") for n in entry["nodes"])
        for prop, entry in node_arcs.items()
    }


class _SetBindLLM:
    async def generate_structured(self, *, prompt, system, schema):
        if schema is QuantityOutput:
            return NO_QUANTITY
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(
            0,
            bindings=[
                SlotBindingDraft(
                    axis="how",
                    property_dcid=_PROP,
                    kind="set",
                    value_dcids=[_VAL_A, _VAL_B],
                )
            ],
            also_plausible=None,
        ), None


def _obs_facet(*, value: float, provenance_id: str) -> dict:
    return {
        "earliestDate": "2020",
        "latestDate": "2020",
        "obsCount": 1,
        "provenanceId": provenance_id,
        "dates": ["2020"],
        "values": [value],
    }


def test_two_stat_vars_carry_only_their_own_set_binding_member():
    """A how-axis set binding across two StatVars sharing one five-tuple:
    each StatVar's own arcs assert one member, so each StatVar's slot_values
    on the wire carries only its own member, never its sibling's."""
    obs = {
        f"{_SV_A}|country/KEN": [_obs_facet(value=10.0, provenance_id="dc/base/SlotValuesA")],
        f"{_SV_B}|country/KEN": [_obs_facet(value=20.0, provenance_id="dc/base/SlotValuesB")],
    }
    graph = FakeGraph(
        nodes=_NODES,
        detect={_QUERY: {"svs": [_SV_A, _SV_B], "cosine_scores": [0.95, 0.9]}},
        resolve={"Kenya": "country/KEN"},
        obs=obs,
    )
    materialise_graph, materialise_sdmx = materialise_double_from_obs(obs)
    materialise_graph._arcs = {
        _SV_A: _member_arcs(_NODES[_SV_A]["arcs"]),
        _SV_B: _member_arcs(_NODES[_SV_B]["arcs"]),
    }
    materialise_graph._subjects = {
        ("testSlotValuesExpenditure", "measuredProperty"): SubjectPage(
            dcids=(_SV_A, _SV_B), truncated=False
        ),
    }

    request = ResolveRequest(
        input=ParsedInput(
            parts=[ParsedPart(variable_text=_QUERY, entities=[ParsedEntity(text="Kenya")])]
        )
    )
    result = offline_resolve(
        request,
        graph=graph,
        llm=_SetBindLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        pac=True,
    )

    assert result.parts[0].status == "definite", f"expected definite, got {result.parts[0]}"
    spec = result.parts[0].spec
    stat_vars_by_ref = {sv.ref.ref: sv for sv in spec.resolved.members}
    assert set(stat_vars_by_ref) == {_SV_A, _SV_B}

    a_values = {v.value.ref.ref for v in stat_vars_by_ref[_SV_A].slot_values}
    b_values = {v.value.ref.ref for v in stat_vars_by_ref[_SV_B].slot_values}
    assert a_values == {_VAL_A}, f"{_SV_A} slot_values should carry only {_VAL_A}, got {a_values}"
    assert b_values == {_VAL_B}, f"{_SV_B} slot_values should carry only {_VAL_B}, got {b_values}"
