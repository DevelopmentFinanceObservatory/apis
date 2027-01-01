"""A slot the bind leaves open binds the one value the variable phrase names by its label or a
measure noun, whatever the binder drafted.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from dfo_apis.search.families.shape import ShapeDraft, SlotKeyDraft
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.reading.matches.qualifier_lookup import NamedMeasure
from dfo_data_tools.indexes.code_index.model.types import MeasurePartitionLabel
from search.engine.region.phase_election import _install_reply, _settle_reply
from search.engine.region.phase_rank_bind import _with_named_values
from tests.apis.search.test_qualifier_guard import qualifier_state

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_GAS = SlotKeyDraft(axis="how", property_dcid="emittedThing", label="emittedThing")
_SOURCE = SlotKeyDraft(axis="how", property_dcid="emissionSource", label="emissionSource")
_AGE_GROUP = SlotKeyDraft(
    axis="how", property_dcid="ageGroupClassification", label="ageGroupClassification"
)


def _nodes(*dcids: str) -> dict:
    return {"nodes": [{"dcid": dcid} for dcid in dcids]}


def _member(name: str, **constraints: str) -> dict:
    return {
        "name": {"nodes": [{"value": name}]},
        "constraintProperties": _nodes(*constraints),
        **{prop: _nodes(value) for prop, value in constraints.items()},
    }


_EMISSIONS = ShapeDraft(
    shape_id="emissions",
    label="Annual Amount Of Emissions: Greenhouse Gas",
    pop_type_dcid="Emissions",
    meas_prop_dcid="amount",
    stat_type_dcid="measuredValue",
    meas_qual_dcid="Annual",
    meas_denom_dcid=None,
    slot_keys=(_GAS, _SOURCE),
    sv_arc_facts={
        "Annual_Emissions_GreenhouseGas": _member(
            "Annual Amount Of Emissions: Greenhouse Gas", emittedThing="GreenhouseGas"
        ),
        "Annual_Emissions_CarbonDioxide": _member(
            "Annual Amount Of Emissions: Carbon Dioxide", emittedThing="CarbonDioxide"
        ),
        "Annual_Emissions_CarbonDioxide_ForestryAndLandUse": _member(
            "Annual Amount Of Emissions: Carbon Dioxide, Forestry And Land Use",
            emittedThing="CarbonDioxide",
            emissionSource="ForestryAndLandUse",
        ),
    },
    slot_taxonomy={
        "how:emittedThing": ["GreenhouseGas", "CarbonDioxide"],
        "how:emissionSource": ["ForestryAndLandUse"],
    },
    value_labels={
        "GreenhouseGas": "GreenhouseGas",
        "CarbonDioxide": "Carbon Dioxide",
        "ForestryAndLandUse": "Forestry And Land Use",
    },
)

# The headline series selects deaths under one year by age, while another member selects the Infant
# age group.
_INFANT_MORTALITY = ShapeDraft(
    shape_id="infant_mortality",
    label="Infant mortality rate",
    pop_type_dcid="MortalityEvent",
    meas_prop_dcid="count",
    stat_type_dcid="measuredValue",
    meas_qual_dcid=None,
    meas_denom_dcid="Count_BirthEvent_LiveBirth",
    slot_keys=(_AGE_GROUP,),
    sv_arc_facts={
        "Count_Death_0Years_AsFractionOf_Count_BirthEvent_LiveBirth": _member(
            "Infant mortality rate"
        ),
        "Count_Death_Infant_AsFractionOf_Count_BirthEvent_LiveBirth": _member(
            "Deaths of infants per live birth", ageGroupClassification="Infant"
        ),
    },
    slot_taxonomy={"how:ageGroupClassification": ["Infant"]},
    value_labels={"Infant": "Infant"},
)


_CARBON_DIOXIDE = replace(
    _EMISSIONS,
    shape_id="carbon_dioxide",
    sv_arc_facts={
        dcid: arcs
        for dcid, arcs in (_EMISSIONS.sv_arc_facts or {}).items()
        if "CarbonDioxide" in dcid
    },
)


def _open(slot: SlotKeyDraft, **fields: object) -> SlotBindingDraft:
    return SlotBindingDraft(
        axis=slot.axis, property_dcid=slot.property_dcid, kind="unbound", **fields
    )


def _value(slot: SlotKeyDraft, value: str) -> SlotBindingDraft:
    return SlotBindingDraft(
        axis=slot.axis, property_dcid=slot.property_dcid, kind="value", value_dcids=[value]
    )


_EVERY_GAS = _open(_GAS, evidence="requested_all", requested_all_phrase="by gas")


@pytest.mark.parametrize(
    ("shape", "variable", "drafted", "bound"),
    [
        pytest.param(
            _EMISSIONS,
            "greenhouse gas emissions",
            [_open(_GAS), _open(_SOURCE)],
            {"emittedThing": ["GreenhouseGas"]},
            id="one-value-named",
        ),
        pytest.param(
            _EMISSIONS, "emissions", [_open(_GAS), _open(_SOURCE)], {}, id="no-value-named"
        ),
        pytest.param(
            _EMISSIONS,
            "greenhouse gas emissions by gas",
            [_EVERY_GAS, _open(_SOURCE)],
            {},
            id="asked-in-full",
        ),
        pytest.param(
            _EMISSIONS,
            "greenhouse gas and carbon dioxide emissions",
            [_open(_GAS), _open(_SOURCE)],
            {},
            id="two-values-named",
        ),
        pytest.param(
            _EMISSIONS,
            "emissions excluding greenhouse gas",
            [_open(_GAS), _open(_SOURCE)],
            {},
            id="value-excluded",
        ),
        pytest.param(
            _EMISSIONS,
            "greenhouse gas emissions",
            [_value(_GAS, "CarbonDioxide"), _open(_SOURCE)],
            {"emittedThing": ["CarbonDioxide"]},
            id="reply-bound-another-value",
        ),
        pytest.param(
            _EMISSIONS,
            "greenhouse gas emissions",
            [_open(_GAS), _value(_SOURCE, "ForestryAndLandUse")],
            {"emissionSource": ["ForestryAndLandUse"]},
            id="no-member-holds-both",
        ),
        pytest.param(
            _CARBON_DIOXIDE,
            "carbon dioxide emissions",
            [_open(_GAS), _open(_SOURCE)],
            {},
            id="every-member-holds-it",
        ),
        pytest.param(
            _INFANT_MORTALITY,
            "infant mortality rate",
            [_open(_AGE_GROUP)],
            {},
            id="label-names-the-measure",
        ),
    ],
)
def test_an_open_slot_binds_the_one_value_the_phrase_names(shape, variable, drafted, bound):
    result, named = _with_named_values(drafted, shape, variable)

    assert {b.property_dcid: b.value_dcids for b in result if b.value_dcids} == bound
    assert named == {b.property_dcid for b in result if b.value_dcids and b not in drafted}
    assert [b.kind for b in result if b not in drafted] == ["value"] * len(named)


def test_settlement_binds_the_gas_a_reply_left_open():
    """The recorded Gemini reply left `emittedThing` unbound, so the answer read every gas and never
    handed the part to the UN SDG series.
    """
    state = qualifier_state(
        variable="greenhouse gas emissions",
        shape_draft=_EMISSIONS,
        bindings=[_open(_GAS, evidence="mentioned"), _open(_SOURCE, evidence="mentioned")],
        unplaced=[],
        entities=("Nigeria",),
    )
    state.capped_shapes = [_EMISSIONS]

    _install_reply(state, _settle_reply(state, _EMISSIONS, state.bind_result.bindings))

    assert [(b.property_dcid, b.kind, b.value_dcids) for b in state.bind_result.bindings] == [
        ("emittedThing", "value", ["GreenhouseGas"]),
        ("emissionSource", "unbound", []),
    ]
    assert state.text_recognized_properties == {"emittedThing"}


_ACTIVITY = SlotKeyDraft(axis="what", property_dcid="activitySource", label="activitySource")

_REAL_ACTIVITY = ShapeDraft(
    shape_id="real_activity",
    label="Real gross domestic product by economic activity",
    pop_type_dcid="EconomicActivity",
    meas_prop_dcid="amount",
    stat_type_dcid="measuredValue",
    meas_qual_dcid="RealValue",
    meas_denom_dcid=None,
    slot_keys=(_ACTIVITY,),
    sv_arc_facts={
        "Amount_EconomicActivity_GrossDomesticProduction_RealValue": _member(
            "Real gross domestic product by economic activity",
            activitySource="GrossDomesticProduction",
        ),
        "Amount_EconomicActivity_GrossValueAdded_RealValue": _member(
            "Amount of Economic Activity (Real Value): Gross Value Added",
            activitySource="GrossValueAdded",
        ),
    },
    slot_taxonomy={"what:activitySource": ["GrossDomesticProduction", "GrossValueAdded"]},
    value_labels={
        "GrossDomesticProduction": "Gross Domestic Production",
        "GrossValueAdded": "Gross Value Added",
    },
)


def _noun(label: str, *pairs: tuple[str, str]) -> MeasurePartitionLabel:
    return MeasurePartitionLabel(axis_values=pairs, label=label)


_GDP = _noun(
    "GDP",
    ("populationType", "EconomicActivity"),
    ("measuredProperty", "amount"),
    ("activitySource", "GrossDomesticProduction"),
)
_GVA = _noun(
    "GVA",
    ("populationType", "EconomicActivity"),
    ("measuredProperty", "amount"),
    ("activitySource", "GrossValueAdded"),
)
_OTHER_GDP = _noun(
    "GDP",
    ("populationType", "EconomicProduction"),
    ("measuredProperty", "amount"),
    ("activitySource", "GrossDomesticProduction"),
)


def _named(*nouns: MeasurePartitionLabel) -> tuple[NamedMeasure, ...]:
    return (NamedMeasure(nouns, ((7, 10),)),)


@pytest.mark.parametrize(
    ("nouns", "drafted", "bound"),
    [
        pytest.param(
            _named(_GDP, _OTHER_GDP),
            [_open(_ACTIVITY)],
            {"activitySource": ["GrossDomesticProduction"]},
            id="the-noun-names-one-held-value",
        ),
        pytest.param(_named(_OTHER_GDP), [_open(_ACTIVITY)], {}, id="another-population"),
        pytest.param(
            (*_named(_GDP), *_named(_GVA)), [_open(_ACTIVITY)], {}, id="two-held-values-named"
        ),
        pytest.param(
            _named(_GDP),
            [_open(_ACTIVITY, evidence="requested_all", requested_all_phrase="by activity")],
            {},
            id="asked-in-full",
        ),
        pytest.param(
            _named(_GDP),
            [_value(_ACTIVITY, "GrossValueAdded")],
            {"activitySource": ["GrossValueAdded"]},
            id="reply-bound-another-value",
        ),
    ],
)
def test_an_open_slot_binds_the_value_a_named_measure_noun_declares(nouns, drafted, bound):
    result, named = _with_named_values(drafted, _REAL_ACTIVITY, "global GDP", nouns)

    assert {b.property_dcid: b.value_dcids for b in result if b.value_dcids} == bound
    assert named == {b.property_dcid for b in result if b.value_dcids and b not in drafted}
