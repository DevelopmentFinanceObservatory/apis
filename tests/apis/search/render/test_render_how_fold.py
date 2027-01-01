from __future__ import annotations

import pytest

from dfo_apis.search.models.spec.resolved_facts import (
    OpenConstraintAxisFact,
)
from dfo_apis.search.models.terms.grammar import (
    BindingSet,
    BindingUnbound,
    BindingValue,
    Shape,
    Slot,
    SlotValue,
    TimeWindow,
)
from dfo_apis.search.models.terms.statvar import (
    StatVar,
)
from dfo_apis.search.render.heading import heading_from_parts
from dfo_apis.search.render.plan import render_sentence, render_sentence_plan
from dfo_apis.search.render.tokens import plan_tokens, sentence_from_plan
from tests.apis.search.render._helpers import (
    _gender_slot,
    _how_slot,
    _ref,
    _rendered,
    _residence_type_slot,
    _slot_key,
    _spec,
    _what_slot,
    _where_slot,
    assert_round_trip,
)


def test_single_adjectival_how_slot_folds_before_what():
    spec = _spec(
        measured_property=_ref("count", "count"),
        population_type=_ref("Population", "population"),
        slots=[_gender_slot("schemaFemale", "Female"), _where_slot("Kenya")],
        stat_vars=[
            StatVar(
                ref=_ref("sv1", "SV One"),
                shape_id="test-shape",
                slot_values=[],
                constraint_properties=[],
            ),
            StatVar(
                ref=_ref("sv2", "SV Two"),
                shape_id="test-shape",
                slot_values=[],
                constraint_properties=[],
            ),
        ],
    )
    plan = render_sentence_plan(spec)
    assert_round_trip(plan, render_sentence(spec))
    assert sentence_from_plan(plan) == "Kenya's female population."

    gender_tok = next(t for t in plan if t.property_dcid == "gender")
    assert gender_tok.kind == "slot"
    assert gender_tok.axis == "how"
    assert gender_tok.binding_ref == "how:gender"
    assert gender_tok.text == "female"

    what_idx = next(i for i, t in enumerate(plan) if t.axis == "what")
    assert plan.index(gender_tok) < what_idx


def test_multiple_adjectival_how_slots_fold_in_slot_order():
    spec = _spec(
        measured_property=_ref("count", "count"),
        population_type=_ref("Population", "population"),
        slots=[
            _gender_slot("schemaFemale", "Female"),
            _residence_type_slot("schemaUrban", "Urban"),
            _where_slot("Kenya"),
        ],
        stat_vars=[
            StatVar(
                ref=_ref("sv1", "SV One"),
                shape_id="test-shape",
                slot_values=[],
                constraint_properties=[],
            ),
            StatVar(
                ref=_ref("sv2", "SV Two"),
                shape_id="test-shape",
                slot_values=[],
                constraint_properties=[],
            ),
        ],
    )
    assert _rendered(spec) == "Kenya's female Urban population."


def test_adjectival_and_nonadjectival_how_slots_mix():
    slot = Slot(
        key=_slot_key("how", "gender", "Gender", "gender"),
        binding=BindingValue(
            value=SlotValue(ref=_ref("schemaFemale", "Female"), value_kind="entity")
        ),
    )
    spec = _spec(slots=[slot, _how_slot("health")])
    assert _rendered(spec) == "Female development finance flow for health."


def test_unbound_adjectival_how_slot_stays_in_how_position():
    unbound_gender = Slot(
        key=_slot_key("how", "gender", "Gender", "gender"),
        binding=BindingUnbound(),
    )
    spec = _spec(slots=[_what_slot("ODA Grants"), unbound_gender])
    plan = render_sentence_plan(spec)
    assert_round_trip(plan, render_sentence(spec))
    assert sentence_from_plan(plan) == "ODA Grants."

    what_idx = next(i for i, t in enumerate(plan) if t.axis == "what")
    how_idx = next(i for i, t in enumerate(plan) if t.axis == "how")
    assert how_idx > what_idx  # stays after "what"
    how_tok = plan[how_idx]
    assert how_tok.kind == "slot"
    assert how_tok.text == ""
    assert how_tok.binding_ref == "how:gender"


def test_set_bound_adjectival_how_slot_folds():
    slot = Slot(
        key=_slot_key("how", "gender", "Gender", "gender"),
        binding=BindingSet(
            values=[
                SlotValue(ref=_ref("schemaFemale", "Female"), value_kind="entity"),
                SlotValue(ref=_ref("schemaMale", "Male"), value_kind="entity"),
            ]
        ),
    )
    spec = _spec(slots=[slot])
    assert _rendered(spec) == "Female and Male development finance flow."


def test_adjectival_fold_skips_word_already_named_by_sv_name_fallback():
    """`Count_Person_Male`'s graph name is "Male population", so folding gender=Male as well
    rendered "Male Male population".
    """
    spec = _spec(
        measured_property=_ref("count", "count"),
        population_type=_ref("Person", "Person"),
        slots=[_gender_slot("schemaMale", "Male"), _where_slot("Kenya")],
        stat_vars=[
            StatVar(
                ref=_ref("Count_Person_Male", "Male population"),
                shape_id="test-shape",
                slot_values=[],
                constraint_properties=[],
            )
        ],
    )
    plan = render_sentence_plan(spec)
    assert_round_trip(plan, render_sentence(spec))
    assert sentence_from_plan(plan) == "Kenya's male population."

    gender_tok = next(t for t in plan if t.property_dcid == "gender")
    assert gender_tok.kind == "slot"
    assert gender_tok.axis == "how"
    assert gender_tok.text == ""
    assert gender_tok.binding_ref == "how:gender"
    assert gender_tok.states == []
    assert next(t for t in plan if t.axis == "what").states == ["how:gender"]


def test_adjectival_fold_skips_multiple_words_already_named_by_sv_name():
    """A bound `what` slot keeps this on the per-member redundancy gate: the StatVar-name fold would
    drop both how slots whatever they name.
    """
    spec = _spec(
        slots=[
            _what_slot("Total urban female population"),
            _gender_slot("schemaFemale", "Female"),
            _residence_type_slot("Urban", "Urban"),
            _where_slot("Kenya"),
        ],
    )
    plan = render_sentence_plan(spec)
    assert_round_trip(plan, render_sentence(spec))
    assert sentence_from_plan(plan) == "Kenya's total urban female population."
    what_tok = next(t for t in plan if t.axis == "what")
    assert what_tok.states == [what_tok.binding_ref, "how:gender", "how:residenceType"]


def test_adjectival_fold_still_applies_when_word_not_named_by_what_text():
    """A bound `what` slot keeps this on the per-member redundancy gate, not the StatVar-name fold."""
    spec = _spec(
        slots=[
            _what_slot("Male population"),
            _residence_type_slot("Urban", "Urban"),
            _where_slot("Kenya"),
        ],
    )
    plan = render_sentence_plan(spec)
    assert_round_trip(plan, render_sentence(spec))
    assert sentence_from_plan(plan) == "Kenya's urban Male population."


def test_boolean_dcid_how_value_drops_to_empty_placeholder():
    slot = Slot(
        key=_slot_key(
            "how",
            "fixedBroadbandSubscription",
            "Fixed Broadband Subscription",
            "fixed broadband subscription",
        ),
        binding=BindingValue(value=SlotValue(ref=_ref("True", "True"), value_kind="enum_value")),
    )
    spec = _spec(
        measured_property=_ref("Count_Person_UsingInternet", "Percent of internet users"),
        slots=[slot, _where_slot("Ethiopia")],
    )
    plan = render_sentence_plan(spec)
    assert_round_trip(plan, render_sentence(spec))
    assert sentence_from_plan(plan) == "Ethiopia's percent of internet users."
    assert not any(t.kind == "text" and t.text == " for " for t in plan)
    assert not any("how:fixedBroadbandSubscription" in t.states for t in plan)
    how_tok = next(t for t in plan if t.property_dcid == "fixedBroadbandSubscription")
    assert how_tok.kind == "slot"
    assert how_tok.axis == "how"
    assert how_tok.text == ""
    assert how_tok.binding_ref == "how:fixedBroadbandSubscription"


def test_boolean_literal_how_value_drops_to_empty_placeholder():
    """Literal values do not survive spec identity minting (`_slot_binding_member`), so this calls
    `heading_from_parts` directly.
    """
    shape = Shape(
        shape_id="test-shape",
        label="Test Shape",
        population_type=_ref("DevelopmentFinance", "Development Finance"),
        measured_property=_ref("DevelopmentFinanceFlow", "Development Finance Flow"),
        stat_type=_ref("measuredValue", "Measured Value"),
        measurement_qualifier=None,
        measurement_denominator=None,
        slot_keys=[],
        member_count=1,
    )
    slot = Slot(
        key=_slot_key("how", "isProvisional", "Provisional Flag", "provisional flag"),
        binding=BindingValue(value=SlotValue(value_kind="literal", literal="True")),
    )
    slots = [_what_slot("ODA Grants"), slot]
    plan = plan_tokens(
        heading_from_parts(slots, [], shape, window=None, pinned_properties=frozenset())
    )
    assert_round_trip(plan, sentence_from_plan(plan))
    assert sentence_from_plan(plan) == "ODA Grants."
    how_tok = next(t for t in plan if t.property_dcid == "isProvisional")
    assert how_tok.kind == "slot"
    assert how_tok.text == ""
    assert how_tok.binding_ref == "how:isProvisional"


def test_how_phrase_leading_preposition_gets_no_connective():
    slot = Slot(
        key=_slot_key("how", "measurementMethod", "Measurement Method", "measurement method"),
        binding=BindingValue(
            value=SlotValue(
                ref=_ref("WithCoveredEmployment", "with covered employment"),
                value_kind="enum_value",
            )
        ),
    )
    spec = _spec(
        measured_property=_ref("MovingAverage1Week", "moving average 1 week window"),
        slots=[slot],
    )
    plan = render_sentence_plan(spec)
    assert_round_trip(plan, render_sentence(spec))
    assert sentence_from_plan(plan) == "Moving average 1 week window with covered employment."
    assert not any(t.kind == "text" and t.text == " for " for t in plan)
    how_tok = next(t for t in plan if t.axis == "how")
    assert how_tok.text == "with covered employment"


def test_post_what_slot_folds_when_value_named_in_parenthetical():
    """A bound `what` slot keeps this on the per-member redundancy gate, not the StatVar-name fold."""
    slot = Slot(
        key=_slot_key("how", "measurementMethod", "Measurement Method", "measurement method"),
        binding=BindingValue(
            value=SlotValue(ref=_ref("schemaFemale", "Female"), value_kind="enum_value")
        ),
    )
    spec = _spec(
        slots=[_what_slot("Maternal mortality ratio (female)"), slot],
    )
    plan = render_sentence_plan(spec)
    assert_round_trip(plan, render_sentence(spec))
    assert sentence_from_plan(plan) == "Maternal mortality ratio (female)."
    assert not any(t.kind == "text" and t.text == " for " for t in plan)
    how_tok = next(t for t in plan if t.axis == "how")
    assert how_tok.kind == "slot"
    assert how_tok.text == ""
    assert how_tok.binding_ref == "how:measurementMethod"


def test_set_bound_adjectival_slot_folds_whole_when_any_member_named():
    """A bound `what` slot keeps the test on the per-member gate; a single StatVar name would drop
    the whole how slot.
    """
    slot = Slot(
        key=_slot_key("how", "gender", "Gender", "gender"),
        binding=BindingSet(
            values=[
                SlotValue(ref=_ref("schemaFemale", "Female"), value_kind="entity"),
                SlotValue(ref=_ref("schemaMale", "Male"), value_kind="entity"),
            ]
        ),
    )
    spec = _spec(
        slots=[_what_slot("Female population"), slot, _where_slot("Togo")],
    )
    plan = render_sentence_plan(spec)
    assert_round_trip(plan, render_sentence(spec))
    assert sentence_from_plan(plan) == "Togo's female population."
    assert not any("how:gender" in t.states for t in plan)
    gender_tok = next(t for t in plan if t.property_dcid == "gender")
    assert gender_tok.kind == "slot"
    assert gender_tok.axis == "how"
    assert gender_tok.text == ""
    assert gender_tok.binding_ref == "how:gender"


def test_post_what_set_bound_slot_drops_only_the_named_member():
    """A bound `what` slot keeps this on the per-member gate, not the StatVar-name fold."""
    slot = Slot(
        key=_slot_key("how", "populationSubgroup", "Population Subgroup", "population subgroup"),
        binding=BindingSet(
            values=[
                SlotValue(ref=_ref("schemaFemale", "Female"), value_kind="enum_value"),
                SlotValue(ref=_ref("schemaMale", "Male"), value_kind="enum_value"),
            ]
        ),
    )
    spec = _spec(slots=[_what_slot("Female population"), slot])
    plan = render_sentence_plan(spec)
    assert_round_trip(plan, render_sentence(spec))
    assert sentence_from_plan(plan) == "Female population for Male."
    how_tok = next(t for t in plan if t.axis == "how")
    assert how_tok.kind == "slot"
    assert how_tok.text == "Male"
    assert how_tok.binding_ref == "how:populationSubgroup"
    assert how_tok.states == ["how:populationSubgroup"]
    assert "how:populationSubgroup" not in next(t for t in plan if t.axis == "what").states


def test_statvar_name_folds_how_slot_for_connective_property():
    how_slot = Slot(
        key=_slot_key("how", "activitySource", "Activity Source", "activity source"),
        binding=BindingValue(
            value=SlotValue(
                ref=_ref("GrossDomesticProduction", "GrossDomesticProduction"),
                value_kind="entity",
            )
        ),
    )
    spec = _spec(
        measured_property=_ref("amount", "amount"),
        slots=[how_slot, _where_slot("Guatemala")],
        window=TimeWindow(start_year=1960, end_year=2024),
        resolved_sources=[_ref("WorldDevelopmentIndicators", "World Development Indicators")],
        stat_vars=[
            StatVar(
                ref=_ref(
                    "Amount_EconomicActivity_GrossDomesticProduction_Nominal",
                    "Nominal gross domestic product",
                ),
                shape_id="test-shape",
                slot_values=[],
                constraint_properties=[],
            )
        ],
    )
    plan = render_sentence_plan(spec)
    assert_round_trip(plan, render_sentence(spec))
    assert sentence_from_plan(plan) == (
        "Guatemala's nominal gross domestic product, 1960 to 2024. World Development Indicators."
    )
    how_tok = next(t for t in plan if t.axis == "how")
    assert how_tok.kind == "slot"
    assert how_tok.text == ""
    assert how_tok.property_dcid == "activitySource"
    assert how_tok.binding_ref == "how:activitySource"
    assert next(t for t in plan if t.axis == "what").states == ["how:activitySource"]


def test_statvar_name_folds_how_slot_of_connective_property():
    how_slot = Slot(
        key=_slot_key(
            "how",
            "placeOfResidenceClassification",
            "Place Of Residence Classification",
            "residence classification",
        ),
        binding=BindingValue(value=SlotValue(ref=_ref("Urban", "Urban"), value_kind="entity")),
    )
    spec = _spec(
        measured_property=_ref("count", "count"),
        slots=[how_slot, _where_slot("Kenya")],
        stat_vars=[
            StatVar(
                ref=_ref("Count_Person_Urban", "Total urban population"),
                shape_id="test-shape",
                slot_values=[],
                constraint_properties=[],
            )
        ],
    )
    plan = render_sentence_plan(spec)
    assert_round_trip(plan, render_sentence(spec))
    assert sentence_from_plan(plan) == "Kenya's total urban population."
    how_tok = next(t for t in plan if t.axis == "how")
    assert how_tok.text == ""
    assert how_tok.property_dcid == "placeOfResidenceClassification"


def test_statvar_name_folds_how_slot_catalog_title_case_label():
    how_slot = Slot(
        key=_slot_key("how", "employmentStatus", "Employment Status", "employment status"),
        binding=BindingValue(
            value=SlotValue(ref=_ref("BLS_InLaborForce", "In the Labor Force"), value_kind="entity")
        ),
    )
    spec = _spec(
        measured_property=_ref("count", "count"),
        slots=[how_slot],
        stat_vars=[
            StatVar(
                ref=_ref(
                    "Percent_Person_BLS_InLaborForce",
                    "Percent of Working Age Population in the Labor Force",
                ),
                shape_id="test-shape",
                slot_values=[],
                constraint_properties=[],
            )
        ],
    )
    plan = render_sentence_plan(spec)
    assert_round_trip(plan, render_sentence(spec))
    assert sentence_from_plan(plan) == "Percent of working age population in the labor force."
    how_tok = next(t for t in plan if t.axis == "how")
    assert how_tok.text == ""


def test_how_slot_renders_normally_with_two_resolved_stat_vars():
    spec = _spec(
        measured_property=_ref("fertilityRate", "fertilityRate"),
        slots=[_how_slot("Female")],
        stat_vars=[
            StatVar(
                ref=_ref("sv1", "SV One"),
                shape_id="test-shape",
                slot_values=[],
                constraint_properties=[],
            ),
            StatVar(
                ref=_ref("sv2", "SV Two"),
                shape_id="test-shape",
                slot_values=[],
                constraint_properties=[],
            ),
        ],
    )
    assert _rendered(spec) == "Fertility rate for Female."


def test_keep_how_properties_prevents_the_fold():
    how_slot = Slot(
        key=_slot_key("how", "activitySource", "Activity Source", "activity source"),
        binding=BindingValue(
            value=SlotValue(
                ref=_ref("GrossDomesticProduction", "GrossDomesticProduction"),
                value_kind="entity",
            )
        ),
    )
    spec = _spec(
        measured_property=_ref("amount", "amount"),
        slots=[how_slot],
        stat_vars=[
            StatVar(
                ref=_ref(
                    "Amount_EconomicActivity_GrossDomesticProduction_Nominal",
                    "Nominal gross domestic product",
                ),
                shape_id="test-shape",
                slot_values=[],
                constraint_properties=[],
            )
        ],
    )
    plan = render_sentence_plan(spec, keep_how_properties=frozenset({"activitySource"}))
    rendered = sentence_from_plan(plan)
    assert_round_trip(plan, rendered)
    assert rendered == "Nominal gross domestic product for gross domestic production."
    how_tok = next(t for t in plan if t.axis == "how")
    assert how_tok.text == "gross domestic production"


_PPG = ("PublicOrPubliclyGuaranteed", "public or publicly guaranteed")
_PUBLICLY_GUARANTEED = ("PubliclyGuaranteedClaim", "publicly guaranteed")
_GENERAL_GOVERNMENT = ("IDSDebtorTypeGG", "general government (IDS debtor type)")
_PUBLIC_SECTOR = ("IDSDebtorTypePS", "public sector (IDS debtor type)")
_PRIVATE_SECTOR = ("IDSDebtorTypePrivateSector", "private sector (IDS debtor type)")


def _value_slot(prop: str, prop_label: str, value: tuple[str, str]) -> Slot:
    return Slot(
        key=_slot_key("how", prop, prop_label, prop_label),
        binding=BindingValue(value=SlotValue(ref=_ref(*value), value_kind="enum_value")),
    )


def _debt_service(slots: list[Slot], open_axis_facts=None) -> str:
    return _rendered(
        _spec(
            measured_property=_ref("amount", "debt service"),
            population_type=_ref("FinancialFlow", "financial flow"),
            slots=slots,
            open_axis_facts=open_axis_facts,
            stat_vars=[
                StatVar(
                    ref=_ref(f"sv{n}", f"SV {n}"),
                    shape_id="test-shape",
                    slot_values=[],
                    constraint_properties=[],
                )
                for n in (1, 2)
            ],
        )
    )


@pytest.mark.parametrize(
    ("debtor", "guarantee", "kept"),
    [
        (_GENERAL_GOVERNMENT, _PPG, False),
        (_PUBLIC_SECTOR, _PPG, False),
        (_PRIVATE_SECTOR, _PPG, True),
        (_PRIVATE_SECTOR, _PUBLICLY_GUARANTEED, True),
        (None, _PPG, True),
    ],
    ids=["general-government", "public-sector", "private-ppg", "private-guaranteed", "aggregate"],
)
def test_a_public_sector_debtor_type_drops_the_guarantee_it_implies(debtor, guarantee, kept):
    slots = [_value_slot("guaranteeStatus", "guarantee status", guarantee)]
    if debtor is not None:
        slots.append(_value_slot("idsDebtorType", "IDS debtor type", debtor))
    rendered = _debt_service(slots)

    assert (f"for {guarantee[1]}" in rendered) is kept, rendered
    if debtor is not None:
        assert debtor[1].removesuffix(" (IDS debtor type)") in rendered, rendered


def test_an_agreed_public_sector_debtor_drops_the_bound_guarantee():
    fact = OpenConstraintAxisFact(
        property="idsDebtorType",
        varies=False,
        value=_ref(*_GENERAL_GOVERNMENT),
        distinct_count=1,
        undeclared_count=0,
    )
    rendered = _debt_service(
        [_value_slot("guaranteeStatus", "guarantee status", _PPG)], open_axis_facts=[fact]
    )

    assert "publicly guaranteed" not in rendered, rendered
