from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from dfo_apis.search.families.values.measure_families import MeasurePartition
from dfo_apis.search.models.response import (
    DefinitePart,
)
from dfo_apis.search.models.spec.coverage import (
    BreadthDim,
    CoverageBreadth,
)
from dfo_apis.search.models.spec.options import (
    SlotOption,
    SlotOptions,
)
from dfo_apis.search.models.spec.resolved_facts import (
    OpenConstraintAxisFact,
    ResolvedFacet,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.terms.entity import (
    EntityGroup,
)
from dfo_apis.search.models.terms.grammar import (
    BindingUnbound,
    BindingValue,
    GraphRef,
    Slot,
    SlotValue,
)
from dfo_apis.search.models.terms.statvar import (
    StatVar,
)
from dfo_apis.search.render.facts.words import content_words
from dfo_apis.search.render.heading import heading_for, heading_from_parts
from dfo_apis.search.render.parts.candidates import candidates_sentence_plan
from dfo_apis.search.render.parts.envelope import compose_envelope_sentence
from dfo_apis.search.render.parts.no_data import no_data_sentence_plan
from dfo_apis.search.render.plan import render_sentence, render_sentence_plan
from dfo_apis.search.render.tokens import heading_tokens, plan_words, sentence_from_plan
from search.engine.spec_build import measure_label_for_partition
from tests.apis.search.render._helpers import (
    _entity_from,
    _entity_to,
    _ref,
    _slot_key,
    _spec,
    _where_place_slot,
    assert_round_trip,
    recorded_spec,
)


def _how(prop: str, dcid: str, label: str) -> Slot:
    return Slot(
        key=_slot_key("how", prop, prop, prop),
        binding=BindingValue(value=SlotValue(ref=_ref(dcid, label), value_kind="enum_value")),
    )


_CRS_GROSS_ODA = (
    "Amount_FinancialFlow_Gross_Disbursement_CRSTypeOfFlow10_CRSTypeOfFinance110_"
    "CRSCooperationModalityA01_CRSPurposeCode11330_Nominal"
)


def _members(*constraint_properties: str, dcid: str = "sv1") -> list[StatVar]:
    return [
        StatVar(
            ref=_ref(dcid, "SV1"),
            shape_id="test-shape",
            slot_values=[],
            constraint_properties=sorted(constraint_properties),
        )
    ]


def _with(spec: Spec, **resolved: object) -> Spec:
    return spec.model_copy(update={"resolved": spec.resolved.model_copy(update=resolved)})


def _with_measure_label(spec: Spec) -> Spec:
    label = measure_label_for_partition(MeasurePartition(values=_MLS_001_PARTITION, members=()))
    labelled = _with(spec, measure_label=label.text, measure_label_axes=label.axes)
    return labelled.model_copy(
        update={
            "resolved": labelled.resolved.stating_measure_label_named_values(label.named_values)
        }
    )


def _aid(*, entities, **kwargs) -> Spec:
    return _spec(
        population_type=_ref("FinancialFlow", "Financial flow"),
        measured_property=_ref("amount", "amount"),
        slots=[
            _how("crsTypeOfFlow", "CRSTypeOfFlow10", "official development assistance"),
            _how("financialFlowType", "Disbursement", "disbursement"),
            _how("nettingBasis", "Gross", "gross"),
        ],
        entities=entities,
        stat_vars=_members(
            "crsTypeOfFlow", "financialFlowType", "nettingBasis", dcid=_CRS_GROSS_ODA
        ),
        measure_label="gross disbursements",
        measure_label_axes=["financialFlowType", "nettingBasis"],
        **kwargs,
    )


def _debt_stock(**kwargs) -> Spec:
    return _spec(
        population_type=_ref("FinancialPosition", "Financial position"),
        measured_property=_ref("amount", "amount"),
        entities=[_entity_to("country/KEN", "Kenya")],
        stat_vars=_members("financialPositionType"),
        open_axis_facts=[
            OpenConstraintAxisFact(
                property="financialPositionType",
                varies=False,
                value=_ref("AmountOutstanding", "amount outstanding"),
                distinct_count=1,
                undeclared_count=0,
            )
        ],
        **kwargs,
    )


def _heading_cases() -> list[object]:
    debt_service = _spec(
        population_type=_ref("FinancialFlow", "Financial flow"),
        measured_property=_ref("amount", "amount"),
        slots=[_how("financialFlowType", "ServicingPayment", "servicing payment")],
        entities=[_entity_to("country/GHA", "Ghana"), _entity_from("country/CHN", "China")],
        stat_vars=_members("financialFlowType"),
    )
    gdp_per_capita = _spec(
        population_type=_ref("EconomicProduction", "Economic production"),
        measured_property=_ref("valueAdded", "value added"),
        measurement_denominator=_ref("Count_Person", "Total population"),
        slots=[
            _how("currencyConversionBasis", "PurchasingPowerParityRate", "purchasing power parity"),
            _how("fixedCapitalConsumptionBasis", "GrossOfFixedCapitalConsumption", "gross"),
            _how("productTaxBasis", "IncludingProductTaxes", "including taxes on products"),
            _where_place_slot("country/JPN", "Japan"),
        ],
        stat_vars=_members(
            "currencyConversionBasis", "fixedCapitalConsumptionBasis", "productTaxBasis"
        ),
        facets={
            "unit": ResolvedFacet(
                basis="fallback", ref="PPPInternationalDollar", label="PPP international dollar"
            )
        },
    )
    gni = _spec(
        population_type=_ref("EconomicUnit", "economic unit"),
        measured_property=_ref("primaryIncome", "primary income"),
        slots=[
            _how("fixedCapitalConsumptionBasis", "GrossOfFixedCapitalConsumption", "gross"),
            _where_place_slot("country/DNK", "Denmark"),
        ],
        stat_vars=_members("fixedCapitalConsumptionBasis"),
    )
    return [
        pytest.param(
            _aid(
                entities=[
                    _entity_to("country/KEN", "Kenya"),
                    _entity_from("country/DEU", "Germany"),
                ]
            ),
            "Germany's gross ODA disbursements to Kenya.",
            id="aid",
        ),
        pytest.param(debt_service, "Ghana's external debt service owed to China.", id="debt"),
        pytest.param(
            gdp_per_capita, "Japan's GDP per capita in PPP international dollars.", id="weo"
        ),
        pytest.param(gni, "Denmark's gross national income.", id="weo-gni"),
    ]


@pytest.mark.parametrize(
    ("dcid", "constraint_properties", "expected"),
    [
        pytest.param(
            _CRS_GROSS_ODA,
            ("crsTypeOfFlow", "financialFlowType", "nettingBasis"),
            "aid",
            id="crs",
        ),
        pytest.param(
            "Amount_FinancialFlow_Net_Disbursement_DAC1AidType8863_Nominal",
            ("dac1AidType", "financialFlowType", "nettingBasis"),
            "aid",
            id="dac1-net-disbursement",
        ),
        pytest.param(
            "Amount_FinancialFlow_Net_Disbursement_DAC2aAidType206_Nominal",
            ("dac2aAidType", "financialFlowType", "nettingBasis"),
            "aid",
            id="dac2a-net-disbursement",
        ),
        pytest.param(
            "Amount_FinancialFlow_Net_Disbursement_DACTypeOfFinanceNonGrants_DAC2bAidType297_Nominal",
            ("dac2bAidType", "dacTypeOfFinance", "financialFlowType", "nettingBasis"),
            "aid",
            id="dac2b-interest-received",
        ),
        pytest.param(
            "Amount_FinancialFlow_Disbursement_LongTermMaturity_WithIMFCredit_Nominal",
            ("financialFlowType", "includesIMFCredit", "maturityBand"),
            "debt_lending",
            id="ids-disbursement",
        ),
    ],
)
def test_a_disbursement_reads_in_the_family_its_index_row_declares(
    dcid: str, constraint_properties: tuple[str, ...], expected: str
):
    spec = _spec(
        population_type=_ref("FinancialFlow", "Financial flow"),
        measured_property=_ref("amount", "amount"),
        slots=[_how("financialFlowType", "Disbursement", "disbursement")],
        entities=[_entity_from("country/DEU", "Germany"), _entity_to("country/KEN", "Kenya")],
        stat_vars=_members(*constraint_properties, dcid=dcid),
    )
    assert heading_for(spec).heading.family == expected


@pytest.mark.parametrize(("spec", "expected"), _heading_cases())
def test_heading_reads_in_possessive_order_with_family_wording(spec: Spec, expected: str):
    plan = render_sentence_plan(spec)
    assert_round_trip(plan, render_sentence(spec))
    assert sentence_from_plan(plan) == expected
    assert all(t.segment == "heading" for t in plan)
    assert all(t.text == "" for t in plan if t.axis == "how")


def test_role_tokens_carry_the_role_refs():
    spec = _aid(
        entities=[_entity_to("country/KEN", "Kenya"), _entity_from("country/DEU", "Germany")]
    )
    plan = render_sentence_plan(spec)
    roles = {t.role: (t.text, t.binding_ref, t.entity_refs) for t in plan if t.role}
    assert roles == {
        "origin": ("Germany", "origin:", ["country/DEU"]),
        "destination": ("Kenya", "where:", ["country/KEN"]),
    }


_DONORS = [
    _entity_from("country/AUT", "Austria"),
    _entity_from("country/BEL", "Belgium"),
    _entity_from("country/BGR", "Bulgaria"),
    _entity_from("country/CYP", "Cyprus"),
]


@pytest.mark.parametrize(
    ("donors", "groups", "expected"),
    [
        pytest.param(
            _DONORS[:3],
            None,
            "Gross ODA disbursements to Ethiopia from Austria, Belgium, and Bulgaria.",
            id="three-named",
        ),
        pytest.param(
            _DONORS,
            None,
            "Gross ODA disbursements to Ethiopia from 4 providers.",
            id="four-counted",
        ),
        pytest.param(
            _DONORS,
            {"origin": EntityGroup(label="EU member states")},
            "Gross ODA disbursements to Ethiopia from the 4 EU member states.",
            id="group",
        ),
        pytest.param(
            _DONORS,
            {"origin": EntityGroup(label="DAC donors")},
            "Gross ODA disbursements to Ethiopia from the 4 DAC donors.",
            id="group-named-by-its-members",
        ),
        pytest.param(
            _DONORS,
            {"origin": EntityGroup(label="European Union", entity_type="ContinentalUnion")},
            "Gross ODA disbursements to Ethiopia from the 4 European Union members.",
            id="group-with-a-union-node",
        ),
    ],
)
def test_a_role_names_at_most_three_entities(donors, groups, expected: str):
    spec = _aid(entities=[_entity_to("country/ETH", "Ethiopia"), *donors])
    spec = _with(spec, entity_groups=groups)
    plan = render_sentence_plan(spec)
    assert sentence_from_plan(plan) == expected
    origin = next(t for t in plan if t.role == "origin")
    assert origin.entity_refs == [e.ref.ref for e in donors]


_AFRICAN = [_entity_to(f"country/{code}", code) for code in ("ETH", "GHA", "KEN", "MWI")]
_UNALLOCATED = [
    _entity_to(dcid, f"{dcid}, unallocated by country")
    for dcid in ("DACAfricaUnallocated", "DACEasternAfricaUnallocated")
]
_AFRICA = {"destination": EntityGroup(ref="africa", label="Africa", entity_type="Continent")}


@pytest.mark.parametrize(
    ("recipients", "groups", "counted", "said"),
    [
        pytest.param(
            [*_AFRICAN, *_UNALLOCATED],
            _AFRICA,
            True,
            "the 4 countries and territories in Africa and 2 unallocated amounts",
            id="region",
        ),
        pytest.param(
            [*_AFRICAN, _UNALLOCATED[0]],
            None,
            True,
            "4 recipients and 1 unallocated amount",
            id="no-group",
        ),
        pytest.param(
            [*_AFRICAN, *_UNALLOCATED],
            _AFRICA,
            False,
            "the countries and territories in Africa and unallocated amounts",
            id="uncounted",
        ),
        pytest.param(
            _AFRICAN,
            _AFRICA,
            True,
            "the 4 countries and territories in Africa",
            id="countries-alone",
        ),
    ],
)
def test_an_unallocated_amount_is_not_counted_as_a_country(recipients, groups, counted, said):
    """A summed region also binds amounts its source allocates to no country, counted after the
    countries.
    """
    spec = _aid(entities=[_entity_from("country/DEU", "Germany"), *recipients])
    plan = heading_tokens(
        heading_from_parts(
            spec.resolved.slots,
            spec.resolved.entities,
            spec.resolved.shape,
            None,
            facts=spec.resolved.sentence_facts,
            pinned_properties=frozenset(),
            entity_groups=groups,
            counted=counted,
        ).heading
    )
    destination = next(t for t in plan if t.role == "destination")
    assert destination.text == said
    assert destination.entity_refs == [e.ref.ref for e in recipients]


@pytest.mark.parametrize(
    ("dcid", "label", "entity_type"),
    [
        ("africa", "Africa", "Continent"),
        ("WesternAfrica", "Western Africa", "UNGeoRegion"),
        ("undata-geo/G00134000", "Americas", "GeoRegion"),
        ("EasternAfrica", "Eastern Africa", "Country"),
    ],
)
def test_a_region_group_reads_as_the_places_in_it(dcid: str, label: str, entity_type: str):
    """A place in a region is no member of it, and the membership policy decides what is a region
    whatever the node's graph type: dev types the Americas a `GeoRegion`.
    """
    region = EntityGroup(ref=dcid, label=label, entity_type=entity_type)
    spec = _aid(entities=[_entity_to("country/ETH", "Ethiopia"), *_DONORS])
    spec = _with(spec, entity_groups={"origin": region})

    plan = render_sentence_plan(spec)

    origin = next(t for t in plan if t.role == "origin")
    assert "4" in origin.text.split()
    assert origin.text.endswith(f"in {label}")
    assert "members" not in sentence_from_plan(plan)
    assert origin.entity_refs == [e.ref.ref for e in _DONORS]


@pytest.mark.parametrize(
    ("member_count", "expected"),
    [
        pytest.param(162, "Germany's gross ODA disbursements to 162 recipients.", id="count"),
        pytest.param(1, "Germany's gross ODA disbursements.", id="one-unnamed-says-nothing"),
    ],
)
def test_an_open_role_reads_its_count(member_count: int, expected: str):
    """A count of one with no name says nothing, so it reads nothing, never "1 recipients"."""
    spec = _aid(
        entities=[_entity_from("country/DEU", "Germany")],
        coverage=CoverageBreadth(
            has_data=True, dimensions=[BreadthDim(label="recipients", count=member_count)]
        ),
    )
    plan = render_sentence_plan(spec)
    assert sentence_from_plan(plan) == expected
    tokens = [(t.text, t.binding_ref, t.entity_refs) for t in plan if t.role == "destination"]
    assert tokens == ([] if member_count == 1 else [("162 recipients", "where:", [])])


def test_an_open_role_with_no_count_reads_all_unless_a_how_value_narrows_it():
    plan = render_sentence_plan(_debt_stock())
    assert sentence_from_plan(plan) == "Kenya's outstanding external debt owed to all creditors."
    creditors = next(t for t in plan if t.role == "origin")
    assert (creditors.text, creditors.binding_ref) == ("all creditors", "origin:")

    narrowed = _debt_stock(slots=[_how("idsCreditorType", "Bondholders", "bondholders")])
    assert render_sentence(narrowed) == "Kenya's outstanding external debt owed to bondholders."


def _options(prop: str, *, values: int, truncated: bool) -> SlotOptions:
    return SlotOptions(
        key=_slot_key("how", prop, prop, prop),
        options=[
            SlotOption(
                value=SlotValue(ref=GraphRef(ref=f"v{i}", label=f"v{i}"), value_kind="enum_value")
            )
            for i in range(values)
        ],
        truncated=truncated,
        source="observed",
    )


@pytest.mark.parametrize(
    ("values", "truncated"),
    [
        pytest.param(1, True, id="one-observed"),
        pytest.param(1, False, id="one-in-full-level"),
        pytest.param(3, True, id="several-observed"),
    ],
)
def test_a_bound_how_slot_speaks_whatever_its_observed_options_hold(values: int, truncated: bool):
    """The one-observed row is a resubmit's menu, whose posted members have only the bound value."""
    spec = _aid(
        entities=[_entity_to("country/KEN", "Kenya"), _entity_from("country/DEU", "Germany")]
    )
    spec = _with(
        spec,
        slots=[*spec.resolved.slots, _how("crsPurpose", "CRSPurposeCode14030", "basic sanitation")],
        slot_options=[_options("crsPurpose", values=values, truncated=truncated)],
    )
    plan = render_sentence_plan(spec)
    assert sentence_from_plan(plan) == (
        "Germany's gross ODA disbursements to Kenya for basic sanitation."
    )
    purpose = next(t for t in plan if t.property_dcid == "crsPurpose")
    assert purpose.binding_ref == "how:crsPurpose"


def test_values_the_members_share_beside_an_authored_noun_are_silent():
    spec = _aid(
        entities=[_entity_to("country/MWI", "Malawi"), _entity_from("org/GF", "Global Fund")]
    )
    spec = _with(
        spec,
        slots=[
            *spec.resolved.slots,
            Slot(
                key=_slot_key("how", "crsTypeOfFinance", "type of finance", "instrument"),
                binding=BindingUnbound(),
            ),
        ],
        open_axis_facts=[
            OpenConstraintAxisFact(
                property="crsTypeOfFinance",
                varies=False,
                value=_ref("CRSTypeOfFinance110", "standard grant"),
                distinct_count=1,
                undeclared_count=0,
            )
        ],
    )
    plan = render_sentence_plan(spec)
    assert sentence_from_plan(plan) == "Global Fund's gross ODA disbursements to Malawi."
    instrument = next(t for t in plan if t.property_dcid == "crsTypeOfFinance")
    assert (instrument.text, instrument.binding_ref) == ("", "how:crsTypeOfFinance")

    kept = render_sentence_plan(spec, keep_how_properties=frozenset({"crsTypeOfFinance"}))
    assert sentence_from_plan(kept) == (
        "Global Fund's gross ODA disbursements to Malawi as standard grants."
    )


def test_mls_001_names_the_imputed_multilateral_measure_once():
    recorded = recorded_spec(json.loads(Path(__file__).with_name("mls_001_spec.json").read_text()))
    spec = _with_measure_label(recorded)
    plan = render_sentence_plan(spec)
    heading = sentence_from_plan([t for t in plan if t.segment == "heading"])
    assert heading == "Norway's imputed multilateral ODA to 175 recipients, 2011 to 2024."
    silent = {t.binding_ref for t in plan if t.axis == "how" and not t.text}
    assert {"how:crsTypeOfFlow", "how:dac2aAidType"} <= silent
    noun = heading_for(spec).heading.noun
    assert noun.named_axes == ("dac2aAidType",)
    assert {"crsTypeOfFlow", "dac2aAidType"} <= noun.consumed_axes


def test_every_sentence_surface_leaves_out_a_slot_the_five_tuple_pins():
    """mls-001's measure label names neither pinned slot, so only the pins keep "for imputed
    multilateral ODA" out of the sentences.
    """
    spec = recorded_spec(json.loads(Path(__file__).with_name("mls_001_spec.json").read_text()))
    assert not spec.resolved.measure_label_named_values
    sentence = render_sentence_plan(spec)
    part = DefinitePart(
        status="definite",
        warnings=[],
        spec=spec.model_copy(
            update={"resolved": spec.resolved.model_copy(update={"sentence_plan": sentence})}
        ),
    )
    envelope = compose_envelope_sentence([part])
    assert envelope is not None
    surfaces = {
        "spec": sentence_from_plan(sentence),
        "envelope": envelope[0],
        "candidates": sentence_from_plan(candidates_sentence_plan([spec, spec])),
        "no_data": sentence_from_plan(
            no_data_sentence_plan(
                "no_observations", gate="no_member_has_data_at_place", flagged_match=spec
            )
        ),
    }
    assert {
        name: "imputed multilateral ODA" in text for name, text in surfaces.items()
    } == dict.fromkeys(surfaces, False)


def test_heading_tokens_leave_out_the_period_and_take_claim_form():
    recorded = recorded_spec(json.loads(Path(__file__).with_name("mls_001_spec.json").read_text()))
    plan = heading_for(_with_measure_label(recorded))
    heading = plan.heading
    assert sentence_from_plan(heading_tokens(heading, period=False)) == (
        "Norway's imputed multilateral ODA to 175 recipients."
    )
    assert sentence_from_plan(heading_tokens(heading, period=False, claim=True)) == (
        "Norway's imputed multilateral ODA to 175 recipients"
    )
    unled = dataclasses.replace(
        heading, lead=None, noun=dataclasses.replace(heading.noun, text="Gross disbursements")
    )
    assert sentence_from_plan(heading_tokens(unled, claim=True)) == (
        "gross disbursements to 175 recipients, 2011 to 2024"
    )
    assert {"norway's", "imputed", "oda", "recipients", "2024", "sectors"} <= plan_words(plan)
    assert "sectors" not in content_words(sentence_from_plan(heading_tokens(heading)))


_MLS_001_PARTITION = (
    ("populationType", "FinancialFlow"),
    ("measuredProperty", "attributedAmount"),
    ("measurementQualifier", "Nominal"),
    ("financialFlowType", "Disbursement"),
    ("financialObligationType", None),
    ("nettingBasis", "Gross"),
)
