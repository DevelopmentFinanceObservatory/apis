from __future__ import annotations

import pytest

from dfo_data_tools.indexes.code_index.model.shared import get_measure_index
from dfo_data_tools.indexes.code_index.views.labels import family_label
from dfo_data_tools.indexes.code_index.views.members import canonical_identity
from dfo_data_tools.indexes.statvar_members.member_groups import five_tuple_from_identity
from tests.data_tools.indexes.code_index.aid_identity import (
    IMPUTED_PROVENANCE,
    education_aid_identity,
    imputed_education_aid_identity,
)
from tests.data_tools.indexes.code_index.support import INDEX_FIXTURE, load_index

_HEADLINE = "provenance/ONEOECDHeadlineODA"


@pytest.fixture(scope="module")
def index():
    return load_index(INDEX_FIXTURE)


def _iati_expenditure_identity(*, omit: str | None = None) -> dict:
    """Less the slot `omit` when given."""
    identity = education_aid_identity()
    identity["slots"] = [slot for slot in identity["slots"] if slot["property"] != omit]
    identity["slots"].append(
        {
            "property": "iatiTransactionType",
            "binding": {"state": "value", "ref": "IATITransactionType4"},
        }
    )
    identity["slots"].sort(key=lambda slot: slot["property"])
    return identity


def _commitments_identity(*, transaction_type: str | None = None) -> dict:
    """As a measure sibling of a disbursement answer has it (`mint_sibling_identity`)."""
    identity = education_aid_identity()
    identity["shape"]["population_type"] = "FinancialObligation"
    identity["slots"] = [
        slot
        for slot in identity["slots"]
        if slot["property"] not in ("financialFlowType", "nettingBasis")
    ]
    identity["slots"].append(
        {"property": "financialObligationType", "binding": {"state": "value", "ref": "Commitment"}}
    )
    if transaction_type is not None:
        identity["slots"].append(
            {
                "property": "iatiTransactionType",
                "binding": {"state": "value", "ref": transaction_type},
            }
        )
    identity["slots"].sort(key=lambda slot: slot["property"])
    return identity


@pytest.mark.parametrize(
    ("identity", "expected"),
    [
        (
            education_aid_identity(),
            "gross disbursements, education, official development assistance",
        ),
        (imputed_education_aid_identity(), "imputed multilateral ODA, education"),
        # The bound IATI type names the measure (`bound_code_label`).
        (_iati_expenditure_identity(), "expenditure, education, official development assistance"),
        # An identity omitting a declared slot elects no row, yet the partition still has type 4.
        (
            _iati_expenditure_identity(omit="crsTypeOfFinance"),
            "expenditure, education, official development assistance",
        ),
        # No commitments StatVar has type 3, so the bound type names no sibling.
        (
            _commitments_identity(transaction_type="IATITransactionType3"),
            "commitments, education, official development assistance",
        ),
    ],
    ids=[
        "crs",
        "imputed",
        "iati-expenditure",
        "iati-expenditure-slot-omitted",
        "commitments-beside-type-3",
    ],
)
def test_a_family_label_leads_with_the_measure_partition_label(index, identity, expected):
    assert family_label(identity, index=index, measure_index=get_measure_index()) == expected


_HEADLINE_IDENTITY = {
    "identity_version": "spec1",
    "shape": {
        "kind": "statvar_schema",
        "population_type": "FinancialFlow",
        "measured_property": "amount",
        "stat_type": "measuredValue",
        "measurement_qualifier": "Nominal",
    },
    "slots": [
        {"property": "dac1AidType", "binding": {"state": "value", "ref": "DAC1AidType1010"}},
        {"property": "financialFlowType", "binding": {"state": "value", "ref": "Disbursement"}},
        {"property": "nettingBasis", "binding": {"state": "value", "ref": "Net"}},
    ],
    "entities": {"origin": ["country/USA"]},
    "requested_window": {"kind": "range", "start_year": 2015, "end_year": 2020},
}


@pytest.mark.parametrize(
    ("identity", "plain"),
    [
        (
            education_aid_identity(source="provenance/ONEBilateralAndImputedMultilateral"),
            education_aid_identity(),
        ),
        (
            {**_HEADLINE_IDENTITY, "facets": {"provenance": {"state": "value", "ref": _HEADLINE}}},
            _HEADLINE_IDENTITY,
        ),
    ],
    ids=["stacked", "spliced"],
)
def test_a_composite_is_named_by_its_declaration(index, identity, plain):
    """A stacked composite's components share the measure; a spliced one's changes, so its label
    replaces it.
    """
    measures = get_measure_index()
    composite = index.composite(identity["facets"]["provenance"]["ref"])
    assert composite is not None
    plain_label = family_label(plain, index=index, measure_index=measures)
    assert plain_label is not None
    measure, _, slots = plain_label.partition(", ")

    label = family_label(identity, index=index, measure_index=measures)

    lead = [measure, composite.label] if composite.kind == "stacked" else [composite.label]
    assert label == ", ".join([*lead, *([slots] if slots else [])])


_DAC2A_IDENTITY = {
    **_HEADLINE_IDENTITY,
    "slots": [
        {"property": "dac2aAidType", "binding": {"state": "value", "ref": "DAC2aAidType206"}},
        {"property": "financialFlowType", "binding": {"state": "value", "ref": "Disbursement"}},
        {"property": "nettingBasis", "binding": {"state": "value", "ref": "Net"}},
    ],
}


def test_a_stacked_composite_of_one_table_names_its_cut(index):
    """Bilateral destinations are a cut of DAC2a's rows, so the name is total ODA's plus the cut."""
    measures = get_measure_index()
    cut = {
        **_DAC2A_IDENTITY,
        "facets": {"provenance": {"state": "value", "ref": "provenance/ONEDAC2aBilateral"}},
    }
    plain = family_label(_DAC2A_IDENTITY, index=index, measure_index=measures)
    assert plain is not None
    measure, *slots = plain.split(", ")

    label = family_label(cut, index=index, measure_index=measures)

    assert label == ", ".join([f"{measure} (bilateral flows)", *slots])


def test_the_imputed_label_leaves_out_every_slot_its_five_tuple_pins(index):
    identity = imputed_education_aid_identity()
    pinned = index.dataset_pins[IMPUTED_PROVENANCE, five_tuple_from_identity(identity["shape"])]
    bound = {slot["property"] for slot in identity["slots"] if slot["binding"]["state"] == "value"}
    assert pinned.keys() <= bound

    label = family_label(identity, index=index, measure_index=get_measure_index())

    assert label is not None
    _, _, slots = label.partition(", ")
    for value in pinned.values():
        row = index.code_by_dcid(value)
        assert row is not None
        assert row.label not in slots


def test_the_imputed_label_is_one_whether_the_identity_binds_its_pins_or_not(index):
    identity = imputed_education_aid_identity(source=IMPUTED_PROVENANCE)
    for slot in identity["slots"]:
        if slot["property"] in ("crsTypeOfFlow", "dac2aAidType"):
            slot["binding"] = {"state": "unbound"}
    canonical = canonical_identity(index, identity)
    assert canonical != identity

    assert family_label(canonical, index=index, measure_index=get_measure_index()) == (
        family_label(identity, index=index, measure_index=get_measure_index())
    )


def test_a_family_with_no_labelled_partition_names_its_slots_alone(index):
    identity = education_aid_identity()
    identity["shape"]["measured_property"] = "unlabelledProperty"
    purpose = next(slot for slot in identity["slots"] if slot["property"] == "crsPurpose")
    purpose["binding"] = {"state": "set", "refs": ["CRSPurposeCode110", "CRSPurposeCode120"]}

    label = family_label(identity, index=index, measure_index=get_measure_index())

    assert label == "education/health, official development assistance"


def test_a_family_with_nothing_labelled_has_no_label(index):
    identity = {
        "shape": {"population_type": "Person", "measured_property": "count"},
        "slots": [{"property": "gender", "binding": {"state": "unbound"}}],
    }

    assert family_label(identity, index=index, measure_index=get_measure_index()) is None
