"""Which two series count the same amounts, which do not, and which facts may refuse a sum."""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping

import pytest

from dfo_analysis_engine.kernel.memberships import SeriesRelation
from dfo_data_tools.indexes.code_index.model.declarations import FLOW_FORMS, PARTITIONS
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.series_relations import (
    SeriesDefinition,
    SeriesRelations,
    codes_definition,
    relate_definitions,
)
from dfo_data_tools.indexes.statvar_members.types import FiveTuple
from tests.data_tools.indexes.code_index.support import INDEX_FIXTURE, PRODUCTION_CODES, load_index

APART = (SeriesRelation.APART, False)
EQUAL = (SeriesRelation.EQUAL, True)
INSIDE = (SeriesRelation.INSIDE, True)
INSIDE_CAUTION = (SeriesRelation.INSIDE, False)
OVERLAPS = (SeriesRelation.OVERLAPS, True)
OVERLAPS_CAUTION = (SeriesRelation.OVERLAPS, False)
NOT_KNOWN = (SeriesRelation.NOT_KNOWN, False)

_CRS = "provenance/OECDCreditorReportingSystem"
_CLIMATE = "provenance/ONEClimateFinance"
_CRDF = "provenance/OECDClimateRelatedDevelopmentFinance"
_WDI = "dc/base/WorldDevelopmentIndicators"

_GROSS = "Amount_FinancialFlow_Gross_Disbursement"
_NET = "Amount_FinancialFlow_Net_Disbursement"
_COMMITTED = "Amount_FinancialObligation_Commitment"
_IMPUTED = "AttributedAmount_FinancialFlow_Gross_Disbursement"
_GRANTS = f"{_GROSS}_DACTypeOfFinanceGrants_DAC2aAidType201_Nominal"
_LOANS = f"{_NET}_DACTypeOfFinanceNonGrants_DAC2aAidType218_Nominal"
_ODA_NET = f"{_NET}_DAC2aAidType206_Nominal"
_ODA_GROSS = f"{_GROSS}_DAC2aAidType206_Nominal"
_SERVICE = "Amount_FinancialFlow_ServicingPayment_PublicOrPubliclyGuaranteed_Nominal"
_INTEREST = "Amount_FinancialFlow_InterestPayment_PublicOrPubliclyGuaranteed_Nominal"
_PRINCIPAL = "Amount_FinancialFlow_PrincipalRepayment_PublicOrPubliclyGuaranteed_Nominal"
_DEBT_STOCK = "Amount_FinancialPosition_AmountOutstanding_PublicOrPubliclyGuaranteed_Nominal"


def _crs(purpose: str, *, measure: str = _GROSS, flow: str = "10") -> str:
    return (
        f"{measure}_CRSTypeOfFlow{flow}_CRSTypeOfFinance110_CRSCooperationModalityC01"
        f"_CRSPurposeCode{purpose}_Nominal"
    )


@pytest.fixture(scope="module")
def index() -> CodeIndex:
    return load_index(INDEX_FIXTURE)


@pytest.fixture(scope="module")
def relations(index: CodeIndex) -> SeriesRelations:
    return SeriesRelations(index)


@pytest.mark.parametrize(
    ("one", "other", "expected", "dimension"),
    [
        pytest.param(_GRANTS, _ODA_NET, INSIDE, "dac2aAidType", id="grants-in-total-oda"),
        pytest.param(_crs("12220"), _ODA_NET, INSIDE, "crsPurpose", id="crs-health-in-total-oda"),
        pytest.param(
            _crs("12220"),
            f"{_NET}_DAC1AidType1010_Nominal",
            INSIDE,
            "crsPurpose",
            id="crs-health-in-dac1-oda",
        ),
        pytest.param(
            _crs("72010"),
            f"{_GROSS}_DAC2aAidType216_Nominal",
            INSIDE,
            "crsPurpose",
            id="crs-relief-in-humanitarian-aid",
        ),
        pytest.param(_ODA_NET, _ODA_GROSS, OVERLAPS, "nettingBasis", id="net-and-gross"),
        pytest.param(
            _ODA_NET, f"{_NET}_DAC1AidType1010_Nominal", EQUAL, "", id="oda-of-two-tables"
        ),
        pytest.param(
            f"{_COMMITTED}_DAC1AidType1010_Nominal",
            _ODA_NET,
            OVERLAPS_CAUTION,
            "populationType",
            id="commitments-and-disbursements",
        ),
        pytest.param(
            "Amount_FinancialObligation_Commitment_CRSTypeOfFlow10_CRSTypeOfFinance110"
            "_CRSCooperationModalityC01_CRSPurposeCode12220_Nominal",
            _crs("12220"),
            OVERLAPS_CAUTION,
            "populationType",
            id="commitments-and-disbursements-of-one-sector",
        ),
        pytest.param(_INTEREST, _SERVICE, INSIDE, "financialFlowType", id="interest-in-service"),
        pytest.param(_PRINCIPAL, _SERVICE, INSIDE, "financialFlowType", id="principal-in-service"),
        pytest.param(
            f"{_NET}_DAC1AidType1015_Nominal",
            f"{_NET}_DAC1AidType1010_Nominal",
            INSIDE,
            "dac1AidType",
            id="bilateral-in-dac1-oda",
        ),
        pytest.param(
            f"{_NET}_DAC1AidType2000_Nominal",
            f"{_NET}_DAC1AidType1010_Nominal",
            INSIDE,
            "dac1AidType",
            id="multilateral-in-dac1-oda",
        ),
        pytest.param(
            f"{_GROSS}_DACTypeOfFinanceGrants_DAC1AidType1010_Nominal",
            f"{_GROSS}_DAC1AidType1010_Nominal",
            INSIDE,
            "dacTypeOfFinance",
            id="grants-of-a-dac1-line",
        ),
        pytest.param(
            f"{_NET}_DACTypeOfFinanceNonGrants_DAC2aAidType205_Nominal",
            _ODA_NET,
            INSIDE_CAUTION,
            "dac2aAidType",
            id="a-parent-only-the-graph-gives",
        ),
        pytest.param(
            "Amount_FinancialFlow_InterestPayment_IDSDebtorTypeGG_Nominal",
            "Amount_FinancialFlow_InterestPayment_IDSDebtorTypePS_Nominal",
            INSIDE_CAUTION,
            "idsDebtorType",
            id="a-value-parent-only-the-graph-gives",
        ),
        pytest.param(
            _INTEREST,
            "Amount_FinancialFlow_InterestPayment_IDSCreditorTypeBLAT_Nominal",
            NOT_KNOWN,
            "guaranteeStatus",
            id="a-property-one-variable-leaves-out",
        ),
        pytest.param(
            _crs("12220"), _GRANTS, NOT_KNOWN, "crsPurpose", id="a-narrower-concept-is-no-proof"
        ),
        pytest.param(
            _crs("12220"),
            f"{_GROSS}_DAC2aAidType207_Nominal",
            NOT_KNOWN,
            "crsPurpose",
            id="a-line-the-crs-has-no-code-for",
        ),
        pytest.param(
            _crs("12220"), _DEBT_STOCK, NOT_KNOWN, "provenance", id="aid-and-external-debt"
        ),
        pytest.param(
            f"{_IMPUTED}_DAC2aAidType106_Nominal",
            f"{_NET}_DAC1AidType1010_Nominal",
            NOT_KNOWN,
            "provenance",
            id="imputed-aid-and-oda-with-core-contributions",
        ),
        pytest.param(
            _ODA_NET,
            f"{_ODA_NET}_AsAFractionOf_Count_Person",
            NOT_KNOWN,
            "measurementDenominator",
            id="an-amount-and-its-rate",
        ),
        pytest.param(_GRANTS, "NoSuchVariable", NOT_KNOWN, "", id="an-unlisted-variable"),
        pytest.param(_GRANTS, _LOANS, APART, "dac2aAidType", id="grants-and-loans"),
        pytest.param(
            f"{_NET}_DAC1AidType1015_Nominal",
            f"{_NET}_DAC1AidType2000_Nominal",
            APART,
            "dac1AidType",
            id="bilateral-and-multilateral",
        ),
        pytest.param(
            _PRINCIPAL, _INTEREST, APART, "financialFlowType", id="principal-and-interest"
        ),
        pytest.param(_crs("12220"), _crs("11220"), APART, "crsPurpose", id="two-sectors"),
        pytest.param(
            _crs("72010"),
            _crs("12220", measure=_NET),
            APART,
            "crsPurpose",
            id="two-sectors-net-and-gross",
        ),
        pytest.param(
            _ODA_NET,
            f"{_IMPUTED}_DAC2aAidType106_Nominal",
            APART,
            "measuredProperty",
            id="bilateral-and-imputed-of-one-table",
        ),
        pytest.param(
            _crs("12220"),
            f"{_IMPUTED}_DAC2aAidType106_Nominal",
            APART,
            "measuredProperty",
            id="bilateral-and-imputed-of-two-tables",
        ),
        pytest.param(
            _ODA_NET,
            f"{_NET}_DAC2bAidType296_Nominal",
            APART,
            "crsTypeOfFlow",
            id="oda-and-official-non-concessional-flows",
        ),
        pytest.param(
            f"{_NET}_DAC1AidType1010_Nominal",
            f"{_NET}_DAC1AidType200_Nominal",
            APART,
            "crsTypeOfFlow",
            id="oda-and-other-official-flows-of-one-table",
        ),
    ],
)
def test_two_variables(
    index: CodeIndex,
    relations: SeriesRelations,
    one: str,
    other: str,
    expected: tuple[SeriesRelation, bool],
    dimension: str,
):
    # A misspelt variable is not known, which would pass a case that expects a caution.
    assert index.statvar_by_dcid(one)
    assert index.statvar_by_dcid(other) or other == "NoSuchVariable"
    found = relations(one, other)

    assert (found.relation, found.refuses, found.dimension) == (*expected, dimension)
    mirrored = relations(other, f"dcid:{one}")
    swapped = {
        SeriesRelation.INSIDE: SeriesRelation.INCLUDES,
        SeriesRelation.INCLUDES: SeriesRelation.INSIDE,
    }
    assert mirrored.relation == swapped.get(found.relation, found.relation)
    assert (mirrored.refuses, mirrored.dimension) == (found.refuses, found.dimension)


def test_a_parent_code_and_its_child_hold_different_rows(
    index: CodeIndex, relations: SeriesRelations
):
    """In a system that is `disjoint_from_children` a variable coded to a parent is apart from
    one coded to its child, with every other property equal."""
    by_rest: dict[object, dict[str, str]] = {}
    for row in index.statvars:
        if row.datasets == (_CRS,):
            rest = {k: v for k, v in row.constraint_properties.items() if k != "crsPurpose"}
            key = (row.measured_property, row.population_type, json.dumps(rest, sort_keys=True))
            by_rest.setdefault(key, {})[row.constraint_properties["crsPurpose"]] = row.dcid
    pairs = [
        (variables[code.parent], variables[code.dcid])
        for variables in by_rest.values()
        for code in index.codes_by_system["crsPurpose"]
        if code.parent in variables and code.dcid in variables
    ]

    assert pairs
    assert {relations(*pair).relation for pair in pairs} == {SeriesRelation.APART}


_FLOW = FiveTuple("FinancialFlow", "amount", "measuredValue", "Nominal", None)
_PEOPLE = FiveTuple("Person", "count", "measuredValue", None, None)


def _definition(
    values: Mapping[str, str], *, measure: FiveTuple, datasets: Collection[str] = ()
) -> SeriesDefinition:
    return SeriesDefinition(
        measure=measure,
        values={prop: frozenset({value}) for prop, value in values.items()},
        datasets=frozenset(datasets),
    )


def _climate(objective: str, dataset: str = _CLIMATE) -> SeriesDefinition:
    code = f"{objective}ClimateChangePolicyObjective"
    return _definition({"climatePolicyObjective": code}, measure=_FLOW, datasets=(dataset,))


def _people(**values: str) -> SeriesDefinition:
    return _definition(values, measure=_PEOPLE, datasets=(_WDI,))


@pytest.mark.parametrize(
    ("one", "other", "expected"),
    [
        pytest.param(_climate("AdaptationOnly"), _climate("MitigationOnly"), APART, id="climate"),
        pytest.param(_climate("CrossCutting"), _climate(""), INSIDE, id="climate-total"),
        pytest.param(
            _climate("CrossCutting", _CRDF),
            _climate("", _CRDF),
            INSIDE_CAUTION,
            id="climate-total-of-an-unchecked-table",
        ),
        pytest.param(_people(gender="Male"), _people(gender="Female"), APART, id="sexes"),
        pytest.param(_people(gender="Female"), _people(), INSIDE_CAUTION, id="women-in-population"),
        pytest.param(
            _people(age="Years0To14"), _people(age="Years65Onwards"), APART, id="age-bands"
        ),
        pytest.param(
            _people(age="Years15To64"), _people(), INSIDE_CAUTION, id="age-band-in-population"
        ),
        pytest.param(
            _people(age="Years15To24"), _people(age="Years15To64"), NOT_KNOWN, id="undeclared-age"
        ),
        pytest.param(
            _people(gender="Female", employment="Employed"),
            _people(),
            NOT_KNOWN,
            id="a-part-stating-more-than-the-partition",
        ),
    ],
)
def test_series_the_index_does_not_list(
    index: CodeIndex,
    one: SeriesDefinition,
    other: SeriesDefinition,
    expected: tuple[SeriesRelation, bool],
):
    found = relate_definitions(one, other, index=index)

    assert (found.relation, found.refuses) == expected


@pytest.mark.parametrize(
    ("one", "other", "expected"),
    [
        pytest.param(
            {"crsPurpose": ["CRSPurposeCode122"]},
            {"crsPurpose": ["CRSPurposeCode120"]},
            INSIDE,
            id="a-sub-sector-in-its-sector",
        ),
        pytest.param(
            {"crsPurpose": ["CRSPurposeCode120"], "crsTypeOfFinance": None},
            {"crsPurpose": None, "crsTypeOfFinance": ["CRSTypeOfFinance100"]},
            OVERLAPS,
            id="a-sector-and-an-instrument",
        ),
        pytest.param(
            {"crsPurpose": ["CRSPurposeCode120"]},
            {"crsPurpose": ["CRSPurposeCode110"]},
            APART,
            id="two-sectors",
        ),
        pytest.param(
            {"crsPurpose": ["CRSPurposeCode120"], "crsTypeOfFinance": None},
            {"crsPurpose": ["CRSPurposeCode120"]},
            NOT_KNOWN,
            id="an-open-slot-and-an-unstated-one",
        ),
    ],
)
def test_codes_a_dataset_binds(
    index: CodeIndex,
    one: Mapping[str, Collection[str] | None],
    other: Mapping[str, Collection[str] | None],
    expected: tuple[SeriesRelation, bool],
):
    """Two datasets of one table read the same stored rows where their codes meet, so a code holds
    its descendants here."""
    first, second = (
        codes_definition(_FLOW, bound, datasets=(_CRS,), index=index) for bound in (one, other)
    )
    found = relate_definitions(first, second, index=index)

    assert (found.relation, found.refuses) == expected


def test_iati_beside_the_crs_is_a_caution(index: CodeIndex, relations: SeriesRelations):
    """IATI's publishers each file an account of their own, so no pair with another table
    refuses, and a commitment beside its disbursement is no pair of separate transactions."""
    iati = [row for row in index.statvars if "iatiTransactionType" in row.constraint_properties]
    by_codes = {
        (row.population_type, *(row.constraint_properties[prop] for prop in _CRS_SYSTEMS)): row.dcid
        for row in iati
    }
    committed, disbursed = next(
        (dcid, by_codes["FinancialFlow", *codes])
        for (population, *codes), dcid in by_codes.items()
        if population == "FinancialObligation" and ("FinancialFlow", *codes) in by_codes
    )
    beside = [relations(row.dcid, _ODA_NET) for row in iati]

    assert relations(committed, disbursed).relation is SeriesRelation.OVERLAPS
    assert not relations(committed, disbursed).refuses
    assert {fact.relation for fact in beside} == {SeriesRelation.APART, SeriesRelation.NOT_KNOWN}


_CRS_SYSTEMS = ("crsPurpose", "crsTypeOfFinance", "crsTypeOfFlow", "crsCooperationModality")


def test_the_labels_name_the_part_and_the_total(relations: SeriesRelations):
    names = [
        relations(*pair).labels
        for pair in ((_GRANTS, _ODA_NET), (_crs("12220"), _ODA_NET), (_ODA_NET, _ODA_GROSS))
    ]

    assert all(one and other and one != other for one, other in names)
    assert names[0][1] == names[1][1]
    assert not any("_Nominal" in label for pair in names for label in pair)


def test_every_declared_code_is_one_a_graph_has(index: CodeIndex):
    """A misspelt code would leave its partition silent."""
    production = json.loads(PRODUCTION_CODES.read_text())["codes"]
    stated = {
        (prop, value)
        for row in (*index.statvars, *index.listed_statvars)
        for prop, value in row.constraint_properties.items()
    } | {(system, code) for system, codes in production.items() for code in codes}
    declared = {
        (partition.property, value)
        for partition in PARTITIONS
        if partition.population_type is None
        for value in (partition.total, *(part.value for part in partition.parts))
        if value is not None
    } | {(forms.property, form.value) for forms in FLOW_FORMS for form in forms.forms}

    assert declared <= stated
