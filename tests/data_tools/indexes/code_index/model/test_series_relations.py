"""Which two series count the same amounts, which do not, and which facts may refuse a sum."""

from __future__ import annotations

import dataclasses
import gzip
import hashlib
import json
import random
from collections import Counter
from collections.abc import Collection, Mapping
from typing import Any

import pyarrow as pa
import pytest

from dfo_analysis_engine.kernel.memberships import (
    SHARED_AMOUNTS_RULES,
    Amounts,
    AtOneDate,
    CountedRows,
    Memberships,
    PassesOn,
    Pays,
    SeriesFacts,
    SeriesRelation,
)
from dfo_analysis_engine.kernel.party_totals import PartyCells
from dfo_analysis_engine.run.amounts import counted_twice
from dfo_data_tools.indexes.code_index.exchange.loader import parse_index
from dfo_data_tools.indexes.code_index.model import declarations, series_relations
from dfo_data_tools.indexes.code_index.model.declarations import (
    FLOW_FORMS,
    NESTINGS,
    PARTITIONS,
    SEPARATES,
)
from dfo_data_tools.indexes.code_index.model.declared_words import CONCEPTS
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.scope_conventions import (
    FUNDER_TOTALS,
    OUTSIDE_FUNDERS,
    PUBLISHED_PROVIDER_SCOPES,
    REDISTRIBUTED_PROVIDERS,
)
from dfo_data_tools.indexes.code_index.model.series_relations import (
    SeriesDefinition,
    SeriesRelations,
    at_one_date,
    codes_definition,
    gives_bilaterally,
    held_at_one_date,
    party_inside,
    passes_on,
    receives_core,
    relate_definitions,
)
from dfo_data_tools.indexes.code_index.model.types import (
    ANY_DATASET,
    Concept,
    DeclaredForms,
    DeclaredNesting,
    DeclaredPartition,
    DeclaredSeparate,
)
from dfo_data_tools.indexes.statvar_members.types import FiveTuple
from dfo_data_tools.platform.vocabulary.roles import RoleAxis
from tests.data_tools.indexes.code_index.support import INDEX_FIXTURE, PRODUCTION_CODES, load_index

APART = (SeriesRelation.APART, True)
APART_CAUTION = (SeriesRelation.APART, False)
EQUAL = (SeriesRelation.EQUAL, True)
EQUAL_CAUTION = (SeriesRelation.EQUAL, False)
INSIDE = (SeriesRelation.INSIDE, True)
INSIDE_CAUTION = (SeriesRelation.INSIDE, False)
OVERLAPS = (SeriesRelation.OVERLAPS, True)
OVERLAPS_CAUTION = (SeriesRelation.OVERLAPS, False)
NOT_KNOWN = (SeriesRelation.NOT_KNOWN, False)

_CRS = "provenance/OECDCreditorReportingSystem"
_CLIMATE = "provenance/ONEClimateFinance"
_CRDF = "provenance/OECDClimateRelatedDevelopmentFinance"

_GROSS = "Amount_FinancialFlow_Gross_Disbursement"
_NET = "Amount_FinancialFlow_Net_Disbursement"
_COMMITTED = "Amount_FinancialObligation_Commitment"
_GRANT = "GrantEquivalent_FinancialFlow_Disbursement"
_IMPUTED = "AttributedAmount_FinancialFlow_Gross_Disbursement"
_GRANTS = f"{_GROSS}_DACTypeOfFinanceGrants_DAC2aAidType201_Nominal"
_LOANS = f"{_NET}_DACTypeOfFinanceNonGrants_DAC2aAidType218_Nominal"
_ODA_NET = f"{_NET}_DAC2aAidType206_Nominal"
_ODA_GROSS = f"{_GROSS}_DAC2aAidType206_Nominal"
_SERVICE = "Amount_FinancialFlow_ServicingPayment_PublicOrPubliclyGuaranteed_Nominal"
_INTEREST = "Amount_FinancialFlow_InterestPayment_PublicOrPubliclyGuaranteed_Nominal"
_PRINCIPAL = "Amount_FinancialFlow_PrincipalRepayment_PublicOrPubliclyGuaranteed_Nominal"
_INTEREST_ON = "Amount_FinancialFlow_InterestPayment"
_IDA, _EU = "InternationalDevelopmentAssociation", "EuropeanUnionInstitutions"
_MAYBE = (SeriesRelation.NOT_KNOWN, False)
_DEBT_STOCK = "Amount_FinancialPosition_AmountOutstanding_PublicOrPubliclyGuaranteed_Nominal"


def _crs(purpose: str, *, measure: str = _GROSS, flow: str = "10", finance: str = "110") -> str:
    return (
        f"{measure}_CRSTypeOfFlow{flow}_CRSTypeOfFinance{finance}_CRSCooperationModalityC01"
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
            INSIDE_CAUTION,
            "crsPurpose",
            id="crs-relief-in-humanitarian-aid",
        ),
        pytest.param(
            f"{_GROSS}_CRSTypeOfFlow10_CRSTypeOfFinance110_CRSCooperationModalityB01"
            "_CRSPurposeCode52010_Nominal",
            f"{_GROSS}_DAC2aAidType213_Nominal",
            INSIDE_CAUTION,
            "crsPurpose",
            id="crs-food-aid-in-developmental-food-aid",
        ),
        pytest.param(
            f"{_NET}_DAC2aAidType255_Nominal",
            f"{_NET}_DAC1AidType1600_Nominal",
            EQUAL_CAUTION,
            "",
            id="debt-relief-of-two-tables",
        ),
        pytest.param(
            f"{_NET}_DAC2aAidType255_Nominal",
            _ODA_GROSS,
            INSIDE_CAUTION,
            "dac2aAidType",
            id="debt-relief-in-gross-oda",
        ),
        pytest.param(
            f"{_NET}_DAC1AidType200_Nominal",
            f"{_NET}_DAC2bAidType972_Nominal",
            NOT_KNOWN,
            "provenance",
            id="other-official-flows-of-two-tables",
        ),
        *(
            pytest.param(
                f"{_GROSS}_DAC2aAidType{line}_Nominal",
                total,
                INSIDE_CAUTION,
                "dac2aAidType",
                id=f"line-{line}-in-{total[21:24]}-oda",
            )
            for line in ("207", "213", "216")
            for total in (_ODA_GROSS, _ODA_NET)
        ),
        pytest.param(_LOANS, _ODA_NET, INSIDE, "dac2aAidType", id="loans-in-total-oda"),
        *(
            pytest.param(
                _crs(purpose, measure=measure, finance=finance),
                total,
                expected,
                "crsTypeOfFinance" if expected is APART_CAUTION else "crsPurpose",
                id=f"debt-relief-{finance}-{measure[21:24]}-in-{name}-oda",
            )
            for purpose, finance, beside_net, beside_gross in (
                ("12240", "610", INSIDE_CAUTION, INSIDE),
                ("60061", "611", INSIDE, INSIDE),
                ("60040", "620", APART_CAUTION, APART_CAUTION),
                ("99810", "621", INSIDE, INSIDE),
            )
            for measure in (_GROSS, _NET)
            for name, total, expected in (
                ("net", _ODA_NET, beside_net),
                ("net-dac1", f"{_NET}_DAC1AidType1010_Nominal", beside_net),
                ("gross", _ODA_GROSS, beside_gross),
            )
        ),
        *(
            pytest.param(
                f"{measure}_DACTypeOfFinanceNonGrants_DAC1AidType1010_Nominal",
                f"{measure}_DAC1AidType2000_Nominal",
                OVERLAPS_CAUTION,
                "dac1AidType",
                id=f"loans-and-multilateral-oda-that-only-cross-{measure[7:]}",
            )
            for measure in (_GROSS, _COMMITTED)
        ),
        *(
            pytest.param(
                f"{_INTEREST_ON}_{one}_Nominal",
                f"{_INTEREST_ON}_{other}_Nominal",
                APART,
                dimension,
                id=f"{one}-and-{other}",
            )
            for one, other, dimension in (
                ("IDSCreditorTypeBLAT", "IDSCreditorTypeMLAT", "idsCreditorType"),
                ("IDSCreditorTypeOFFT", "IDSCreditorTypePRVT", "idsCreditorType"),
                ("IDSCreditorTypeBLAT", "IDSCreditorTypePBND", "idsCreditorType"),
                ("IDSCreditorTypePBND", "IDSCreditorTypePCBK", "idsCreditorType"),
                (
                    "PubliclyGuaranteedClaim_IDSDebtorTypePrivateSector",
                    "NotPubliclyGuaranteed_IDSDebtorTypePrivateSector",
                    "guaranteeStatus",
                ),
                ("IDSDebtorTypeCB", "IDSDebtorTypeGG", "idsDebtorType"),
                (
                    "DebtInstrument_IDSConcessional",
                    "DebtInstrument_IDSNonConcessional",
                    "idsConcessionality",
                ),
            )
        ),
        *(
            pytest.param(
                f"{_INTEREST_ON}_{part}_Nominal",
                f"{_INTEREST_ON}_{group}_Nominal",
                INSIDE,
                dimension,
                id=f"{part}-in-{group}",
            )
            for part, group, dimension in (
                ("IDSCreditorTypeBLAT", "IDSCreditorTypeOFFT", "idsCreditorType"),
                ("IDSCreditorTypePBND", "IDSCreditorTypePRVT", "idsCreditorType"),
                ("IDSDebtorTypeCB", "IDSDebtorTypePS", "idsDebtorType"),
            )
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
            f"{_COMMITTED}_DACTypeOfFinanceGrants_DAC1AidType1010_Nominal",
            f"{_COMMITTED}_DAC1AidType1010_Nominal",
            INSIDE,
            "dacTypeOfFinance",
            id="committed-grants-of-a-dac1-line",
        ),
        pytest.param(
            f"{_NET}_DACTypeOfFinanceNonGrants_DAC2aAidType205_Nominal",
            _ODA_NET,
            INSIDE_CAUTION,
            "dac2aAidType",
            id="a-parent-only-the-graph-gives",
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
            APART_CAUTION,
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
            APART_CAUTION,
            "crsTypeOfFlow",
            id="oda-and-other-official-flows-of-one-table",
        ),
        pytest.param(
            f"{_COMMITTED}_DACTypeOfFinanceGrants_DAC1AidType1015_Nominal",
            f"{_GROSS}_DACTypeOfFinanceNonGrants_DAC1AidType1200_Nominal",
            APART,
            "dacTypeOfFinance",
            id="grants-and-non-grants-of-a-line-and-its-part-on-two-bases",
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


@pytest.mark.parametrize(
    ("part", "total", "expected"),
    [
        pytest.param(f"{_NET}_{{1300}}", f"{_NET}_{{1015}}", INSIDE, id="modality"),
        pytest.param(f"{_GROSS}_{{1910}}", f"{_GROSS}_{{1015}}", INSIDE, id="in-kind-donations"),
        pytest.param(f"{_COMMITTED}_{{1902}}", f"{_COMMITTED}_{{1015}}", INSIDE, id="memo-item"),
        pytest.param(f"{_GRANT}_{{11042}}", f"{_GRANT}_{{1015}}", INSIDE, id="grant-equivalent"),
        pytest.param(f"{_NET}_{{1611}}", f"{_NET}_{{1015}}", INSIDE, id="by-two-lines-between"),
        pytest.param(f"{_NET}_{{1330}}", f"{_NET}_{{1010}}", INSIDE, id="in-total-oda"),
        pytest.param(f"{_NET}_{{1900}}", f"{_NET}_{{1015}}", INSIDE, id="recoveries"),
        pytest.param(
            f"{_NET}_{{1900}}", f"{_GROSS}_{{1015}}", INSIDE_CAUTION, id="recoveries-of-gross-aid"
        ),
        pytest.param(
            f"{_GROSS}_{{1600}}", f"{_NET}_{{1015}}", INSIDE_CAUTION, id="gross-debt-relief-in-net"
        ),
        pytest.param(f"{_NET}_{{1640}}", f"{_NET}_{{1015}}", INSIDE_CAUTION, id="no-definition"),
        pytest.param(f"{_NET}_{{11030}}", f"{_NET}_{{1015}}", INSIDE_CAUTION, id="psi-flows"),
    ],
)
def test_a_dac1_line_refuses_beside_the_total_its_definition_puts_it_in(
    index: CodeIndex,
    relations: SeriesRelations,
    part: str,
    total: str,
    expected: tuple[SeriesRelation, bool],
):
    one, other = (
        name.replace("{", "DAC1AidType").replace("}", "_Nominal") for name in (part, total)
    )
    assert index.statvar_by_dcid(one)
    assert index.statvar_by_dcid(other)
    found, mirrored = relations(one, other), relations(other, one)

    assert (found.relation, found.refuses) == expected
    assert (mirrored.relation, mirrored.refuses) == (SeriesRelation.INCLUDES, expected[1])


@pytest.mark.parametrize(
    ("one", "other", "expected"),
    [
        pytest.param(f"{_NET}_{{1100}}", f"{_NET}_{{1200}}", APART, id="modalities"),
        pytest.param(f"{_GROSS}_{{1910}}", f"{_GROSS}_{{1300}}", APART, id="in-kind-donations"),
        pytest.param(f"{_GRANT}_{{11016}}", f"{_GRANT}_{{11017}}", APART, id="grant-equivalents"),
        pytest.param(f"{_NET}_{{1211}}", f"{_NET}_{{1310}}", APART, id="under-two-lines"),
        pytest.param(f"{_NET}_{{1301}}", f"{_NET}_{{1400}}", APART, id="within-one-of-two-lines"),
        pytest.param(f"{_NET}_{{1901}}", f"{_NET}_{{2000}}", APART, id="beside-multilateral-aid"),
        pytest.param(f"{_NET}_{{1100}}", f"{_GROSS}_{{1200}}", NOT_KNOWN, id="on-two-bases"),
        pytest.param(f"{_NET}_{{1301}}", f"{_NET}_{{1310}}", NOT_KNOWN, id="identified-within"),
        pytest.param(f"{_NET}_{{1901}}", f"{_NET}_{{1100}}", NOT_KNOWN, id="memo-item"),
        pytest.param(f"{_NET}_{{1901}}", f"{_NET}_{{1902}}", NOT_KNOWN, id="two-memo-items"),
        pytest.param(f"{_GRANT}_{{11016}}", f"{_GRANT}_{{1100}}", NOT_KNOWN, id="two-splits"),
    ],
)
def test_two_dac1_lines_are_apart_where_one_definition_adds_them_up(
    index: CodeIndex,
    relations: SeriesRelations,
    one: str,
    other: str,
    expected: tuple[SeriesRelation, bool],
):
    first, second = (
        name.replace("{", "DAC1AidType").replace("}", "_Nominal") for name in (one, other)
    )
    assert index.statvar_by_dcid(first)
    assert index.statvar_by_dcid(second)
    founds = relations(first, second), relations(second, first)

    assert [(found.relation, found.refuses) for found in founds] == [expected] * 2


def test_debt_relief_refuses_only_on_the_bases_its_citation_covers(
    index: CodeIndex, relations: SeriesRelations
):
    """Every CRS series of a debt relief type beside total ODA on its own basis."""
    totals = {
        "gross": _ODA_GROSS,
        "net": _ODA_NET,
        "grant_equivalent": "GrantEquivalent_FinancialFlow_Disbursement_DAC1AidType1010_Nominal",
        "commitments": f"{_COMMITTED}_DAC1AidType1010_Nominal",
    }
    prefix = {
        "gross": _GROSS,
        "net": _NET,
        "grant_equivalent": "GrantEquivalent_",
        "commitments": _COMMITTED,
    }
    found: dict[tuple[str, str], set[tuple[SeriesRelation, bool]]] = {}
    for row in index.statvars:
        codes = row.constraint_properties
        finance = codes.get("crsTypeOfFinance", "").removeprefix("CRSTypeOfFinance")
        if row.datasets != (_CRS,) or codes.get("crsTypeOfFlow") != "CRSTypeOfFlow10":
            continue
        if finance[:2] not in ("61", "62", "63"):
            continue
        basis = next(name for name, start in prefix.items() if row.dcid.startswith(start))
        fact = relations(row.dcid, totals[basis])
        found.setdefault((finance, basis), set()).add((fact.relation, fact.refuses))
    refused = {
        ("610", "gross"),
        *((code, on) for code in ("611", "621") for on in ("gross", "net")),
    }
    silent = {("620", "gross"), ("620", "net")}

    assert {basis for _, basis in found} == totals.keys()
    assert {("636", "net"), ("610", "grant_equivalent"), ("620", "commitments")} < found.keys()
    assert {pair for pair, facts in found.items() if facts == {INSIDE}} == refused
    assert {pair for pair, facts in found.items() if facts == {APART_CAUTION}} == silent
    rest = {fact for pair, facts in found.items() if pair not in refused | silent for fact in facts}
    assert found["620", "commitments"] == {NOT_KNOWN}
    assert rest == {INSIDE_CAUTION, NOT_KNOWN}


_IMPUTED_ODA = f"{_IMPUTED}_DAC2aAidType106_Nominal"
_IMPUTED_HEALTH = f"{_IMPUTED}_CRSTypeOfFlow10_DAC2aAidType106_CRSPurposeCode12220_Nominal"


@pytest.mark.parametrize(
    ("one", "other", "gives"),
    [
        pytest.param(_IMPUTED_ODA, _ODA_NET, (True, False), id="imputed-and-outflows"),
        pytest.param(_IMPUTED_HEALTH, _crs("12220"), (True, False), id="imputed-of-one-sector"),
        pytest.param(_IMPUTED_HEALTH, _crs("11220"), (False, False), id="imputed-of-another"),
        pytest.param(
            _IMPUTED_ODA,
            f"{_NET}_DAC2bAidType296_Nominal",
            (False, False),
            id="imputed-and-flows-that-are-no-oda",
        ),
        pytest.param(_IMPUTED_ODA, _DEBT_STOCK, (False, False), id="imputed-and-a-stock"),
        pytest.param(_IMPUTED_ODA, _IMPUTED_ODA, (True, True), id="imputed-of-two-donors"),
        pytest.param(
            f"{_NET}_DAC1AidType1010_Nominal", _ODA_NET, (True, False), id="oda-with-core"
        ),
        pytest.param(
            f"{_NET}_DAC1AidType2000_Nominal",
            f"{_NET}_DAC1AidType1015_Nominal",
            (True, False),
            id="core-and-a-line-apart-from-it",
        ),
        pytest.param(
            f"{_NET}_DAC1AidType2101_Nominal", _ODA_NET, (True, False), id="a-part-of-core"
        ),
        pytest.param(
            f"{_NET}_DAC1AidType1015_Nominal", _ODA_NET, (False, False), id="bilateral-line"
        ),
        pytest.param(_ODA_NET, _ODA_NET, (False, False), id="outflows-of-two-donors"),
        pytest.param(_ODA_NET, _ODA_GROSS, (False, False), id="net-and-gross"),
    ],
)
def test_a_series_that_counts_money_given_to_a_multilateral_says_so(
    index: CodeIndex,
    relations: SeriesRelations,
    one: str,
    other: str,
    gives: tuple[bool, bool],
):
    assert index.statvar_by_dcid(one)
    assert index.statvar_by_dcid(other)

    assert relations(one, other).gives == gives
    assert relations(other, one).gives == gives[::-1]


@pytest.mark.parametrize(
    ("one", "other", "core", "imputes"),
    [
        (_ODA_NET, _ODA_NET, (True, True), (False, False)),
        (_ODA_NET, _GRANTS, (True, True), (False, False)),
        (_ODA_NET, _IMPUTED_ODA, (True, False), (True, False)),
        (_ODA_NET, _IMPUTED_HEALTH, (True, False), (True, False)),
        (_ODA_NET, _crs("12220"), (True, False), (False, False)),
        (_ODA_NET, f"{_NET}_DAC2bAidType296_Nominal", (False, False), (False, False)),
        (_ODA_NET, _DEBT_STOCK, (False, False), (False, False)),
        (_crs("12220"), _IMPUTED_ODA, (False, False), (False, False)),
    ],
)
def test_a_dac2a_line_counts_core_contributions_where_an_organisation_is_its_recipient(
    relations: SeriesRelations,
    one: str,
    other: str,
    core: tuple[bool, bool],
    imputes: tuple[bool, bool],
):
    found, mirrored = relations(one, other), relations(other, one)

    assert (found.core, found.imputes) == (core, imputes)
    assert (mirrored.core, mirrored.imputes) == (core[::-1], imputes[::-1])


@pytest.mark.parametrize(
    ("recipient", "expected"),
    [
        ("InternationalDevelopmentAssociation", True),
        ("EuropeanCommission", True),
        ("DACOtherUnitedNations", True),
        ("DACAllMultilateralRecipients", True),
        ("DACAllRecipients", True),
        ("DACDevelopingCountries", False),
        ("DACAfrica", False),
        ("DACBilateralUnallocated", False),
        ("country/KEN", False),
        ("country/ZZZ", False),
        ("NoSuchRecipient", True),
    ],
)
def test_a_recipient_that_may_pass_on_what_it_is_given(
    index: CodeIndex, recipient: str, expected: bool
):
    assert receives_core(recipient, index=index) is expected


def test_an_agency_that_dac2a_lists_as_a_donor_gives_under_its_own_name(index: CodeIndex):
    agencies = {ref for ref in index.parties if passes_on(ref, index=index) is PassesOn.ITSELF}
    recipients = {
        ref
        for ref in agencies
        if index.parties[ref].publishes("destination", (series_relations.DAC2A,))
        and receives_core(ref, index=index)
    }
    again = {
        recipient: {donor for donor in agencies if receives_core(recipient, donor, index=index)}
        for recipient in recipients
    }
    others = {recipient for recipient, donors in again.items() if donors == agencies}

    assert others == {
        "AsianDevelopmentBankSpecialFunds",
        "EuropeanCommission",
        "EuropeanInvestmentBank",
        "InterAmericanDevelopmentBankFundForSpecialOperations",
        "MultilateralInvestmentGuaranteeAgency",
    }
    assert all(again[each] == {each} for each in recipients - others)


@pytest.mark.parametrize(
    ("donor", "expected"),
    [
        ("InternationalDevelopmentAssociation", PassesOn.ITSELF),
        ("EuropeanUnionInstitutions", PassesOn.ITSELF),
        ("country/FRA", PassesOn.NO),
        ("GatesFoundation", PassesOn.NO),
        ("DACPrivateDonors", PassesOn.NO),
        ("DACCountriesTotal", PassesOn.NO),
        ("DACEUMembers", PassesOn.NO),
        ("DACEUMembersAndEUInstitutions", PassesOn.SOME),
        ("DACMultilaterals", PassesOn.SOME),
        ("DACOfficialDonors", PassesOn.SOME),
        ("country/ZZZ", PassesOn.NO),
        ("NoSuchDonor", PassesOn.SOME),
    ],
)
def test_a_donor_that_may_pass_on_what_others_gave_it(
    index: CodeIndex, donor: str, expected: PassesOn
):
    assert passes_on(donor, index=index) is expected


def test_an_agency_of_a_country_passes_nothing_on(monkeypatch: pytest.MonkeyPatch):
    office = "ForeignCommonwealthAndDevelopmentOffice"
    index = load_index(INDEX_FIXTURE)
    under = dataclasses.replace(index.parties[office], parent="country/GBR")
    monkeypatch.setattr(index, "parties", {**index.parties, office: under})

    assert passes_on(office, index=index) is PassesOn.NO


type _Aid = tuple[str, str] | tuple[str, str, str]
"""A variable, a donor and a recipient, Kenya where none is given."""


def _added(*amounts: _Aid) -> Amounts:
    """One value that adds up amounts of aid in 2021."""
    zero = pa.array([0], pa.int32())
    return Amounts(
        parts=tuple(
            CountedRows(
                source=pa.table(
                    {
                        "stat_var": [f"dcid:{stat_var}"],
                        "time_period": ["2021"],
                        "financingProvider": [donor],
                        "financingRecipient": [recipient[0] if recipient else "country/KEN"],
                    }
                ),
                rows=zero,
                values=zero,
                sides=zero,
            )
            for stat_var, donor, *recipient in amounts
        )
    )


@pytest.mark.parametrize(
    ("one", "other", "expected"),
    [
        pytest.param(
            (_IMPUTED_ODA, "country/FRA"),
            (_ODA_NET, "InternationalDevelopmentAssociation"),
            (SeriesRelation.NOT_KNOWN, False),
            id="imputed-aid-and-what-the-bank-gives",
        ),
        pytest.param(
            (_ODA_NET, "country/FRA"),
            (_ODA_GROSS, "country/DEU"),
            None,
            id="net-of-one-country-and-gross-of-another",
        ),
        pytest.param(
            (_ODA_NET, "country/FRA"),
            (_ODA_GROSS, "country/FRA"),
            (SeriesRelation.OVERLAPS, True),
            id="net-and-gross-of-one-country",
        ),
        pytest.param(
            (_ODA_NET, "country/FRA"),
            (_IMPUTED_ODA, "country/FRA"),
            None,
            id="bilateral-and-imputed-of-one-country",
        ),
        pytest.param(
            (_ODA_NET, "DACOfficialDonors"),
            (_IMPUTED_ODA, "DACCountriesTotal"),
            (SeriesRelation.NOT_KNOWN, False),
            id="bilateral-of-all-donors-and-imputed-of-countries",
        ),
        pytest.param(
            (_ODA_NET, "DACMultilaterals"),
            (_IMPUTED_ODA, "country/GBR"),
            (SeriesRelation.NOT_KNOWN, False),
            id="outflows-of-the-multilaterals-and-imputed-of-one-country",
        ),
        pytest.param(
            (_ODA_NET, "EuropeanUnionInstitutions"),
            (_IMPUTED_ODA, "country/FRA"),
            (SeriesRelation.NOT_KNOWN, False),
            id="outflows-of-the-eu-and-imputed-of-one-country",
        ),
        pytest.param(
            (_ODA_NET, "DACOfficialDonors"),
            (_IMPUTED_ODA, "DACOfficialDonors"),
            (SeriesRelation.NOT_KNOWN, False),
            id="both-of-a-group-that-has-multilaterals",
        ),
        *(
            pytest.param(
                (_ODA_NET, "country/FRA", recipient),
                other,
                expected,
                id=f"aid-to-{recipient}-and-{name}",
            )
            for recipient, expected in (
                ("DACAllRecipients", (SeriesRelation.NOT_KNOWN, False)),
                ("DACAllMultilateralRecipients", (SeriesRelation.NOT_KNOWN, False)),
                ("InternationalDevelopmentAssociation", (SeriesRelation.NOT_KNOWN, False)),
                ("country/KEN", None),
                ("DACDevelopingCountries", None),
            )
            for name, other in (
                ("its-imputed-aid", (_IMPUTED_ODA, "country/FRA")),
                ("the-banks-own", (_ODA_NET, "InternationalDevelopmentAssociation")),
            )
        ),
        pytest.param(
            (_ODA_NET, "country/FRA", "DACAllRecipients"),
            (_IMPUTED_ODA, "country/DEU"),
            None,
            id="aid-to-all-and-the-imputed-aid-of-another",
        ),
        pytest.param(
            (_ODA_NET, "country/FRA", "InternationalDevelopmentAssociation"),
            (_ODA_NET, "country/FRA"),
            None,
            id="aid-of-one-country-to-the-bank-and-to-a-country",
        ),
        *(
            pytest.param(
                (_ODA_NET, "country/FRA", recipient), (_ODA_NET, *other), expected, id=name
            )
            for name, recipient, other, expected in (
                ("two-agencies-to-one", _IDA, (_EU, _IDA), None),
                ("aid-to-one-agency-and-from-another", _IDA, ("AfricanDevelopmentFund",), None),
                ("the-commission-gives-as-the-eu", "EuropeanCommission", (_EU,), _MAYBE),
                ("two-agencies-to-the-commission", "EuropeanCommission", (_IDA,), _MAYBE),
                ("all-recipients-and-an-agency", "DACAllRecipients", (_EU,), _MAYBE),
                ("an-agency-and-all-donors", _IDA, ("DACOfficialDonors",), _MAYBE),
            )
        ),
        *(
            pytest.param(
                (f"{_GROSS}_DAC2aAidType{line}_Nominal", donor),
                (_ODA_NET, donor),
                (SeriesRelation.INCLUDES, refused),
                id=f"line-{line}-of-{donor}",
            )
            for line in ("207", "213", "216")
            for donor, refused in (
                ("country/FRA", True),
                ("DACCountriesTotal", True),
                ("EuropeanUnionInstitutions", False),
                ("InternationalDevelopmentAssociation", False),
                ("GatesFoundation", False),
            )
        ),
    ],
)
def test_a_sum_of_two_donors_aid(
    index: CodeIndex,
    relations: SeriesRelations,
    one: _Aid,
    other: _Aid,
    expected: tuple[SeriesRelation, bool] | None,
):
    totals = {"DACOfficialDonors", "DACCountriesTotal", "DACMultilaterals"}
    memberships = Memberships(
        parties=lambda total: frozenset({"country/FRA", "country/DEU"}),
        places=lambda places: (),
        party=lambda role, ref, period, provenance: PartyCells(
            kind="total" if ref in totals else "party"
        ),
        series=SeriesFacts(
            relate=relations,
            relate_sums=relations.of_sums,
            passes_on=lambda donor: passes_on(donor, index=index),
            receives_core=lambda *pair: receives_core(*pair, index=index),
            gives_bilaterally=lambda donor: gives_bilaterally(donor, index=index),
            funds=lambda donor, passer, period: Pays.NOT_KNOWN,
            counts_payment=lambda *asked: False,
            at_one_date=lambda ref: at_one_date(ref, index=index),
            part_of=index.party_ancestors,
        ),
        single=lambda role, ref: False,
        inside=lambda role, ref, total: False,
    )
    checked = counted_twice(_added(one, other), memberships=memberships)
    found = checked.found

    assert checked.cut is None
    assert (found and (found.relation, found.certain)) == expected


def _uncited[Row: (DeclaredPartition, DeclaredNesting, DeclaredForms, DeclaredSeparate, Concept)](
    rows: Collection[Row],
) -> tuple[Row, ...]:
    return tuple(dataclasses.replace(row, source="") for row in rows)


_BY_PARTITION = (_GRANTS, _ODA_NET)
_BY_ABSENT_VALUE = (
    f"{_GROSS}_DACTypeOfFinanceGrants_DAC1AidType1010_Nominal",
    f"{_GROSS}_DAC1AidType1010_Nominal",
)
_BY_NESTING = (f"{_GROSS}_DAC2aAidType216_Nominal", _ODA_GROSS)
_BY_GROUP = (
    f"{_INTEREST_ON}_IDSCreditorTypeBLAT_Nominal",
    f"{_INTEREST_ON}_IDSCreditorTypeOFFT_Nominal",
)
_BY_FORMS = (_ODA_NET, _ODA_GROSS)
_BY_CONCEPT = (_crs("12220"), _ODA_NET)
_BY_SEPARATE = (
    f"{_INTEREST_ON}_IDSCreditorTypeBLAT_Nominal",
    f"{_INTEREST_ON}_IDSCreditorTypeMLAT_Nominal",
)


def test_a_refusal_rests_on_the_publishers_definition(
    relations: SeriesRelations, monkeypatch: pytest.MonkeyPatch
):
    """Without its `source`, each kind of declared relation gives a caution."""
    pairs = (
        _BY_PARTITION,
        _BY_ABSENT_VALUE,
        _BY_NESTING,
        _BY_GROUP,
        _BY_FORMS,
        _BY_CONCEPT,
        (_GRANTS, _LOANS),
        _BY_SEPARATE,
    )
    cited = [relations(*pair) for pair in pairs]
    monkeypatch.setattr(series_relations, "PARTITIONS", _uncited(PARTITIONS))
    monkeypatch.setattr(series_relations, "NESTINGS", _uncited(NESTINGS))
    monkeypatch.setattr(series_relations, "SEPARATES", _uncited(SEPARATES))
    forms = {row.property: row for row in _uncited(FLOW_FORMS)}
    monkeypatch.setattr(series_relations, "_FORMS", forms)
    payload = json.loads(gzip.decompress(INDEX_FIXTURE.read_bytes()))
    index = parse_index(payload, concepts=_uncited(CONCEPTS))
    uncited = [SeriesRelations(index)(*pair) for pair in pairs]

    assert [fact.refuses or fact.bilateral for fact in cited] == [True] * len(pairs)
    assert [fact.refuses or fact.bilateral for fact in uncited] == [False] * len(pairs)
    assert [fact.relation for fact in uncited] == [fact.relation for fact in cited]


def test_every_row_that_refuses_cites_a_definition():
    refusing = [row for row in PARTITIONS if row.refuses_in]

    assert refusing
    assert all(row.source for row in (*refusing, *NESTINGS, *FLOW_FORMS))


def test_a_changed_table_raises_the_version_of_the_rules():
    """A stored result is told from one checked by other facts by `SHARED_AMOUNTS_RULES` alone. The
    words of a citation change nothing. Whether there is one does, and which rows share it."""
    sources = {"": 0}

    def plain(value: Any) -> Any:
        if dataclasses.is_dataclass(value):
            held = {each.name: getattr(value, each.name) for each in dataclasses.fields(value)}
            if "source" in held:
                held["source"] = sources.setdefault(held["source"], len(sources))
            return plain(held)
        if isinstance(value, Mapping):
            return {str(key): plain(each) for key, each in value.items()}
        if isinstance(value, set | frozenset):
            return sorted((plain(each) for each in value), key=str)
        return [plain(each) for each in value] if isinstance(value, tuple | list) else value

    names = (
        *("PARTITIONS", "NESTINGS", "TIMINGS", "CODED_TIMINGS", "SCALES", "WHOLES", "SEPARATES"),
        *("FLOW_FORMS", "COMPOSITES", "WORLD_BANK_RATES", "TOTAL_GROUPS"),
        "PARTIES_COUNTED_IN_TOTALS",
    )
    paying = (REDISTRIBUTED_PROVIDERS, OUTSIDE_FUNDERS, FUNDER_TOTALS, PUBLISHED_PROVIDER_SCOPES)
    tables = [*(getattr(declarations, name) for name in names), *paying]
    tables = json.dumps([plain(table) for table in tables], sort_keys=True)
    digest = hashlib.sha256(tables.encode()).hexdigest()[:16]

    assert (SHARED_AMOUNTS_RULES, digest) == (11, "6664ba15c177cd27"), (
        "raise SHARED_AMOUNTS_RULES, then record it here with the new digest"
    )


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


def _definition(
    values: Mapping[str, str], *, measure: FiveTuple, datasets: Collection[str] = ()
) -> SeriesDefinition:
    return SeriesDefinition(
        measure=measure,
        values={prop: frozenset({value}) for prop, value in values.items()},
        datasets=frozenset(datasets),
    )


def _line(
    line: str, finance: str = "", *, netting: str = "Gross", dataset: str = "OECDDAC1"
) -> SeriesDefinition:
    """A line of a DAC table, all of it or its amounts of one type of finance."""
    system = "dac1AidType" if dataset == "OECDDAC1" else "dac2aAidType"
    values = {"nettingBasis": netting, system: f"DAC{system[3:]}{line}"}
    if finance:
        values["dacTypeOfFinance"] = f"DACTypeOfFinance{finance}"
    return _definition(values, measure=_FLOW, datasets=(f"provenance/{dataset}",))


_BOTH_PARTS = SeriesDefinition(
    measure=_FLOW,
    values={
        "nettingBasis": frozenset({"Net"}),
        "dac2aAidType": frozenset({"DAC2aAidType201", "DAC2aAidType218"}),
    },
    datasets=frozenset({"provenance/OECDDAC2A"}),
)


def _climate(objective: str, dataset: str = _CLIMATE) -> SeriesDefinition:
    code = f"{objective}ClimateChangePolicyObjective"
    return _definition({"climatePolicyObjective": code}, measure=_FLOW, datasets=(dataset,))


@pytest.mark.parametrize(
    ("one", "other", "expected"),
    [
        pytest.param(_climate("AdaptationOnly"), _climate("MitigationOnly"), APART, id="climate"),
        pytest.param(_climate("CrossCutting"), _climate(""), INSIDE, id="climate-total"),
        pytest.param(
            _climate("CrossCutting", _CRDF),
            _climate("", _CRDF),
            INSIDE,
            id="climate-total-of-the-oecd",
        ),
        pytest.param(
            _climate("CrossCutting", _CRS),
            _climate("", _CRS),
            INSIDE_CAUTION,
            id="climate-total-of-an-uncited-table",
        ),
        pytest.param(_line("1010", "Grants"), _line("1010"), INSIDE, id="gross-grants"),
        pytest.param(
            _line("1010", "Grants", netting="Net"),
            _line("1010", netting="Net"),
            INSIDE_CAUTION,
            id="net-grants",
        ),
        pytest.param(
            _line("207", "Grants", dataset="OECDDAC2A"),
            _line("207", dataset="OECDDAC2A"),
            INSIDE_CAUTION,
            id="grants-of-a-dac2a-line",
        ),
        pytest.param(
            _BOTH_PARTS,
            _line("206", netting="Net", dataset="OECDDAC2A"),
            INSIDE,
            id="grants-and-loans-are-not-all-of-oda",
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
            OVERLAPS_CAUTION,
            id="a-sector-and-an-instrument",
        ),
        pytest.param(
            {"crsPurpose": ["CRSPurposeCode12262"], "crsTypeOfFinance": None},
            {"crsPurpose": None, "crsTypeOfFinance": ["CRSTypeOfFinance510"]},
            OVERLAPS_CAUTION,
            id="malaria-control-and-common-equity",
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
        for value in (partition.total, *(part.value for part in partition.parts))
        if value is not None
    } | {(forms.property, form.value) for forms in FLOW_FORMS for form in forms.forms}
    declared |= {(row.property, code) for row in NESTINGS for code in (row.part, row.total)}
    declared |= {(separate.property, value) for separate in SEPARATES for value in separate.values}
    declared |= {
        (entry.code_system, code)
        for concept in index.concepts
        for entry in concept.limited
        for code in (entry.parent, *(code for code, _ in (*entry.counted, *entry.left_out)))
    }

    assert declared <= stated


def test_the_written_nestings_agree_with_the_parents_the_data_publishes(index: CodeIndex):
    """The graph gives a line's parent without the definition that states it, so a line is
    written here for its citation (`NESTINGS`). One that the data has moved must not refuse a sum
    by its old total. The committed index says what the data published when it was recorded. It gives
    no parent to the lines left over."""
    parents = {row.dcid: row.parent for row in index.codes if row.parent is not None}
    published = [row for row in NESTINGS if row.part in parents]

    assert [row for row in published if not index.code_within(row.part, row.total)] == []
    assert {row.property for row in published} == {"dac1AidType"}
    assert {row.part for row in NESTINGS} - parents.keys() == {
        "DAC2aAidType207", "DAC2aAidType213", "DAC2aAidType216",
        "IDSCreditorTypeBLAT", "IDSCreditorTypeMLAT",
        "IDSCreditorTypePBND", "IDSCreditorTypePCBK", "IDSCreditorTypePROP",
        "IDSDebtorTypeCB", "IDSDebtorTypeGG", "IDSDebtorTypeOPS",
    }  # fmt: skip


def test_only_two_forms_of_one_flow_are_told_as_forms(relations: SeriesRelations):
    committed = f"{_COMMITTED}_DAC1AidType1010_Nominal"

    assert relations(_ODA_NET, _ODA_GROSS).forms
    assert not relations(committed, _ODA_NET).forms
    assert not relations(_GRANTS, _ODA_NET).forms


@pytest.mark.parametrize(
    ("stat_var", "held"),
    [
        (_DEBT_STOCK, AtOneDate.MONEY),
        (_SERVICE, AtOneDate.NO),
        (_ODA_NET, AtOneDate.NO),
        (f"{_COMMITTED}_DAC1AidType1010_Nominal", AtOneDate.NO),
        (f"{_ODA_NET}_AsAFractionOf_Count_Person", AtOneDate.NOT_KNOWN),
        (
            "Mean_InterestRate_FinancialObligation_Commitment_IDSCreditorTypeOFFT",
            AtOneDate.NOT_KNOWN,
        ),
        ("NoSuchVariable", AtOneDate.NOT_KNOWN),
        ("worldBank/NE_EXP_GNFS_CD", AtOneDate.NO),
        ("worldBank/BX_TRF_PWKR_CD_DT", AtOneDate.NO),
        ("worldBank/NY_GNP_MKTP_CD", AtOneDate.NO),
        ("worldBank/NY_GNP_PCAP_CD", AtOneDate.NOT_KNOWN),
        ("worldBank/NE_EXP_GNFS_ZS", AtOneDate.NOT_KNOWN),
        ("worldBank/FI_RES_TOTL_CD", AtOneDate.MONEY),
        ("worldBank/FI_RES_TOTL_MO", AtOneDate.NOT_KNOWN),
        ("worldBank/DT_DOD_DECT_CD", AtOneDate.MONEY),
        ("worldBank/DT_DOD_DECT_GN_ZS", AtOneDate.NOT_KNOWN),
        ("worldBank/SM_POP_REFG", AtOneDate.PEOPLE),
        ("worldBank/SP_POP_TOTL_FE_ZS", AtOneDate.NOT_KNOWN),
        ("worldBank/FR_INR_LEND", AtOneDate.NOT_KNOWN),
    ],
)
def test_what_a_variable_counts_at_one_date(index: CodeIndex, stat_var: str, held: AtOneDate):
    listed = stat_var != "NoSuchVariable" and not stat_var.startswith("worldBank/")
    assert (index.statvar_by_dcid(stat_var) is not None) is listed
    assert at_one_date(f"dcid:{stat_var}", index=index) is held


@pytest.mark.parametrize(
    ("population_type", "measured", "stated", "held"),
    [
        ("Person", "count", {"placeOfResidenceClassification": "Urban"}, AtOneDate.PEOPLE),
        ("Person", "income", {}, AtOneDate.NOT_KNOWN),
        ("Person", "lifeExpectancy", {}, AtOneDate.NOT_KNOWN),
        ("EconomicActivity", "amount", {"activitySource": "GrossNationalIncome"}, AtOneDate.NO),
        ("EconomicActivity", "giniIndex", {}, AtOneDate.NOT_KNOWN),
        ("Remittance", "amount", {"transferType": "InwardRemittance"}, AtOneDate.NO),
        ("BirthEvent", "count", {"medicalStatus": "LiveBirth"}, AtOneDate.NO),
        ("Debt", "amount", {"debtor": "Government"}, AtOneDate.MONEY),
    ],
)
def test_what_a_measure_the_index_does_not_list_counts_at_one_date(
    index: CodeIndex,
    population_type: str,
    measured: str,
    stated: Mapping[str, str],
    held: AtOneDate,
):
    measure = FiveTuple(population_type, measured, "measuredValue", None, None)
    values = {prop: frozenset({value}) for prop, value in stated.items()}
    unlisted = {"Unlisted": SeriesDefinition(measure=measure, values=values)}

    assert held_at_one_date(measure, stated) is held
    assert at_one_date("dcid:Unlisted", index=index, unlisted=unlisted) is held
    assert at_one_date("dcid:Unlisted", index=index) is AtOneDate.NOT_KNOWN


_POSITION = "Amount_FinancialPosition"
_STOCK, _DEBT_SERVICE = (
    f"{_POSITION}_AmountOutstanding_Nominal",
    "Amount_FinancialFlow_ServicingPayment_Nominal",
)


@pytest.mark.parametrize("total", [_STOCK, _DEBT_SERVICE])
def test_the_total_of_debt_has_every_kind_of_it(
    index: CodeIndex, relations: SeriesRelations, total: str
):
    """Every debtor, creditor, maturity and term, and no arrears nor amounts not yet paid out."""
    whole = index.statvar_by_dcid(total)
    assert whole is not None
    kinds = [
        row
        for row in (*index.statvars, *index.listed_statvars)
        if row.dcid != total
        and row.population_type == whole.population_type
        and row.datasets == whole.datasets
        and row.constraint_properties.items() > whole.constraint_properties.items()
        and row.measurement_denominator is None
    ]
    outside = {"currencyOfDenomination", "financingResource", "interestRateVariability"}
    inside = [row for row in kinds if not outside & row.constraint_properties.keys()]
    found = {row.dcid: relations(row.dcid, total) for row in inside}

    assert len(inside) > 100
    assert {(fact.relation, fact.refuses) for fact in found.values()} == {INSIDE}
    for row in kinds:
        if row not in inside:
            assert (relations(row.dcid, total).relation, False) == NOT_KNOWN


@pytest.mark.parametrize(
    ("kind", "relation"),
    [
        ("AmountUndisbursed", SeriesRelation.NOT_KNOWN),
        ("InterestArrears", SeriesRelation.NOT_KNOWN),
        ("PrincipalArrears", SeriesRelation.INSIDE),
    ],
)
def test_arrears_and_amounts_not_paid_out_refuse_nothing_beside_the_total_of_debt(
    index: CodeIndex, relations: SeriesRelations, kind: str, relation: SeriesRelation
):
    """The graph has principal in arrears under the amount outstanding, and cites nothing."""
    every = (*index.statvars, *index.listed_statvars)
    rows = [row.dcid for row in every if row.dcid.startswith(f"{_POSITION}_{kind}_")]

    assert rows
    found = [relations(row, _STOCK) for row in rows]
    assert {(fact.relation, fact.refuses) for fact in found} == {(relation, False)}


def test_long_term_debt_is_not_inside_the_debt_of_one_debtor(relations: SeriesRelations):
    """A series that itself states a debtor is no total of all debt."""
    one = f"{_POSITION}_AmountOutstanding_IDSCreditorTypeMLAT_IDSDebtorTypePS_Nominal"
    other = f"{_POSITION}_AmountOutstanding_IDSCreditorTypeMLAT_Nominal"

    assert relations(one, other).relation is SeriesRelation.NOT_KNOWN


def _defined(population_type: str, measured: str = "amount", **stated: str) -> SeriesDefinition:
    return SeriesDefinition(
        measure=FiveTuple(population_type, measured, "measuredValue", None, None),
        values={prop: frozenset({value}) for prop, value in stated.items()},
    )


_UNLISTED = {
    "Gdp": _defined("EconomicActivity", activitySource="GrossDomesticProduction"),
    "Gni": _defined("EconomicActivity", activitySource="GrossNationalIncome"),
    "GdpOfFarming": _defined(
        "EconomicActivity", activitySource="GrossDomesticProduction", naics="Farming"
    ),
    "GdpPerPerson": SeriesDefinition(
        measure=FiveTuple("EconomicActivity", "amount", "measuredValue", None, "PerCapita"),
        values={"activitySource": frozenset({"GrossDomesticProduction"})},
    ),
    "Exports": _defined("EconomicActivity", activitySource="Exports"),
    "People": _defined("Person", "count"),
    "Urban": _defined("Person", "count", placeOfResidenceClassification="Urban"),
    "Women": _defined("Person", "count", gender="Female"),
    "LifeOfWomen": _defined("Person", "lifeExpectancy", gender="Female"),
}


@pytest.mark.parametrize(
    ("one", "other", "ratio"),
    [
        (_ODA_NET, "Gdp", True),
        (_ODA_NET, "People", True),
        (_STOCK, "Gdp", True),
        ("Gdp", "People", True),
        (_DEBT_SERVICE, _STOCK, True),
        ("Urban", "People", False),
        (_ODA_NET, f"{_COMMITTED}_DAC1AidType1010_Nominal", False),
        (f"{_COMMITTED}_DebtInstrument_IDSConcessional_Nominal", _SERVICE, False),
        (_GRANTS, _LOANS, False),
        (_ODA_NET, "NoSuchVariable", False),
    ],
)
def test_two_series_of_different_subjects_make_a_ratio(
    index: CodeIndex, one: str, other: str, ratio: bool
):
    relate = SeriesRelations(index, _UNLISTED)

    assert (relate(one, other).ratio, relate(other, one).ratio) == (ratio, ratio)


def test_two_sums_are_apart_only_where_each_two_of_their_variables_are(index: CodeIndex):
    relations = SeriesRelations(index)
    pools: dict[Any, list[str]] = {}
    for row in index.statvars:
        pools.setdefault((*sorted(row.datasets), row.measured_property), []).append(row.dcid)
    told, rng = Counter[str](), random.Random(4)
    for _ in range(400):
        ones, others = (
            frozenset(rng.sample(pool, min(len(pool), rng.randint(1, 5))))
            for pool in rng.choices(list(pools.values()), k=2)
        )
        sums = relations.of_sums(ones, others)
        each = [relations(one, other) for one in ones for other in others]
        if sums.relation is SeriesRelation.APART:
            told["apart"] += 1
            assert {fact.relation for fact in each} == {SeriesRelation.APART}
            assert not sums.refuses or all(fact.refuses for fact in each)
        for way in ("gives", "core", "imputes"):
            for held, *facts in zip(
                getattr(sums, way), *(getattr(fact, way) for fact in each), strict=True
            ):
                told["closed"] += not held
                assert held or not any(facts)

    assert told["apart"] > 20 and told["closed"] > 200


def test_a_sum_with_a_variable_no_index_lists_is_not_known(index: CodeIndex):
    listed = frozenset({index.statvars[0].dcid})
    found = SeriesRelations(index).of_sums(listed | {"NoSuchVariable"}, listed)

    assert found.relation is SeriesRelation.NOT_KNOWN
    assert found.gives == found.core == found.imputes == (True, True)


@pytest.mark.parametrize(
    ("one", "other", "ratio"),
    [
        ("Exports", "Gdp", True),
        ("Exports", "Gni", True),
        ("Exports", "worldBank/NY_GDP_MKTP_CD", True),
        ("worldBank/NE_EXP_GNFS_CD", "worldBank/NY_GNP_MKTP_CD", True),
        ("NoSuchVariable", "Gdp", True),
        ("LifeOfWomen", "People", True),
        ("worldBank/SP_POP_TOTL_FE_IN", "worldBank/SP_POP_TOTL", True),
        ("worldBank/SP_POP_TOTL_MA_IN", "worldBank/SP_POP_TOTL_FE_IN", False),
        ("Gdp", "Gni", True),
        ("Gdp", "Exports", False),
        ("Exports", "GdpOfFarming", False),
        ("Exports", "GdpPerPerson", False),
        ("Exports", "worldBank/NY_GDP_MKTP_KD_ZG", False),
        ("Exports", "worldBank/NE_IMP_GNFS_CD", False),
        (_DEBT_SERVICE, "worldBank/BX_GSR_GNFS_CD", True),
        (_DEBT_SERVICE, "worldBank/BX_GSR_TOTL_CD", True),
        (_DEBT_SERVICE, "worldBank/NE_EXP_GNFS_KD", True),
        (_DEBT_SERVICE, "worldBank/NE_EXP_GNFS_ZS", False),
        (_DEBT_SERVICE, "worldBank/NE_EXP_GNFS", False),
        (_DEBT_SERVICE, "worldBank/BX_GSR_MRCH_CD", False),
        ("Women", "Urban", False),
        ("Women", "People", False),
        ("Gdp", "Gdp", False),
    ],
)
def test_anything_over_a_scale_is_a_ratio(index: CodeIndex, one: str, other: str, ratio: bool):
    """Where it is a part of it, as the women of the population are, a share of it is one."""
    assert SeriesRelations(index, _UNLISTED)(one, f"dcid:{other}").ratio is ratio


def test_a_series_the_index_does_not_list_is_inside_one_that_states_less(index: CodeIndex):
    relate = SeriesRelations(index, _UNLISTED)
    found = [relate(*pair) for pair in (("Urban", "People"), ("People", "Urban"))]

    assert [(fact.relation, fact.refuses) for fact in found] == [
        INSIDE_CAUTION,
        (SeriesRelation.INCLUDES, False),
    ]
    assert relate("Urban", "Women").relation is SeriesRelation.NOT_KNOWN
    assert relate("LifeOfWomen", "People").relation is SeriesRelation.NOT_KNOWN
    assert SeriesRelations(index)("Urban", "People").relation is SeriesRelation.NOT_KNOWN


@pytest.mark.parametrize(
    ("party", "total", "axis", "inside"),
    [
        ("country/DEU", "DACOfficialDonors", "origin", True),
        ("InternationalDevelopmentAssociation", "DACOfficialDonors", "origin", True),
        ("GroupOfSeven", "DACOfficialDonors", "origin", True),
        ("DACMultilaterals", "DACOfficialDonors", "origin", True),
        ("GatesFoundation", "DACOfficialDonors", "origin", False),
        ("DACPrivateDonors", "DACOfficialDonors", "origin", False),
        ("GatesFoundation", "DACPrivateDonors", "origin", False),
        ("country/DEU", "DACMultilaterals", "origin", False),
        ("country/KEN", "DACAllRecipients", "destination", True),
        ("DACDevelopingCountries", "DACAllRecipients", "destination", True),
        ("DACAllMultilateralRecipients", "DACAllRecipients", "destination", True),
        ("country/KEN", "DACDevelopingCountries", "destination", True),
        ("DACAfrica", "DACDevelopingCountries", "destination", True),
        ("DACNewIndependentStates", "DACDevelopingCountries", "destination", False),
        ("DACAllMultilateralRecipients", "DACDevelopingCountries", "destination", False),
        ("DACAllRecipients", "DACDevelopingCountries", "destination", False),
        ("country/KEN", "DACFragileStates", "destination", False),
        ("NoSuchParty", "DACAllRecipients", "destination", False),
    ],
)
def test_a_dac_total_has_the_parties_of_its_kind(
    index: CodeIndex, party: str, total: str, axis: RoleAxis, inside: bool
):
    assert total in index.parties
    assert party_inside(party, total, axis=axis, index=index) is inside


def test_every_group_of_official_donors_is_in_their_total(index: CodeIndex):
    groups = {
        dcid
        for dcid, row in index.parties.items()
        if row.kind == "total" and row.publishes("origin", ANY_DATASET)
    }
    outside = {
        group
        for group in groups
        if not party_inside(group, "DACOfficialDonors", axis="origin", index=index)
    }

    assert outside == {"DACOfficialDonors", "DACPrivateDonors", "PostcodeLotteryGroup"}
