"""The authored declarations the code index export reads beside the graph.

Nothing here reads the graph or imports a script, so a build with no graph client can load it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from dfo_data_tools.indexes.code_index.model.types import (
    CodedTiming,
    ComponentRecipe,
    CompositeDeclaration,
    DatasetDeclaration,
    DeclaredDefault,
    DeclaredForms,
    DeclaredNesting,
    DeclaredPartition,
    DeclaredScale,
    DeclaredSeparate,
    DeclaredTiming,
    DeclaredWhole,
    HouseDefaultCase,
    MeasureAxis,
    NationalCurrency,
    NotedWord,
    PartitionPart,
    PartyClass,
    PartyKind,
    PartyWord,
    Quantity,
    StatedWord,
    UnitPin,
    WholeTotalSet,
    YearPeriod,
)
from dfo_data_tools.platform.vocabulary.roles import RoleAxis


@dataclass(frozen=True)
class DeclaredParent:
    """A parent code DFO declares where the graph enum has none for `children`.

    A graph node of `dcid` with exactly these children replaces the declared row. A node with other
    children, or another graph parent of a child, is refused. `named_for` is the child whose measure
    the name means (`None` for the sum alone). The engine reads it from here, so the declaration
    stays once the graph has the parent.
    """

    dcid: str
    name: str
    children: tuple[str, ...]
    definition: str
    named_for: str | None = None


@dataclass(frozen=True)
class CodeSystemConfig:
    """One code system's graph enum and semantic declarations.

    `declared_by_every_statvar_of` lists datasets whose every `StatVar` declares the property. A
    dataset is enumerated only through systems that list it. `classification_codes` says whether
    values have a publisher's `classificationCode`: the export refuses a value that breaks it either
    way, except those in `uncoded`. `table_local`, `nested_within` and `not_stated` apply when the
    index loads, so a deploy changes them without a new release.
    """

    code_system: str
    enum_dcid: str
    expected_hierarchical: bool
    disjoint_from_children: bool
    summable: bool
    absent_reading: str
    declared_by_every_statvar_of: tuple[str, ...]
    plain_name: str
    defaults: tuple[DeclaredDefault, ...] = ()
    no_vocabulary_terms: tuple[str, ...] = ()
    house_case: HouseDefaultCase | None = None
    bound_code_names_measure: bool = False
    classification_codes: bool = True
    uncoded: frozenset[str] = frozenset()
    declared_parents: tuple[DeclaredParent, ...] = ()
    table_local: bool = False
    nested_within: tuple[tuple[str, str], ...] = ()
    not_stated: frozenset[str] = frozenset()


CRS = "provenance/OECDCreditorReportingSystem"
_IMPUTED_MULTILATERAL_SECTORS = "provenance/ONEImputedMultilateralSectors"
DAC1 = "provenance/OECDDAC1"
DAC2A = "provenance/OECDDAC2A"
_DAC2B = "provenance/OECDDAC2B"
IDS = "provenance/WorldBankInternationalDebtStatistics"
_WEO = "provenance/IMFWorldEconomicOutlook"
_ONE_CLIMATE_FINANCE = "provenance/ONEClimateFinance"
_OECD_CRDF = "provenance/OECDClimateRelatedDevelopmentFinance"
_UNFCCC_BTR = "provenance/UNFCCCBiennialTransparencyReports"
# Its member provenances, one per publisher, are those whose `isPartOf` names it.
IATI = "dataset/InternationalAidTransparencyInitiative"

CRS_PURPOSE_HEALTH = "CRSPurposeCode120"
CRS_PURPOSE_REPRODUCTIVE_HEALTH = "CRSPurposeCode130"
CRS_PURPOSE_EMERGENCY_RESPONSE = "CRSPurposeCode720"
CRS_PURPOSE_RECONSTRUCTION_RELIEF = "CRSPurposeCode730"
CRS_FLOW_PRIVATE_SECTOR_INSTRUMENTS = "CRSTypeOfFlow60"
DAC1_TOTAL_ODA = "DAC1AidType1010"
DAC1_BILATERAL_ODA = "DAC1AidType1015"
DAC1_MULTILATERAL_ODA = "DAC1AidType2000"
DAC2A_TOTAL_ODA = "DAC2aAidType206"
DAC2A_IMPUTED_MULTILATERAL_ODA = "DAC2aAidType106"
CLIMATE_FINANCE = "ClimateChangePolicyObjective"
IATI_DISBURSEMENT = "IATITransactionType3"
IATI_EXPENDITURE = "IATITransactionType4"
IATI_REIMBURSEMENT = "IATITransactionType7"
IATI_EQUITY = "IATITransactionType8"
# DFO's parent of IATI transaction types 3, 4, 7 and 8, which the graph does not have yet. Its sum
# is the disbursement the CRS reports.
IATI_DISBURSEMENTS_ALL = "IATITransactionTypeDisbursements"

# Stacked composites of a provider's bilateral flows and its imputed multilateral share.
CRS_INCLUSIVE = "provenance/ONEBilateralAndImputedMultilateral"
DAC2A_INCLUSIVE = "provenance/ONEDAC2aBilateralAndImputedMultilateral"

DAC2A_BILATERAL = "provenance/ONEDAC2aBilateral"

DAC_MULTILATERALS = "DACMultilaterals"

# Datasets whose `StatVar` nodes declare no code system, so no code read reaches them.
LISTED_DATASETS: tuple[str, ...] = (IDS, _WEO)

# The graph has a `StatVar`'s indicator codes as an unordered set and its units on facets, so it
# cannot say which code identifies which unit. The WEO rows copy the `unit` column of the
# dfo-pipelines WEO mapping seed, where an empty unit means the national currency.
SOURCE_CODE_UNITS: Mapping[tuple[str, str], UnitPin] = {
    (_WEO, "NGDP"): NationalCurrency(role="observationAbout"),
    (_WEO, "NGDPD"): "CurrencyUSD",
    (_WEO, "NGDPPC"): NationalCurrency(role="observationAbout"),
    (_WEO, "NGDPDPC"): "CurrencyUSD",
}

# IATI's codes for an unstated value. The CRS has none, so they have no `classificationCode`.
_CRS_NOT_REPORTED_PURPOSE = "CRSPurposeCodeNotReported"
_CRS_NOT_REPORTED_FLOW = "CRSTypeOfFlowNotReported"
_CRS_NOT_REPORTED_FINANCE = "CRSTypeOfFinanceNotReported"
_CRS_NOT_REPORTED_MODALITY = "CRSCooperationModalityNotReported"

# The CRS's codes for aid whose sector the provider does not name.
_CRS_UNSPECIFIED_PURPOSES = ("CRSPurposeCode998", "CRSPurposeCode99810")

CODE_SYSTEMS: tuple[CodeSystemConfig, ...] = (
    CodeSystemConfig(
        code_system="crsPurpose",
        enum_dcid="CRSPurposeCodeEnum",
        expected_hierarchical=True,
        disjoint_from_children=True,
        summable=True,
        absent_reading="not_declared",
        declared_by_every_statvar_of=(CRS, _IMPUTED_MULTILATERAL_SECTORS, IATI),
        plain_name="sector",
        house_case="sector",
        # The pipeline drops the CRS Rio markers and no purpose code names climate, so a CRS
        # question naming it is refused.
        no_vocabulary_terms=("climate",),
        uncoded=frozenset({_CRS_NOT_REPORTED_PURPOSE}),
        not_stated=frozenset({_CRS_NOT_REPORTED_PURPOSE, *_CRS_UNSPECIFIED_PURPOSES}),
    ),
    CodeSystemConfig(
        code_system="crsTypeOfFinance",
        enum_dcid="CRSTypeOfFinanceEnum",
        expected_hierarchical=True,
        disjoint_from_children=True,
        summable=True,
        absent_reading="not_declared",
        declared_by_every_statvar_of=(CRS, IATI),
        plain_name="instrument",
        uncoded=frozenset({_CRS_NOT_REPORTED_FINANCE}),
        not_stated=frozenset({_CRS_NOT_REPORTED_FINANCE}),
    ),
    CodeSystemConfig(
        code_system="crsCooperationModality",
        enum_dcid="CRSCooperationModalityEnum",
        expected_hierarchical=True,
        disjoint_from_children=True,
        summable=True,
        absent_reading="not_declared",
        declared_by_every_statvar_of=(IATI,),
        plain_name="modality",
        uncoded=frozenset({_CRS_NOT_REPORTED_MODALITY}),
        not_stated=frozenset({_CRS_NOT_REPORTED_MODALITY}),
    ),
    CodeSystemConfig(
        code_system="crsTypeOfFlow",
        enum_dcid="CRSTypeOfFlowEnum",
        expected_hierarchical=False,
        disjoint_from_children=True,
        summable=True,
        absent_reading="not_declared",
        declared_by_every_statvar_of=(CRS, _IMPUTED_MULTILATERAL_SECTORS, IATI),
        plain_name="flow",
        # `when_named=("aid",)` also covers a variable phrase naming only "aid". It requires an open
        # flow slot and no qualifier match or tie.
        defaults=(
            DeclaredDefault(
                code="CRSTypeOfFlow10",
                when_bound_under=("CRSTypeOfFinance100",),
                when_named=("aid",),
            ),
        ),
        no_vocabulary_terms=("non-concessional",),
        uncoded=frozenset({_CRS_NOT_REPORTED_FLOW}),
        not_stated=frozenset({_CRS_NOT_REPORTED_FLOW}),
    ),
    # DAC2a aid types nest totals over parts, and a net total includes gross parts and netted
    # repayments, so siblings neither sum nor exclude the parent.
    CodeSystemConfig(
        code_system="dac2aAidType",
        enum_dcid="DAC2aAidTypeEnum",
        expected_hierarchical=True,
        disjoint_from_children=False,
        summable=False,
        absent_reading="not_declared",
        declared_by_every_statvar_of=(_IMPUTED_MULTILATERAL_SECTORS, DAC2A),
        plain_name="aid type",
        defaults=(
            DeclaredDefault(
                code=DAC2A_TOTAL_ODA,
                when_bound_under=(),
                when_open=True,
                note="The answer covers official development assistance of every aid type.",
            ),
        ),
        # The graph gives only grants and loans their parent arc under total ODA.
        nested_within=tuple(
            (f"DAC2aAidType{code}", DAC2A_TOTAL_ODA) for code in (201, 207, 213, 216, 218, 255)
        ),
    ),
    # DAC1 aid types nest totals and memo items repeat amounts counted elsewhere, so siblings
    # neither sum nor exclude the parent.
    CodeSystemConfig(
        code_system="dac1AidType",
        enum_dcid="DAC1AidTypeEnum",
        expected_hierarchical=True,
        disjoint_from_children=False,
        summable=False,
        absent_reading="not_declared",
        declared_by_every_statvar_of=(DAC1,),
        plain_name="aid type",
        defaults=(
            DeclaredDefault(
                code=DAC1_TOTAL_ODA,
                when_bound_under=(),
                when_open=True,
                note="The answer covers official development assistance of every aid type.",
            ),
        ),
    ),
    # DAC2b flow types nest totals and net totals include gross parts, so siblings neither sum nor
    # exclude the parent.
    CodeSystemConfig(
        code_system="dac2bAidType",
        enum_dcid="DAC2bAidTypeEnum",
        expected_hierarchical=True,
        disjoint_from_children=False,
        summable=False,
        absent_reading="not_declared",
        declared_by_every_statvar_of=(_DAC2B,),
        plain_name="official flow type",
        # The net total includes every code except interest received.
        defaults=(
            DeclaredDefault(
                code="DAC2bAidType296",
                when_bound_under=(),
                when_open=True,
                note=(
                    "No official flow type was named, so the answer covers net official"
                    " non-concessional flows."
                ),
            ),
        ),
    ),
    # The objective parts add up to the total `ClimateChangePolicyObjective`, so siblings neither
    # exclude the parent nor sum beside it.
    CodeSystemConfig(
        code_system="climatePolicyObjective",
        enum_dcid="ClimateChangePolicyObjectiveEnum",
        expected_hierarchical=True,
        disjoint_from_children=False,
        summable=False,
        absent_reading="not_declared",
        declared_by_every_statvar_of=(_ONE_CLIMATE_FINANCE, _OECD_CRDF, _UNFCCC_BTR),
        plain_name="climate objective",
        defaults=(
            DeclaredDefault(
                code=CLIMATE_FINANCE,
                when_bound_under=(),
                when_open=True,
                note=(
                    "No climate objective was named, so the answer covers all climate finance,"
                    " whatever its objective."
                ),
            ),
        ),
        classification_codes=False,
    ),
    # IATI transaction types are distinct transactions, so a sum across them counts nothing twice.
    CodeSystemConfig(
        code_system="iatiTransactionType",
        enum_dcid="IATITransactionTypeEnum",
        expected_hierarchical=True,
        disjoint_from_children=True,
        summable=True,
        absent_reading="not_declared",
        declared_by_every_statvar_of=(IATI,),
        plain_name="transaction type",
        table_local=True,
        # The types share the CRS measure partitions, whose label would call expenditure "gross
        # disbursements".
        bound_code_names_measure=True,
        # "disbursements" names the CRS measure, so it is no synonym of type 3: it binds the
        # disbursements parent through this default.
        defaults=(
            DeclaredDefault(
                code=IATI_DISBURSEMENTS_ALL,
                when_bound_under=(),
                when_named=("disbursement", "disbursements", "disbursed"),
            ),
            DeclaredDefault(
                code=IATI_DISBURSEMENTS_ALL,
                when_bound_under=(),
                when_open=True,
                note=(
                    "No transaction type was named, so the answer counts disbursements:"
                    " IATI transaction types 3, 4, 7 and 8, the sum comparable to the CRS."
                ),
            ),
        ),
        uncoded=frozenset({IATI_DISBURSEMENTS_ALL}),
        declared_parents=(
            DeclaredParent(
                dcid=IATI_DISBURSEMENTS_ALL,
                name="disbursements of types 3, 4, 7 and 8 (IATI Transaction Type)",
                children=(
                    IATI_DISBURSEMENT,
                    IATI_EXPENDITURE,
                    IATI_REIMBURSEMENT,
                    IATI_EQUITY,
                ),
                definition=(
                    "The CRS-comparable disbursement: disbursements, expenditure,"
                    " reimbursements and purchases of equity together, the four IATI"
                    " transaction types that record funds placed at a recipient's disposal."
                ),
                # IATI calls only type 3 a disbursement, so a sum with any other type says so.
                named_for=IATI_DISBURSEMENT,
            ),
        ),
    ),
)


# One declaration per published table. A lower rank serves when two tables can serve one family. A
# missing row reads as zero where the table includes zero rows (CRS, imputed sectors) or is a
# register of transactions (IATI), and as unknown in the DAC tables. DAC2a and DAC2b call an
# `amount` row bilateral only for a country recipient, since a flow to a multilateral organisation
# is a core contribution. Climate finance includes other official flows, so "aid" and "ODA" name its
# rows loosely and those answers carry a note. The imputed table, the OECD CRDF, UNFCCC and IATI
# answer only questions that name them or something no other table offers.
_AID_WORDS = ("aid", "oda", "official development assistance")


def _aid_notes(note: str) -> tuple[NotedWord, ...]:
    return tuple(NotedWord(word=word, note=note) for word in _AID_WORDS)


_MULTILATERAL_PROVIDER = PartyWord(
    word="multilateral",
    measured_property="amount",
    axis="origin",
    party=DAC_MULTILATERALS,
    where={"destination": "country"},
)
ABSENT_YEARS_READ_ZERO: frozenset[str] = frozenset(
    {CRS, _IMPUTED_MULTILATERAL_SECTORS, IATI, DAC1, DAC2A, _DAC2B}
)
"""Datasets in which a year without a row counts as zero in an average over years, where the donor
reported that year.

Distinct from `DatasetDeclaration.absent_observation`, which is about a code a sum lacks: DAC1 reads
that as unknown. Only `/v2` calculations read this, and no release stores it.
"""
OECD_AID_TABLES: frozenset[str] = frozenset({CRS, DAC1, DAC2A, _DAC2B})
"""A recipient thin in one of these has the years of the others read for what a missing row says."""
DATASETS: tuple[DatasetDeclaration, ...] = (
    DatasetDeclaration(
        id=CRS,
        label="OECD Creditor Reporting System (CRS)",
        description=(
            "Development finance that providers report to the OECD activity by activity, by"
            " sector, type of flow, type of finance and co-operation modality."
        ),
        opt_in=False,
        absent_observation="zero",
        account="provider",
        rank=0,
        stated_words=(
            StatedWord(word="bilateral", measured_property="amount"),
            StatedWord(word="bilateral", measured_property="grantEquivalent"),
        ),
        house_default_for=("sector",),
    ),
    DatasetDeclaration(
        id=_IMPUTED_MULTILATERAL_SECTORS,
        label="ONE Imputed Multilateral Sectors",
        description=(
            "The share of each multilateral organisation's spending attributed back to a"
            " bilateral provider, in proportion to that provider's share of the organisation's"
            " core resources."
        ),
        opt_in=True,
        absent_observation="zero",
        account="provider",
        rank=10,
        invariants={"crsTypeOfFlow": "CRSTypeOfFlow10", "dac2aAidType": "DAC2aAidType106"},
    ),
    DatasetDeclaration(
        id=DAC1,
        label="OECD DAC1",
        description=(
            "Donors' aggregate official and private flows reported to the OECD, as totals by"
            " donor without a breakdown by recipient."
        ),
        opt_in=False,
        absent_observation="unknown",
        account="provider",
        rank=20,
        house_default_for=("donor",),
        ratio_base_axis="origin",
        subject_axis="origin",
    ),
    DatasetDeclaration(
        id=DAC2A,
        label="OECD DAC2a",
        description=(
            "Donors' official development assistance disbursements reported to the OECD, by"
            " recipient and type of aid."
        ),
        opt_in=False,
        absent_observation="unknown",
        account="provider",
        rank=30,
        stated_words=(
            StatedWord(
                word="bilateral", measured_property="amount", where={"destination": "country"}
            ),
        ),
        party_words=(_MULTILATERAL_PROVIDER,),
        house_default_for=("recipient",),
        ratio_base_axis="destination",
    ),
    DatasetDeclaration(
        id=_DAC2B,
        label="OECD DAC2b",
        description=(
            "Other official flows and officially supported export credits that providers report"
            " to the OECD, by recipient and type of flow."
        ),
        opt_in=False,
        absent_observation="unknown",
        account="provider",
        rank=40,
        stated_words=(
            StatedWord(
                word="bilateral", measured_property="amount", where={"destination": "country"}
            ),
        ),
        party_words=(_MULTILATERAL_PROVIDER,),
    ),
    DatasetDeclaration(
        id=_ONE_CLIMATE_FINANCE,
        label="ONE Data Climate Finance",
        description=(
            "Climate finance each provider committed and paid out, by recipient, as ONE Data"
            " estimates it from the OECD's CRS and climate-related development finance data."
        ),
        opt_in=False,
        absent_observation="unknown",
        account="provider",
        rank=50,
        noted_words=_aid_notes(
            "ONE Data Climate Finance counts all official climate finance, other official"
            " flows as well as ODA, so the figure is wider than aid alone."
        ),
    ),
    DatasetDeclaration(
        id=_OECD_CRDF,
        label="OECD Climate-related Development Finance",
        description=(
            "Climate-related development finance commitments the OECD publishes by provider"
            " and recipient, counting every Rio-marked project at full value."
        ),
        opt_in=True,
        absent_observation="unknown",
        account="provider",
        rank=60,
        noted_words=_aid_notes(
            "The OECD's climate-related development finance counts all official climate"
            " finance, other official flows as well as ODA, so the figure is wider than aid"
            " alone."
        ),
    ),
    DatasetDeclaration(
        id=_UNFCCC_BTR,
        label="UNFCCC Biennial Transparency Reports",
        description=(
            "Bilateral climate finance each party reports to the UNFCCC in its Biennial"
            " Transparency Report, as totals by party without a breakdown by recipient."
        ),
        opt_in=True,
        absent_observation="unknown",
        account="provider",
        rank=70,
    ),
    DatasetDeclaration(
        id=IATI,
        label="IATI",
        description=(
            "Development and humanitarian finance that organisations publish transaction by"
            " transaction under the IATI Standard, by recipient, sector and transaction type."
        ),
        opt_in=True,
        absent_observation="zero",
        account="provider",
        rank=80,
        # One flow can appear as a provider's disbursement and again as the implementer's
        # expenditure.
        members_report_overlapping_accounts=True,
        default_after_others=True,
    ),
)


QUANTITIES: tuple[Quantity, ...] = (
    Quantity(
        id="official_flows",
        stat_type="measuredValue",
        denominator=None,
        measured_properties=("amount", "grantEquivalent"),
        population_types=("FinancialFlow", "FinancialObligation"),
        datasets=(CRS, DAC1, DAC2A, _DAC2B, IATI),
        caveats={IATI: ("overlapping_reporters",)},
        scopes={DAC2A: "oda", _DAC2B: "official_non_concessional_flows"},
    ),
)


# These decide whether a sum of two series counts an amount twice. A `refuses_in` dataset is one
# whose published figures show each part inside its total, and a row refuses only where its `source`
# cites the publisher's definition.
PARTITIONS: tuple[DeclaredPartition, ...] = (
    # Net loans can be negative, so a part may be larger in size than its total. The two parts are
    # not all of the total.
    DeclaredPartition(
        property="dac2aAidType",
        total=DAC2A_TOTAL_ODA,
        total_name="total ODA",
        parts=(
            PartitionPart(
                "DAC2aAidType201",
                "ODA grants",
                states=(("dacTypeOfFinance", "DACTypeOfFinanceGrants"),),
            ),
            PartitionPart(
                "DAC2aAidType218",
                "ODA loans and other long-term capital",
                states=(("dacTypeOfFinance", "DACTypeOfFinanceNonGrants"),),
            ),
        ),
        source=(
            "OECD Converged Directives, paragraph 550: DAC2a total net ODA is grants, capital"
            " subscriptions, recoveries and net loans."
        ),
        refuses_in=(DAC2A,),
    ),
    DeclaredPartition(
        property="dac1AidType",
        total=DAC1_TOTAL_ODA,
        total_name="total ODA",
        parts=(
            PartitionPart(DAC1_BILATERAL_ODA, "bilateral ODA"),
            PartitionPart(DAC1_MULTILATERAL_ODA, "multilateral ODA"),
        ),
        source=(
            "OECD Converged Directives, paragraph 275: DAC1 ODA (1010) is the sum of bilateral"
            " (1015) and multilateral (2000) ODA."
        ),
        refuses_in=(DAC1,),
    ),
    # A line that states no type of finance is the line's total. The directives say so of DAC1 gross
    # disbursements and commitments alone, so other lines give a caution.
    DeclaredPartition(
        property="dacTypeOfFinance",
        total=None,
        total_name="grants and non-grants",
        parts=(
            PartitionPart("DACTypeOfFinanceGrants", "grants"),
            PartitionPart("DACTypeOfFinanceNonGrants", "non-grants"),
        ),
        source=(
            "OECD Converged Directives, paragraph 270: DAC1 gross disbursements and commitments are"
            " broken down into grants and non-grants."
        ),
        refuses_in=(DAC1,),
        refuses_on=("gross", "commitments"),
    ),
    DeclaredPartition(
        property="financialFlowType",
        total="ServicingPayment",
        total_name="debt service",
        parts=(
            PartitionPart("PrincipalRepayment", "principal repayments"),
            PartitionPart("InterestPayment", "interest payments"),
        ),
        source=(
            "World Bank IDS, DT.TDS.DLXF.CD definition: debt service is the sum of principal"
            " repayments and interest payments actually made."
        ),
        refuses_in=(IDS,),
    ),
    # UNFCCC report figures have no split by objective.
    DeclaredPartition(
        property="climatePolicyObjective",
        total=CLIMATE_FINANCE,
        total_name="climate finance",
        parts=(
            PartitionPart("AdaptationOnlyClimateChangePolicyObjective", "adaptation finance"),
            PartitionPart("MitigationOnlyClimateChangePolicyObjective", "mitigation finance"),
            PartitionPart("CrossCuttingClimateChangePolicyObjective", "cross-cutting finance"),
            PartitionPart(
                "UnspecifiedClimateChangePolicyObjective",
                "climate finance of an unspecified objective",
            ),
        ),
        source=(
            "DevelopmentFinanceObservatory/pipelines"
            " docs/one/climate_finance/one_climate_finance/transformations.md: each figure is"
            " published as a total and in four parts that add up to it, adaptation only,"
            " mitigation only, cross-cutting and unspecified."
            " docs/one/climate_finance/oecd_crdf/transformations.md: each figure is published as a"
            " total and in three parts that add up to it, adaptation only, mitigation only and"
            " cross-cutting."
        ),
        refuses_in=(_ONE_CLIMATE_FINANCE, _OECD_CRDF),
    ),
)


# What the publisher puts under bilateral ODA (1015) in DAC1, by line code (DCD/DAC(2026)14). The
# first field says the definition gives the line as the sum of the codes. Net columns have
# recoveries and repayments as negative amounts, so a row applies to one basis alone.
_DAC1_LINES: tuple[tuple[bool, int, tuple[int, ...], str], ...] = (
    (
        True,
        1015,
        (1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900, 1910, 1999, 11040),
        "OECD Converged Directives, paragraph 276: DAC1 bilateral ODA (1015) is the sum of codes"
        " 1100 to 1900 and 1999. OECD rules for compiling aggregates from CRS++ reporting, May 2024,"
        " sheet DAC1b: it is the sum of items 1 to 12, which are those codes, in-kind donations of"
        " goods (1910) and the grant equivalents of private sector instruments (11040).",
    ),
    (
        False,
        1015,
        (1901, 1902, 1903, 1904, 1905, 1906),
        "OECD Converged Directives, paragraph 329: the memo items for bilateral ODA give"
        " information on items already included under its co-operation modalities.",
    ),
    (
        True,
        1015,
        (11016, 11017, 1600, 11040),
        "OECD Converged Directives, paragraph 254: DAC1a bilateral ODA is the sum of bilateral"
        " grants (11016) and the grant equivalents of bilateral loans (11017), debt relief (1600)"
        " and private sector instruments (11040).",
    ),
    (
        True,
        1100,
        (1110, 1120),
        "OECD Converged Directives, paragraph 277: budget support is the sum of general (1110) and"
        " sector (1120) budget support.",
    ),
    (
        True,
        1200,
        (1210, 1220, 1230),
        "OECD Converged Directives, paragraph 281: bilateral core support and pooled programmes"
        " and funds (1200) are the sum of codes 1210, 1220 and 1230.",
    ),
    (
        True,
        1210,
        (1211, 1212, 1213, 1214),
        "OECD Converged Directives, paragraph 282: core support to NGOs, partnerships and research"
        " institutes (1210) is the sum of codes 1211, 1212, 1213 and 1214.",
    ),
    (
        True,
        1300,
        (1310, 1320),
        "OECD Converged Directives, paragraph 292: project-type interventions (1300) are the sum of"
        " investment (1310) and other projects (1320).",
    ),
    (
        False,
        1300,
        (1301, 1330),
        "OECD Converged Directives, paragraphs 298 and 299: programme-based projects (1330) and the"
        " cost of donor experts (1301) are identified within project-type interventions (1300).",
    ),
    (
        True,
        1400,
        (1410, 1420),
        "OECD Converged Directives, paragraph 300: experts and other technical assistance (1400)"
        " are the sum of donor country personnel (1410) and other technical assistance (1420).",
    ),
    (
        True,
        1500,
        (1510, 1520),
        "OECD Converged Directives, paragraph 306: scholarships and student costs in donor"
        " countries (1500) are the sum of codes 1510 and 1520.",
    ),
    (
        True,
        1600,
        (1610, 1620, 1630),
        "OECD Converged Directives, paragraph 309: debt relief (1600) is the sum of debt"
        " forgiveness and rescheduling (1610), other action on debt (1620), and offsetting entries"
        " (1630).",
    ),
    (
        True,
        1610,
        (1611, 1615, 1616, 1617),
        "OECD Converged Directives, paragraph 311: debt forgiveness and rescheduling (1610) is the"
        " sum of ODA (1611), other official flow (1615), export credit (1616) and private (1617)"
        " claims.",
    ),
    (
        True,
        1620,
        (1621, 1622, 1623, 1624),
        "OECD Converged Directives, paragraph 316: other action on debt (1620) is the sum of codes"
        " 1621, 1622, 1623 and 1624.",
    ),
    (
        True,
        1800,
        (1810, 1820),
        "OECD Converged Directives, paragraph 320: other in-donor expenditures (1800) are the sum"
        " of development awareness (1810) and refugees in donor countries (1820).",
    ),
    (
        True,
        11017,
        (11019, 11020, 11021, 11022),
        "OECD Converged Directives, paragraph 256: the grant equivalents of bilateral loans (11017)"
        " are the sum of codes 11019, 11020, 11021 and 11022.",
    ),
    (
        True,
        11040,
        (11041, 11042, 11044),
        "OECD Converged Directives, paragraph 262: the grant equivalents of private sector"
        " instruments (11040) are the sum of codes 11041, 11042 and 11044.",
    ),
)

# No definition says what multilateral creditors include, so RDB and MOTH have no row, nor do
# commercial banks and other creditors (PNGC).
_DEBT_GROUPS: tuple[tuple[str, str, tuple[str, ...], str], ...] = (
    (
        "idsCreditorType",
        "IDSCreditorTypeOFFT",
        ("IDSCreditorTypeBLAT", "IDSCreditorTypeMLAT"),
        "World Bank IDS 2025 methodology, page 7: official creditors include multilateral and"
        " bilateral lenders.",
    ),
    (
        "idsCreditorType",
        "IDSCreditorTypePRVT",
        ("IDSCreditorTypePBND", "IDSCreditorTypePCBK", "IDSCreditorTypePROP"),
        "World Bank IDS 2025 methodology, page 8: private creditors include commercial banks,"
        " bondholders, and other private creditors.",
    ),
    (
        "idsDebtorType",
        "IDSDebtorTypePS",
        ("IDSDebtorTypeCB", "IDSDebtorTypeGG", "IDSDebtorTypeOPS"),
        "World Bank IDS 2025 methodology, page 6 figure: public sector debtors are the general"
        " government, the central bank and other public sector bodies.",
    ),
)

# Lines whose definition puts them in another, though they may overlap. The DAC2a definitions speak
# of bilateral aid only, so other donors give a caution. Lines no definition puts in a sum, such as
# net debt relief (255) and the memo items, have no row.
NESTINGS: tuple[DeclaredNesting, ...] = (
    DeclaredNesting(
        property="dac2aAidType",
        part="DAC2aAidType207",
        total=DAC2A_TOTAL_ODA,
        source=(
            "OECD Converged Directives, paragraph 551: DAC2a free-standing technical co-operation"
            " is included in bilateral grants and gross loans."
        ),
        bilateral=True,
    ),
    DeclaredNesting(
        property="dac2aAidType",
        part="DAC2aAidType213",
        total=DAC2A_TOTAL_ODA,
        source=(
            "OECD Converged Directives, paragraph 552: DAC2a developmental food aid is included in"
            " bilateral grants and gross loans."
        ),
        bilateral=True,
    ),
    DeclaredNesting(
        property="dac2aAidType",
        part="DAC2aAidType216",
        total=DAC2A_TOTAL_ODA,
        source=(
            "OECD Converged Directives, paragraph 553: DAC2a humanitarian aid is included in"
            " bilateral grants and gross loans."
        ),
        bilateral=True,
    ),
    *(
        DeclaredNesting(
            property="dac1AidType",
            part=f"DAC1AidType{part}",
            total=f"DAC1AidType{total}",
            source=source,
            one_basis=True,
            summed=summed,
        )
        for summed, total, parts, source in _DAC1_LINES
        for part in parts
    ),
    *(
        DeclaredNesting(property=prop, part=part, total=total, source=source)
        for prop, total, parts, source in _DEBT_GROUPS
        for part in parts
    ),
)


# A measure with no row here is not known to be a flow, so a sum of its years gives a caution. Money
# at one date refuses it.
TIMINGS: tuple[DeclaredTiming, ...] = (
    DeclaredTiming("FinancialFlow", "nothing"),
    DeclaredTiming("FinancialObligation", "nothing", ("financialObligationType", "Commitment")),
    DeclaredTiming("EconomicProduction", "nothing"),
    DeclaredTiming("EconomicActivity", "nothing", measured="amount"),
    DeclaredTiming("Remittance", "nothing", measured="amount"),
    DeclaredTiming("BirthEvent", "nothing", measured="count"),
    DeclaredTiming("MortalityEvent", "nothing", measured="count"),
    DeclaredTiming("FinancialPosition", "money"),
    DeclaredTiming("Debt", "money", measured="amount"),
    DeclaredTiming("Person", "people", measured="count"),
)

_WORLD_BANK_AMOUNTS = frozenset({"CD", "CN", "KD", "KN"})
WORLD_BANK_RATES = frozenset({"EMPL", "FM", "PC", "PCAP", "PCD", "XD", "ZG", "ZS"})
"""Units marking a share, rate, index or per-person amount, whatever else the code has."""

# World Bank codes by what their topic and subject count: flows in a period, or debt and reserves at
# the end of one.
CODED_TIMINGS: tuple[CodedTiming, ...] = (
    CodedTiming(
        (
            *("BM", "BN", "BX", "DC", "NE", "NV", "NY"),
            *("DT_NFL", "DT_ODA", "DT_TDS", "GC_REV", "GC_TAX", "GC_XPN"),
            *("MS_MIL_XPND", "TM_VAL", "TX_VAL"),
        ),
        "nothing",
        _WORLD_BANK_AMOUNTS,
    ),
    CodedTiming(("DT_DOD", "FI_RES_TOTL", "FI_RES_XGLD", "GC_DOD"), "money", _WORLD_BANK_AMOUNTS),
    CodedTiming(("SL_TLF_TOTL", "SM_POP_REFG", "SP_POP_TOTL", "VC_IDP_TOCV"), "people"),
)

SCALES: tuple[DeclaredScale, ...] = (
    DeclaredScale(
        ("NY_GDP_MKTP",),
        _WORLD_BANK_AMOUNTS,
        ("EconomicActivity", "amount"),
        {"activitySource": "GrossDomesticProduction"},
    ),
    DeclaredScale(
        ("NY_GNP_MKTP",),
        _WORLD_BANK_AMOUNTS,
        ("EconomicActivity", "amount"),
        {"activitySource": "GrossNationalIncome"},
    ),
    DeclaredScale(("SP_POP_TOTL",), measure=("Person", "count")),
    DeclaredScale(("BX_GSR_GNFS", "BX_GSR_TOTL", "NE_EXP_GNFS"), _WORLD_BANK_AMOUNTS),
)
_DEBT_PARTS = frozenset(
    {
        "guaranteeStatus",
        "idsConcessionality",
        "idsCreditorType",
        "idsDebtorType",
        "includesIMFCredit",
        "maturityBand",
    }
)

# Arrears and undisbursed amounts are other position types and in neither total.
WHOLES: tuple[DeclaredWhole, ...] = (
    DeclaredWhole(
        dataset=IDS,
        stated={"financialPositionType": "AmountOutstanding"},
        parts=_DEBT_PARTS,
        source=(
            "World Bank IDS, DT.DOD.DECT.CD definition: total external debt is the sum of public,"
            " publicly guaranteed, and private nonguaranteed long-term debt, use of IMF credit, and"
            " short-term debt."
        ),
    ),
    DeclaredWhole(
        dataset=IDS,
        stated={"financialFlowType": "ServicingPayment"},
        parts=_DEBT_PARTS,
        source=(
            "World Bank IDS, DT.TDS.DECT.CD definition: total debt service is the sum of principal"
            " repayments and interest paid on long-term debt, interest paid on short-term debt, and"
            " repayments to the IMF."
        ),
    ),
)


# PNGC and MOTH, two World Bank codes for other creditors, have no row beside their siblings, since
# they may include banks, suppliers or regional banks.
SEPARATES: tuple[DeclaredSeparate, ...] = (
    DeclaredSeparate(
        property="idsCreditorType",
        values=("IDSCreditorTypeOFFT", "IDSCreditorTypePRVT"),
        source=(
            "World Bank IDS 2025 methodology, pages 7 and 8: official creditors are multilateral"
            " and bilateral lenders, and private creditors are bondholders, commercial banks and"
            " others."
        ),
    ),
    DeclaredSeparate(
        property="idsCreditorType",
        values=("IDSCreditorTypeBLAT", "IDSCreditorTypeMLAT"),
        source=(
            "World Bank IDS 2025 methodology, page 7: official creditors are multilateral and"
            " bilateral lenders."
        ),
    ),
    DeclaredSeparate(
        property="idsCreditorType",
        values=("IDSCreditorTypePBND", "IDSCreditorTypePCBK", "IDSCreditorTypePROP"),
        source=(
            "World Bank IDS 2025 methodology, page 8: private creditors are commercial banks,"
            " bondholders and other private creditors."
        ),
    ),
    DeclaredSeparate(
        property="idsCreditorType",
        values=("IDSCreditorTypePBND", "IDSCreditorTypePNGC"),
        source=(
            "World Bank IDS 2025 methodology, page 6 figure: private nonguaranteed debt is owed to"
            " bondholders or to commercial banks and other creditors."
        ),
    ),
    DeclaredSeparate(
        property="idsDebtorType",
        values=("IDSDebtorTypePS", "IDSDebtorTypePrivateSector"),
        source=(
            "World Bank IDS 2025 methodology, page 38: a debtor of external debt is a public debtor"
            " or a private debtor."
        ),
    ),
    DeclaredSeparate(
        property="idsDebtorType",
        values=("IDSDebtorTypeCB", "IDSDebtorTypeGG", "IDSDebtorTypeOPS"),
        source=(
            "World Bank IDS 2025 methodology, page 6 figure: public sector debtors are the general"
            " government, the central bank and other public sector bodies."
        ),
    ),
    DeclaredSeparate(
        property="guaranteeStatus",
        values=("PublicOrPubliclyGuaranteed", "NotPubliclyGuaranteed"),
        source=(
            "World Bank IDS 2025 methodology, page 38: private nonguaranteed debt has no public"
            " sector guarantee by the debtor country."
        ),
    ),
    DeclaredSeparate(
        property="guaranteeStatus",
        values=("PubliclyGuaranteedClaim", "NotPubliclyGuaranteed"),
        source=(
            "World Bank IDS 2025 methodology, page 38: publicly guaranteed debt is a private"
            " debtor's obligation that a public entity guarantees."
        ),
    ),
    DeclaredSeparate(
        property="idsConcessionality",
        values=("IDSConcessional", "IDSNonConcessional"),
        source=(
            "World Bank IDS 2025 methodology, page 34: concessional debt is official lending with"
            " an original grant element of 35 percent or more, or classed as concessional by the"
            " World Bank."
        ),
    ),
)


FLOW_FORMS: tuple[DeclaredForms, ...] = (
    DeclaredForms(
        property="nettingBasis",
        forms=(
            PartitionPart("Gross", "gross disbursements"),
            PartitionPart("Net", "net disbursements"),
        ),
        source=(
            "OECD Converged Directives, paragraph 163: net flows are gross disbursements less"
            " amounts received."
        ),
    ),
)


# The graph has no node for these: the mint composes each from its components' frames. The CRS
# absence is left unfilled, so a CRS composite equals bilateral plus imputed on every year. DAC2a
# publishes imputed multilateral ODA (106) as gross disbursements alone, so that component reads the
# gross line whatever basis is asked. DAC2a reads a missing row as unknown, so it writes no zero
# rows. The OECD headline splices DAC1 net flows to 2017 and grant equivalents from 2018, when the
# OECD made them its headline.
COMPOSITES: tuple[CompositeDeclaration, ...] = (
    CompositeDeclaration(
        provenance=CRS_INCLUSIVE,
        label="bilateral plus imputed multilateral (OECD CRS and ONE Imputed Multilateral Sectors)",
        measure_noun="including imputed multilateral spending",
        kind="stacked",
        components=(
            ComponentRecipe(role="bilateral", dataset=CRS),
            ComponentRecipe(
                role="imputed",
                dataset=_IMPUTED_MULTILATERAL_SECTORS,
                provenance=_IMPUTED_MULTILATERAL_SECTORS,
                measured_property="attributedAmount",
                bind={"dac2aAidType": DAC2A_IMPUTED_MULTILATERAL_ODA},
                drop_unbound=frozenset({"crsCooperationModality", "crsTypeOfFinance"}),
                zero_absent=True,
            ),
        ),
    ),
    CompositeDeclaration(
        provenance=DAC2A_INCLUSIVE,
        label=(
            "bilateral plus imputed multilateral (OECD DAC2a ODA plus imputed multilateral ODA,"
            " added as published)"
        ),
        measure_noun="including imputed multilateral ODA",
        kind="stacked",
        components=(
            ComponentRecipe(
                role="bilateral",
                dataset=DAC2A,
                bind={"dac2aAidType": DAC2A_TOTAL_ODA},
                destinations="bilateral",
            ),
            ComponentRecipe(
                role="imputed",
                dataset=DAC2A,
                provenance=DAC2A,
                basis=("attributedAmount", "Gross"),
                bind={"dac2aAidType": DAC2A_IMPUTED_MULTILATERAL_ODA},
                destinations="bilateral",
            ),
        ),
    ),
    CompositeDeclaration(
        provenance=DAC2A_BILATERAL,
        label="OECD DAC2a",
        measure_noun="(bilateral flows)",
        kind="stacked",
        components=(
            ComponentRecipe(
                role="bilateral",
                dataset=DAC2A,
                bind={"dac2aAidType": DAC2A_TOTAL_ODA},
                destinations="bilateral",
            ),
        ),
    ),
    CompositeDeclaration(
        provenance="provenance/ONEOECDHeadlineODA",
        label="OECD headline ODA (net flows to 2017, grant equivalents from 2018)",
        measure_noun="OECD headline ODA",
        kind="spliced",
        components=(
            ComponentRecipe(
                role="headline_net",
                dataset=DAC1,
                periods=YearPeriod(first=None, last=2017),
                basis=("amount", "Net"),
            ),
            ComponentRecipe(
                role="headline_ge",
                dataset=DAC1,
                periods=YearPeriod(first=2018, last=None),
                basis=("grantEquivalent", None),
            ),
        ),
    ),
)


# Every type a party of a declared or listed dataset has is named here, or the export refuses the
# party. A type mapped to `None` gives no kind, and a second type supplies one.
PARTY_TYPE_KINDS: Mapping[str, PartyKind | None] = {
    "Country": "party",
    "Organization": "party",
    "DACGroup": "total",
    "Grouping": "total",
    "UNCountryDevelopmentGroup": "total",
    "WorldBankIncomeGroup": "total",
    "WorldBankLendingGroup": "total",
    "WorldBankRegion": "total",
    "DACRecipientUnallocatedByCountry": "residual",
    "DACUnspecifiedParty": "residual",
    "IATIUnresolvedParty": "residual",
    "IDSUnidentifiedCreditor": "residual",
    "AdministrativeArea": None,
    "AdministrativeArea1": None,
    "AdministrativeArea2": None,
    "City": None,
    "LendingEntityEnum": None,
    "Place": None,
    "ProvisionalNode": None,
    "SpecialAdministrativeRegion": None,
}


@dataclass(frozen=True)
class KindOverride:
    """A kind one party takes in place of its graph types' kind, and why.

    `datasets` limits the override to those provenances (`None` for all). The export refuses a
    scoped override whose party a dataset outside `reviewed` publishes, so a new one is reviewed
    first. `party_class` applies only with `datasets=None`, to a `total` whose members share it.
    """

    kind: PartyKind
    reason: str
    datasets: frozenset[str] | None = None
    reviewed: frozenset[str] = frozenset()
    party_class: PartyClass | None = None


# Groups that DAC2a and DAC2b publish beside their members, so a sum across providers would count
# them twice. A row stands only when the group equals the sum of its members in every reported year.
# The IMF reports alone in 1977 to 1981, so it has no row. Each IMF trust fund equals the IMF where
# DAC2a or DAC2b report it, so it is a `total` only in the dataset that publishes both. The CRS
# never publishes the IMF, so there the funds stay parties.
PARTY_KIND_OVERRIDES: Mapping[str, KindOverride] = {
    "AfricanDevelopmentBankGroup": KindOverride(
        "total", "AfricanDevelopmentBank plus AfricanDevelopmentFund"
    ),
    "IMFConcessionalTrustFunds": KindOverride(
        "total",
        "InternationalMonetaryFund in DAC2A: equal to the dollar in gross ODA in every year the "
        "trust funds report (Kenya 1988 to 2024, 19 years, 756.1m in 2020; Bangladesh 1987 to "
        "2024, 18 years); a party in the CRS, which never publishes the IMF",
        datasets=frozenset({DAC2A}),
        reviewed=frozenset({CRS, DAC2A}),
    ),
    "IMFResilienceAndSustainabilityTrust": KindOverride(
        "total",
        "InternationalMonetaryFund in DAC2B: equal to the dollar in gross disbursements in the "
        "one year it reports (Kenya 2024: 180.2m); a party in the CRS and the climate finance "
        "tables, which never publish the IMF",
        datasets=frozenset({_DAC2B}),
        reviewed=frozenset({CRS, _DAC2B, _ONE_CLIMATE_FINANCE, _OECD_CRDF}),
    ),
    "InterAmericanDevelopmentBankGroup": KindOverride(
        "total", "InterAmericanDevelopmentBank plus IDBInvest"
    ),
    "PostcodeLotteryGroup": KindOverride(
        "total",
        "the Dutch, German, Norwegian, People's and Swedish postcode lotteries",
        party_class="private",
    ),
    "WorldBankGroup": KindOverride(
        "total",
        "InternationalDevelopmentAssociation, InternationalBankForReconstructionAndDevelopment "
        "and InternationalFinanceCorporation",
    ),
}


@dataclass(frozen=True)
class TotalGroup:
    """The group a total covers, as Search names it.

    With `sums_members` the total equals the group's members plus `residuals` (sorted), otherwise it
    is the published figure, which can differ, with no residuals. With `declares_providers` each
    member is read as a provider when named without a direction.
    """

    group: str
    residuals: tuple[str, ...] = ()
    sums_members: bool = True
    declares_providers: bool = False


def _unallocated(*regions: str) -> tuple[str, ...]:
    return tuple(sorted(f"DAC{region}Unallocated" for region in regions))


# The graph links no total to its group, so this table is reviewed by hand. A summing row stands
# only when the total equals its members plus residuals in every year from 2000 to 2023. A region
# keyed to a graph place stays there, since a total has one group. Only DAC countries, total,
# declares providers: the non-DAC group has major recipients such as Iraq, whose question without a
# direction is about aid received.
TOTAL_GROUPS: Mapping[str, TotalGroup] = {
    "DACAfrica": TotalGroup(
        "africa",
        _unallocated(
            "Africa",
            "EasternAfrica",
            "MiddleAfrica",
            "NorthOfSahara",
            "SouthOfSahara",
            "SouthernAfrica",
            "WesternAfrica",
        ),
    ),
    "DACAmerica": TotalGroup(
        "undata-geo/G00134000",
        _unallocated(
            "America", "Caribbean", "CaribbeanAndCentralAmerica", "CentralAmerica", "SouthAmerica"
        ),
    ),
    "DACAsia": TotalGroup(
        "groups/OECD.DAC.Region.Asia",
        tuple(
            sorted(
                (
                    *_unallocated(
                        "Asia",
                        "CentralAsia",
                        "FarEastAsia",
                        "MiddleEast",
                        "SouthAndCentralAsia",
                        "SouthAsia",
                    ),
                    "DACMekongDeltaProject",
                )
            )
        ),
    ),
    "DACCaribbean": TotalGroup("Caribbean", _unallocated("Caribbean")),
    "DACCaribbeanAndCentralAmerica": TotalGroup(
        "groups/OECD.DAC.Region.CaribbeanAndCentralAmerica",
        _unallocated("Caribbean", "CaribbeanAndCentralAmerica", "CentralAmerica"),
    ),
    "DACCentralAmerica": TotalGroup("CentralAmerica", _unallocated("CentralAmerica")),
    "DACCountriesTotal": TotalGroup("groups/OECD.DAC", sums_members=False, declares_providers=True),
    "DACEasternAfrica": TotalGroup(
        "groups/OECD.DAC.Region.EasternAfrica", _unallocated("EasternAfrica")
    ),
    "DACEurope": TotalGroup(
        "groups/OECD.DAC.Region.Europe", _unallocated("Europe", "ExYugoslavia")
    ),
    "DACFarEastAsia": TotalGroup(
        "groups/OECD.DAC.Region.FarEastAsia",
        tuple(sorted((*_unallocated("FarEastAsia"), "DACMekongDeltaProject"))),
    ),
    "DACMelanesia": TotalGroup("Melanesia", _unallocated("Melanesia")),
    "DACMicronesia": TotalGroup("Micronesia", _unallocated("Micronesia")),
    "DACMiddleAfrica": TotalGroup(
        "groups/OECD.DAC.Region.MiddleAfrica", _unallocated("MiddleAfrica")
    ),
    "DACMiddleEast": TotalGroup("groups/OECD.DAC.Region.MiddleEast", _unallocated("MiddleEast")),
    "DACNonDACCountries": TotalGroup("groups/OECD.NonDAC"),
    "DACNorthOfSahara": TotalGroup(
        "groups/OECD.DAC.Region.NorthOfSahara", _unallocated("NorthOfSahara")
    ),
    "DACOceania": TotalGroup(
        "oceania", _unallocated("Melanesia", "Micronesia", "Oceania", "Polynesia")
    ),
    "DACPolynesia": TotalGroup("Polynesia", _unallocated("Polynesia")),
    "DACSouthAmerica": TotalGroup(
        "groups/OECD.DAC.Region.SouthAmerica", _unallocated("SouthAmerica")
    ),
    "DACSouthAndCentralAsia": TotalGroup(
        "groups/OECD.DAC.Region.SouthAndCentralAsia",
        _unallocated("CentralAsia", "SouthAndCentralAsia", "SouthAsia"),
    ),
    "DACSouthOfSahara": TotalGroup(
        "groups/OECD.DAC.Region.SouthOfSahara",
        _unallocated(
            "EasternAfrica", "MiddleAfrica", "SouthOfSahara", "SouthernAfrica", "WesternAfrica"
        ),
    ),
    "DACSouthernAfrica": TotalGroup("SouthernAfrica", _unallocated("SouthernAfrica")),
    "DACWesternAfrica": TotalGroup(
        "groups/OECD.DAC.Region.WesternAfrica", _unallocated("WesternAfrica")
    ),
    "GroupOfSeven": TotalGroup("GroupOfSeven"),
    "UNLandlockedDevelopingCountries": TotalGroup("groups/UN.LLDC"),
    "UNLeastDevelopedCountries": TotalGroup("groups/UN.LDC", sums_members=False),
    "WorldBankHighIncome": TotalGroup("groups/WB.IncomeGroup.High"),
    "WorldBankLowIncome": TotalGroup("groups/WB.IncomeGroup.Low"),
}

# Parties a total counts that neither its group nor its residuals list, such as Romania in DAC
# countries, total. A check for counting a party twice reads these. Search does not.
PARTIES_COUNTED_IN_TOTALS: Mapping[str, tuple[str, ...]] = {
    "DACAfrica": ("EastAfricanCommunity",),
    "DACAsia": ("IndusBasinDevelopmentFund",),
    "DACCountriesTotal": ("country/ROU",),
    "DACEasternAfrica": ("EastAfricanCommunity",),
    "DACSouthAndCentralAsia": ("IndusBasinDevelopmentFund",),
    "DACSouthOfSahara": ("EastAfricanCommunity",),
    "UNLeastDevelopedCountries": ("country/LAO",),
}

# Private providers by `dacCode`, from the OECD DAC codelist: the graph types them `Organization`
# like any multilateral, so this is the only record of the grouping. Listed parties take class
# `private` and keep the kind `party`. The export aborts if a published provider coded 1601 to 1699
# is unlisted. The Private Infrastructure Development Group (1014) is a multilateral and stays
# `official`.
PRIVATE_PROVIDERS: Mapping[int, str] = {
    1601: "GatesFoundation",  # Gates Foundation
    1602: "DutchPostcodeLottery",  # Dutch Postcode Lottery
    1603: "SwedishPostcodeLottery",  # Swedish Postcode Lottery
    1604: "PeoplesPostcodeLottery",  # People's Postcode Lottery
    1605: "MetLifeFoundation",  # MetLife Foundation
    1606: "MastercardFoundation",  # Mastercard Foundation
    1608: "IKEAFoundation",  # IKEA Foundation
    1609: "VanLeerFoundation",  # Van Leer Foundation
    1610: "MAVAFoundation",  # MAVA Foundation
    1611: "OakFoundation",  # Oak Foundation
    1612: "HAndMFoundation",  # H&M Foundation
    1613: "LaudesFoundation",  # Laudes Foundation
    1614: "ComicRelief",  # Charity Projects Ltd (Comic Relief)
    1615: "ChildrensInvestmentFundFoundation",  # Children's Investment Fund Foundation
    1616: "GatsbyFoundation",  # Gatsby Charitable Foundation
    1617: "ConradNHiltonFoundation",  # Conrad N. Hilton Foundation
    1618: "DavidAndLucilePackardFoundation",  # David and Lucile Packard Foundation
    1619: "JohnDAndCatherineTMacArthurFoundation",  # John D. and Catherine T. MacArthur Foundation
    1620: "AndrewCarnegieFoundation",  # Carnegie Corporation of New York
    1621: "MichaelAndSusanDellFoundation",  # Michael & Susan Dell Foundation
    1622: "OmidyarNetwork",  # Omidyar Network Fund, Inc.
    1623: "RockefellerFoundation",  # Rockefeller Foundation
    1624: "WilliamAndFloraHewlettFoundation",  # William and Flora Hewlett Foundation
    1625: "ArcusFoundation",  # Arcus Foundation
    1626: "GordonAndBettyMooreFoundation",  # Gordon and Betty Moore Foundation
    1627: "FordFoundation",  # Ford Foundation
    1628: "WellcomeTrust",  # Wellcome Trust
    1629: "UBSOptimusFoundation",  # UBS Optimus Foundation
    1630: "WorldDiabetesFoundation",  # World Diabetes Foundation
    1631: "McKnightFoundation",  # McKnight Foundation
    1632: "CitiFoundation",  # Citi Foundation
    1633: "LEGOFoundation",  # LEGO Foundation
    1634: "NorwegianPostcodeLottery",  # Norwegian Postcode Lottery
    1636: "JacobsFoundation",  # Jacobs Foundation
    1637: "Arcadia",  # Arcadia
    1638: "MargaretACargillFoundation",  # Margaret A. Cargill Foundation
    1639: "LaCaixaFoundation",  # La Caixa Banking Foundation
    1640: "BloombergPhilanthropies",  # Bloomberg Family Foundation
    1641: "SusanThompsonBuffettFoundation",  # Susan T. Buffett Foundation
    1642: "HowardGBuffettFoundation",  # Howard G. Buffett Foundation
    1643: "OpenSocietyFoundations",  # Open Society Foundations
    1644: "FondationBotnar",  # Fondation Botnar
    1646: "BezosEarthFund",  # Bezos Earth Fund
    1647: "GermanPostcodeLottery",  # German Postcode Lottery
    1648: "LeonaMAndHarryBHelmsleyCharitableTrust",  # Leona M. and Harry B. Helmsley Charitable Trust
    1650: "GoodVenturesFoundation",  # Good Ventures Foundation
}


@dataclass(frozen=True)
class WholeWindow:
    """What a total covers in one dataset: every party of the classes in `covers`, from `first_year`
    (all years when `None`) to the last year the dataset publishes the total.
    """

    covers: tuple[PartyClass, ...]
    first_year: int | None = None


@dataclass(frozen=True)
class WholePopulationTotal:
    """A total with a whole population on `axis`: it covers every party of its window's classes, so
    it and their sum count the same population. A total of a named group only is a
    `ContainingTotal`. A dataset not in `datasets` reads it as an ordinary total.
    """

    axis: RoleAxis
    datasets: Mapping[str, WholeWindow]
    reason: str


# A dataset is named only where the total passes a composition check against the party sum. A year
# added after the checked range joins the window unchecked. DACAllRecipients is whole in DAC2a from
# 1984 only, as members exceed it before. DAC2b publishes regional totals with no country rows for
# most providers, so it is not named.
WHOLE_POPULATION_TOTALS: Mapping[str, WholePopulationTotal] = {
    "DACAllRecipients": WholePopulationTotal(
        axis="destination",
        datasets={DAC2A: WholeWindow(("official", "residual"), first_year=1984)},
        reason=(
            "DAC2A: official plus residual recipients equal the total from 1984 to 2024 for seven "
            "donors, apart from Japan 1988 (0.19%), Germany 2002 (0.22%) and France 2008 "
            "(0.04m), which are OECD revision noise; DAC2B fails in nearly every donor-year"
        ),
    ),
    "DACOfficialDonors": WholePopulationTotal(
        axis="origin",
        datasets={DAC2A: WholeWindow(("official",)), _DAC2B: WholeWindow(("official",))},
        reason=(
            "DACCountriesTotal plus DACNonDACCountries plus DACMultilaterals, to the dollar in "
            "every year, DAC2A and DAC2B, at four recipients"
        ),
    ),
    "DACPrivateDonors": WholePopulationTotal(
        axis="origin",
        datasets={DAC2A: WholeWindow(("private",))},
        reason=(
            "the sum of the PRIVATE_PROVIDERS rows, to the dollar in every year from 2009, "
            "DAC2A, at three recipients; DAC2B does not publish it"
        ),
    ),
}


@dataclass(frozen=True)
class ContainingTotal:
    """A published group total that Search binds on a flow side a question leaves open. It is no
    whole-population total: other parties on that side stay outside it.
    """

    total: str
    reason: str


# DAC members are served by the DAC countries total, since a sum over every provider would count
# multilateral outflows on top of the core contributions that fund them.
CONTAINING_TOTALS: Mapping[tuple[str, RoleAxis], ContainingTotal] = {
    (DAC1, "origin"): ContainingTotal(
        total="DACCountriesTotal",
        reason=(
            "DAC countries, total holds every DAC member's ODA, and no multilateral's outflows "
            "beside the core contributions the members' totals count"
        ),
    ),
}

# Datasets whose recipients are the DAC List of ODA Recipients alone, so a question naming the DAC's
# developing countries total reads the side as unnamed where that total has no row. UNFCCC, DAC1 and
# World Bank debt use other lists.
DAC_RECIPIENT_LIST_DATASETS: tuple[str, ...] = (
    CRS,
    _IMPUTED_MULTILATERAL_SECTORS,
    _OECD_CRDF,
    _ONE_CLIMATE_FINANCE,
)

# Members cover disjoint classes of party and are published together in one dataset. The first
# phrase labels the population, and an official-finance measure reads its official members alone.
WHOLE_TOTAL_SETS: tuple[WholeTotalSet, ...] = (
    WholeTotalSet(
        phrase="all donors including private",
        axis="origin",
        members=("DACOfficialDonors", "DACPrivateDonors"),
    ),
    WholeTotalSet(
        phrase="all donors",
        axis="origin",
        members=("DACOfficialDonors", "DACPrivateDonors"),
    ),
    WholeTotalSet(
        phrase="every donor",
        axis="origin",
        members=("DACOfficialDonors", "DACPrivateDonors"),
    ),
)


# Axis order controls partition election.
MEASURE_AXES: tuple[MeasureAxis, ...] = (
    MeasureAxis(
        axis="populationType",
        kind="shape",
        role="free",
        prefer=("FinancialFlow", "FinancialObligation"),
    ),
    MeasureAxis(
        axis="measuredProperty",
        kind="shape",
        role="basis",
        prefer=("amount", "grantEquivalent"),
    ),
    MeasureAxis(
        axis="measurementQualifier",
        kind="shape",
        role="free",
        prefer=("Nominal", "RealValue", "PurchasingPowerParity"),
    ),
    MeasureAxis(
        axis="financialFlowType",
        kind="constraint",
        role="free",
        prefer=("Disbursement",),
        label="flow type",
    ),
    MeasureAxis(
        axis="financialObligationType",
        kind="constraint",
        role="free",
        prefer=("Commitment",),
    ),
    MeasureAxis(
        axis="nettingBasis",
        kind="constraint",
        role="free",
        prefer=("Gross", "Net"),
        label="netting basis",
    ),
)
