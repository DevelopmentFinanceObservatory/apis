"""The authored declarations the code index export reads.

Code systems, datasets, party kinds and total groups, the private providers, the
whole-population totals, measure axes, labels and nouns, synonyms, concept groups, slot plain
names, shape slot defaults, broad readings, implied values, measure classes and variable
aliases. The export (`dfo_data_tools.indexes.code_index.exchange.export`) reads them beside the graph. Nothing here reads the
graph or imports a script, so a build that has no graph client can load them.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from dfo_data_tools.indexes.code_index.model.types import (
    BroadReading,
    ComponentRecipe,
    CompositeDeclaration,
    Concept,
    ConceptMember,
    ConceptRelation,
    DatasetDeclaration,
    DeclaredDefault,
    HouseDefaultCase,
    ImpliedValue,
    MeasureAxis,
    MeasureClassDeclaration,
    MeasurePartitionLabel,
    MemberCodes,
    NationalCurrency,
    NotedWord,
    PartlyStatedValue,
    PartyClass,
    PartyKind,
    PartyWord,
    Quantity,
    ShapeSlotDefault,
    StatedWord,
    StatTypeWordDeclaration,
    UnitPin,
    WholeTotalSet,
    YearPeriod,
)
from dfo_data_tools.platform.vocabulary.roles import RoleAxis


@dataclass(frozen=True)
class DeclaredParent:
    """A parent code DFO declares in a code system whose graph enum has none for `children`.

    The export writes it as a code row of the system with no `classificationCode`, named
    `name`, and gives each of `children` it as their parent, as a graph `specializationOf`
    arc would. `definition` is the sentence that says what the code means. While the graph
    has no node of `dcid`, the export writes this row. Once the graph enumerates a node of
    `dcid` whose children are exactly `children`, the graph's row is the parent, with the
    graph's name and definition, and the declaration may stay or go. A node of `dcid` with
    other children, or a graph parent of one of `children`, is refused
    (`dfo_data_tools.indexes.code_index.exchange.export.DECLARED_PARENT_IN_GRAPH`).

    `named_for` is the child whose measure the parent's name means, `None` when it means
    the sum alone. A part binding the parent states the children its data sums
    (`search.engine.departures` `codes_summed`), unless that data has `named_for` alone,
    whose numbers are what the name says. The engine reads `named_for` from this
    declaration, so the declaration stays once the graph has the parent.
    """

    dcid: str
    name: str
    children: tuple[str, ...]
    definition: str
    named_for: str | None = None


@dataclass(frozen=True)
class CodeSystemConfig:
    """One code system's graph enum and semantic declarations.

    `enum_dcid` is the enumeration the system's codes are `typeOf`. The declaration includes it
    as the system's graph id. `hierarchical` is derived from graph rows and checked against the expected value.

    `declared_by_every_statvar_of` lists the provenances of the datasets whose every `StatVar`
    declares this property. CRS statistical variables all declare `crsPurpose`, `crsTypeOfFinance`, and
    `crsTypeOfFlow`. Imputed multilateral statistical variables all declare `crsPurpose`, `crsTypeOfFlow`, and
    `dac2aAidType`, and none declares `crsTypeOfFinance`. IATI statistical variables all declare the four CRS
    systems and `iatiTransactionType`. DAC1 statistical variables all declare `dac1AidType`
    and no CRS code system, and DAC2a and DAC2b statistical variables all declare their table's aid type
    (`dac2aAidType`, `dac2bAidType`) and no CRS code system. `crsCooperationModality` is
    optional for older CRS statistical variables. A dataset is enumerated only through systems that list it,
    and the export checks every exported row against the listing.

    `plain_name` is the singular lowercase noun used after "any". `defaults` lists the
    system's declared defaults in the order they are tried, a `when_open` one last
    (`CodeSystemDeclaration.defaults`). A default code belongs to this
    system, scope codes belong to other systems, and `when_named` entries are lowercase and
    non-empty. Export validates these conditions before writing. `no_vocabulary_terms` lists
    the lowercase words naming a distinction of this axis no code expresses
    (`CodeSystemDeclaration.no_vocabulary_terms`). `house_case` is the kind of question an
    admitted code makes a part (`CodeSystemDeclaration.house_case`).
    `bound_code_names_measure` makes a code bound alone the answer's measure label, by its
    short name (`CodeSystemDeclaration.bound_code_names_measure`).

    `classification_codes` says whether the enum's values include a `classificationCode` arc,
    the publisher's code. The export refuses a value that breaks the declaration either way,
    so a system's rows all include a code (`CodeRow.code`) or none do. The climate policy
    objectives are DFO's values and no publisher codes them. `uncoded` lists the dcids of a
    system with `classification_codes=True` that the publisher left without a code. Such a row
    exports with `code` `None` and must have no `classificationCode`, and every other value of
    the system must include one. `declared_parents` lists the parent codes DFO declares where the
    graph has none (`DeclaredParent`). Each exports uncoded.

    `table_local` and `nested_within` reach the declaration when the index loads
    (`dfo_data_tools.indexes.code_index.exchange.loader.parse_index`, `CodeSystemDeclaration.table_local`,
    `CodeSystemDeclaration.nested_within`), so a deploy changes them without a new release. The
    export and the loader refuse a `nested_within` pair naming a code the system does not
    list.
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


CRS = "provenance/OECDCreditorReportingSystem"
_IMPUTED_MULTILATERAL_SECTORS = "provenance/ONEImputedMultilateralSectors"
DAC1 = "provenance/OECDDAC1"
DAC2A = "provenance/OECDDAC2A"
_DAC2B = "provenance/OECDDAC2B"
_IDS = "provenance/WorldBankInternationalDebtStatistics"
_WEO = "provenance/IMFWorldEconomicOutlook"
_ONE_CLIMATE_FINANCE = "provenance/ONEClimateFinance"
_OECD_CRDF = "provenance/OECDClimateRelatedDevelopmentFinance"
_UNFCCC_BTR = "provenance/UNFCCCBiennialTransparencyReports"
# The graph's IATI Dataset node. Its member provenances, one per publisher, are the provenances
# whose `isPartOf` names it (`dfo_data_tools.indexes.code_index.exchange.export.resolve_dataset_members`).
_IATI = "dataset/InternationalAidTransparencyInitiative"

# Codes only one dataset includes, which the scope conventions name through these constants.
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
# DFO's parent of IATI transaction types 3, 4, 7 and 8, the types whose statistical variables state
# `financialFlowType: Disbursement`, which the graph does not have yet (`DeclaredParent`). Its
# sum is the disbursement the CRS reports.
IATI_DISBURSEMENTS_ALL = "IATITransactionTypeDisbursements"

# The stacked composites of a provider's bilateral flows and its imputed share of multilateral
# spending (`COMPOSITES`): one over the CRS and ONE's imputed multilateral table, one over
# DAC2a's two lines.
CRS_INCLUSIVE = "provenance/ONEBilateralAndImputedMultilateral"
DAC2A_INCLUSIVE = "provenance/ONEDAC2aBilateralAndImputedMultilateral"

# DAC2a's total ODA read to its bilateral recipients alone (`COMPOSITES`).
DAC2A_BILATERAL = "provenance/ONEDAC2aBilateral"

# The DAC's published total of the multilateral organisations' outflows, a provider of DAC1,
# DAC2a and DAC2b.
DAC_MULTILATERALS = "DACMultilaterals"

# Datasets whose statistical variables declare no code system, so no code read reaches them. The export lists
# every `StatVar` an indicator of theirs measures into `listed_statvars` (`listed_dcids`), each with
# its indicator codes (`export_source_codes`).
LISTED_DATASETS: tuple[str, ...] = (_IDS, _WEO)

# The unit a publisher's indicator code names, where the code pins one. The graph has a `StatVar`'s
# codes as an unordered set and its units on facets, so it cannot say which code identifies which
# unit. `export_source_codes` checks each row against the graph. The WEO rows copy the `unit`
# column of dfo-pipelines `dbt/seeds/imf/weo/weo_indicator_mapping.csv`: `NGDPD` and `NGDPDPC`
# name `CurrencyUSD`, and `NGDP` and `NGDPPC` leave it empty, which the pipeline fills with each
# country's national currency (identity v1's national-currency binding on the place observed).
SOURCE_CODE_UNITS: Mapping[tuple[str, str], UnitPin] = {
    (_WEO, "NGDP"): NationalCurrency(role="observationAbout"),
    (_WEO, "NGDPD"): "CurrencyUSD",
    (_WEO, "NGDPPC"): NationalCurrency(role="observationAbout"),
    (_WEO, "NGDPDPC"): "CurrencyUSD",
}

# IATI statistical variables declare these codes for a transaction that states no purpose, flow, finance type
# or modality. The CRS has no such code, so none includes a `classificationCode`.
_CRS_NOT_REPORTED_PURPOSE = "CRSPurposeCodeNotReported"
_CRS_NOT_REPORTED_FLOW = "CRSTypeOfFlowNotReported"
_CRS_NOT_REPORTED_FINANCE = "CRSTypeOfFinanceNotReported"
_CRS_NOT_REPORTED_MODALITY = "CRSCooperationModalityNotReported"

# Exported declarations set CRS behaviour.
# `crsTypeOfFlow` is flat, with nine root codes.
CODE_SYSTEMS: tuple[CodeSystemConfig, ...] = (
    CodeSystemConfig(
        code_system="crsPurpose",
        enum_dcid="CRSPurposeCodeEnum",
        expected_hierarchical=True,
        disjoint_from_children=True,
        summable=True,
        absent_reading="not_declared",
        declared_by_every_statvar_of=(CRS, _IMPUTED_MULTILATERAL_SECTORS, _IATI),
        plain_name="sector",
        house_case="sector",
        # The CRS tags climate finance with its Rio markers, which the pipeline drops, and no
        # purpose code names it, so a question naming climate on a CRS shape refuses the
        # qualifier.
        no_vocabulary_terms=("climate",),
        uncoded=frozenset({_CRS_NOT_REPORTED_PURPOSE}),
    ),
    CodeSystemConfig(
        code_system="crsTypeOfFinance",
        enum_dcid="CRSTypeOfFinanceEnum",
        expected_hierarchical=True,
        disjoint_from_children=True,
        summable=True,
        absent_reading="not_declared",
        declared_by_every_statvar_of=(CRS, _IATI),
        plain_name="instrument",
        uncoded=frozenset({_CRS_NOT_REPORTED_FINANCE}),
    ),
    CodeSystemConfig(
        code_system="crsCooperationModality",
        enum_dcid="CRSCooperationModalityEnum",
        expected_hierarchical=True,
        disjoint_from_children=True,
        summable=True,
        absent_reading="not_declared",
        declared_by_every_statvar_of=(_IATI,),
        plain_name="modality",
        uncoded=frozenset({_CRS_NOT_REPORTED_MODALITY}),
    ),
    CodeSystemConfig(
        code_system="crsTypeOfFlow",
        enum_dcid="CRSTypeOfFlowEnum",
        expected_hierarchical=False,
        disjoint_from_children=True,
        summable=True,
        absent_reading="not_declared",
        declared_by_every_statvar_of=(CRS, _IMPUTED_MULTILATERAL_SECTORS, _IATI),
        plain_name="flow",
        # A grant bound under CRSTypeOfFinance100 defaults to ODA when no flow is named.
        # `when_named=("aid",)` also covers a variable phrase naming only "aid". The trigger
        # requires an open flow slot and no qualifier match or tie.
        defaults=(
            DeclaredDefault(
                code="CRSTypeOfFlow10",
                when_bound_under=("CRSTypeOfFinance100",),
                when_named=("aid",),
            ),
        ),
        # No CRS flow type separates non-concessional flows from concessional ones, so a
        # question naming them on a CRS shape refuses the qualifier.
        no_vocabulary_terms=("non-concessional",),
        uncoded=frozenset({_CRS_NOT_REPORTED_FLOW}),
    ),
    # Imputed multilateral and DAC2a statistical variables include `dac2aAidType`, and CRS statistical variables do not. DAC2a
    # aid types nest totals over their parts ("ODA grants" under "ODA"), and a net total includes
    # gross parts and the repayments netted off them, so siblings neither sum nor exclude the
    # parent. Every imputed row has the one root code its table's invariant names.
    CodeSystemConfig(
        code_system="dac2aAidType",
        enum_dcid="DAC2aAidTypeEnum",
        expected_hierarchical=True,
        disjoint_from_children=False,
        summable=False,
        absent_reading="not_declared",
        declared_by_every_statvar_of=(_IMPUTED_MULTILATERAL_SECTORS, DAC2A),
        plain_name="aid type",
        # A DAC2a question that names no aid type asks about total ODA. The imputed table's
        # slot has its invariant code alone, so the default binds nothing there.
        defaults=(
            DeclaredDefault(
                code=DAC2A_TOTAL_ODA,
                when_bound_under=(),
                when_open=True,
                note="The answer covers official development assistance of every aid type.",
            ),
        ),
        # Grants, loans, technical co-operation, developmental food aid, humanitarian aid
        # and debt relief are components of total ODA. The graph gives grants and loans
        # their parent arc and leaves the other four flat.
        nested_within=tuple(
            (f"DAC2aAidType{code}", DAC2A_TOTAL_ODA) for code in (201, 207, 213, 216, 218, 255)
        ),
    ),
    # DAC1 aid types nest totals over their parts ("bilateral ODA" under "ODA"), and memo items
    # repeat amounts already counted elsewhere, so siblings neither sum nor exclude the parent.
    CodeSystemConfig(
        code_system="dac1AidType",
        enum_dcid="DAC1AidTypeEnum",
        expected_hierarchical=True,
        disjoint_from_children=False,
        summable=False,
        absent_reading="not_declared",
        declared_by_every_statvar_of=(DAC1,),
        plain_name="aid type",
        # A DAC1 question that names no aid type asks about total ODA.
        defaults=(
            DeclaredDefault(
                code=DAC1_TOTAL_ODA,
                when_bound_under=(),
                when_open=True,
                note="The answer covers official development assistance of every aid type.",
            ),
        ),
    ),
    # DAC2b flow types nest totals over their parts (OOF under official non-concessional
    # flows), and a net total includes gross parts and the repayments netted off them, so siblings
    # neither sum nor exclude the parent.
    CodeSystemConfig(
        code_system="dac2bAidType",
        enum_dcid="DAC2bAidTypeEnum",
        expected_hierarchical=True,
        disjoint_from_children=False,
        summable=False,
        absent_reading="not_declared",
        declared_by_every_statvar_of=(_DAC2B,),
        plain_name="official flow type",
        # A DAC2b question that names no flow type asks about the net total, the root
        # that includes every code except interest received. The table publishes it net alone.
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
    # Every climate finance `StatVar` states its objective: the total
    # (`ClimateChangePolicyObjective`) or one of the parts under it, adaptation only,
    # mitigation only, cross-cutting and unspecified, which add up to it. A total has its
    # parts, so siblings neither exclude the parent nor sum in a rollup beside it. DFO mints
    # the objectives, so no publisher codes them.
    CodeSystemConfig(
        code_system="climatePolicyObjective",
        enum_dcid="ClimateChangePolicyObjectiveEnum",
        expected_hierarchical=True,
        disjoint_from_children=False,
        summable=False,
        absent_reading="not_declared",
        declared_by_every_statvar_of=(_ONE_CLIMATE_FINANCE, _OECD_CRDF, _UNFCCC_BTR),
        plain_name="climate objective",
        # A climate finance question that names no objective asks about the total.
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
    # Every IATI `StatVar` states the IATI transaction type its numbers record: an outgoing
    # commitment (2), a disbursement (3), an expenditure (4), a reimbursement (7), a purchase
    # of equity (8) or a credit guarantee (10). The types are distinct transactions, so a sum
    # across them does not add any amount twice. `IATI_DISBURSEMENTS_ALL` is the parent of types 3, 4, 7
    # and 8, the four that state `financialFlowType: Disbursement`, so a part binding it reads
    # their statistical variables and sums them, the disbursement the CRS reports.
    CodeSystemConfig(
        code_system="iatiTransactionType",
        enum_dcid="IATITransactionTypeEnum",
        expected_hierarchical=True,
        disjoint_from_children=True,
        summable=True,
        absent_reading="not_declared",
        declared_by_every_statvar_of=(_IATI,),
        plain_name="transaction type",
        # A transaction type is IATI's record of the step a flow took, and only IATI codes it.
        table_local=True,
        # The types share the CRS measure partitions, so the partition label would call
        # expenditure "gross disbursements". A bound type names the measure by its short name.
        bound_code_names_measure=True,
        # "disbursements" names the CRS measure, so it is no synonym of type 3, and a part
        # saying it binds the disbursements parent through this default, as does a part naming
        # no transaction type. Type 3 alone takes IATI's words ("transaction type 3").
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
        # The export writes this parent while the graph has no disbursements node. A graph
        # node of the same dcid over types 3, 4, 7 and 8 takes its place, and one over other
        # children is refused (`export.DECLARED_PARENT_IN_GRAPH`). IATI gives the sum no
        # code, so a graph node of it includes none (`uncoded`).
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
                # The IATI Standard calls type 3 alone a disbursement, so a sum with any
                # other type, such as a publisher filing expenditure alone, says so.
                named_for=IATI_DISBURSEMENT,
            ),
        ),
    ),
)


# One declaration per published table. CRS commitments and some disbursement purpose codes include
# explicit zero rows, so a missing row for those cells reads as zero, and the imputed sectors table
# reads the same way. DAC1, DAC2a and DAC2b read a missing row as unknown, the reading for a table
# with no zero-row evidence. A question answers from the imputed table only when it names the
# table, or names or ranks a breakdown such as a sector that no other table of its measure
# offers, so DAC2a's imputed multilateral line answers the rest (`phase_rank_bind._without_unasked_opt_in`).
# Of two tables that can serve one family, the lower rank serves it. DAC1, DAC2a and DAC2b
# share the CRS five-tuples under their codes (`dac1AidType`, `dac2aAidType`,
# `dac2bAidType`), and DAC2a's one `attributedAmount` row declares fewer properties than the
# imputed rows, so each forms a separate family (`CodeIndex.family_of`) and its rank orders it
# against no other table. Every imputed row is an ODA flow of the imputed multilateral aid type,
# declared as invariants the loader checks against every row. Each of the five is a table a
# provider reports, so each gives the provider's account of a flow. Every row of the CRS is a
# flow from one provider to one recipient, which the OECD calls bilateral whatever the provider
# is, because the CRS import leaves out the rows that record a core contribution to a multilateral
# organisation. So the CRS states "bilateral" of both measured properties it publishes
# (`DatasetDeclaration.stated_words`). A DAC2a or DAC2b `amount` row is bilateral only where
# its recipient is a country, since a flow to a multilateral organisation is a core
# contribution, so those tables state it where the destination is a country. DAC2a's
# `attributedAmount` row, imputed multilateral aid, and DAC1, whose aid types split bilateral
# from multilateral, state nothing. "Multilateral" names a party of DAC2a and DAC2b
# (`DatasetDeclaration.party_words`): their provider `DACMultilaterals` is the DAC's published
# total of the multilateral organisations' outflows, so a DAC2a or DAC2b `amount` row to a
# country is multilateral where its provider is that total. DAC1, whose aid type 2000 codes the
# word as providers' contributions, the CRS and the imputed table name no party. The three
# climate finance tables declare `climatePolicyObjective`, so they form separate families
# and their ranks order them against each other alone. ONE Data Climate Finance answers a
# climate question that names no table. The OECD's CRDF numbers are a second facet of ONE
# Data's commitment indicator, and the UNFCCC reports give each party's totals by its
# method, so each answers only a question that names it. ONE Data Climate Finance and the CRDF
# count every official provider's climate finance, other official flows as well as ODA, so
# "aid", "ODA" and "official development assistance" name their rows loosely. A part
# answering from either reads the word and says the figure is wider than aid alone
# (`DatasetDeclaration.noted_words`). A UNFCCC report totals what its party counts by its
# method, which can reach past official finance, so no single note applies and the words stay
# unread there. IATI is one graph Dataset whose member provenances are its publishers, each a
# provider giving its account of its transactions. Like the CRS it is a register of
# transactions, in which no published transaction is a reported zero, so a missing row reads
# as zero: UNFPA and UNRWA publish expenditure alone, and a sum over transaction types counts
# their absent disbursements as nothing. Its statistical variables share the CRS five-tuples but also
# declare `iatiTransactionType`, so they form separate families. It answers a question
# that names it, or names a transaction type no other table offers.
_AID_WORDS = ("aid", "oda", "official development assistance")


def _aid_notes(note: str) -> tuple[NotedWord, ...]:
    """`note` on each word a question uses for official aid (`_AID_WORDS`)."""
    return tuple(NotedWord(word=word, note=note) for word in _AID_WORDS)


_MULTILATERAL_PROVIDER = PartyWord(
    word="multilateral",
    measured_property="amount",
    axis="origin",
    party=DAC_MULTILATERALS,
    where={"destination": "country"},
)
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
        id=_IATI,
        label="IATI",
        description=(
            "Development and humanitarian finance that organisations publish transaction by"
            " transaction under the IATI Standard, by recipient, sector and transaction type."
        ),
        opt_in=True,
        absent_observation="zero",
        account="provider",
        rank=80,
        # Each member is an organisation reporting its transactions, so one flow can
        # appear as a provider's disbursement and again as the implementer's expenditure.
        members_report_overlapping_accounts=True,
        default_after_others=True,
    ),
)


# The quantities several datasets publish (`Quantity`). The CRS, DAC1, DAC2a and DAC2b are the
# OECD's reports of official flows, and IATI's publishers report the same flows transaction by
# transaction under the CRS codes, each publisher filing its account. DAC2a publishes
# official development assistance alone, and DAC2b official non-concessional flows alone.
QUANTITIES: tuple[Quantity, ...] = (
    Quantity(
        id="official_flows",
        stat_type="measuredValue",
        denominator=None,
        measured_properties=("amount", "grantEquivalent"),
        population_types=("FinancialFlow", "FinancialObligation"),
        datasets=(CRS, DAC1, DAC2A, _DAC2B, _IATI),
        caveats={_IATI: ("overlapping_reporters",)},
        scopes={DAC2A: "oda", _DAC2B: "official_non_concessional_flows"},
    ),
)


# The provenances declared as composites of other tables' indicators (`CompositeDeclaration`). The
# graph has no node for either: the mint composes each from its components' frames
# (`dfo_data_tools.indexes.code_index.model.composites`, `dfo_data_tools.materialise.run.composite`).
#
# A provider's spending including its imputed share of multilateral spending stacks the CRS's
# bilateral flows and the imputed multilateral sectors table on the same years. The imputed
# component binds its table, the one imputed multilateral aid type every imputed row has, and
# the measure the table publishes it under, and leaves out the modality and type-of-finance
# slots its rows do not declare. The imputed table reads a missing row as zero, so inside the
# years both tables cover a recipient the CRS serves and the imputed table does not gets an
# imputed zero row. The CRS's absence is left unfilled: the composite then equals bilateral plus
# imputed on every year it serves.
#
# DAC2a's total ODA (aid type 206) stacks on its imputed multilateral ODA (aid type 106)
# for the same providers and recipients. DAC2a publishes the imputed line as gross disbursements
# alone, an estimate that is neither gross nor net in substance, and the convention adds it to
# total ODA on either basis, so the imputed component reads the gross line whatever basis the
# composite asks for. Both components read DAC2a, so each binds its aid type, and a row's
# aid type names the one component it belongs to (`dfo_data_tools.indexes.code_index.model.composites.component_of`).
# DAC2a reads a missing row as unknown, so the imputed component writes no zero rows.
# A groupby sum then serves, for a cell with one of the two lines, that line
# (`dfo_data_tools.indexes.code_index.model.composites.components_sum`).
#
# The OECD headline ODA splices DAC1's net flows to 2017 and its grant equivalents from 2018,
# the year the OECD made grant equivalents its headline measure.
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


# The kind each graph type gives a party of a declared dataset (`dfo_data_tools.indexes.code_index.model.types.party_kind`).
# Every type a provider or recipient of a declared or listed dataset includes is named here. The export refuses
# a party with a type this table does not name, or whose types give it no single kind. A type
# mapped to `None` has no kind; a second type supplies one: `Place` beside
# `Country` (India), `ProvisionalNode` beside `Organization` (IDA), `LendingEntityEnum` beside
# `Organization` (EUROFIMA), the administrative types beside `Country` (Hong Kong, Mayotte). IDS
# publishes World Bank regions ("Sub-Saharan Africa, excluding high income") and lending groups
# ("IDA total") as debtors beside the countries they group, and its unidentified creditors
# ("bondholders", "multiple lenders") as creditors that have no other creditor's numbers. IATI
# gives each publisher its unresolved party (`IATIUnresolvedParty/fcdo`) for the provider
# organisations it names that resolve to no node.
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
    """The kind one party takes in place of its graph types' kind, and why.

    `datasets` lists the provenances where the override applies, each publishing the party; in every
    other dataset the party keeps its types' kind (`PartyRow.dataset_kinds`). With `datasets=None`, it applies in
    every dataset. `reviewed` are the provenances publishing the party whose numbers the override
    was checked against, `datasets` among them; the export refuses a scoped override whose party
    another dataset publishes, so a dataset that starts publishing it is reviewed first.

    `party_class` is the class of a `total` with no whole marker whose members all have one
    class, `None` where they do not. It applies only with `datasets=None`, where the party is a
    total in every dataset: the Postcode Lottery Group is `private`, as each of its
    lotteries is (`PRIVATE_PROVIDERS`), so an official-finance measure leaves it out
    (`dfo_data_tools.indexes.code_index.views.donor_classes.official_exclusions`)."""

    kind: PartyKind
    reason: str
    datasets: frozenset[str] | None = None
    reviewed: frozenset[str] = frozenset()
    party_class: PartyClass | None = None


# The parties whose kind differs from what their graph types give. An organisation is typed
# `Organization` and so reads as a `party`, yet DAC2A and DAC2B publish a group of organisations
# beside its members, so a sum across providers counts the members twice. A row stands when, in every
# year the group reports (1960 to 2024), its gross and net disbursements equal the sum of its
# members' within one dollar per member: DAC2A's ODA (aid type 206) and DAC2B's total (aid type
# 972), at DACAllRecipients and, wherever the group reports there, at Bangladesh, Ethiopia, India
# and Kenya. A search over every subset of the other providers' gross disbursements at
# DACAllRecipients, for each of the 122 organisation providers of the two datasets, finds a sum for
# these four and for the IMF only.
#
# An override applies in the datasets it names, and a party keeps its types' kind in the others.
# The IMF reports alone in 1977 to 1981 (Kenya 1977: 6.0m. Bangladesh 1977: 15.6m in DAC2A gross
# ODA), so it is no sum of its trust funds and has no row. Each IMF trust fund equals the IMF in
# every year and indicator it reports in DAC2A and DAC2B, so each is a `total` the IMF's
# row already includes. The CRS publishes both trust funds and never the IMF, so there each stays a
# `party` and a sum of CRS providers keeps the IMF's numbers. DAC2A publishes the Concessional Trust
# Funds and not the Resilience and Sustainability Trust, and DAC2B the reverse, so each override
# names the one dataset that publishes it beside the IMF.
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
    """The group a total covers, as Search names it, and how it is represented.

    With `sums_members` true the total equals the sum of the group's members plus
    `residuals`, the residuals it counts beside them, sorted. With `sums_members` false the
    total is the figure the source publishes for the group, which can differ from that sum,
    and it counts no residuals. With `declares_providers` true a dataset publishing the total
    declares each member of the group a provider, so search reads a member named without a
    direction as the provider on that dataset (`search.engine.region.undirected`)."""

    group: str
    residuals: tuple[str, ...] = ()
    sums_members: bool = True
    declares_providers: bool = False


def _unallocated(*regions: str) -> tuple[str, ...]:
    """The DAC residuals "<region>, unallocated by country" of `regions`, sorted."""
    return tuple(sorted(f"DAC{region}Unallocated" for region in regions))


# The group each total covers, as search names the group: a graph place, or a resolver group's
# dcid (`dfo_data_tools.indexes.entity_resolution.pack.regions.identity_to_dcid`). The graph links no total to its group, so
# this table is reviewed by hand. A row has its group in one of two ways. A summing row
# (`sums_members` true) stands when, in every year from 2000 to 2023, the total equals the sum of
# the group's members plus the residuals the row counts beside them: France's DAC2A ODA
# disbursements for the recipient totals, DAC1 ODA by provider for the provider ones. A published row
# (`sums_members` false) names the figure the source publishes for a group whose members' sum
# differs from it, and counts no residuals: DAC countries, total, which DAC1, DAC2A and DAC2B
# publish as a provider, differs from the sum over the DAC's members where members report late.
# A continent's residuals include those of its subregions ("South of Sahara, unallocated by
# country" within Africa). The DAC regions whose members differ from the graph's places (Asia,
# Europe, North and South of Sahara, among others) include resolvekit's DAC region groups, which
# list the DAC's members. A region already keyed to a graph place stays there, since a total
# has one group. The East African Community and the Indus Basin count inside DAC's Eastern
# Africa and South and Central Asia, but they are parties, not residuals, and their amounts stop
# before 1994, so no row counts them. Totals that have no group: DAC's lower and upper middle
# income and small island states totals differ from the sums over the resolver's members, and
# Northern America has no amounts after 1996. DAC countries, total, alone declares providers
# (`TotalGroup.declares_providers`). The non-DAC providers' total and the G7's declare none, so
# those providers fall to the coverage rule: the non-DAC group has major recipients such as
# Iraq and Timor-Leste, whose question named without a direction is about the aid they receive.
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
    "UNLeastDevelopedCountries": TotalGroup("groups/UN.LDC"),
    "WorldBankHighIncome": TotalGroup("groups/WB.IncomeGroup.High"),
    "WorldBankLowIncome": TotalGroup("groups/WB.IncomeGroup.Low"),
}

# Private providers of development finance by `dacCode` and party. The OECD DAC codelist
# (`dfo-pipelines/dbt/seeds/oecd/dac_codelists/dac_donor_code_codelist.csv`) types 48 providers
# `Private donor`, codes 1601 to 1650, and the graph types them `Organization` like any
# multilateral, so the table is the only record of the grouping until the ontology types them. A
# listed party takes the class `private` (`PartyRow.party_class`). Every other party is `official`.
# A listed party keeps the kind `party` its types give. 46 of the 48 codes name a
# party a declared dataset publishes. Code 1645 (CHANEL Foundation) has no graph node, and 1649
# (`NovoNordiskFoundation`) has one that no dataset publishes;
# `dfo_data_tools.indexes.code_index.exchange.export._check_private_providers` aborts the export when either, or any other code
# from 1601 to 1699, reaches a published provider unlisted.
# Code 1014 (Private Infrastructure Development Group) is a multilateral on the same list and stays
# `official`; the Postcode Lottery Group (20035) stays a `total` override of the class `private`,
# as its five national lotteries are.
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
    """What a total covers in one dataset: every party of the classes in `covers` on its axis, from
    `first_year` through the last year the dataset publishes the total, or in every year it
    publishes it when `first_year` is `None` (`dfo_data_tools.indexes.code_index.model.types.WholeMarker`). The export reads
    the last year from the release's indicator coverage (`dfo_data_tools.release.parts.dfo`), so the window grows
    as the dataset adds years."""

    covers: tuple[PartyClass, ...]
    first_year: int | None = None


@dataclass(frozen=True)
class WholePopulationTotal:
    """A total that has a whole population on `axis`, with the datasets where it does: in
    each it covers every party of the classes its window names (`WholeWindow.covers`), so it
    and the sum of those parties count the same population. A total that has a named group
    and not a whole class is a containing total (`ContainingTotal`).

    `datasets` maps a provenance to which parties the total covers there. A dataset that publishes the total
    and is not named reads it as an ordinary total. `reason` states the composition check and the
    numbers it found."""

    axis: RoleAxis
    datasets: Mapping[str, WholeWindow]
    reason: str


# The totals that have a whole population on their axis, per dataset: in a named dataset the total
# covers every party of the classes given on its axis, so a sum of those parties and the total count
# the same population. The published figure can still differ from the sum of the listed members,
# by late reporters for example, as the DACOfficialDonors paragraph below records. The index
# loader checks that no two markers cover a class in common on one dataset and axis, and the frame
# cells mark a total whole (in the window's years, in the named dataset). A dataset is named when the total's composition check passes
# there, from the first year given through the last year the dataset publishes the total, or in
# every year it publishes it when no first year is given. The checks read the dev graph on
# coverage build 20261013T115221Z-ab2a6880. A party sum is the sum of the official party providers'
# rows, and a component with no row in a year counts zero.
#
# DACOfficialDonors equals DACCountriesTotal + DACNonDACCountries + DACMultilaterals to the dollar
# in every year it is published, 1960 to 2024, at Bangladesh, Ethiopia, India and Kenya, in DAC2A
# (aid type 206) and DAC2B (aid type 972). The sum of the official party providers differs from the total by
# what late reporters leave out (Ethiopia 2021: 4,267.6m against 4,250.8m). The total has no row
# at DACAllRecipients in either dataset.
#
# DACPrivateDonors is published in DAC2A only, from 2009 (DAC2B has no row at Bangladesh, Ethiopia,
# India or Kenya, 1960 to 2024). It equals the sum of the PRIVATE_PROVIDERS rows to the dollar in
# every year at Ethiopia, Kenya and India (Ethiopia 2021: 310.8m).
#
# DACAllRecipients is published in DAC2A and DAC2B but is a whole total in DAC2A alone. The sum of its official
# and residual recipients equals the total from 1984 to 2024 for France, the United States,
# Germany, Japan, the United Kingdom, IDA and the EU institutions, except in Japan 1988 (members
# 19.5m above the total, 0.19%), Germany 2002 (14.8m, 0.22%) and France 2008 (0.04m), which are
# OECD revision noise. Before 1984 the members exceed it by 0.02% to 0.83% (France 1976 to 1983,
# Japan and the United Kingdom 1976 to 1982), the Part II and MADCT recipients outside the
# developing-country population, so the window starts in 1984. The export ends the window in the
# last year DAC2A publishes the total, so a year after 2024 joins it without a composition check:
# the check covers 1984 to 2024 alone. In DAC2B the check fails in nearly every year for every
# DAC provider checked, because DAC2B publishes regional totals with no country rows for most providers
# (France 2020: 965.1m at DACAllRecipients against 77.9m of residual rows and no country row.
# Japan 2020: short by 8.6bn), so DAC2B is not named.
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
    """A published group total that Search binds on a flow side a question leaves open, in the
    one dataset that publishes it there. It has the members of the group `TOTAL_GROUPS` gives
    it, which the membership registry lists, and not every party of a class, so it is no
    whole-population total (`WholePopulationTotal`): other parties the dataset has on the
    side stay outside it. `reason` states why the total contains a part on that side."""

    total: str
    reason: str


# The total each dataset serves on a flow side the question leaves open, by dataset and axis
# (`search.engine.region.whole_totals.containing_reading`). DAC1 publishes provider totals for
# DAC countries, non-DAC countries, multilaterals and official providers. The DAC countries'
# total is the one a DAC member's figure sits in: a sum over every provider would count each
# multilateral's outflows on top of the members' core contributions to it, which DAC1's
# total ODA already counts.
CONTAINING_TOTALS: Mapping[tuple[str, RoleAxis], ContainingTotal] = {
    (DAC1, "origin"): ContainingTotal(
        total="DACCountriesTotal",
        reason=(
            "DAC countries, total holds every DAC member's ODA, and no multilateral's outflows "
            "beside the core contributions the members' totals count"
        ),
    ),
}

# The datasets whose recipients are the DAC List of ODA Recipients alone: its countries, its
# regions and the DAC's lines of aid allocated to no country. A question naming the DAC's total
# of developing countries reads the recipient side unnamed on these where they publish no row of
# that total (`search.engine.region.whole_totals.covers_unpublished`). The CRS and ONE's
# imputed multilateral sectors table report against the List, and the OECD's climate-related
# development finance and ONE Data Climate Finance, built from the CRS and that table, keep its
# recipients. The UNFCCC reports name the developing country Parties of the Convention, a
# different list, DAC1 names no recipient but the one it publishes, and the World Bank's debt
# statistics list its debtor countries, so none of them reads so.
DAC_RECIPIENT_LIST_DATASETS: tuple[str, ...] = (
    CRS,
    _IMPUTED_MULTILATERAL_SECTORS,
    _OECD_CRDF,
    _ONE_CLIMATE_FINANCE,
)

# Whole totals read as one population under a phrase. The members cover disjoint classes of party
# and are published together in one dataset (`dfo_data_tools.indexes.code_index.exchange.loader._check_whole_totals`). `All
# donors` and `every donor` name the same population as `all donors including private`. The
# first phrase labels it. On an official-finance measure the population reads its official
# members alone (`search.engine.region.place_roles.official_members`): DAC2a's ODA reads
# `DACOfficialDonors`.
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
# `measuredProperty` is the basis axis, and either basis value generalises.
# `label` names an axis the graph does not give any plain name for, as a description's dimension.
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


@dataclass(frozen=True, slots=True)
class MeasureValueText:
    """Authored text overrides for one measure-value dcid.

    `label` replaces the graph name. `synonyms` add to `alternateName`. `matchable` controls text
    lookup. `amount` keeps a display label but skips text indexing because queries use it as a
    determiner. `same_reading_as` names the canonical value of an alias dcid. Query text naming
    the alias resolves to the canonical value, so authored synonyms belong on the canonical one.
    `named_by` are further texts that name the value wherever a text has one as a run of
    words, beside its whole names, when Search asks which basis values a phrase names
    (`qualifier_match.measure_values_named`). The qualifier matcher reads no `named_by` text,
    so one does not take any span from a code that reads it.
    """

    label: str | None = None
    synonyms: tuple[str, ...] = ()
    matchable: bool = True
    same_reading_as: str | None = None
    named_by: tuple[str, ...] = ()


# Text overrides merge into measure rows.
# Unmapped dcids keep graph names and aliases, and stay matchable.
# A text names a value when it has a whole name of the value (its label, a synonym or a
# graph name) or one of its `named_by` texts as a run of words
# (`qualifier_match.measure_values_named`).
MEASURE_VALUE_TEXT: Mapping[str, MeasureValueText] = {
    "Nominal": MeasureValueText(
        label="nominal",
        synonyms=("current prices", "at current prices", "current US dollars"),
    ),
    # "constant" alone covers "constant <year> prices" and "constant <year> euros", since
    # matching reads exact text and a year is not a fixed token.
    "RealValue": MeasureValueText(
        label="real terms",
        synonyms=(
            "real",
            "in real terms",
            "at constant prices",
            "constant",
            "constant prices",
            "constant US dollars",
            "inflation-adjusted",
            "adjusted for inflation",
        ),
    ),
    "InflationAdjusted": MeasureValueText(label="inflation adjusted", same_reading_as="RealValue"),
    "PurchasingPowerParity": MeasureValueText(label="purchasing power parity", synonyms=("PPP",)),
    "amount": MeasureValueText(matchable=False),
    # "Mobilised" alone names private finance mobilised ("finance mobilised by guarantees").
    "amountMobilised": MeasureValueText(named_by=("mobilised",)),
    # These phrases name the imputed tables' measure as "grant equivalent" names CRS's. As a
    # synonym the bare verb would read in any question using "attributed to" ("deaths
    # attributed to air pollution") and warn that it was not applied. "Imputed multilateral"
    # is the name DAC2a's imputed multilateral ODA and the imputed multilateral commitments
    # give the measure. As a synonym it would take "imputed" from DAC2aAidType106 in "imputed
    # multilateral aid". Both name the value only for the declared basis preference.
    "attributedAmount": MeasureValueText(
        synonyms=("attributed aid", "attributed to donors"),
        named_by=("attributed", "imputed multilateral"),
    ),
}

# Values exported whether or not a CRS `StatVar` row includes them. The price bases below are
# used by World Bank, IMF and DC-native indicators outside the index; a query names them.
DECLARED_MEASURE_VALUES: Mapping[str, tuple[str, ...]] = {
    "measurementQualifier": ("InflationAdjusted", "PurchasingPowerParity", "RealValue"),
}

# Extra aliases supplement graph `alternateName`. Unmapped dcids keep graph names and aliases.
# `development assistance` and `other official flows` fill terms the graph aliases miss.
# Qualifier matching uses text alone, so `aid` would bind ODA for any phrase containing it.
# `when_named=("aid",)` handles `aid` as the extracted variable when the flow slot is open and
# qualifier matching leaves the slot unmatched or ambiguous.
# "Imputed" names DAC2a's imputed multilateral line when the query has no more specific label for it
# ("imputed aid from Norway"), so DAC1's provider totals, which read nothing, do not cover it.
CODE_SYNONYMS: Mapping[str, tuple[str, ...]] = {
    # DFO convention: "reproductive health" means the whole sector 130 (population policies and
    # reproductive health), broader than 13020 "reproductive health care".
    "CRSPurposeCode130": ("reproductive health",),
    "CRSTypeOfFlow10": ("development assistance",),
    # A flow type's short name (`CODE_SHORT_NAMES`) prints in the answer heading, so each is
    # also a name a query can use. "philanthropy" is the bare noun of "private philanthropy".
    "CRSTypeOfFlow21": ("other official flows", "OOF"),
    "CRSTypeOfFlow22": ("export credits",),
    "CRSTypeOfFlow30": ("private philanthropy", "philanthropy"),
    "CRSTypeOfFlow36": ("private FDI",),
    "CRSTypeOfFlow37": ("other private flows",),
    "DAC1AidType1820": ("refugee costs in donor countries",),
    "DAC2aAidType106": ("imputed",),
    # The climate tables' measure labels name the total ("climate finance commitments"), so
    # the heading's noun is also a query's. "climate finance" and bare "climate" ("Germany
    # climate commitments") read it. Matching is per vocabulary, so the words read nothing on
    # a CRS or DAC shape, and "investment climate" stays the longer CRS purpose span.
    "ClimateChangePolicyObjective": ("climate finance", "climate"),
    # ONE Data counts a project marked for both objectives once, as cross-cutting, so
    # "adaptation" reads the adaptation-only part and the heading's short name says so. The
    # phrases that include "climate" or "finance" identify the objective in any code system
    # (`CODE_SYNONYMS_WITHIN_VOCABULARY`).
    "AdaptationOnlyClimateChangePolicyObjective": (
        "adaptation",
        "climate adaptation",
        "adaptation finance",
    ),
    "MitigationOnlyClimateChangePolicyObjective": (
        "mitigation",
        "climate mitigation",
        "mitigation finance",
    ),
    "CrossCuttingClimateChangePolicyObjective": ("cross-cutting",),
    # The graph identifies each IATI transaction type with an "(IATI Transaction Type)" suffix,
    # which the label keeps, so each type's plain name is a synonym. "commitment" and
    # "disbursement" are left out. They name the CRS measures (`financialObligationType`,
    # `financialFlowType`), and a code synonym of the same text ties with the measure value
    # in every vocabulary, so "commitments to Kenya" would read a flow. Every IATI commitment
    # is an outgoing commitment, so its five-tuple pins type 2 (`CodeIndex.dataset_pins`), and
    # "disbursements" binds the disbursements parent through the system's declared default.
    # "spending" and "spend" name that parent too and "equity" type 8, on an IATI shape alone
    # (`CODE_SYNONYMS_WITHIN_VOCABULARY`).
    "IATITransactionType2": ("outgoing commitment",),
    "IATITransactionType4": ("expenditure",),
    "IATITransactionType7": ("reimbursement",),
    "IATITransactionType8": ("purchase of equity", "equity"),
    "IATITransactionType10": ("credit guarantee",),
    IATI_DISBURSEMENTS_ALL: ("spending", "spend"),
}

# Code synonyms that name their code only on a shape of its code system. Such a shape
# reads them as it reads any synonym, so "Germany climate commitments" binds the climate total
# and "climate finance for adaptation" the adaptation-only part. Read in every code system
# together they name nothing (`qualifier_match.cross_vocabulary_codes`), so recall does not add
# family of a recalled five-tuple for them (`clients.graph.with_reading_families`): beside a
# CRS question the bare words include other senses, as in "disaster risk mitigation" (CRS
# purpose 43060) and "social mitigation of HIV and AIDS" (a CRS purpose label). The climate
# phrases among `CODE_SYNONYMS` ("climate finance", "adaptation finance", "climate
# mitigation") name the objective there and still bring its family in.
CODE_SYNONYMS_WITHIN_VOCABULARY: Mapping[str, frozenset[str]] = {
    "ClimateChangePolicyObjective": frozenset({"climate"}),
    "AdaptationOnlyClimateChangePolicyObjective": frozenset({"adaptation"}),
    "MitigationOnlyClimateChangePolicyObjective": frozenset({"mitigation"}),
    # "expenditure" names IATI's type 4 on an IATI shape. Read in every code system, it would
    # bring the IATI family into a World Bank question on government expenditure, and
    # "spending" would do the same for "health spending". "equity" would read type 8 beside
    # a CRS question on equity investment.
    "IATITransactionType4": frozenset({"expenditure"}),
    "IATITransactionType8": frozenset({"equity"}),
    IATI_DISBURSEMENTS_ALL: frozenset({"spending", "spend"}),
}

# Names a question uses for a code that no matcher reads, exported as `CodeRow.also_called`.
# Only the closest-match test reads them (`search.engine.closest_match`): "aid" answered with
# DAC1's or DAC2a's bound ODA code identifies the measure asked. As a code synonym "aid" would bind
# ODA for any phrase with the word, and as a declared default's `when_named` it would drive
# the binding of those aid types. CRS ODA does not need any entry: its default's `when_named` is "aid".
CODE_ALSO_CALLED: Mapping[str, tuple[str, ...]] = {
    DAC1_TOTAL_ODA: ("aid",),
    "DAC2aAidType206": ("aid",),
}

# Code synonyms `_strip_measure_words` keeps whole although a measure value's words sit inside
# them, because there the word names no measure. Each is written casefolded. Without "social
# safety net" on CRSPurposeCode16010, "net" in "social safety nets in Kenya" would read as the
# netting basis. DAC1AidType1900's and 2110's "negative commitments" are recovered amounts,
# not the commitment measure.
MEASURE_WORD_SYNONYMS_KEPT: frozenset[str] = frozenset(
    {
        "social safety net",
        "recoveries on bilateral oda grants and negative commitments",
        "recoveries on bilateral oda grants / negative commitments",
        "recoveries on multilateral oda grants and capital subscriptions and negative commitments",
        "recoveries on multilateral oda grants and capital subscriptions / negative commitments",
    }
)


def _member(
    *codes: tuple[str, tuple[str, ...]], relation: ConceptRelation = "exact"
) -> ConceptMember:
    """A `ConceptMember` binding each `(code_system, codes)` of `codes`."""
    return ConceptMember(
        codes=tuple(MemberCodes(code_system=system, codes=values) for system, values in codes),
        relation=relation,
    )


def _one(code_system: str, *codes: str, relation: ConceptRelation = "exact") -> ConceptMember:
    """A `ConceptMember` binding `codes` of one code system."""
    return _member((code_system, codes), relation=relation)


_DAC_AID_TYPES = ("dac1AidType", "dac2aAidType", "dac2bAidType")

# Concepts the tables state in their codes (`Concept`), each code system once. A question's
# bound codes translate through them from one table's vocabulary to another's
# (`CodeIndex.counterpart`). The export gives the codes of each concept's single-code `exact`
# members the union of their labels and synonyms as synonyms (`_apply_concept_groups`), less
# the measure words they include (`_strip_measure_words`). The five-tuple family election compares
# the query phrases each table's codes read
# (`search.engine.retrieval.bound_values.elect_five_tuple_family`), so a table whose code misses
# a text another table's code of the same concept reads loses every question naming it.
#
# DAC2a's and DAC1's aid types break nothing down by sector, so each CRS sector concept states
# the three DAC systems absent. A DAC2a component of ODA bound beside the ODA type of flow keeps
# the component (`CodeSystemConfig.nested_within`).
CONCEPTS: tuple[Concept, ...] = (
    Concept(
        id="oda",
        members=(
            _one("crsTypeOfFlow", "CRSTypeOfFlow10"),
            _one("dac1AidType", DAC1_TOTAL_ODA),
            _one("dac2aAidType", DAC2A_TOTAL_ODA),
        ),
        absent=("dac2bAidType",),
    ),
    # DAC2a's grants (201) have its debt forgiveness grants (212), which the CRS files under
    # the debt-relief finance types, so the CRS's ODA grants are narrower. Its loans and other
    # long-term capital (218) include rescheduled debt (214) and equity (217). The CRS member
    # names debt instruments (420, the parent of standard loans 421), mezzanine finance (430)
    # and equity (500), and leaves rescheduling under debt relief. It names the withdrawn loan
    # type 400 too, the parent of 410 and 411, which IATI loans state. Only IATI's ontology
    # defines 400, so the member ties it to IATI and a graph without IATI reads 420, 430 and
    # 500. DAC1 reports grants and loans split into bilateral and multilateral lines with no
    # total, so it states no counterpart of either.
    Concept(
        id="oda_grants",
        members=(
            _member(
                ("crsTypeOfFlow", ("CRSTypeOfFlow10",)),
                ("crsTypeOfFinance", ("CRSTypeOfFinance100",)),
                relation="narrower",
            ),
            _one("dac2aAidType", "DAC2aAidType201"),
        ),
        absent=("dac1AidType", "dac2bAidType"),
    ),
    Concept(
        id="oda_loans",
        members=(
            ConceptMember(
                codes=(
                    MemberCodes(code_system="crsTypeOfFlow", codes=("CRSTypeOfFlow10",)),
                    MemberCodes(
                        code_system="crsTypeOfFinance",
                        codes=(
                            "CRSTypeOfFinance400",
                            "CRSTypeOfFinance420",
                            "CRSTypeOfFinance430",
                            "CRSTypeOfFinance500",
                        ),
                        dataset_codes=((_IATI, ("CRSTypeOfFinance400",)),),
                    ),
                ),
                relation="narrower",
            ),
            _one("dac2aAidType", "DAC2aAidType218"),
        ),
        absent=("dac1AidType", "dac2bAidType"),
    ),
    # The CRS binds humanitarian aid as the three purposes under 700, which its statistical variables
    # include. DAC1 includes humanitarian aid only for the West Bank and Gaza Strip.
    Concept(
        id="humanitarian_aid",
        members=(
            _one("crsPurpose", "CRSPurposeCode720", "CRSPurposeCode730", "CRSPurposeCode740"),
            _one("dac2aAidType", "DAC2aAidType216"),
        ),
        absent=("dac1AidType", "dac2bAidType"),
    ),
    # DAC1's food aid line is relief food aid, a humanitarian flow.
    Concept(
        id="developmental_food_aid",
        members=(
            _one("crsPurpose", "CRSPurposeCode520"),
            _one("dac2aAidType", "DAC2aAidType213"),
        ),
        absent=("dac1AidType", "dac2bAidType"),
    ),
    Concept(
        id="refugees_in_donor",
        members=(
            _one("crsPurpose", "CRSPurposeCode930"),
            _one("dac1AidType", "DAC1AidType1820"),
        ),
    ),
    # DAC2a publishes official development assistance alone.
    Concept(
        id="non_export_credit_oof",
        members=(
            _one("crsTypeOfFlow", "CRSTypeOfFlow21"),
            _one("dac1AidType", "DAC1AidType200"),
            _one("dac2bAidType", "DAC2bAidType972"),
        ),
        absent=("dac2aAidType",),
    ),
    Concept(
        id="export_credits",
        members=(
            _one("crsTypeOfFlow", "CRSTypeOfFlow22"),
            _one("dac1AidType", "DAC1AidType3000"),
            _one("dac2bAidType", "DAC2bAidType292"),
        ),
        absent=("dac2aAidType",),
    ),
    # DAC2b's official non-concessional flows (296) include other official flows, export credits
    # and private sector instrument flows (260). The CRS and DAC1 members leave out the last.
    Concept(
        id="official_non_concessional_flows",
        members=(
            _one("crsTypeOfFlow", "CRSTypeOfFlow21", "CRSTypeOfFlow22", relation="narrower"),
            _one("dac1AidType", "DAC1AidType200", "DAC1AidType3000", relation="narrower"),
            _one("dac2bAidType", "DAC2bAidType296"),
        ),
        absent=("dac2aAidType",),
    ),
    Concept(
        id="private_fdi",
        members=(
            _one("crsTypeOfFlow", "CRSTypeOfFlow36"),
            _one("dac1AidType", "DAC1AidType340"),
        ),
    ),
    Concept(
        id="capital_subscription_deposit",
        members=(
            _one("crsTypeOfFinance", "CRSTypeOfFinance310"),
            _one("dac2aAidType", "DAC2aAidType210"),
        ),
    ),
    Concept(
        id="capital_subscription_encashment",
        members=(
            _one("crsTypeOfFinance", "CRSTypeOfFinance311"),
            _one("dac2aAidType", "DAC2aAidType211"),
        ),
    ),
    Concept(
        id="administrative_costs",
        members=(
            _one("crsPurpose", "CRSPurposeCode910"),
            _one("dac1AidType", "DAC1AidType1700"),
        ),
    ),
    Concept(
        id="development_awareness",
        members=(
            _one("crsPurpose", "CRSPurposeCode99820"),
            _one("dac1AidType", "DAC1AidType1810"),
        ),
    ),
    Concept(
        id="technical_cooperation",
        members=(
            _one("dac1AidType", "DAC1AidType1902"),
            _one("dac2aAidType", "DAC2aAidType207"),
        ),
    ),
    # The CRS's action relating to debt (purpose 600) adds debt management and swaps to the
    # forgiveness, rescheduling and buy-backs the DAC tables count as debt relief.
    Concept(
        id="debt_relief",
        members=(
            _one("crsPurpose", "CRSPurposeCode600", relation="broader"),
            _one("dac1AidType", "DAC1AidType1600"),
            _one("dac2aAidType", "DAC2aAidType255"),
        ),
        absent=("dac2bAidType",),
    ),
    Concept(
        id="debt_relief_offset_export_credits",
        members=(
            _one("dac1AidType", "DAC1AidType3102"),
            _one("dac2bAidType", "DAC2bAidType295"),
        ),
    ),
    Concept(
        id="debt_relief_offset_oof",
        members=(
            _one("dac1AidType", "DAC1AidType1020"),
            _one("dac2bAidType", "DAC2bAidType298"),
        ),
    ),
    *(
        Concept(id=concept, members=(_one("crsPurpose", *codes),), absent=_DAC_AID_TYPES)
        for concept, codes in (
            ("education", ("CRSPurposeCode110",)),
            ("health", ("CRSPurposeCode120", "CRSPurposeCode130")),
            ("water_and_sanitation", ("CRSPurposeCode140",)),
            ("energy", ("CRSPurposeCode230",)),
            ("agriculture", ("CRSPurposeCode311",)),
        )
    ),
)

# The graph has no `shortName` arc on the CRS flow-type or finance-type codes. A flow type's
# name reads inside a possessive heading ("Germany's gross ODA disbursements"), a finance
# type's after "as" ("as grants"). A graph `shortName` arc, where one exists, wins over the
# name authored here.
CODE_SHORT_NAMES: Mapping[str, str] = {
    "CRSTypeOfFlow10": "ODA",
    "CRSTypeOfFlow21": "OOF",
    "CRSTypeOfFlow22": "export credits",
    "CRSTypeOfFlow30": "private philanthropy",
    "CRSTypeOfFlow36": "private FDI",
    "CRSTypeOfFlow37": "other private flows",
    "CRSTypeOfFlow40": "non-flow indicators",
    "CRSTypeOfFlow50": "other flows",
    "CRSTypeOfFlow60": "private sector instruments",
    # A climate objective reads after "for" in a heading ("climate finance commitments for
    # adaptation only"). The total names no part, and the climate label names it.
    "AdaptationOnlyClimateChangePolicyObjective": "adaptation only",
    "MitigationOnlyClimateChangePolicyObjective": "mitigation only",
    "CrossCuttingClimateChangePolicyObjective": "adaptation and mitigation",
    "UnspecifiedClimateChangePolicyObjective": "an unspecified objective",
    # An IATI transaction type bound alone is the answer's measure label
    # (`CodeSystemConfig.bound_code_names_measure`), so each short name is a noun naming a measure.
    "IATITransactionType2": "outgoing commitments",
    "IATITransactionType3": "type 3 disbursements",
    "IATITransactionType4": "expenditure",
    "IATITransactionType7": "reimbursements",
    "IATITransactionType8": "purchases of equity",
    "IATITransactionType10": "credit guarantees",
    IATI_DISBURSEMENTS_ALL: "disbursements",
    # Finance types read after "as" in a heading ("to Nigeria as grants").
    "CRSTypeOfFinance0": "non-flow items",
    "CRSTypeOfFinance1": "gross national income",
    "CRSTypeOfFinance2": "ODA as a share of GNI",
    "CRSTypeOfFinance3": "total flows as a share of GNI",
    "CRSTypeOfFinance4": "population",
    "CRSTypeOfFinance100": "grants",
    "CRSTypeOfFinance110": "standard grants",
    "CRSTypeOfFinance210": "interest subsidies",
    "CRSTypeOfFinance310": "capital subscriptions on deposit basis",
    "CRSTypeOfFinance311": "capital subscriptions on encashment basis",
    "CRSTypeOfFinance420": "debt instruments",
    "CRSTypeOfFinance421": "loans",
    "CRSTypeOfFinance422": "reimbursable grants",
    "CRSTypeOfFinance4221": "loan-type reimbursable grants",
    "CRSTypeOfFinance4222": "reflow-based reimbursable grants",
    "CRSTypeOfFinance423": "bonds",
    "CRSTypeOfFinance424": "asset-backed securities",
    "CRSTypeOfFinance425": "other debt securities",
    "CRSTypeOfFinance430": "mezzanine finance instruments",
    "CRSTypeOfFinance431": "subordinated loans",
    "CRSTypeOfFinance432": "preferred equity",
    "CRSTypeOfFinance433": "other hybrid instruments",
    "CRSTypeOfFinance434": "multilateral hybrid capital",
    "CRSTypeOfFinance500": "equity",
    "CRSTypeOfFinance510": "common equity",
    "CRSTypeOfFinance520": "shares in collective investment vehicles",
    "CRSTypeOfFinance530": "reinvested earnings",
    "CRSTypeOfFinance600": "debt relief",
    "CRSTypeOfFinance610": "debt forgiveness of ODA claims on principal",
    "CRSTypeOfFinance611": "debt forgiveness of ODA claims on interest",
    "CRSTypeOfFinance612": "debt forgiveness of OOF claims on principal",
    "CRSTypeOfFinance613": "debt forgiveness of OOF claims on interest",
    "CRSTypeOfFinance614": "debt forgiveness of private claims on principal",
    "CRSTypeOfFinance615": "debt forgiveness of private claims on interest",
    "CRSTypeOfFinance616": "debt forgiveness of OOF claims under debt service reduction",
    "CRSTypeOfFinance617": "debt forgiveness of private claims under debt service reduction",
    "CRSTypeOfFinance618": "other debt forgiveness",
    "CRSTypeOfFinance620": "debt rescheduling of ODA claims on principal",
    "CRSTypeOfFinance621": "debt rescheduling of ODA claims on interest",
    "CRSTypeOfFinance622": "debt rescheduling of OOF claims on principal",
    "CRSTypeOfFinance623": "debt rescheduling of OOF claims on interest",
    "CRSTypeOfFinance624": "debt rescheduling of private claims on principal",
    "CRSTypeOfFinance625": "debt rescheduling of private claims on interest",
    "CRSTypeOfFinance626": "debt rescheduling of OOF claims under debt service reduction",
    "CRSTypeOfFinance627": "debt rescheduling of private claims under debt service reduction",
    "CRSTypeOfFinance630": "debt rescheduling of OOF claims under debt service reduction on original loan principal",
    "CRSTypeOfFinance631": "debt rescheduling of OOF claims under debt service reduction on original loan interest",
    "CRSTypeOfFinance632": "debt rescheduling of private claims under debt service reduction on original loan principal",
    "CRSTypeOfFinance633": "debt forgiveness of export credit claims on principal",
    "CRSTypeOfFinance634": "debt forgiveness of export credit claims on interest",
    "CRSTypeOfFinance635": "debt forgiveness of export credit claims under debt service reduction",
    "CRSTypeOfFinance636": "debt rescheduling of export credit claims on principal",
    "CRSTypeOfFinance637": "debt rescheduling of export credit claims on interest",
    "CRSTypeOfFinance638": "debt rescheduling of export credit claims under debt service reduction",
    "CRSTypeOfFinance639": "debt rescheduling of export credit claims under debt service reduction on original loan principal",
    "CRSTypeOfFinance1000": "guarantees and other unfunded contingent liabilities",
    "CRSTypeOfFinance1100": "guarantees and insurance",
    "CRSTypeOfFinance1101": "individual loan guarantees",
    "CRSTypeOfFinance1102": "loan portfolio guarantees",
    "CRSTypeOfFinance1103": "individual mezzanine finance guarantees",
    "CRSTypeOfFinance1104": "mezzanine finance portfolio guarantees",
    "CRSTypeOfFinance1105": "individual equity finance guarantees",
    "CRSTypeOfFinance1106": "equity portfolio guarantees",
    "CRSTypeOfFinance1107": "first-loss guarantees",
    "CRSTypeOfFinance1108": "other guarantees",
}

# A label keys a measure partition, or a family whose rows share fewer measure axes than a
# partition. `label_for_pairs` picks the most specific label, so a family-level label never
# names a full partition. `measurementQualifier` stays outside the key, because no measure
# label states the price basis (`dfo_data_tools.indexes.code_index.views.labels.compose_measure_label`).
#
# Each label's `definition` restates the OECD's words: the DAC Glossary for commitments,
# disbursements, imputed multilateral flows and the grant element
# (https://www.oecd.org/dac/dac-glossary.htm), the ODA definition for grant equivalents
# (https://www.oecd.org/dac/financing-sustainable-development/development-finance-standards/officialdevelopmentassistancedefinitionandcoverage.htm),
# and the mobilisation standard for private finance mobilised
# (https://www.oecd.org/dac/financing-sustainable-development/development-finance-standards/mobilisation.htm).
_MOBILISED = (
    "Finance from private sources that official development finance interventions, such as "
    "guarantees, syndicated loans and direct investment, mobilise for a project"
)
_CLIMATE = (("climatePolicyObjective", CLIMATE_FINANCE),)
# The climate labels match every climate table, so their definitions leave out how much of a
# project each one counts. The dataset descriptions state it.
_CLIMATE_TARGET = "for activities that target climate change adaptation or mitigation"
_ATTRIBUTED_CLIMATE = (
    "A provider's share of the climate finance that development banks and climate funds {verb}, "
    "in proportion to its core contributions to them"
)
MEASURE_PARTITION_LABELS: tuple[MeasurePartitionLabel, ...] = (
    # The climate finance tables share partitions with the CRS, DAC and imputed tables, so
    # their labels key on the objective as well (`MeasurePartitionLabel.codes`) and name its
    # total. A part reads after the label ("climate finance commitments for adaptation only").
    MeasurePartitionLabel(
        axis_values=(
            ("financialObligationType", "Commitment"),
            ("measuredProperty", "amount"),
            ("populationType", "FinancialObligation"),
        ),
        codes=_CLIMATE,
        label="climate finance commitments",
        named_values=_CLIMATE,
        definition=f"Firm written obligations to give resources to a recipient {_CLIMATE_TARGET}.",
    ),
    MeasurePartitionLabel(
        axis_values=(
            ("financialFlowType", "Disbursement"),
            ("measuredProperty", "amount"),
            ("nettingBasis", "Gross"),
            ("populationType", "FinancialFlow"),
        ),
        codes=_CLIMATE,
        label="climate finance gross disbursements",
        named_values=_CLIMATE,
        definition=(
            f"The amount released to recipients in a period {_CLIMATE_TARGET}, before any "
            "repayments are subtracted."
        ),
    ),
    MeasurePartitionLabel(
        axis_values=(
            ("financialObligationType", "Commitment"),
            ("measuredProperty", "attributedAmount"),
            ("populationType", "FinancialObligation"),
        ),
        codes=_CLIMATE,
        label="attributed climate finance commitments",
        named_values=_CLIMATE,
        definition=f"{_ATTRIBUTED_CLIMATE.format(verb='commit')}.",
    ),
    MeasurePartitionLabel(
        axis_values=(
            ("financialFlowType", "Disbursement"),
            ("measuredProperty", "attributedAmount"),
            ("nettingBasis", "Gross"),
            ("populationType", "FinancialFlow"),
        ),
        codes=_CLIMATE,
        label="attributed climate finance gross disbursements",
        named_values=_CLIMATE,
        definition=f"{_ATTRIBUTED_CLIMATE.format(verb='disburse')}, before any repayments.",
    ),
    MeasurePartitionLabel(
        axis_values=(
            ("financialObligationType", "Commitment"),
            ("measuredProperty", "amount"),
            ("populationType", "FinancialObligation"),
        ),
        label="commitments",
        definition=(
            "Firm written obligations, backed by the necessary funds, to give specified "
            "resources to a recipient country or multilateral organisation."
        ),
    ),
    # A family spanning both netting bases (CRS and DAC1 disbursements) reads as this
    # label. A gross or net partition matches its more specific label.
    MeasurePartitionLabel(
        axis_values=(
            ("financialFlowType", "Disbursement"),
            ("measuredProperty", "amount"),
            ("populationType", "FinancialFlow"),
        ),
        label="disbursements",
        definition=(
            "Funds released to a recipient, or goods and services bought for it, in a period: "
            "the actual transfer of resources, recorded gross or net of repayments."
        ),
    ),
    MeasurePartitionLabel(
        axis_values=(
            ("financialFlowType", "Disbursement"),
            ("measuredProperty", "amount"),
            ("nettingBasis", "Gross"),
            ("populationType", "FinancialFlow"),
        ),
        label="gross disbursements",
        definition=(
            "The total amount released to recipients, or spent on goods and services for them, "
            "in a period, before any repayments are subtracted."
        ),
    ),
    MeasurePartitionLabel(
        axis_values=(
            ("financialFlowType", "Disbursement"),
            ("measuredProperty", "amount"),
            ("nettingBasis", "Net"),
            ("populationType", "FinancialFlow"),
        ),
        label="net disbursements",
        definition=(
            "The amount released to recipients in a period, less any loan principal repaid or "
            "grants recovered in the same period."
        ),
    ),
    MeasurePartitionLabel(
        axis_values=(
            ("financialFlowType", "Disbursement"),
            ("measuredProperty", "attributedAmount"),
            ("nettingBasis", "Gross"),
            ("populationType", "FinancialFlow"),
        ),
        # ONE imputed multilateral statistical variables and DAC2a's imputed multilateral row have this
        # partition, all gross disbursements of one aid type, so the aid type is the
        # measure's name.
        label="imputed multilateral ODA",
        named_values=(
            ("crsTypeOfFlow", "CRSTypeOfFlow10"),
            ("dac2aAidType", "DAC2aAidType106"),
        ),
        definition=(
            "A provider's core contributions to multilateral agencies, shared out among "
            "recipients in proportion to where those agencies disbursed their funds that year."
        ),
    ),
    # Only ONE Data Climate Finance has this partition, under the climate label below.
    MeasurePartitionLabel(
        axis_values=(
            ("financialObligationType", "Commitment"),
            ("measuredProperty", "attributedAmount"),
            ("populationType", "FinancialObligation"),
        ),
        label="imputed multilateral commitments",
        definition=(
            "A provider's share of what multilateral agencies commit to recipients, in "
            "proportion to its core contributions to those agencies."
        ),
    ),
    MeasurePartitionLabel(
        axis_values=(
            ("financialFlowType", "Disbursement"),
            ("measuredProperty", "grantEquivalent"),
            ("populationType", "FinancialFlow"),
        ),
        label="grant equivalents",
        definition=(
            "A measure of a provider's effort that counts each grant, loan or other flow at its "
            "face value times its grant element, so a grant counts in full and a loan counts only "
            "for the share given through terms softer than the market's."
        ),
    ),
    # Only DAC1 statistical variables have `amountMobilised`, the private finance that official flows mobilise.
    MeasurePartitionLabel(
        axis_values=(
            ("financialFlowType", "Disbursement"),
            ("measuredProperty", "amountMobilised"),
            ("populationType", "FinancialFlow"),
        ),
        label="private finance mobilised by disbursements",
        definition=f"{_MOBILISED}, recorded as disbursements.",
    ),
    MeasurePartitionLabel(
        axis_values=(
            ("financialFlowType", "Disbursement"),
            ("measuredProperty", "amountMobilised"),
            ("nettingBasis", "Gross"),
            ("populationType", "FinancialFlow"),
        ),
        label="private finance mobilised by gross disbursements",
        definition=f"{_MOBILISED}, recorded as disbursements before any repayments.",
    ),
    MeasurePartitionLabel(
        axis_values=(
            ("financialFlowType", "Disbursement"),
            ("measuredProperty", "amountMobilised"),
            ("nettingBasis", "Net"),
            ("populationType", "FinancialFlow"),
        ),
        label="private finance mobilised by net disbursements",
        definition=f"{_MOBILISED}, recorded as disbursements less repayments.",
    ),
    MeasurePartitionLabel(
        axis_values=(
            ("financialObligationType", "Commitment"),
            ("measuredProperty", "amountMobilised"),
            ("populationType", "FinancialObligation"),
        ),
        label="private finance mobilised by commitments",
        definition=f"{_MOBILISED}, recorded as commitments.",
    ),
)


# Nouns for IDS and WEO measures, which no measure partition covers. A heading would
# otherwise read the graph name, which includes the unit inside it: "Debt service on
# external debt (current US$)". Each entry is keyed on exact five-tuple and constraint
# values, read on the dev graph, and matched with `label_for_pairs`. A heading or card matches
# nouns on its measure's pairs less the price basis (`measurementQualifier`) and the
# denominator, which its unit states; a dataset description matches them with the price basis
# and names a per-head denominator no noun keys on "per capita"
# (`dfo_data_tools.description.words.vocabulary.Vocabulary.measure`). A noun keyed on a price basis, on
# `measurementQualifier` or on a constraint such as `currencyConversionBasis`, has a name that
# states the basis ("GNI, PPP", "GDP, PPP"), and its names that state none name it only in a
# request that names the basis too (`search.engine.qualifier_match.declared_measures_named`):
# "GDP" answered at purchasing power parity departs from the question, and "GDP per capita
# PPP" applies.
# No entry keys on `financialFlowType = Disbursement` alone, since CRS disbursements include
# that value and take their partition's label (`_verify_measure_nouns`).
#
# A noun names every measure whose pairs contain its key, and a card shows the constraints
# beyond the key (`maturityBand = LongTermMaturity`, an `economicSector`) beside the
# definition. So each noun's `definition` states only what its key states, and applies to every
# measure the noun names. It follows its publisher's note on the indicator named beside it, less
# any clause on maturity, IMF credit, guarantee, sector or price basis: the World Bank's
# indicator notes for IDS and World Development Indicators indicator
# (https://api.worldbank.org/v2/indicator/<code>), and the IMF's WEO indicator descriptions
# (https://api.imf.org/external/sdmx/3.0/structure/codelist/IMF.RES/CL_WEO_INDICATOR/+).
_POPULATION = "populationType"
_PROPERTY = "measuredProperty"
_STAT_TYPE = "statType"

_GDP_BASIS = (
    ("productTaxBasis", "IncludingProductTaxes"),
    ("fixedCapitalConsumptionBasis", "GrossOfFixedCapitalConsumption"),
)
# The IMF's WEO descriptor of NGDPD and PPPGDP, and the World Bank's note on NY.GDP.MKTP.CD:
# GDP "is the total income earned through the production of goods and services in an economic
# territory during an accounting period", measured by the expenditure, income or production
# approach. It names no sector, so it applies to the sector indicator the WDI noun also names.
_GDP_DEFINITION = (
    "The total income earned through the production of goods and services in an economy "
    "during a period, measured by what is spent, earned or produced."
)
# The graph names GDP indicator "gross domestic product" ("Nominal gross domestic product"), and
# a heading reads that name where no noun covers the indicator's pairs, so "GDP" names it.
_GDP_ALSO_CALLED = ("gross domestic product",)


def _noun(
    label: str, *pairs: tuple[str, str], definition: str, also_called: tuple[str, ...] = ()
) -> MeasurePartitionLabel:
    return MeasurePartitionLabel(
        axis_values=pairs, label=label, definition=definition, also_called=also_called
    )


def _ids(
    label: str, population: str, axis: str, value: str, *, definition: str
) -> MeasurePartitionLabel:
    return _noun(
        label,
        (_POPULATION, population),
        (_PROPERTY, "amount"),
        (_STAT_TYPE, "measuredValue"),
        (axis, value),
        definition=definition,
    )


_IDS_FLOW = (
    (_POPULATION, "FinancialFlow"),
    (_PROPERTY, "amount"),
    (_STAT_TYPE, "measuredValue"),
)
_WITH_IMF_CREDIT = (
    ("maturityBand", "LongTermMaturity"),
    ("includesIMFCredit", "WithIMFCredit"),
)

MEASURE_NOUNS: tuple[MeasurePartitionLabel, ...] = (
    # World Bank International Debt Statistics.
    _ids(
        "external debt service",
        "FinancialFlow",
        "financialFlowType",
        "ServicingPayment",
        # DT.TDS.DLXF.CD: `"the sum of principal repayments and interest payments actually made"`
        definition=(
            "Principal and interest actually paid by borrowers, in currency, goods or services, "
            "on external debt."
        ),
    ),
    _ids(
        "interest payments on external debt",
        "FinancialFlow",
        "financialFlowType",
        "InterestPayment",
        # DT.INT.DECT.CD: "actual amounts of interest paid by the borrower in currency, goods, or
        # services"
        definition=(
            "Interest actually paid by borrowers, in currency, goods or services, on external debt."
        ),
    ),
    _ids(
        "principal repayments on external debt",
        "FinancialFlow",
        "financialFlowType",
        "PrincipalRepayment",
        # DT.AMT.DLXF.CD
        definition=(
            "Principal actually repaid by borrowers, in currency, goods or services, on "
            "external debt."
        ),
    ),
    # An IDS `StatVar` declaring `netOf` nets one of two things off disbursements: principal
    # repayments, or servicing payments (principal and interest). Each value has its noun.
    _noun(
        "net flows on external debt",
        *_IDS_FLOW,
        ("financialFlowType", "Disbursement"),
        ("netOf", "PrincipalRepayment"),
        ("nettingBasis", "Net"),
        # DT.NFL.DLXF.CD: "Net flows ... received by the borrower during the year are
        # disbursements minus principal repayments."
        definition=(
            "Disbursements on external debt received by borrowers in a year, less the principal "
            "they repaid in it."
        ),
    ),
    _noun(
        "net transfers on external debt",
        *_IDS_FLOW,
        ("financialFlowType", "Disbursement"),
        ("netOf", "ServicingPayment"),
        ("nettingBasis", "Net"),
        # DT.NTR.DLXF.CD: "Net transfers are net flows minus interest payments during the year"
        definition=(
            "Disbursements on external debt received by borrowers in a year, less the principal "
            "and interest they paid in it."
        ),
    ),
    # The four IDS statistical variables declaring `includesIMFCredit = WithIMFCredit` are long-term
    # disbursements and principal repayments. The shared entry names a pair of them.
    _noun(
        "flows on long-term external debt with IMF credit",
        *_IDS_FLOW,
        *_WITH_IMF_CREDIT,
        # DT.DIS.DLTF.CD and DT.AMT.DLTF.CD
        definition=(
            "Disbursements or principal repayments on long-term external debt, counted "
            "together with purchases from or repurchases to the IMF."
        ),
    ),
    _noun(
        "disbursements on long-term external debt with IMF credit",
        *_IDS_FLOW,
        *_WITH_IMF_CREDIT,
        ("financialFlowType", "Disbursement"),
        # DT.DIS.DLTF.CD
        definition=(
            "Drawings by borrowers on long-term external loan commitments, together with "
            "purchases from the IMF outside the reserve tranche."
        ),
    ),
    _noun(
        "principal repayments on long-term external debt with IMF credit",
        *_IDS_FLOW,
        *_WITH_IMF_CREDIT,
        ("financialFlowType", "PrincipalRepayment"),
        # DT.AMT.DLTF.CD
        definition=(
            "Principal actually repaid on long-term external debt, together with repurchases "
            "of IMF credit outside the reserve tranche."
        ),
    ),
    _ids(
        "outstanding external debt",
        "FinancialPosition",
        "financialPositionType",
        "AmountOutstanding",
        # DT.DOD.DECT.CD: "debt owed to nonresidents repayable in currency, goods, or services"
        definition="Debt owed to non-residents and repayable in currency, goods or services.",
    ),
    _ids(
        "principal arrears on external debt",
        "FinancialPosition",
        "financialPositionType",
        "PrincipalArrears",
        # DT.AXA.DPPG.CD: "principal repayment due but not paid, on a cumulative basis"
        definition=(
            "Principal on external debt that has fallen due and not been paid, added up over "
            "all past years."
        ),
    ),
    _ids(
        "interest arrears on external debt",
        "FinancialPosition",
        "financialPositionType",
        "InterestArrears",
        # DT.IXA.DPPG.CD: "interest payment due but not paid, on a cumulative basis"
        definition=(
            "Interest on external debt that has fallen due and not been paid, added up over "
            "all past years."
        ),
    ),
    _ids(
        "undisbursed external debt",
        "FinancialPosition",
        "financialPositionType",
        "AmountUndisbursed",
        # DT.UND.DPPG.CD: "debt undrawn at year end"
        definition="External loans committed but not yet drawn at the end of the year.",
    ),
    # IMF World Economic Outlook.
    _noun(
        "GDP",
        (_POPULATION, "EconomicProduction"),
        (_PROPERTY, "valueAdded"),
        (_STAT_TYPE, "measuredValue"),
        *_GDP_BASIS,
        # NGDPD
        definition=_GDP_DEFINITION,
        also_called=_GDP_ALSO_CALLED,
    ),
    _noun(
        "GDP",
        (_POPULATION, "EconomicProduction"),
        (_PROPERTY, "valueAdded"),
        (_STAT_TYPE, "measuredValue"),
        *_GDP_BASIS,
        ("currencyConversionBasis", "PurchasingPowerParityRate"),
        # PPPGDP. A heading names the price basis in its unit ("GDP in PPP international
        # dollars"), so the label leaves it out and another name states it.
        definition=_GDP_DEFINITION,
        also_called=("GDP, PPP", *_GDP_ALSO_CALLED),
    ),
    _noun(
        "output gap",
        (_POPULATION, "EconomicProduction"),
        (_PROPERTY, "outputGap"),
        (_STAT_TYPE, "measuredValue"),
        *_GDP_BASIS,
        # NGAP_NPGDP
        definition="The difference between an economy's actual output and its potential output.",
    ),
    _noun(
        "potential GDP",
        (_POPULATION, "EconomicProduction"),
        (_PROPERTY, "valueAdded"),
        (_STAT_TYPE, "measuredValue"),
        *_GDP_BASIS,
        ("cyclicalAdjustment", "CyclicallyAdjusted"),
        # The base of NGAP_NPGDP, which the graph names "Potential gross domestic product
        # (GDP)".
        definition=(
            "The output an economy can produce with its resources fully employed and "
            "inflation steady."
        ),
        also_called=("potential gross domestic product",),
    ),
    _noun(
        "gross national savings",
        (_POPULATION, "EconomicUnit"),
        (_PROPERTY, "saving"),
        (_STAT_TYPE, "measuredValue"),
        ("fixedCapitalConsumptionBasis", "GrossOfFixedCapitalConsumption"),
        # NGSD_NGDP
        definition=(
            "The income that an economy's residents, including households, corporations and "
            "government, earn in a period and do not consume."
        ),
    ),
    _noun(
        "gross national income",
        (_POPULATION, "EconomicUnit"),
        (_PROPERTY, "primaryIncome"),
        (_STAT_TYPE, "measuredValue"),
        ("fixedCapitalConsumptionBasis", "GrossOfFixedCapitalConsumption"),
        # PrimaryIncome_EconomicUnit_GrossOfFixedCapitalConsumption_Nominal: the graph identifies the
        # indicator by its property, "primary income", which the sentence cannot promote.
        definition=(
            "The income earned by an economy's residents from production and from abroad, "
            "before any deduction for the wear on fixed capital."
        ),
    ),
    _noun(
        "gross capital formation",
        (_POPULATION, "FinalExpenditure"),
        (_PROPERTY, "amount"),
        (_STAT_TYPE, "measuredValue"),
        ("finalExpenditureType", "CapitalFormation"),
        ("fixedCapitalConsumptionBasis", "GrossOfFixedCapitalConsumption"),
        # NID_NGDP
        definition=(
            "Acquisitions less disposals of produced assets for fixed capital formation, "
            "inventories or valuables."
        ),
    ),
    # Base Data Commons indicator that WEO questions elect (World Development Indicators).
    _noun(
        "GDP",
        (_POPULATION, "EconomicActivity"),
        (_PROPERTY, "amount"),
        (_STAT_TYPE, "measuredValue"),
        ("activitySource", "GrossDomesticProduction"),
        # NY.GDP.MKTP.CD
        definition=_GDP_DEFINITION,
        also_called=_GDP_ALSO_CALLED,
    ),
    _noun(
        "GDP growth",
        (_POPULATION, "EconomicActivity"),
        (_PROPERTY, "amount"),
        (_STAT_TYPE, "growthRate"),
        ("activitySource", "GrossDomesticProduction"),
        # NY.GDP.MKTP.KD.ZG: "the percentage change over each previous year"
        definition="The change in gross domestic product from the year before, as a percentage.",
    ),
    # The graph has the World Bank's gross national income only at purchasing power parity
    # (`Amount_EconomicActivity_GrossNationalIncome_PurchasingPowerParity` and its per capita
    # twin). The noun keys on no denominator, so it names both twins, and a description adds
    # "per capita" to the twin's (`dfo_data_tools.description.words.vocabulary.Vocabulary.measure`). The definition
    # names the measure and no aggregate.
    _noun(
        "GNI, PPP",
        (_POPULATION, "EconomicActivity"),
        (_PROPERTY, "amount"),
        (_STAT_TYPE, "measuredValue"),
        ("activitySource", "GrossNationalIncome"),
        ("measurementQualifier", "PurchasingPowerParity"),
        # NY.GNP.MKTP.PP.CD: "gross national income (GNI) converted to international dollars
        # using purchasing power parity rates"
        definition=(
            "Gross national income converted to international dollars at purchasing power "
            "parity rates, at which a dollar buys the same goods in every economy."
        ),
        also_called=("gross national income",),
    ),
    _noun(
        "GNI growth",
        (_POPULATION, "EconomicActivity"),
        (_PROPERTY, "amount"),
        (_STAT_TYPE, "growthRate"),
        ("activitySource", "GrossNationalIncome"),
        # NY.GNP.MKTP.KD.ZG: "annual percentage growth rate of GNI"
        definition="The change in gross national income from the year before, as a percentage.",
    ),
    _noun(
        "health expenditure",
        (_POPULATION, "EconomicActivity"),
        (_PROPERTY, "amount"),
        (_STAT_TYPE, "measuredValue"),
        ("activitySource", "ExpenditureActivity"),
        ("expenditureType", "HealthcareExpenditure"),
        # SH.XPD.CHEX.PC.CD
        definition="Current spending on healthcare goods and services consumed during the year.",
    ),
    _noun(
        "government debt",
        (_POPULATION, "Debt"),
        (_PROPERTY, "amount"),
        (_STAT_TYPE, "measuredValue"),
        ("debtor", "Government"),
        # GC.DOD.TOTL.CN
        definition=(
            "The stock of a central government's direct fixed-term contractual obligations to "
            "others outstanding on a date, including currency and deposits, securities other "
            "than shares, and loans."
        ),
    ),
)
# A birth in demographic statistics is a live birth, and the crude birth rate is live births
# per person. A births question that names no status reads live births. Debt named without a
# flow word ("Kenya's debt owed to China") is the stock outstanding, so a debt position that
# names no position type reads the amount outstanding.
SHAPE_SLOT_DEFAULTS: tuple[ShapeSlotDefault, ...] = (
    ShapeSlotDefault(
        population_type="BirthEvent", property_dcid="medicalStatus", value_dcid="LiveBirth"
    ),
    ShapeSlotDefault(
        population_type="FinancialPosition",
        property_dcid="financialPositionType",
        value_dcid="AmountOutstanding",
    ),
)

# The World Bank's "publicly guaranteed" debt is the private-sector debt a public body
# guarantees, but the words alone ask for public and publicly guaranteed debt, the aggregate.
# Every IDS indicator of the guaranteed claim is the private-sector debtor's, so a question names
# the narrow category exactly when it names a debtor ("publicly guaranteed private-sector
# debt").
BROAD_READINGS: tuple[BroadReading, ...] = (
    BroadReading(
        property_dcid="guaranteeStatus",
        value_dcid="PubliclyGuaranteedClaim",
        reads_as="PublicOrPubliclyGuaranteed",
        unless_bound="idsDebtorType",
        held_with="IDSDebtorTypePrivateSector",
        note=(
            "Publicly guaranteed was read as public and publicly guaranteed debt. For "
            "private-sector debt under a public guarantee, ask for publicly guaranteed "
            "private-sector debt."
        ),
    ),
)

# The singular noun a question uses for a constraint property the code systems do not
# declare ("across all types of finance", `"held in different currencies"`). A code
# system's noun is its `CodeSystemConfig.plain_name`. A graph label
# includes its publisher's prefix ("DAC type of finance", "IDS creditor type"), and a single word
# of it names no slot, so a slot without a noun here is named by its whole label.
SLOT_PLAIN_NAMES: Mapping[str, str] = {
    "currencyOfDenomination": "currency",
    "dacTypeOfFinance": "type of finance",
    "financialFlowType": "flow type",
    "financialObligationType": "obligation type",
    "financialPositionType": "position type",
    "financingForm": "financing form",
    "financingResource": "financing resource",
    "guaranteeStatus": "guarantee status",
    "idsConcessionality": "concessionality",
    "idsCreditorType": "creditor type",
    "idsDebtorType": "debtor type",
    "includesIMFCredit": "IMF credit",
    "interestRateVariability": "interest rate variability",
    "maturityBand": "maturity",
    "netOf": "netted flow",
    "nettingBasis": "netting basis",
}

# Life expectancy is life expectancy at birth, and gross domestic product is the product of
# all economic activities. The headline indicator of each states nothing on the property, and
# the indicator stating the value covers fewer years (`LifeExpectancy_Person_0Years` runs 1980
# to 2020). A live test fails on a declaration no `StatVar` of the measure states in the graph
# (`tests/data_tools/indexes/code_index/model/test_implied_values_live.py`).
IMPLIED_VALUES: tuple[ImpliedValue, ...] = (
    ImpliedValue(
        population_type="Person",
        measured_property="lifeExpectancy",
        property_dcid="age",
        value_dcid="Years0",
    ),
    ImpliedValue(
        population_type="EconomicActivity",
        measured_property="amount",
        property_dcid="economicSector",
        value_dcid="AllEconomicActivities",
    ),
)

# The lender-named IDS debt indicator state financingResource=DebtInstrument and the debt totals
# state no financingResource, though both include debt instruments. The export refuses a
# declaration with no five-tuple where the dataset has a row stating the value and a row
# stating nothing on the property (`dfo_data_tools.indexes.code_index.exchange.loader._check_partly_stated_values`).
PARTLY_STATED_VALUES: tuple[PartlyStatedValue, ...] = (
    PartlyStatedValue(
        provenance=_IDS,
        property_dcid="financingResource",
        value_dcid="DebtInstrument",
    ),
)

# The words naming each measure class, read whole-word from a lowercase phrase or label.
# Incidence also reads from "new" followed within three tokens by "infection(s)" or
# "case(s)", as in "Number of new HIV infections per 1,000 uninfected population" and
# "Number Of New Reported Cases Of ...". A bare "cases" names no class: most "Number of X
# Cases" labels describe notified or cumulative counts. "Living with" names a population ("people
# living with HIV"), which is a prevalence only when no measure word names another class:
# "Deaths among people living with HIV" is a mortality.
MEASURE_CLASSES: tuple[MeasureClassDeclaration, ...] = (
    MeasureClassDeclaration("prevalence", re.compile(r"\bprevalence\b")),
    MeasureClassDeclaration(
        "incidence",
        re.compile(r"\bincidence\b|\bnew(?:\s+\S+){0,3}?\s+(?:infections?|cases?)\b"),
    ),
    MeasureClassDeclaration(
        "mortality", re.compile(r"\b(?:mortality|deaths|death\s+rates?|dying)\b")
    ),
    MeasureClassDeclaration("prevalence", re.compile(r"\bliving\s+with\b"), fallback=True),
)

# The words naming a statType other than measuredValue, read whole-word from a lowercase
# variable phrase: "GDP growth" asks for the growth rate.
STAT_TYPE_WORDS: tuple[StatTypeWordDeclaration, ...] = (
    StatTypeWordDeclaration(re.compile(r"\bgrowth\b"), "growthRate"),
)

# Acronyms recall confuses, expanded in the variable query before recall. GNI scores 0.6342 for
# GiniIndex_EconomicActivity. Its full term finds the aggregate. U5MR and IMR hit unrelated
# variables, while their full terms find the mortality variables. CO2's full term scores higher
# than the acronym. GDP recalls correctly without expansion. PPG recalls no variable for "debt
# service for PPG debt". Its full term finds the public and publicly guaranteed debt service
# indicator.
VARIABLE_ALIASES: Mapping[str, str] = {
    "gni": "gross national income",
    "co2": "carbon dioxide emissions",
    "u5mr": "under five mortality rate",
    "imr": "infant mortality rate",
    "ppg": "public and publicly guaranteed",
}
