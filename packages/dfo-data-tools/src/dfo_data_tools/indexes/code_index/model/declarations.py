"""The authored declarations the code index export reads.

Code systems, datasets, party kinds and total groups, the private providers, the
whole-population totals, measure axes, labels and nouns, synonyms, concept groups, slot plain
names, shape slot defaults, broad readings, implied values, measure classes and variable
aliases. The export (`dfo_data_tools.indexes.code_index.exchange.export`) reads them beside the graph. Nothing here reads the
graph or imports a script, so a build that has no graph client can load them.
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
    """A parent code DFO declares in a code system whose graph enum has none for `children`.

    The export writes it as a code row of the system with no `classificationCode`, named
    `name`, and gives each of `children` it as their parent, as a graph `specializationOf`
    arc would. `definition` is the sentence that says what the code means. While the graph
    has no node of `dcid`, the export writes this row. Once the graph enumerates a node of
    `dcid` whose children are exactly `children`, the graph's row is the parent, with the
    graph's name and definition, and the declaration may stay or go. A node of `dcid` with
    other children, or a graph parent of one of `children`, is refused
    (`dfo_data_tools.indexes.code_index.exchange.export_codes.DECLARED_PARENT_IN_GRAPH`).

    `named_for` is the child whose measure the parent's name means, `None` when it means
    the sum alone. A part binding the parent states the children its data sums
    (`dfo_apis.search.retrieval.units.departures` `codes_summed`), unless that data has `named_for` alone,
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

    `table_local`, `nested_within` and `not_stated` reach the declaration when the index loads
    (`dfo_data_tools.indexes.code_index.exchange.loader.parse_index`, `CodeSystemDeclaration.table_local`,
    `CodeSystemDeclaration.nested_within`, `CodeSystemDeclaration.not_stated`), so a deploy
    changes them without a new release. The
    export and the loader refuse a `nested_within` pair naming a code the system does not
    list. A `not_stated` code the index has no row of stays declared, since no row then has it.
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
# The graph's IATI Dataset node. Its member provenances, one per publisher, are the provenances
# whose `isPartOf` names it (`dfo_data_tools.indexes.code_index.exchange.export.resolve_dataset_members`).
IATI = "dataset/InternationalAidTransparencyInitiative"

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
LISTED_DATASETS: tuple[str, ...] = (IDS, _WEO)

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

# The CRS's own codes for aid whose sector the provider does not name: "Unallocated / Unspecified"
# and, below it, "Sectors not specified".
_CRS_UNSPECIFIED_PURPOSES = ("CRSPurposeCode998", "CRSPurposeCode99810")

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
        declared_by_every_statvar_of=(CRS, _IMPUTED_MULTILATERAL_SECTORS, IATI),
        plain_name="sector",
        house_case="sector",
        # The CRS tags climate finance with its Rio markers, which the pipeline drops, and no
        # purpose code names it, so a question naming climate on a CRS shape refuses the
        # qualifier.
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
        not_stated=frozenset({_CRS_NOT_REPORTED_FLOW}),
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
        declared_by_every_statvar_of=(IATI,),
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
ABSENT_YEARS_READ_ZERO: frozenset[str] = frozenset(
    {CRS, _IMPUTED_MULTILATERAL_SECTORS, IATI, DAC1, DAC2A, _DAC2B}
)
"""The datasets in which a year without a row counts as zero in an average over years, where the
donor reported in that year.

This asks another question than `DatasetDeclaration.absent_observation`, which says whether a code
that a sum lacks is zero. In DAC1 a donor with no row for debt relief in a year gave none, so its
average over years counts that year as zero. A total over aid types that lacks one of them may lack
a part the donor never reported, so DAC1 reads an absent code as unknown. A calculation of `/v2`
alone reads this, and no release holds it. A dataset not named here, such as climate finance or
debt, keeps an average over the years with a row."""
OECD_AID_TABLES: frozenset[str] = frozenset({CRS, DAC1, DAC2A, _DAC2B})
"""The tables of aid that the OECD publishes. A recipient that is thin in one of them, with a gap at
either end, has the years of the others, so what a year without a row says of it reads them all."""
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
        datasets=(CRS, DAC1, DAC2A, _DAC2B, IATI),
        caveats={IATI: ("overlapping_reporters",)},
        scopes={DAC2A: "oda", _DAC2B: "official_non_concessional_flows"},
    ),
)


# The published totals and their parts (`DeclaredPartition`), which decide whether a sum of two
# series counts an amount twice (`dfo_data_tools.indexes.code_index.model.series_relations`). A
# `refuses_in` dataset is one whose published figures show each part inside its total. A row
# refuses only where its `source` cites the publisher's definition. A new partition is a row here.
PARTITIONS: tuple[DeclaredPartition, ...] = (
    # Net loans are negative where repayments exceed new lending, so a part may be larger in size
    # than the total that includes it. The total has capital subscriptions and recoveries too, so
    # the two parts are not all of it.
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
    # A DAC table's line that states no type of finance is the line's total. The directives say so of
    # DAC1's gross disbursements and commitments alone, so its net amounts and the lines of DAC2a
    # and DAC2b give a caution.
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
    # The OECD's climate-related development finance publishes the total and the first three parts.
    # The figures of the UNFCCC reports have no split by objective.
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


# What the publisher puts under bilateral ODA (1015) in DAC1, by the code of the line that holds it.
# The paragraphs are those of DCD/DAC(2026)14. The first field says that the definition gives the
# line as the sum of the codes. It adds up each column, and a column of net amounts has recoveries,
# repayments and offsetting entries as negative amounts, so a row holds on one basis alone.
#
# In the net figures the lines add up to 1015 in 346 of 423 cases of a donor and year for 2010 to
# 2017, and 51 of the rest publish no line. From 2018 they nearly always do with private sector
# instruments, as flows (11030) or, from 2023, as grant equivalents (11040). With the unassigned aid
# (99999) the gross lines do in most cases for 1995 to 2009 and in few before, where the definitions
# alone put a line inside the total. No gross line exceeds it. The committed cost of donor experts
# (1301) does twice, and a net line can, since repayments on other lines lower the total.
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

# The groups of the World Bank's debt codes: the property, the group, the codes in it, and the
# definition that says so. No definition says what multilateral creditors include, so the regional
# development banks (RDB) and other multilateral creditors (MOTH) have no row. Nor have commercial
# banks and other creditors (PNGC), which the page 6 figure lists for private nonguaranteed debt.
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

# The lines whose definition puts them in another line, though they may overlap one another. That of
# the DAC2a lines speaks of bilateral aid only, so for another donor they give a caution. Net debt
# relief (255) has no row, as no definition says where it lies: DAC2a publishes it net of offsetting
# entries, so it need not lie in gross ODA. Nor have the DAC1 lines that no definition puts in a sum:
# the memo items 1614, 1640 and 1826, private sector instruments as flows (11018, 11023, 11024 and
# 11030), 11026, and the unassigned aid of earlier years (99999).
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


# What the years of a series add up to (`DeclaredTiming`). A measure with no row here is not known to
# be a flow, so a sum of its years gives a caution, and money at one date refuses it.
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
"""The units of an amount of money in a World Bank code: current and constant US dollars, and
current and constant local currency."""

WORLD_BANK_RATES = frozenset({"EMPL", "FM", "PC", "PCAP", "PCD", "XD", "ZG", "ZS"})
"""What a World Bank code has where the series is a share, a rate, an index or an amount for each
person or worker, whatever else it has."""

# The World Bank's codes by what their topic and subject count (`CodedTiming`): the national
# accounts (NE, NV, NY), the balance of payments (BM, BN, BX), trade (TM, TX), aid, taxes,
# spending and debt service in a period, and debt and reserves at the end of one.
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
"""The gross domestic product, the gross national income, the population, and the exports of goods
and services. The exports are those of the balance of payments, without and with the primary income
that debt service is divided by, and those of the national accounts."""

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

# The totals of external debt and of its service, by any debtor and creditor, maturity, guarantee
# and terms. Arrears and undisbursed amounts are of other position types, and in neither.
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


# The debt codes that share no amount (`DeclaredSeparate`). Two of the World Bank's codes for other
# creditors have no row beside their siblings: "commercial banks and other creditors" (PNGC) may
# include banks and suppliers, and "other multilateral" (MOTH) may include regional banks.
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


# The properties whose values give one flow in several forms (`DeclaredForms`).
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
# publish as a provider, differs from the sum over the DAC's members where members report late, and
# the least developed countries' total counts Laos, which left the group in November 2026.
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
    "UNLeastDevelopedCountries": TotalGroup("groups/UN.LDC", sums_members=False),
    "WorldBankHighIncome": TotalGroup("groups/WB.IncomeGroup.High"),
    "WorldBankLowIncome": TotalGroup("groups/WB.IncomeGroup.Low"),
}

# The parties a total counts that neither its group nor its residuals list, by total. The OECD
# codelist of providers types Romania as a DAC member
# (`dfo-pipelines/dbt/seeds/oecd/dac_codelists/dac_donor_code_codelist.csv`, code 77), and DAC
# countries, total exceeds the sum of the group's members by Romania's figure in every year
# Romania reports: DAC1 net ODA, 2008 to 2024. In DAC2A net ODA from DAC countries the East African
# Community (1966 to 1988) and the Indus Basin Development Fund (1966 to 1993) are likewise the
# whole of what the totals below exceed their members by. DAC2A's total for the least developed
# countries exceeds the 43 members by the amount of Laos in every year from 2010 to 2024. A check of whether a sum counts a
# party twice reads these. Search does not, so a question about a group keeps the group's members.
PARTIES_COUNTED_IN_TOTALS: Mapping[str, tuple[str, ...]] = {
    "DACAfrica": ("EastAfricanCommunity",),
    "DACAsia": ("IndusBasinDevelopmentFund",),
    "DACCountriesTotal": ("country/ROU",),
    "DACEasternAfrica": ("EastAfricanCommunity",),
    "DACSouthAndCentralAsia": ("IndusBasinDevelopmentFund",),
    "DACSouthOfSahara": ("EastAfricanCommunity",),
    "UNLeastDevelopedCountries": ("country/LAO",),
}

# Private providers of development finance by `dacCode` and party. The OECD DAC codelist
# (`dfo-pipelines/dbt/seeds/oecd/dac_codelists/dac_donor_code_codelist.csv`) types 48 providers
# `Private donor`, codes 1601 to 1650, and the graph types them `Organization` like any
# multilateral, so the table is the only record of the grouping until the ontology types them. A
# listed party takes the class `private` (`PartyRow.party_class`). Every other party is `official`.
# A listed party keeps the kind `party` its types give. 46 of the 48 codes name a
# party a declared dataset publishes. Code 1645 (CHANEL Foundation) has no graph node, and 1649
# (`NovoNordiskFoundation`) has one that no dataset publishes;
# `dfo_data_tools.indexes.code_index.exchange.export_codes.check_private_providers` aborts the export when either, or any other code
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
