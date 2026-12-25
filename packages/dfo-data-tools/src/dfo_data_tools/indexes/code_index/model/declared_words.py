from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from dfo_data_tools.indexes.code_index.model.declarations import (
    CLIMATE_FINANCE,
    DAC1_TOTAL_ODA,
    DAC2A_TOTAL_ODA,
    IATI,
    IATI_DISBURSEMENTS_ALL,
    IDS,
)
from dfo_data_tools.indexes.code_index.model.types import (
    BroadReading,
    Concept,
    ConceptMember,
    ConceptRelation,
    ImpliedValue,
    LimitedCodes,
    MeasureClassDeclaration,
    MeasurePartitionLabel,
    MemberCodes,
    PartlyStatedValue,
    ShapeSlotDefault,
    StatTypeWordDeclaration,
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
# together they name nothing (`qualifier_lookup.cross_vocabulary_codes`), so recall does not add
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
# the binding of those aid types. CRS ODA needs no entry for "aid": its default's `when_named` has it.
# "Foreign aid" is an ordinary name for ODA, and "foreign" is in no other name of these codes.
CODE_ALSO_CALLED: Mapping[str, tuple[str, ...]] = {
    "CRSTypeOfFlow10": ("foreign aid",),
    DAC1_TOTAL_ODA: ("aid", "foreign aid"),
    "DAC2aAidType206": ("aid", "foreign aid"),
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
# (`dfo_apis.search.families.values.bound_values.elect_five_tuple_family`), so a table whose code misses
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
        source=(
            "OECD DAC: official development assistance is a concessional official flow with"
            " development as its main objective, reported as DAC1 line 1010, DAC2a aid type 206"
            " and CRS type of flow 10."
        ),
        # OECD Converged Directives, paragraphs 312, 317, 318 and 548, on disbursements: forgiven
        # principal (610) is a grant that net ODA offsets, and forgiven interest (611) and
        # capitalised interest (621) are not offset. Rescheduled principal (620) is no ODA.
        limited=(
            LimitedCodes(
                code_system="crsTypeOfFinance",
                parent="CRSTypeOfFinance600",
                counted=(
                    ("CRSTypeOfFinance610", ("gross",)),
                    ("CRSTypeOfFinance611", ("gross", "net")),
                    ("CRSTypeOfFinance621", ("gross", "net")),
                ),
                left_out=(("CRSTypeOfFinance620", ("gross", "net")),),
            ),
        ),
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
                        dataset_codes=((IATI, ("CRSTypeOfFinance400",)),),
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
    # DAC2a publishes official development assistance alone. DAC1 and DAC2b publish different figures
    # for some donors and years.
    Concept(
        id="non_export_credit_oof",
        members=(
            _one("crsTypeOfFlow", "CRSTypeOfFlow21"),
            _one("dac1AidType", "DAC1AidType200"),
            _one("dac2bAidType", "DAC2bAidType972"),
        ),
        absent=("dac2aAidType",),
        figures_differ=("dac1AidType", "dac2bAidType"),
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
# request that names the basis too (`dfo_apis.search.reading.matches.qualifier_match.declared_measures_named`):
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
        provenance=IDS,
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
