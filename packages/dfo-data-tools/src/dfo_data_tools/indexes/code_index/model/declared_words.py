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

    `label` replaces the graph name and `matchable` controls text lookup. `amount` skips text
    indexing because queries use it as a determiner. Synonyms of an alias dcid belong on the value
    it resolves to (`same_reading_as`). `named_by` texts name the value to Search's basis question
    only: the qualifier matcher reads none, so they take no span from a code.
    """

    label: str | None = None
    synonyms: tuple[str, ...] = ()
    matchable: bool = True
    same_reading_as: str | None = None
    named_by: tuple[str, ...] = ()


# Unmapped dcids keep graph names and aliases, and stay matchable.
MEASURE_VALUE_TEXT: Mapping[str, MeasureValueText] = {
    "Nominal": MeasureValueText(
        label="nominal",
        synonyms=("current prices", "at current prices", "current US dollars"),
    ),
    # Matching reads exact text and a year is not a fixed token, so "constant" alone is needed.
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
    "amountMobilised": MeasureValueText(named_by=("mobilised",)),
    # These are `named_by` and not synonyms: a bare "attributed" would match "deaths attributed to
    # air pollution", and "imputed multilateral" as a synonym would take "imputed" from
    # DAC2aAidType106.
    "attributedAmount": MeasureValueText(
        synonyms=("attributed aid", "attributed to donors"),
        named_by=("attributed", "imputed multilateral"),
    ),
}


# Exported whether or not a CRS row includes them: indicators outside the index use the price bases
# and a query names them.
DECLARED_MEASURE_VALUES: Mapping[str, tuple[str, ...]] = {
    "measurementQualifier": ("InflationAdjusted", "PurchasingPowerParity", "RealValue"),
}


# `aid` is no synonym, since qualifier matching reads text alone and would bind ODA for any phrase
# with it. "Imputed" names DAC2a's imputed multilateral line when no more specific label does, so
# DAC1's provider totals do not cover it.
CODE_SYNONYMS: Mapping[str, tuple[str, ...]] = {
    # DFO convention: the whole sector 130, broader than 13020.
    "CRSPurposeCode130": ("reproductive health",),
    "CRSTypeOfFlow10": ("development assistance",),
    # A flow type's short name prints in the answer heading, so each is also a name a query can use.
    "CRSTypeOfFlow21": ("other official flows", "OOF"),
    "CRSTypeOfFlow22": ("export credits",),
    "CRSTypeOfFlow30": ("private philanthropy", "philanthropy"),
    "CRSTypeOfFlow36": ("private FDI",),
    "CRSTypeOfFlow37": ("other private flows",),
    "DAC1AidType1820": ("refugee costs in donor countries",),
    "DAC2aAidType106": ("imputed",),
    # Matching is per vocabulary, so these read nothing on a CRS or DAC shape.
    "ClimateChangePolicyObjective": ("climate finance", "climate"),
    # ONE Data counts a project marked for both objectives once, as cross-cutting.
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
    # "commitment" and "disbursement" are left out: they name the CRS measures, and a code synonym
    # of the same text ties with the measure value in every vocabulary, so "commitments to Kenya"
    # would read a flow. IATI's five-tuple pins type 2, and "disbursements" binds its parent through
    # the declared default.
    "IATITransactionType2": ("outgoing commitment",),
    "IATITransactionType4": ("expenditure",),
    "IATITransactionType7": ("reimbursement",),
    "IATITransactionType8": ("purchase of equity", "equity"),
    "IATITransactionType10": ("credit guarantee",),
    IATI_DISBURSEMENTS_ALL: ("spending", "spend"),
}


# Code synonyms that apply only on a shape of their code system. Across all systems they name
# nothing, because beside a CRS question the bare words have other senses ("disaster risk
# mitigation").
CODE_SYNONYMS_WITHIN_VOCABULARY: Mapping[str, frozenset[str]] = {
    "ClimateChangePolicyObjective": frozenset({"climate"}),
    "AdaptationOnlyClimateChangePolicyObjective": frozenset({"adaptation"}),
    "MitigationOnlyClimateChangePolicyObjective": frozenset({"mitigation"}),
    # Read everywhere, these would bring the IATI family into "government expenditure", "health
    # spending" and CRS equity questions.
    "IATITransactionType4": frozenset({"expenditure"}),
    "IATITransactionType8": frozenset({"equity"}),
    IATI_DISBURSEMENTS_ALL: frozenset({"spending", "spend"}),
}


# Names for a code that only the closest-match test reads, exported as `CodeRow.also_called`. As a
# synonym or `when_named`, "aid" would bind DAC ODA codes for any phrase with the word.
CODE_ALSO_CALLED: Mapping[str, tuple[str, ...]] = {
    "CRSTypeOfFlow10": ("foreign aid",),
    DAC1_TOTAL_ODA: ("aid", "foreign aid"),
    "DAC2aAidType206": ("aid", "foreign aid"),
}


# Synonyms `_strip_measure_words` keeps whole, casefolded, because the measure word inside names no
# measure: "net" in "social safety nets" is no netting basis.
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
    return ConceptMember(
        codes=tuple(MemberCodes(code_system=system, codes=values) for system, values in codes),
        relation=relation,
    )


def _one(code_system: str, *codes: str, relation: ConceptRelation = "exact") -> ConceptMember:
    return _member((code_system, codes), relation=relation)


_DAC_AID_TYPES = ("dac1AidType", "dac2aAidType", "dac2bAidType")


# Concepts the tables state in their codes, each code system once, used to translate bound codes
# between tables' vocabularies. The export shares the labels and synonyms of single-code `exact`
# members, and the family election compares the phrases each table reads, so a table whose code
# misses a text loses every question naming it.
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
        # OECD Converged Directives, paragraphs 312, 317, 318, 548: forgiven principal is offset in
        # net ODA, forgiven and capitalised interest are not, rescheduled principal is no ODA.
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
    # DAC2a's grants include debt forgiveness and its loans rescheduled debt, which the CRS files
    # under debt relief, so both CRS members are `narrower`. Both count equity (500, 217) as loans.
    # Only IATI defines the withdrawn loan type 400, so the member ties it to IATI. DAC1 splits
    # grants and loans with no total, so it has no counterpart.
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
    # DAC1 includes humanitarian aid only for the West Bank and Gaza Strip.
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
    # DAC1 and DAC2b publish different figures for some donors and years.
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
    # The CRS and DAC1 members leave out private sector instrument flows (260).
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
    # CRS purpose 600 adds debt management and swaps to what the DAC tables count as debt relief.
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


# The graph has no `shortName` on these codes. A graph `shortName`, where one exists, wins.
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
    # Reads after "for" in a heading.
    "AdaptationOnlyClimateChangePolicyObjective": "adaptation only",
    "MitigationOnlyClimateChangePolicyObjective": "mitigation only",
    "CrossCuttingClimateChangePolicyObjective": "adaptation and mitigation",
    "UnspecifiedClimateChangePolicyObjective": "an unspecified objective",
    # A bound IATI type is the measure label, so each short name is a noun.
    "IATITransactionType2": "outgoing commitments",
    "IATITransactionType3": "type 3 disbursements",
    "IATITransactionType4": "expenditure",
    "IATITransactionType7": "reimbursements",
    "IATITransactionType8": "purchases of equity",
    "IATITransactionType10": "credit guarantees",
    IATI_DISBURSEMENTS_ALL: "disbursements",
    # Finance types read after "as" in a heading.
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


# A label keys a measure partition, and `label_for_pairs` picks the most specific.
# `measurementQualifier` stays outside the key, as no label states the price basis. Definitions
# restate the OECD's DAC Glossary, ODA definition and mobilisation standard.
_MOBILISED = (
    "Finance from private sources that official development finance interventions, such as "
    "guarantees, syndicated loans and direct investment, mobilise for a project"
)


_CLIMATE = (("climatePolicyObjective", CLIMATE_FINANCE),)


# Climate definitions leave out how much of a project each table counts: dataset descriptions state
# it.
_CLIMATE_TARGET = "for activities that target climate change adaptation or mitigation"


_ATTRIBUTED_CLIMATE = (
    "A provider's share of the climate finance that development banks and climate funds {verb}, "
    "in proportion to its core contributions to them"
)


MEASURE_PARTITION_LABELS: tuple[MeasurePartitionLabel, ...] = (
    # Climate tables share partitions with the CRS, DAC and imputed tables, so their labels key on
    # the objective too.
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
    # A gross or net partition matches its more specific label.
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
        # These rows are all gross disbursements of one aid type, so the aid type is the measure's
        # name.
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


# Nouns for IDS and WEO measures, which no partition covers, since the graph name includes the unit.
# Each keys on exact five-tuple and constraint values. A noun keyed on a price basis or
# `currencyConversionBasis` states it in its name, so plain "GDP" answered at PPP departs. No entry
# keys on `financialFlowType = Disbursement` alone, which CRS disbursements share. A noun applies to
# every measure whose pairs contain its key, so its `definition` states only what the key states,
# following the publisher's indicator note.
_POPULATION = "populationType"


_PROPERTY = "measuredProperty"


_STAT_TYPE = "statType"


_GDP_BASIS = (
    ("productTaxBasis", "IncludingProductTaxes"),
    ("fixedCapitalConsumptionBasis", "GrossOfFixedCapitalConsumption"),
)


# It names no sector, so it applies to the sector indicator the WDI noun also names.
_GDP_DEFINITION = (
    "The total income earned through the production of goods and services in an economy "
    "during a period, measured by what is spent, earned or produced."
)


# A heading reads the graph name where no noun covers an indicator.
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
    # An IDS `netOf` nets either principal repayments or principal and interest.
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
    # The shared entry names a pair of the four IMF-credit variables.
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
        # A heading names the price basis in its unit, so the label leaves it out.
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
        # The graph names this indicator by its property, which the sentence cannot promote.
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
    # The graph has World Bank GNI only at PPP. With no denominator key, the noun names both twins.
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


# A birth is a live birth. Debt named without a flow word is the stock outstanding.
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


# "Publicly guaranteed" alone asks for the public and publicly guaranteed aggregate. The narrow
# World Bank category applies only when a debtor is named.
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


# The noun a question uses for a constraint property no code system declares. Graph labels have
# publisher prefixes, so a slot without a noun is named by its whole label.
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


# The headline indicator states nothing on the property, and the one stating the value covers fewer
# years. A live test fails on a declaration no `StatVar` states in the graph.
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


# The lender-named IDS debt indicators state `financingResource=DebtInstrument` and the debt totals
# state none, though both include debt instruments.
PARTLY_STATED_VALUES: tuple[PartlyStatedValue, ...] = (
    PartlyStatedValue(
        provenance=IDS,
        property_dcid="financingResource",
        value_dcid="DebtInstrument",
    ),
)


# The words naming each measure class, read whole-word. "Living with" names a population, which is a
# prevalence only when no measure word names another class. A bare "cases" names no class.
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


STAT_TYPE_WORDS: tuple[StatTypeWordDeclaration, ...] = (
    StatTypeWordDeclaration(re.compile(r"\bgrowth\b"), "growthRate"),
)


# Acronyms recall confuses, expanded in the variable query before recall.
VARIABLE_ALIASES: Mapping[str, str] = {
    "gni": "gross national income",
    "co2": "carbon dioxide emissions",
    "u5mr": "under five mortality rate",
    "imr": "infant mortality rate",
    "ppg": "public and publicly guaranteed",
}
