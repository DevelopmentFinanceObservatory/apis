"""Datasets manifest-warning catalogue. The capability version hashes it.

Codes that no new manifest raises stay listed, because a snapshot read replays stored warnings.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from dfo_data_tools.materialise.output.reshape import RESHAPE_CODE_CATALOGUE

REPORTERS_SUMMED = "reporters_summed"


def reporters_summed_message() -> str:
    """States no count: the warning has it in `reporting_organisation_count` where known."""
    return (
        "This figure adds up transactions that several reporting organisations each report "
        "in their own accounts. Money one of them passes to another can be counted twice: "
        "once when the first reports disbursing it and again when the second reports "
        "spending it."
    )


REPORTERS_COMBINED = "reporters_combined"
"""Rows of several reporting organisations sit side by side and no value adds two of them."""


REPORTER_CODES = frozenset({REPORTERS_SUMMED, REPORTERS_COMBINED})
"""A frame raises at most one of these."""


def with_verdict_in_place(
    warnings: Sequence[Mapping[str, object]],
    verdict: Sequence[Mapping[str, object]],
    *,
    codes: frozenset[str] = REPORTER_CODES,
) -> list[Mapping[str, object]]:
    """Stored `warnings` with their warning of one of `codes` replaced by `verdict`, or `verdict`
    added last.
    """
    held = [warning.get("code") in codes for warning in warnings]
    if not any(held):
        return [*warnings, *verdict]
    at = held.index(True)
    kept = [warning for warning, found in zip(warnings, held, strict=True) if not found]
    return [*kept[:at], *verdict, *kept[at:]]


def served_reporter_verdict(
    warnings: Sequence[Mapping[str, object]],
) -> list[Mapping[str, object]]:
    """A `REPORTERS_COMBINED` beside a `REPORTERS_SUMMED` is left out, since the sum's verdict is
    the valid one. An older revision's collapse stores both.
    """
    if not any(warning.get("code") == REPORTERS_SUMMED for warning in warnings):
        return list(warnings)
    return [warning for warning in warnings if warning.get("code") != REPORTERS_COMBINED]


def reporters_combined_message(count: int) -> str:
    return (
        f"This frame sets figures from {count} reporting organisations side by side; their "
        "accounts overlap, so do not add them together. Money one of them passes to another "
        "can appear in the figures of both."
    )


UNIT_NOT_AS_STATED = "unit_not_as_stated"
"""Figures are not in the stated unit, mix currencies, or sum ratios. A new build is refused."""

UNIT_NOT_AS_STATED_SEVERITY = "degraded"

UNIT_NOT_AS_STATED_CODES = frozenset({UNIT_NOT_AS_STATED, "unit_conversion_unavailable"})
"""Versions stored before `UNIT_NOT_AS_STATED` have the other code. Drop it once no stored version
has it.
"""


def stored_fault_caution(fault: str) -> dict[str, object]:
    return {
        "code": UNIT_NOT_AS_STATED,
        "severity": UNIT_NOT_AS_STATED_SEVERITY,
        "detail": f"{fault} A new calculation that does so is refused.",
    }


CURRENCY_NOT_YET_SHARED = "currency_not_yet_shared"
"""Amounts from before a place used the currency, converted by the publisher at one fixed rate."""

CURRENCY_NOT_YET_SHARED_SEVERITY = "degraded"


def currency_not_yet_shared_message(until: str) -> str:
    return (
        f"Some euro figures here are of years in which {until} did not use the euro yet. Each was "
        "converted at one fixed rate, so for those years the amounts do not compare the countries "
        "correctly. Amounts in US dollars do."
    )


PLACES_OR_DONORS_OVERLAP = "places_or_donors_overlap"
"""A sum or mean adds places or parties that include the same amounts, such as Kenya and the World,
or this could not be checked.
"""


DATASETS_WARNING_CATALOGUE: dict[str, tuple[str, str, str]] = {
    "revision_unavailable": (
        "Revision Unavailable",
        "No live revision endpoint is available; graph_revision and source_revisions "
        "are a fixed sentinel, and a drift check against them cannot detect an "
        "upstream refresh mid-materialisation.",
        "info",
    ),
    "enrichment_unavailable": (*RESHAPE_CODE_CATALOGUE["enrichment_unavailable"], "info"),
    "facet_default_selected": (
        "Facet Default Selected",
        "An unbound facet axis had more than one candidate value, DFO precedence did "
        "not decide between them, and this deployment's default policy chose one by "
        "the bound places or role tuples it covers, then the requested years it "
        "covers, then observation count, then recency, then a deterministic tie-break.",
        "warn",
    ),
    "deflator_projected": (
        "Deflator Projected",
        "A converted observation's exchange rate or price deflator at the observation "
        "year or the base year came from a projection facet rather than an actual.",
        "info",
    ),
    "currency_unmapped_omitted": (
        "Currency Unmapped Omitted",
        "A conversion into each entity's own currency left out the rows of the entities "
        "that no single currency names through nationalCurrencyOf; the warning counts them "
        "and carries the refs of the first ten.",
        "warn",
    ),
    "deflator_missing_omitted": (
        "Deflator Missing Omitted",
        "A constant-price conversion left out each entity's rows in the years the deflator "
        "table holds no value for it, and every row of an entity it holds no value for in "
        "the base year; the warning counts them and carries the refs of the first ten.",
        "warn",
    ),
    "stat_vars_summed": (
        "StatVars Summed",
        "The series sums observations from more than one StatVar in the requested "
        "family, and carries the family's reference as its stat_var.",
        "info",
    ),
    "withheld_by_registry": (
        "Withheld By Registry",
        "A series came back empty because every facet for it sits under a provenance "
        "the origin registry does not admit; the warning names those provenances.",
        "warn",
    ),
    "un_system_unavailable": (
        "UN System Unavailable",
        "The UN System Data Commons did not answer for part of the request: either the "
        "resolve, so the answer holds no UN candidates, or reads for named places, so the "
        "answer holds no UN data for the places the warning names.",
        "warn",
    ),
    REPORTERS_SUMMED: (
        "Reporters Summed",
        "The figure sums transactions that several reporting organisations each report, so "
        "money one organisation passes to another can be counted again when the second "
        "reports spending it.",
        "warn",
    ),
    REPORTERS_COMBINED: (
        "Reporters Combined",
        "The frame sets figures from two or more reporting organisations side by side whose "
        "accounts overlap, so money one organisation passes to another can appear in the "
        "figures of both, and adding the figures together can count it twice.",
        "warn",
    ),
    PLACES_OR_DONORS_OVERLAP: (
        "Places Or Donors Overlap",
        "The figure adds up, averages or takes away two places or donors that include the same "
        "amounts, such as a country and a region it is in, so those amounts are counted or taken "
        "away twice, or it may do so: one was in the other in some years only, or it could not be "
        "checked.",
        "warn",
    ),
    "official_donors_read": (
        "Official Donors Read",
        "Private donors that report to this table, such as foundations, are left out because "
        "they report private development finance, which is outside official finance.",
        "info",
    ),
    UNIT_NOT_AS_STATED: (
        "Unit Not As Stated",
        "The dataset asks for a unit that its series cannot be converted to, such as current US "
        "dollars for a series in purchasing-power dollars. Its figures are in the unit the warning "
        "names.",
        UNIT_NOT_AS_STATED_SEVERITY,
    ),
    "origin_catalogue_stale": (
        "Origin Catalogue Stale",
        "The loaded origin catalogue is more than 14 days old.",
        "warn",
    ),
}
