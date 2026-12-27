"""Datasets manifest-warning catalogue, keyed by code to title, detail, and severity.

Warnings appear in 200 manifests. The refusal registry handles errors. The capability
version hashes this catalogue, so wording and severity changes affect it.

A new manifest raises `enrichment_unavailable`, `withheld_by_registry`, `un_system_unavailable`,
`official_donors_read` (`dfo_apis.datasets.versions.manifests.origin.official_donors_warnings`),
`currency_unmapped_omitted` and `deflator_missing_omitted` (the last two from `dfo_data_tools.materialise`), and
a group-by collapse summing rows of several reporting organisations raises `reporters_summed`,
and a frame whose rows set those of two or more of them side by side with no value adding two
raises `reporters_combined`, counted once over the frame's rows as the mint or collapse writes
them (`dfo_apis.datasets.render.reporter_counts`, `dfo_apis.datasets.frames.reporter_checks.ReporterCheck`).
An Analysis run whose sum or mean adds two places or parties that include the same amounts, or may,
raises `places_or_donors_overlap` (`dfo_apis.datasets.analysis.counted_twice`).
A build of a dataset whose definition asks for a unit that nothing converts its series to raises
`unit_not_as_stated` (`dfo_apis.datasets.serving.reads.other_amounts`), which only a dataset
with a version can meet, since a new one is refused.
`origin_catalogue_stale` goes to the manifest's `diagnostics`. `facet_default_selected`,
`stat_vars_summed` and `deflator_projected` are steps and caveats of the version's description
record (`dfo_apis.datasets.versions.manifests.description_record`), and nothing raises `revision_unavailable`. Those
four stay catalogued because stored manifests serve them: a snapshot read replays the warnings
a version was minted with. `reporters_summed` stays a warning, and the description of the
version also states it as a caveat on the step that summed (`Step.reporters_summed`).
`reporters_combined` stays a warning too, and a read of the description states it as a caveat
naming the whole frame, with the count the stored warning has
(`dfo_apis.datasets.versions.manifests.description_record.served_record`). A version minted before versions counted
their reporters gets the warning from `datasets-maintenance backfill-reporters-combined`.

The `dfo_data_tools.materialise` package keeps its warning catalogue independent, except that
`enrichment_unavailable` takes its title and detail from `dfo_data_tools.materialise.output.reshape`, which raises it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from dfo_data_tools.materialise.output.reshape import RESHAPE_CODE_CATALOGUE

REPORTERS_SUMMED = "reporters_summed"
"""The warning a group-by collapse raises when a total sums rows that two or more reporting
organisations of a dataset declaring `members_report_overlapping_accounts` filed
(`datasets_api.groupby.ReporterCheck`)."""


def reporters_summed_message() -> str:
    """The `REPORTERS_SUMMED` message, which a reader of the message alone can act on. It
    states that a figure adds the rows of several reporting organisations, the fact a reader
    acts on, and does not give any count: the warning includes it in `reporting_organisation_count`
    where it is known, and an Analysis run reads only the warning's presence on a root
    version (`analysis_roots.root_reporters_summed`)."""
    return (
        "This figure adds up transactions that several reporting organisations each report "
        "in their own accounts. Money one of them passes to another can be counted twice: "
        "once when the first reports disbursing it and again when the second reports "
        "spending it."
    )


REPORTERS_COMBINED = "reporters_combined"
"""The warning a frame raises when its rows set those of two or more reporting
organisations of a dataset declaring `members_report_overlapping_accounts` side by side and no
value adds the rows of two of them, which `REPORTERS_SUMMED` would state
(`datasets_api.reporter_counts`, `datasets_api.groupby.ReporterCheck`,
`datasets_api.analysis.framed_reporters`)."""


REPORTER_CODES = frozenset({REPORTERS_SUMMED, REPORTERS_COMBINED})
"""The reporter warnings, of which a frame raises at most one: `REPORTERS_SUMMED` already says
the frame holds the rows of several reporting organisations."""


def with_verdict_in_place(
    warnings: Sequence[Mapping[str, object]],
    verdict: Sequence[Mapping[str, object]],
    *,
    codes: frozenset[str] = REPORTER_CODES,
) -> list[Mapping[str, object]]:
    """Stored `warnings` with their warning of one of `codes`, of which a version has at most one,
    replaced by `verdict` in its place, or `verdict` last where they have none: the write of a
    verdict found again over a stored version (`maintenance`, `version_store`)."""
    held = [warning.get("code") in codes for warning in warnings]
    if not any(held):
        return [*warnings, *verdict]
    at = held.index(True)
    kept = [warning for warning, found in zip(warnings, held, strict=True) if not found]
    return [*kept[:at], *verdict, *kept[at:]]


def with_rebuilt_warnings(
    stored: Sequence[Mapping[str, object]],
    rebuilt: Sequence[Mapping[str, object]],
    *,
    reporters: bool = True,
) -> list[Mapping[str, object]]:
    """The `stored` warnings of a version with those that a build of the same frame states again
    (`rebuilt`), each in the place of the stored one: its reporter warning, unless `reporters` is
    false, and the warning that its figures are not in the unit asked for. A stored one goes where
    the build states none. Every other warning stays as it was stored."""
    unit = UNIT_NOT_AS_STATED_CODES
    now = list(stored)
    for codes in (REPORTER_CODES, unit) if reporters else (unit,):
        verdict = [warning for warning in rebuilt if warning.get("code") in codes]
        now = with_verdict_in_place(now, verdict, codes=codes)
    return now


def served_reporter_verdict(
    warnings: Sequence[Mapping[str, object]],
) -> list[Mapping[str, object]]:
    """Stored `warnings` as a read serves them, with at most one reporter warning: a
    `REPORTERS_COMBINED` beside a `REPORTERS_SUMMED` is left out, wherever either sits.
    `REPORTERS_SUMMED` says a value of the frame adds several reporting organisations, which
    `REPORTERS_COMBINED` says no value does, so the sum's verdict remains valid. An older revision's
    collapse stores both when it copies its base version's `REPORTERS_COMBINED` beside the
    `REPORTERS_SUMMED` its sum raises (`manifest.collapsed_head_manifest`)."""
    if not any(warning.get("code") == REPORTERS_SUMMED for warning in warnings):
        return list(warnings)
    return [warning for warning in warnings if warning.get("code") != REPORTERS_COMBINED]


def reporters_combined_message(count: int) -> str:
    """The `REPORTERS_COMBINED` message for a frame with the rows of `count` reporting
    organisations, the figure its `reporting_organisation_count` states."""
    return (
        f"This frame sets figures from {count} reporting organisations side by side; their "
        "accounts overlap, so do not add them together. Money one of them passes to another "
        "can appear in the figures of both."
    )


UNIT_NOT_AS_STATED = "unit_not_as_stated"
"""The warning of a version whose figures are not in the unit that its definition states, or of a
`/v2` version that puts amounts in several currencies into one figure, where nothing converts them, or
adds several years of a ratio or ratios of different wholes, whose sum is no ratio. A build of a new
one is refused."""

UNIT_NOT_AS_STATED_SEVERITY = "degraded"

UNIT_NOT_AS_STATED_CODES = frozenset({UNIT_NOT_AS_STATED, "unit_conversion_unavailable"})
"""The codes of a stored version's `UNIT_NOT_AS_STATED` warning. Versions stored before that code
have the other one until a build or a check gives the warning again. It can go once no stored version
has it."""


def stored_fault_caution(fault: str) -> dict[str, object]:
    """The `UNIT_NOT_AS_STATED` warning of a stored calculation whose steps a build refuses to
    a new one, where `fault` says what is wrong with them (`shared_amounts.STORED_FAULTS`)."""
    return {
        "code": UNIT_NOT_AS_STATED,
        "severity": UNIT_NOT_AS_STATED_SEVERITY,
        "detail": f"{fault} A new calculation that does so is refused.",
    }


CURRENCY_NOT_YET_SHARED = "currency_not_yet_shared"
"""The warning of a calculation that takes together amounts of several places in one currency, of
years before a place used it, which the publisher converted at one fixed rate."""

CURRENCY_NOT_YET_SHARED_SEVERITY = "degraded"


def currency_not_yet_shared_message(until: str) -> str:
    """The `CURRENCY_NOT_YET_SHARED` message for the places `until` names, each with the last year
    before its euro."""
    return (
        f"Some euro figures here are of years in which {until} did not use the euro yet. Each was "
        "converted at one fixed rate, so for those years the amounts do not compare the countries "
        "correctly. Amounts in US dollars do."
    )


PLACES_OR_DONORS_OVERLAP = "places_or_donors_overlap"
"""The warning an Analysis run raises when a sum or a mean adds two places or parties that include
the same amounts, such as Kenya and the World, or when it could not be checked whether they do."""


def places_or_donors_overlap_message(
    named: Sequence[str],
    *,
    shared: str | None,
    in_some_years: str | None,
    period: str,
    taken_away: bool = False,
) -> str:
    """The `PLACES_OR_DONORS_OVERLAP` message for the two places or donors `named`, `shared` a place
    or donor inside both, which is one of the two where the other includes it, and `None` where it
    is not known whether they share one. `in_some_years` is the one of the two that `shared` was in
    for some years only, or may have been where no source dates it. `taken_away` says that the
    figure takes both away, where else it adds them. `named` is empty where the check could not be
    made."""
    if not named:
        return (
            "It could not be checked whether the places or donors combined here include the same "
            "amounts, so the figure may count some amounts twice."
        )
    one, other = named
    does = "takes away" if taken_away else "adds up or averages"
    twice = "take some amounts away" if taken_away else "count some amounts"
    if shared is None:
        return (
            f"A figure here {does} {one} and {other}. It could not be checked whether "
            f"they include the same amounts, so the figure may {twice} twice."
        )
    when = f" for {period}" if period else ""
    if one == other and taken_away:
        return (
            f"A figure here takes {one}{when} away more than once, because two of the figures it "
            "takes away include it."
        )
    if one == other:
        return (
            f"A figure here counts {one}{when} more than once, because two of the figures it adds "
            "up or averages include it."
        )
    if in_some_years is not None:
        return (
            f"A figure here {does} {one} and {other}{when}. "
            f"{in_some_years} may include {shared} in some years only, so the figure may {twice} "
            "twice."
        )
    if shared in named:
        whole = other if shared == one else one
        inside = f"{whole} includes {shared}"
    else:
        inside = f"both include {shared}"
    return (
        f"A figure here {does} {one} and {other}{when}. The two overlap: {inside}, so "
        f"the same amounts are {'taken away' if taken_away else 'counted'} twice."
    )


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
