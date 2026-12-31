from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Literal

from pydantic import (
    Field,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)
from pydantic.json_schema import SkipJsonSchema

from dfo_apis.search.models.terms.base import ROW_IDENTITY, StrictModel
from dfo_apis.search.models.terms.entity import is_none
from dfo_apis.search.models.terms.grammar import HeldKind, TimeWindow
from dfo_apis.search.models.terms.vocab import RoleAxis

# ---------------------------------------------------------------------------
# Coverage arms
# ---------------------------------------------------------------------------


class BreadthDim(StrictModel):
    """One breadth dimension with its cardinality."""

    label: str = Field(description="the dimension, e.g. providers, years, methods, sources")
    count: int = Field(description="e.g. 36, 22, 3")
    residual_count: int | None = Field(
        default=None,
        exclude_if=is_none,
        description=(
            "on an open role's dimension, how many of `count` are residual members "
            "(party_kind residual), counted as RoleAxisFact.residual_count counts them, so "
            "count minus residual_count counts the countable parties. Absent on every other "
            "dimension and where the role holds no residual member"
        ),
    )


class ReportedShare(StrictModel):
    """How much of a partly reported year its source has reported so far, against the
    year before it."""

    basis: Literal["value", "series"] = Field(
        description=(
            "'value': the year's summed reported value over the year before's, 0 or more "
            "and above 1 when the year already exceeds the year before; 'series': the "
            "series holding the year over those holding the year before"
        )
    )
    share: float = Field(description="the share reported so far, e.g. 0.12")
    against: int = Field(description="the year compared with, the year before")


class HeldBack(StrictModel):
    """One run of years a read holds back unless its window opts in to them
    (`TimeWindow.include`): a source's partly reported period, or the projections
    continuing a series past its newest actual year."""

    kind: HeldKind = Field(
        description=(
            "'partial': years the source has reported only in part; 'projected': "
            "projected years after the newest actual year"
        )
    )
    served: bool = Field(
        description=(
            "true when the request's window opted in and these years are in the answer; "
            "false when the answer leaves them out"
        )
    )
    source: str = Field(description="the provenance dcid that marks or continues these years")
    source_name: str | None = Field(
        description="the provenance's display name, e.g. 'OECD CRS'; null when unknown"
    )
    start_year: int = Field(description="the first year of the run")
    end_year: int = Field(description="the last year of the run")
    reported_share: ReportedShare | None = Field(
        description=(
            "for a partial run, how much of its first year is reported so far, when known; "
            "null for a projected run"
        )
    )


def _is_empty(value: object) -> bool:
    return not value


_HELD_BACK_DESCRIPTION = (
    "every run of partly reported or projected years the answer's sources hold, whatever "
    "the request's window. Each states whether the answer serves them (`served`, when the "
    "window's `include` names their kind and the window holds a year of them) or leaves "
    "them out; absent when the sources hold none"
)


class CoverageExact(StrictModel):
    """Observation footprint with an exact count for its resolved window."""

    kind: Literal["exact"] = Field(default="exact", description="coverage kind discriminator")
    has_data: bool = Field(
        description=(
            "whether the exact observation_count has observations in the resolved window, "
            "or in full history when window is absent"
        )
    )
    observation_count: int = Field(
        description=(
            "exact distinct (date, facet) observation pairs for resolved stat_vars and "
            "entities in the resolved window, or full history when window is absent. "
            "A role-bearing series holds one observation per year, so a bulk read counts "
            "its years with data"
        )
    )
    evidence: Literal["facet_metadata", "observed"] = Field(
        default="facet_metadata",
        description=(
            "provenance of observation_count. 'facet_metadata': the count comes from the "
            "graph's facet index and no observation series was delivered for this spec in "
            "this payload. 'observed': a preview series was delivered for this spec in this "
            "payload, and observation_count is still the facet-index count, now backed by "
            "fetchable data. A streaming response's `response` event ships before any "
            "observation fetch, so it always carries 'facet_metadata'; its trailing "
            "`observations` event carries the series. dfo-apis wire field outside the "
            "spec-kit contract."
        ),
    )
    dimensions: list[BreadthDim] | None = Field(
        default=None,
        description=(
            "optional per-facet breadth dimensions; the observations dimension is "
            "window-narrowed to agree with observation_count when window is set, "
            "lifetime otherwise"
        ),
    )
    window: TimeWindow | None = Field(
        default=None, description="the date window this count applies to"
    )
    held_back: list[HeldBack] | None = Field(
        default=None, exclude_if=_is_empty, description=_HELD_BACK_DESCRIPTION
    )


class CoverageBreadth(StrictModel):
    """Observation footprint expressed as structured breadth dimensions."""

    kind: Literal["breadth"] = Field(default="breadth", description="coverage kind discriminator")
    has_data: bool = Field(description="whether the region has any observations")
    dimensions: Annotated[list[BreadthDim], Field(min_length=1)] = Field(
        description="non-empty on breadth; structured dimension counts"
    )
    window: TimeWindow | None = Field(
        default=None, description="the date window this breadth applies to"
    )
    held_back: list[HeldBack] | None = Field(
        default=None, exclude_if=_is_empty, description=_HELD_BACK_DESCRIPTION
    )


class CoverageBare(StrictModel):
    """Observation footprint with no count or dimensions; an honest could-not-count."""

    kind: Literal["bare"] = Field(default="bare", description="coverage kind discriminator")
    has_data: bool = Field(description="whether the region has any observations")
    window: TimeWindow | None = Field(default=None, description="the date window, when known")
    held_back: list[HeldBack] | None = Field(
        default=None, exclude_if=_is_empty, description=_HELD_BACK_DESCRIPTION
    )


Coverage = Annotated[
    CoverageExact | CoverageBreadth | CoverageBare,
    Field(discriminator="kind"),
]


type PartiesByYear = Mapping[int, Mapping[RoleAxis, frozenset[str]]]
"""The parties with data on each flow axis, by calendar year."""


class HeadlineYear(StrictModel):
    """The exact counts for one calendar year of a role-bearing answer's served
    population: observations and series with an observation in it, and how many
    distinct dcids each role carries. A year with no data counts zero."""

    year: int = Field(description="the calendar year these counts are for")
    observations: int = Field(description="exact observation count across served series in year")
    series: int = Field(description="exact series count with an observation in year")
    role_counts: dict[str, int] = Field(
        description=(
            "distinct dcid count per role active in year, keyed by the graph's own role "
            "property dcid; a role with no dcid in the year is absent"
        )
    )


class MissingYear(StrictModel):
    """The series a `latest` answer reads that its cross-section leaves out of the year its
    headline counts: how many, and the oldest and newest of their own latest years before
    that year (`dfo_data_tools.indexes.series_coverage.reads.latest.missing_year`). A series with a gap at that year
    counts at its newest year before it, and one whose only values are after it is left
    out, so `end_year` is always before the headline's year."""

    series: int = Field(description="how many series hold no value in the headline's year")
    start_year: int = Field(
        description="the oldest of those series' own latest years before the headline's year"
    )
    end_year: int = Field(
        description="the newest of those series' own latest years before the headline's year"
    )


class Headline(StrictModel):
    """The exact, one-year summary of a role-bearing answer's own served
    population: the year `CoverageIndex.headline` (series_coverage) heads the
    answer with, whether that year was the one the question named, the exact
    observation and series count in that year alone, and how many distinct dcids
    each role carries in it. `dfo_data_tools.indexes.series_coverage.index.Headline`'s own docstring is
    the source of truth for why `observations` and `series` are always equal
    under this schema.

    The counts are those of the year the answer's read plan serves. Under a `latest`
    window that is the one year its variables elect together
    (`CoverageIndex.elected_family_year`), which
    the preview and a mint of the Spec serve too. Under a named window it is the latest
    year with data in that window, so a question naming 2015 to 2020 counts the latest
    of those years with data. `named_window` carries the years it named.

    Attached to every role-bearing answer (named-destination confirmed and
    open-axis discovered alike), never to a non-role-bearing one: coverage
    only exists for role-bearing series (dfo_data_tools.indexes.series_coverage.schema's own scope
    note), and computing this is a free in-memory bitmask operation, not a
    network read, so there is no population-size reason to withhold it from
    a narrow answer the way the per-series preview stays capped at 20
    regardless of how broad the answer is.
    """

    year: int = Field(
        description=(
            "the year the counts are for. For a latest window it is the elected year: of "
            "the three calendar years ending at the newest year a variable's series hold, "
            "at or before the year the coverage artifact was built, the newest one that at "
            "least half as many series hold as the fullest of the three, and with several "
            "variables the newest year any of them elects. When the preview finds no row in "
            "that year and serves the newest period across the read, it is that period's "
            "year, the counts are its series' and `recent_years` end at it; a streamed "
            "answer states that headline in its trailing observations event. A bulk preview "
            "in the `fixed` order reads no other period, so there the elected year stays "
            "unconfirmed: the preview serves nothing and coverage `evidence` is not "
            "`observed`. For a named window it is the "
            "latest year any served series has an observation inside the window"
        )
    )
    year_named: bool = Field(
        description=(
            "whether the request itself named a year or a range of years, rather than "
            "defaulting to one, independent of whether those years include the shown `year`"
        )
    )
    named_window: TimeWindow | None = Field(
        default=None,
        description=(
            "the year or years the request named: equal bounds for one year, an absent "
            "bound for an open range; null when no year was named. The counts are for "
            "`year` alone, whatever this window holds"
        ),
    )
    observations: int = Field(description="exact observation count across served series in year")
    series: int = Field(description="exact series count with an observation in year")
    role_counts: dict[str, int] = Field(
        description=(
            "distinct dcid count per role active in year, keyed by the graph's own role "
            "property dcid (e.g. financingProvider, financingRecipient) -- never by a "
            "donor/recipient label, so the wire stays aligned with Data Commons' own names"
        )
    )

    recent_years: list[HeadlineYear] = Field(
        min_length=1,
        description=(
            "the counts for three calendar years, newest first, so a newest year with far "
            "fewer series than the years before it reads as incomplete. For a latest window "
            "they are raw counts over every series the answer holds, ending at the newest "
            "year any of them holds at or before the year the coverage artifact was built, or "
            "at the newest year any holds when none holds a year that early; `year` is one of "
            "the three: the newest year a variable heads, which is the year it elected or, for "
            "a variable that elects none, its newest year at or "
            "before the build year. When no variable holds a year that early, each heads its "
            "newest year. `observations`, `series` and `role_counts` count only the variables "
            "heading it. For a named window they end at "
            "`year`, the first entry repeats `observations`, `series` and `role_counts`, and "
            "the earlier years count whether or not `named_window` reaches them. A year with "
            "no data is kept with zero counts. The list stops at the first year the coverage "
            "artifact represents, so it can hold fewer than three entries"
        ),
    )

    missing_year: MissingYear | None = Field(
        default=None,
        exclude_if=is_none,
        description=(
            "for a latest window, the series the answer reads with no value in `year` and "
            "the span of their own latest years before it, so '2023 is the latest year with "
            "data for 294 of 535 series; 241 others end between 2015 and 2022' can be "
            "stated. A series the preview did not serve in `year` counts, dated by the "
            "coverage index; one with values only after `year` does not. Absent when every "
            "series holds `year` and for a named window"
        ),
    )
    recent_parties: SkipJsonSchema[dict[int, dict[RoleAxis, int]] | None] = Field(
        default=None,
        exclude=True,
        description=(
            "how many members each flow axis has with data in each of three calendar years, "
            "by year, newest first, counted over every pair the answer's variables have at "
            "its places, whether or not its window reaches the year: for a latest window "
            "ending at the newest year with data, otherwise at `year`. Each year counts its "
            "members as `RoleAxisFact.member_count` does, without the group totals, or the "
            "totals alone where it has nothing else. A year beside `year` in which the dataset "
            "has a member the count lacks has no entry, nor has a year or an axis with no "
            "known member, so no count is 0. None where they were not counted. Only the "
            "engine sets it, and a dump carries it only under the `ROW_IDENTITY_CONTEXT` "
            "serialisation context"
        ),
    )

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler, info: SerializationInfo):
        # Left unannotated for the reason `PartSource._serialize` gives.
        data = handler(self)
        if self.recent_parties is not None and info.context and info.context.get(ROW_IDENTITY):
            data["recent_parties"] = {
                str(year): dict(counts) for year, counts in self.recent_parties.items()
            }
        return data

    @model_validator(mode="after")
    def _named_window_only_when_a_year_was_named(self) -> Headline:
        if self.named_window is not None and not self.year_named:
            raise ValueError("named_window is set only when year_named is true")
        return self

    @model_validator(mode="after")
    def _year_inside_the_named_window(self) -> Headline:
        """The counted year is one the answer read, so it lies inside the window named."""
        window = self.named_window
        if window is not None and not (
            (window.start_year is None or window.start_year <= self.year)
            and (window.end_year is None or self.year <= window.end_year)
        ):
            raise ValueError(f"year {self.year} lies outside the named window {window!r}")
        return self


class YearsWithData(StrictModel):
    """The calendar years an answer's series hold data, over each series' whole span,
    whatever window the request named.

    A year is stated when a read of the answer under a window of that year alone counts a
    row. The years are those of the plan the answer builds with its window removed and no
    opt-in, which keeps the groups and facets its window elected. A role-bearing per-series
    plan counts every date of the pairs it holds under the request's window, a standard
    plan every place the answer names, and a bulk plan every pair of the facets it elected.
    Under `latest` that is every series with data, so for "latest ODA to Kenya" a
    donor whose series ended in 1995 sets `start_year` within that donor's span, although
    the answer serves only its newest year.

    A source's partly reported period and projected years are left out (`coverage.held_back`
    lists them), whether or not this request opted in to them. Under a unit request a year
    the conversion leaves out is left out, as the download leaves it out, and so is a year
    in which the exchange-rate table lacks a rate for any of the window-free plan's
    currencies; a year a one-year read would serve in another currency can be left out,
    and no year is stated that no read serves. A resubmit with another window elects again
    unless the identity binds its `provenance`, `measurementMethod` and `unit` facets. A
    role-bearing answer reads the years from the coverage artifact
    (`CoverageIndex.series_years`), and any other answer from its series' facet metadata.
    A facet listing all its dates counts the years of those dates, a facet listing none
    counts every year of its own span, and the answer's years are their union. `gap_years`
    is stated only where every year between the first and last is known, `gaps_known` true;
    when any contributing facet lists no dates its middle is unproven, `gaps_known` is false
    and no `gap_years` is stated, though `start_year` and `end_year` stay exact. A merged
    answer is unknown when any member is. In an answer read from facet metadata, a facet
    the window elected counts every year it holds, a continuing facet included, as the
    download extent counts it, so a year inside the main series' gap that only a continuing
    facet holds is listed."""

    start_year: int = Field(description="the first year any held series holds data")
    end_year: int = Field(description="the last year any held series holds data")
    gap_years: list[int] | None = Field(
        default=None,
        exclude_if=_is_empty,
        description=(
            "the years after start_year and before end_year that no held series holds, "
            "in order. Absent when every year between them holds data, and absent when "
            "gaps_known is false"
        ),
    )
    gaps_known: bool = Field(
        default=True,
        description=(
            "true when every year between start_year and end_year is known to hold data or "
            "not, so gap_years (absent when empty) is complete. False when a facet behind "
            "the answer lists no dates, so its middle years are unproven: start_year and "
            "end_year are still the first and last year with data, but gap_years is absent "
            "and years between them may lack data"
        ),
    )

    @model_validator(mode="after")
    def _gaps_inside_the_span(self) -> YearsWithData:
        if self.end_year < self.start_year:
            raise ValueError(f"end_year {self.end_year} precedes start_year {self.start_year}")
        if self.gap_years and not self.gaps_known:
            raise ValueError("gap_years are stated only when gaps_known is true")
        if any(not self.start_year < year < self.end_year for year in self.gap_years or ()):
            raise ValueError("gap_years lie strictly between start_year and end_year")
        return self


def coverage_is_empty(coverage: Coverage) -> bool:
    """Return true when an exact count is zero or ``has_data`` is false."""
    return (isinstance(coverage, CoverageExact) and coverage.observation_count == 0) or (
        not coverage.has_data
    )
