"""State the file a mint of an answer's Spec writes before the first download
(`ResolvedSpec.download`).

The counts are what the answer's read plan serves over the identity's whole window, the
window a mint reads: every year when the identity names none, the plan's range for a range,
and the read's one elected year for `latest` (`coverage.latest_election`). A preview
reads `BulkPlan.served_years` under `latest`, one year, and the counts ignore it.

- A role-bearing plan counts from the coverage index (`CoverageIndex.served_extent`): the
  rows it counts (`coverage.counted_rows`) less the rows a conversion leaves out, the rows
  its headline counts in one year.
- A standard plan, which binds no roles, counts from facet metadata: each served observation group's points
  (`read_plan.series_points`) and dates (`plan_series.series_dates`), as coverage does.

Under a unit request each observation group counts only the years its conversion keeps
(`unit.conversion.CountedConversion`): at constant prices, count only years with a deflator for
that entity. Skip an entity if its deflator lacks the base year or if a
conversion to each entity's currency cannot identify its currency. The rates do not leave any row
out, since the period a unit request shows already has them.

Rows are null when a member the plan reads is missing from the release's coverage view, since
the mint reads it and the count would understate. They are null too when the answer covers
the countries with data because the check of every place did not settle in its request
(`ResolvedScope.unsettled`), since the mint reads every place. They are an upper bound (`rows_exact`
false) under a conversion the count cannot follow in memory
(`unit.conversion.counted_exact`), and when an observation group's facets have no complete date list
and their observation counts can overlap or run past the range (`_points_exact`), or a
conversion keeps only some of the years they span. The window is null when a counted observation group's facets leave its first or
last year unknown, since the file's years could then run past either bound. The licence is
the one served provenance's source-index entry's, as the origin catalogue contains it
(`dfo_data_tools.indexes.origin_catalogue.serving.catalogue.CardFacts`), and a declared dataset's the one its members' entries share
(`dfo_data_tools.indexes.source_facts.member_folds.entry_licence`), so stating it reads nothing over the network.

The years with data (`ResolvedSpec.years_with_data`, `answer_years`) read the same sources
for the plan the answer builds with its window removed (`window_free`), with no opt-in, so
they reach past the identity's window.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache
from typing import TYPE_CHECKING, Literal

import numpy as np

from dfo_apis.search.families.series.licences import provenance_licence
from dfo_apis.search.families.values.bound_values import served_members
from dfo_apis.search.models.spec.coverage import Headline, PartiesByYear, YearsWithData
from dfo_apis.search.models.spec.resolved_facts import DownloadFacts
from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityFacetBinding,
    IdentityFacetValueRequest,
    IdentityUnitRequest,
)
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.retrieval.plans.coverage import (
    answer_headline,
    bound_facet_ids,
    counted_rows,
    coverage_exclusions,
    held_rows,
    latest_election,
    neighbouring_parties,
    stated_parties,
)
from dfo_apis.search.retrieval.plans.plan_kinds import (
    PairPlan,
    ReadPlan,
)
from dfo_apis.search.retrieval.plans.plan_series import (
    PlanSeries,
    PlanYears,
    facet_dates,
    kept_points,
    opt_in,
    series_dates,
    year_of,
)
from dfo_apis.search.retrieval.plans.read_plan import (
    dated_without_complete_dates,
    series_points,
    series_years,
)
from dfo_apis.search.retrieval.units.conversion import (
    UNDECIDED,
    ConversionAvailability,
    CountConversion,
    CountedConversion,
    counted_exact,
    recipe_conversion,
)
from dfo_apis.search.scope.composite import served_groups, unconverted_components
from dfo_apis.search.scope.tables import ScopeFacts
from dfo_apis.stores.specs.issued import IdentityVersion
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.coverage_types import COVERAGE_ROLE_AXES
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, MASK_WORD_BITS

if TYPE_CHECKING:
    from collections.abc import Iterator

    from dfo_apis.search.models.terms.grammar import RequestedWindow
    from dfo_apis.search.retrieval.units.conversion_catalogue import ConversionCatalogue
    from dfo_apis.search.scope.composite import CompositeMint, ServedComponent
    from dfo_data_tools.datacommons.graph.wire.facets import Facet
    from dfo_data_tools.indexes.code_index.model.composites import ComponentIdentity
    from dfo_data_tools.indexes.series_coverage.coverage_types import Role as CoverageRole
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
    from dfo_data_tools.indexes.series_coverage.reads.series_years import KeptYears
    from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
    from dfo_data_tools.platform.vocabulary.roles import RoleAxis
    from search.engine.region.observations.party_totals import Retained


@dataclass(frozen=True)
class Extent:
    """The rows, observation groups and years a read serves, and whether `rows` is exact or an upper
    bound."""

    rows: int
    series: int
    window: TimeWindow | None
    exact: bool


def download_facts(
    plan: ReadPlan,
    coverage_index: CoverageIndex,
    *,
    requested_window: RequestedWindow | None,
    conversion: CountConversion,
    provenance: str | None,
    retained: Retained | None = None,
    scope_settled: bool = True,
) -> DownloadFacts:
    """The facts of the default file a mint of the answer's Spec writes.

    Args:
        plan: The answer's read plan, the plan its coverage and headline count.
        coverage_index: The request's coverage index, which a role-bearing plan counts from.
        requested_window: The identity's window: None for every year, `"latest"`, or a
            range, whose bounds the plan's years include.
        conversion: How the identity's unit request changes the rows
            (`unit.conversion.counted_conversion`).
        provenance: The one provenance the answer serves, or None when it serves several.
        retained: For a role-bearing plan whose definition leaves party totals out, the
            groups a build keeps (`party_totals.retained_rows` over `download_years`), which
            the counts state in place of the uncut coverage read.
        scope_settled: Whether the plan's default place scope, if it has one, is the one a
            mint reads. A countries fallback this request alone took is not.
    """
    years = download_years(plan, requested_window)
    kept = conversion if isinstance(conversion, CountedConversion) else None
    extent = (
        pair_extent(plan, years, kept)
        if isinstance(plan, PairPlan) and plan.roles is None
        else _coverage_extent(plan, coverage_index, years, kept, retained)
    )
    licence = provenance_licence(provenance) if provenance is not None else None
    if extent is None or not scope_settled:
        return DownloadFacts(rows=None, rows_exact=False, series=None, window=None, licence=licence)
    return DownloadFacts(
        rows=extent.rows,
        rows_exact=counted_exact(extent.exact, conversion),
        series=extent.series,
        window=extent.window,
        licence=licence,
    )


def download_years(plan: ReadPlan, requested_window: RequestedWindow | None) -> PlanYears:
    """The years a mint of the answer reads and its download counts: the plan's range for a
    range, `latest` for a `latest` identity, else every year."""
    return (
        plan.years
        if isinstance(plan.years, TimeWindow)
        else ("latest" if requested_window == "latest" else None)
    )


def pair_extent(
    plan: PairPlan, years: PlanYears, conversion: CountedConversion | None = None
) -> Extent:
    """A standard plan's rows, groups and years from its served groups' facet metadata,
    read under `years`, each observation group keeping the years `conversion` keeps. The coverage
    probe counts a slot option's plan here too (`standard.standard_option_coverage`)."""
    rows = series = 0
    exact = True
    found: list[int | None] = []
    for s in plan.served:
        read = plan.years_read(s, years)
        points, points_exact = series_rows(
            s, read, conversion.kept_years(dict(s.role_tuple)) if conversion else None
        )
        exact = exact and points_exact
        if not points:
            continue
        rows += points
        series += 1
        # Each facet's bounds, since an observation group's hull drops a bound one facet leaves unknown.
        spans = [series_dates(s, read)] if read == "latest" else s.group_dates(read)
        found.extend(year_of(date) for span in spans if span is not None for date in span)
    known = [year for year in found if year is not None]
    window = (
        TimeWindow(start_year=min(known), end_year=max(known))
        if known and len(known) == len(found)
        else None
    )
    return Extent(rows=rows, series=series, window=window, exact=exact)


def series_rows(
    series: PlanSeries, years: PlanYears, kept: frozenset[int] | None = None
) -> tuple[int, bool]:
    """The rows one served observation group of a standard plan writes under `years`, in the years
    `kept` names (every year when None), and whether the count is exact: its latest point
    alone under `latest`, else its points (`series_points`), exact when `_points_exact` is true. An observation group without a complete date list counts every point it contains, exact only
    when `kept` has every year of its span."""
    if years == "latest":
        latest = series_dates(series, years)
        held = latest is not None and (kept is None or year_of(latest[0]) in kept)
        return (1 if held else 0), True
    read = years if isinstance(years, TimeWindow) else None
    if kept is None:
        return series_points(series, read), _points_exact(series, read)
    if not dated_without_complete_dates(series.group):
        dates = series.point_dates(read)
        return sum(1 for d in dates if year_of(d) in kept), True
    span = series_dates(series, years)
    first, last = (year_of(span[0]), year_of(span[1])) if span is not None else (None, None)
    whole = first is not None and last is not None and kept.issuperset(range(first, last + 1))
    return series_points(series, read), _points_exact(series, read) and whole


def _points_exact(series: PlanSeries, read: TimeWindow | None) -> bool:
    """Whether `series_points` counts `series` exactly. A group without a complete date
    list counts its facets' whole observation counts: exact for one data-bearing facet
    whose span lies inside `read`, an upper bound for several, whose dates can coincide,
    or for a span `read` clips."""
    facets = [f for f in series.group if f.obs_count > 0]
    if not dated_without_complete_dates(facets):
        return True
    if len(facets) > 1:
        return False
    if read is None:
        return True
    first, last = year_of(facets[0].earliest_date), year_of(facets[0].latest_date)
    return (
        first is not None
        and last is not None
        and (read.start_year is None or first >= read.start_year)
        and (read.end_year is None or last <= read.end_year)
    )


def _coverage_extent(
    plan: ReadPlan,
    index: CoverageIndex,
    years: PlanYears,
    conversion: CountedConversion | None,
    retained: Retained | None = None,
) -> Extent | None:
    """A role-bearing plan's rows, groups and years from the coverage index, each observation group
    keeping the years `conversion` keeps, or those `retained` keeps where the definition
    leaves party totals out, an upper bound where the cut is undecided. None when the index
    lacks a member the plan reads."""
    if plan.roles is None or not all(index.covers(sv) for sv in plan.members):
        return None
    if retained is not None:
        bounds = retained.window()
        return Extent(
            rows=retained.rows(),
            series=retained.series(),
            window=None if bounds is None else TimeWindow(start_year=bounds[0], end_year=bounds[1]),
            exact=retained.exact,
        )
    read = years if isinstance(years, TimeWindow) else None
    latest = latest_election(plan, years)
    extent = index.served_extent(
        variables=plan.members,
        bound=plan.roles.bound,
        served=counted_rows(plan, latest),
        excluded=coverage_exclusions(plan),
        first_year=read.start_year if read is not None else None,
        last_year=read.end_year if read is not None else None,
        latest=latest,
        kept_years=(
            coverage_kept_years(conversion, plan.roles.role_names)
            if conversion is not None
            else None
        ),
        include=opt_in(years),
    )
    if extent is None:
        return Extent(rows=0, series=0, window=None, exact=True)
    return Extent(
        rows=extent.rows,
        series=extent.series,
        window=TimeWindow(start_year=extent.first_year, end_year=extent.last_year),
        exact=True,
    )


def window_free(plan: ReadPlan) -> ReadPlan | None:
    """The plan the same answer builds with its window removed and no opt-in, whose years
    `answer_years` states. Every plan keeps the groups and facets its window elected, the
    ones a card binding the answer's facets fetches, and reads them over every date: a
    plan read per time series then has each one whose elected group has a point on any date
    (`PairPlan.held`), and a bulk plan, whose candidates have only the pairs of its year
    list (`BulkPlan.candidates`), reads every pair of them, which no window narrows
    (`coverage.served_rows`). No group is elected again, so stating the years reads nothing
    beyond the answer's plan. None for a plan `read_in_years` narrowed
    (`served_years`), which has dropped time series another window has."""
    if plan.served_years is not None:
        return None
    return replace(plan, years=None, held_runs=None)


def answer_years(
    plan: ReadPlan,
    coverage_index: CoverageIndex | None,
    *,
    conversion: CountConversion,
    rates: frozenset[int] | Literal["undecided"] | None,
) -> YearsWithData | None:
    """The years `plan`, a plan with its window removed (`window_free`), serves data in
    (`YearsWithData`): the years a read of it under a window of that year alone counts a
    row in. Each time series has the years of the points its facets keep with no opt-in, so a
    source's partly reported period and projected facets have no year. Under a unit request
    each time series keeps the years `conversion` keeps, as the download counts them
    (`CountedConversion.kept_years`), and only the years `rates` has
    (`rate_years.request_rate_years`), since the door narrows an answer to the years
    the exchange-rate table rates.

    - A role-bearing plan reads the coverage index (`CoverageIndex.series_years`) once,
      over the rows it has (`coverage.held_rows`) less those a conversion leaves out
      (`coverage.coverage_exclusions`).
    - A standard plan reads the facet metadata of its time series alone (`_facet_years`), so it
      does not need a coverage index.

    None when the conversion's effect or its rates cannot be read in memory (`UNDECIDED`), for
    a role-bearing plan with no coverage index or one lacking a member the plan reads, for a
    standard plan with a data-bearing facet whose first or last date is unknown or whose
    first or last stated year no facet proves (`_years_with_data`), and when no time series has
    a year."""
    if conversion == UNDECIDED or rates == UNDECIDED:
        return None
    kept = conversion if isinstance(conversion, CountedConversion) else None
    if isinstance(plan, PairPlan) and plan.roles is None:
        proven: set[int] = set()
        possible: set[int] = set()
        for s in plan.held:
            stated = _held_series_years(s)
            if stated is None:
                return None
            allowed = kept.kept_years(dict(s.role_tuple)) if kept is not None else None
            if rates is not None:
                allowed = rates if allowed is None else allowed & rates
            series_proven, series_possible = stated
            proven.update(series_proven if allowed is None else series_proven & allowed)
            possible.update(series_possible if allowed is None else series_possible & allowed)
        return _years_with_data(proven, possible)
    if (
        plan.roles is None
        or coverage_index is None
        or not all(coverage_index.covers(sv) for sv in plan.members)
    ):
        return None
    found = coverage_index.series_years(
        variables=plan.members,
        bound=plan.roles.bound,
        served=held_rows(plan),
        excluded=coverage_exclusions(plan),
        kept_years=(coverage_kept_years(kept, plan.roles.role_names) if kept is not None else None),
    )
    if found is None:
        return None
    masks = found.masks
    epoch = coverage_index.horizon.epoch_year
    held_words = np.bitwise_or.reduce(masks, axis=0).tolist() if masks.shape[0] else []
    found_years = {
        epoch + MASK_WORD_BITS * word + bit
        for word, value in enumerate(held_words)
        for bit in range(int(value).bit_length())
        if int(value) >> bit & 1
    }
    held_years = found_years if rates is None else found_years & rates
    return _years_with_data(held_years, held_years)


def answer_recent_parties(
    plan: ReadPlan,
    coverage_index: CoverageIndex,
    *,
    headline: Headline,
    facets: Mapping[str, IdentityFacetBinding] | None,
    conversion: CountConversion,
    catalogue: ConversionCatalogue | None,
) -> dict[int, dict[RoleAxis, int]] | None:
    """`Headline.recent_parties` of the answer `plan` serves under `headline`
    (`coverage.neighbouring_parties`, `coverage.stated_parties`). Under a unit request, the one
    of the identity's `facets`, each group counts in the years `conversion` keeps, and a year in
    which a party counted has no exchange rate has no entry (`_unrated_parties`).

    None for a plan that is not role-bearing or that `read_in_years` narrowed, and when the
    conversion's effect cannot be read in memory (`UNDECIDED`)."""
    if plan.roles is None or plan.served_years is not None or conversion == UNDECIDED:
        return None
    names = plan.roles.role_names
    counted, uncounted = neighbouring_parties(
        plan,
        coverage_index,
        headline=headline,
        facets=facets,
        kept_years=(
            coverage_kept_years(conversion, names)
            if isinstance(conversion, CountedConversion)
            else None
        ),
    )
    return stated_parties(
        counted,
        uncounted=uncounted,
        unrated=_unrated_parties(
            counted,
            facets,
            names={COVERAGE_ROLE_AXES[role]: name for role, name in names.items()},
            conversion=conversion,
            catalogue=catalogue,
        ),
        datasets=get_index().statvar_provenances(plan.members),
    )


def composite_recent_parties(
    composite: CompositeMint,
    *,
    conversion: CountConversion,
    catalogue: ConversionCatalogue | None,
) -> dict[int, dict[RoleAxis, int]] | None:
    """`Headline.recent_parties` of `composite` (`CompositeMint.recent_parties`), each year
    stated as a table's is (`coverage.stated_parties`). A component reads every member under
    every facet of the provenances it pins, so no party is left uncounted. None where the
    rows the conversion keeps are not known (`_composite_settled`), and where the identity
    binds a unit or method (`bound_facet_ids`), which the components' counts do not read."""
    if (
        bound_facet_ids(composite.identity.facets, composite.facts.coverage.index) is not None
        or not _composite_settled(
            composite.counted_beside, conversion=conversion, catalogue=catalogue
        )
        or (counted := composite.recent_parties()) is None
    ):
        return None
    return stated_parties(
        counted,
        uncounted={},
        unrated=_unrated_parties(
            counted,
            composite.identity.facets,
            names=composite.role_names,
            conversion=conversion,
            catalogue=catalogue,
        ),
        datasets=composite.datasets,
    )


def _unrated_parties(
    counted: PartiesByYear,
    facets: Mapping[str, IdentityFacetBinding] | None,
    *,
    names: Mapping[str, str],
    conversion: CountConversion,
    catalogue: ConversionCatalogue | None,
) -> set[int]:
    """The years of `counted` in which the rows of a party it has lack an exchange rate
    (`_unrated_years`), read in the currency the unit request of `facets` names or, for a
    national-currency request, in that of each party on the role `names` gives its axis."""
    if not isinstance(conversion, CountedConversion) or catalogue is None:
        return set()
    request = _unit_request(facets)
    converted: dict[str, set[int]] = {}
    if isinstance(request.currency, str):
        converted[request.currency] = set(counted)
    else:
        for year, held in counted.items():
            for axis, parties in held.items():
                if names.get(axis) != conversion.target_role:
                    continue
                for party in parties:
                    # The conversion leaves out the rows of a party with no national currency.
                    if (code := catalogue.national_currencies.get(party)) is not None:
                        converted.setdefault(code, set()).add(year)
    return _unrated_years(converted, request, conversion=conversion)


def composite_years(
    composite: CompositeMint,
    *,
    conversion: CountConversion,
    catalogue: ConversionCatalogue | None,
) -> YearsWithData | None:
    """The years in which some component of `composite` keeps a row with its window removed
    (`CompositeMint.served_in_every_year`), less those a missing exchange rate refuses
    (`_unrated_years`), so a request for any stated year alone answers. `conversion` is read over
    the plan of the composite's table identity, whose recipe its components share.

    None when the conversion's effect cannot be read in memory (`UNDECIDED`), when it leaves
    rows out and the years it keeps of a serving component are not known
    (`ServedComponent.kept`), when the snapshot lacks a member a component reads
    (`YearCounts.settled`), and when no component has a year."""
    served = composite.served_in_every_year
    if not _composite_settled(served, conversion=conversion, catalogue=catalogue):
        return None
    held = {year for item in served for year in item.served}
    if isinstance(conversion, CountedConversion) and catalogue is not None:
        held -= _unrated_rows(composite, served, conversion=conversion, catalogue=catalogue)
    return _years_with_data(held, held)


def _composite_settled(
    served: Sequence[ServedComponent],
    *,
    conversion: CountConversion,
    catalogue: ConversionCatalogue | None,
) -> bool:
    """Whether the rows `conversion` keeps of `served` are known: the snapshot has every
    member, and where the conversion leaves rows out, the years it keeps of each component."""
    if conversion == UNDECIDED or not all(item.years.settled for item in served):
        return False
    if not isinstance(conversion, CountedConversion):
        return True
    leaves_out = conversion.deflator_role is not None or conversion.target_role is not None
    return catalogue is not None and not (
        leaves_out and any(item.served and item.kept is None for item in served)
    )


def _unrated_rows(
    composite: CompositeMint,
    served: Sequence[ServedComponent],
    *,
    conversion: CountedConversion,
    catalogue: ConversionCatalogue,
) -> set[int]:
    """The years in which a row of `served` has no exchange rate it converts with under
    `composite`'s unit request (`_unrated_years`). For a national-currency request, the rows
    are those of every pair in every component (`served_groups`), each read in its party's
    currency."""
    request = _unit_request(composite.identity.facets)
    converted: dict[str, set[int]] = {}
    if isinstance(request.currency, str):
        converted[request.currency] = {year for item in served for year in item.served}
    else:
        for item in served:
            groups = served_groups(item, composite.facts)
            names = groups.role_names
            of_recipient = names is not None and names.recipient == conversion.target_role
            for (recipient, donor), years in groups.pairs.items():
                code = catalogue.national_currencies.get(recipient if of_recipient else donor)
                # The conversion leaves out the rows of a party with no national currency.
                if code is not None:
                    converted.setdefault(code, set()).update(years)
    return _unrated_years(converted, request, conversion=conversion)


def _unit_request(facets: Mapping[str, IdentityFacetBinding] | None) -> IdentityUnitRequest:
    """The unit request a `CountedConversion` was read from."""
    unit = (facets or {})["unit"]
    assert isinstance(unit, IdentityFacetValueRequest)
    return unit.request


def _unrated_years(
    converted: Mapping[str, Collection[int]],
    request: IdentityUnitRequest,
    *,
    conversion: CountedConversion,
) -> set[int]:
    """The years in which rows `converted` into a currency, by its code, have no exchange rate
    they convert with under `request`, at the base year included, which a build of that year
    refuses (`dfo_data_tools.materialise.run.composite`)."""
    availability = ConversionAvailability.of(
        conversion.tables, conversion.recipe, natives=conversion.natives, deflator_entities=()
    )
    return {
        year
        for code, years in converted.items()
        for year in frozenset(years)
        - availability.converted_years(
            years=frozenset(years),
            targets=(code,),
            prices=request.prices,
            base_year=request.base_year,
        ).rates
    }


def _held_series_years(series: PlanSeries) -> tuple[frozenset[int], frozenset[int]] | None:
    """The years a read of `series` over every date serves, as the union of `_facet_years`
    over its group's facets, a continuing facet included, as the download extent counts them
    (`pair_extent`, `PlanSeries.point_dates`): those its facets prove have a point, and those
    they can have one in. None when a facet's span has an unknown bound."""
    proven: set[int] = set()
    possible: set[int] = set()
    for facet in series.group:
        stated = _facet_years(facet)
        if stated is None:
            return None
        proven.update(stated[0])
        possible.update(stated[1])
    return frozenset(proven), frozenset(possible)


def _facet_years(facet: Facet) -> tuple[frozenset[int], frozenset[int]] | None:
    """The years `facet` has under every date with no opt-in: those it proves have a point,
    and those it can have one in. A facet listing all its dates proves the years of the dates
    it keeps (`kept_points`), and can have no other. A facet listing none can have every year
    of its kept span (`facet_dates`) and proves the span's ends, its first observation
    and, unless the partial mark moved it (`kept_dates`), its last. Both are
    empty for a facet with no point, and None when its span has an unknown bound: a bound
    the facet does not state (`earliest_date`, `latest_date`) is unknown when its listed dates
    are an incomplete sample, since the sample's first and last need not be the facet's."""
    if facet.obs_count <= 0:
        return frozenset(), frozenset()
    if not facet.dates_complete and (facet.earliest_date is None or facet.latest_date is None):
        return None
    if facet.dates and facet.dates_complete:
        held = frozenset(
            year
            for d in kept_points(facet, facet.dates, include=frozenset())
            if (year := year_of(d)) is not None
        )
        return held, held
    span = facet_dates(facet, None)
    if span is None:
        return frozenset(), frozenset()
    first, last = year_of(span[0]), year_of(span[1])
    if first is None or last is None:
        return None
    observed_last = facet.latest_date or max(facet.dates, default=None)
    proven = frozenset({first, last}) if span[1] == observed_last else frozenset({first})
    return proven, frozenset(range(first, last + 1))


def _years_with_data(proven: set[int], possible: set[int]) -> YearsWithData | None:
    """The years from the first to the last of `possible`, the years the series can hold a
    point in, when `proven`, the years they are known to hold one in, holds both: an end
    no facet proves leaves the field out, since it could lie inside the stated range. Where
    every possible year is proven the years between missing from them are the gaps;
    otherwise the middle is unproven, so no gaps are stated and `gaps_known` is false."""
    if not possible:
        return None
    first, last = min(possible), max(possible)
    if first not in proven or last not in proven:
        return None
    if proven != possible:
        return YearsWithData(start_year=first, end_year=last, gaps_known=False)
    gaps = sorted(set(range(first, last + 1)) - proven)
    return YearsWithData(start_year=first, end_year=last, gap_years=gaps or None)


@dataclass(frozen=True)
class EntityYears:
    """The years an entity's served rows have that a conversion leaves out (`lost`) and
    keeps (`kept`), and those its deflators cover at the base year (`covered`)."""

    lost: frozenset[int]
    kept: frozenset[int]
    covered: frozenset[int]


def deflator_omissions(
    plan: ReadPlan, coverage_index: CoverageIndex | None, conversion: CountedConversion
) -> dict[str, EntityYears]:
    """Each entity on `conversion`'s deflator role whose rows `plan` serves and the
    conversion leaves out for a missing deflator, with the years of those rows and of the
    rows it keeps, from the counts' observation-group years: a role-bearing plan's from the
    coverage index (`CoverageIndex.series_years`), a standard plan's from its facets' dates,
    or every year of their span without a complete date list. Empty at current prices."""
    role = conversion.deflator_role
    if role is None:
        return {}
    served: dict[str, set[int]] = {}
    for entity, years in _served_entity_years(plan, coverage_index, role):
        served.setdefault(entity, set()).update(years)
    return _entity_omissions(served, conversion, role=role)


def _entity_omissions(
    served: Mapping[str, Collection[int]], conversion: CountedConversion, *, role: str
) -> dict[str, EntityYears]:
    """Each entity of `served` on graph role `role` that `conversion` leaves out rows of, with
    the years it loses and keeps of those it has rows in."""
    found: dict[str, EntityYears] = {}
    for entity, years in sorted(served.items()):
        kept = conversion.kept_years({role: entity})
        if kept is not None and (lost := frozenset(years) - kept):
            found[entity] = EntityYears(lost=lost, kept=frozenset(years) & kept, covered=kept)
    return found


def converted_headline(
    stated: Headline | None,
    plan: ReadPlan,
    coverage_index: CoverageIndex,
    *,
    window: TimeWindow | Literal["all", "latest"],
    conversion: CountConversion,
) -> Headline | None:
    """`stated`, the headline of `plan` over the answer's `window`, counted over the rows
    `conversion` keeps, as the download counts them (`download_facts`), so it names no year a
    missing deflator leaves without a row. A `latest` answer keeps the year its read elected.
    `stated` itself where the conversion leaves out no row the count can read. None where no
    row is left."""
    if (
        stated is None
        or plan.roles is None
        or not isinstance(conversion, CountedConversion)
        or (conversion.deflator_role is None and conversion.target_role is None)
    ):
        return stated
    counted = answer_headline(
        plan,
        coverage_index,
        date_request=DateRequest(
            window=window if isinstance(window, TimeWindow) else None, latest=window == "latest"
        ),
        kept_years=coverage_kept_years(conversion, plan.roles.role_names),
    )
    if counted is None:
        return None
    return counted.model_copy(
        update={"year_named": stated.year_named, "named_window": stated.named_window}
    )


def composite_facts(
    coverage: CoverageSnapshot,
    *,
    catalogue: ConversionCatalogue | None,
    identity_version: IdentityVersion,
) -> ScopeFacts:
    """The facts a composite answer's components are read with: the release's code index,
    `coverage`, and the years each component's rows keep under the composite's unit request
    (`ScopeFacts.kept_years`), read from `catalogue`."""

    def kept(component: ComponentIdentity) -> KeptYears | None:
        conversion = _component_conversion(component, coverage.index, catalogue)
        names = _component_roles(component, coverage.index)
        if conversion is None or names is None:
            return None
        if conversion.deflator_role is None and conversion.target_role is None:
            return None  # A missing rate refuses, so this conversion leaves no row out.
        return coverage_kept_years(conversion, names)

    return ScopeFacts(
        identity_version=identity_version, index=get_index(), coverage=coverage, kept_years=kept
    )


def composite_deflator_omissions(
    identity: BaseIdentity, facts: ScopeFacts, *, catalogue: ConversionCatalogue
) -> dict[str, EntityYears]:
    """`deflator_omissions` over the components of composite `identity`: the rows each would
    serve with no conversion against those its deflators keep. Empty for a component whose
    conversion cannot be read in memory."""
    coverage = facts.coverage.index
    lost: dict[str, set[int]] = {}
    kept: dict[str, set[int]] = {}
    covered: dict[str, frozenset[int]] = {}
    for item in unconverted_components(identity, facts):
        conversion = _component_conversion(item.component, coverage, catalogue)
        names = _component_roles(item.component, coverage)
        if conversion is None or names is None or conversion.deflator_role is None:
            continue
        served: dict[str, set[int]] = {}
        for (recipient, donor), years in served_groups(item, facts).pairs.items():
            entity = recipient if names.get("recipient") == conversion.deflator_role else donor
            if entity != ABSENT_ENTITY:
                served.setdefault(entity, set()).update(years)
        for entity, years in served.items():
            kept.setdefault(entity, set()).update(years)
        for entity, omitted in _entity_omissions(
            served, conversion, role=conversion.deflator_role
        ).items():
            lost.setdefault(entity, set()).update(omitted.lost)
            covered[entity] = omitted.covered
    return {
        entity: EntityYears(
            lost=frozenset(years),
            kept=frozenset(kept[entity]) - years,
            covered=covered[entity],
        )
        for entity, years in sorted(lost.items())
    }


def _component_conversion(
    component: ComponentIdentity, coverage: CoverageIndex, catalogue: ConversionCatalogue | None
) -> CountedConversion | None:
    """The conversion the unit request `component` binds runs on its rows, None where it binds
    none or the conversion cannot be read in memory."""
    unit = (BaseIdentity.model_validate(component.identity).facets or {}).get("unit")
    names = _component_roles(component, coverage)
    recipe = catalogue.recipe(component.recipe.dataset) if catalogue is not None else None
    if (
        catalogue is None
        or recipe is None
        or names is None
        or not isinstance(unit, IdentityFacetValueRequest)
    ):
        return None
    conversion = recipe_conversion(
        unit.request,
        recipe,
        roles=tuple(names.values()),
        natives=frozenset(),
        catalogue=catalogue,
    )
    return conversion if isinstance(conversion, CountedConversion) else None


def _component_roles(
    component: ComponentIdentity, coverage: CoverageIndex
) -> dict[CoverageRole, str] | None:
    """The graph role each coverage role of `component`'s members has, None where the
    snapshot has no member of it."""
    for variable in sorted(served_members(BaseIdentity.model_validate(component.identity)) or ()):
        if (names := coverage.role_names.get(variable)) is not None:
            roles: dict[CoverageRole, str | None] = {
                "donor": names.donor,
                "recipient": names.recipient,
            }
            return {role: name for role, name in roles.items() if name is not None}
    return None


def _served_entity_years(
    plan: ReadPlan, index: CoverageIndex | None, role: str
) -> Iterator[tuple[str, frozenset[int]]]:
    """Each served observation group's entity on graph role `role` with the years it serves."""
    years: PlanYears = plan.years
    if isinstance(plan, PairPlan) and plan.roles is None:
        for s in plan.served:
            entity = dict(s.role_tuple).get(role)
            if entity is not None:
                yield entity, series_years(s, plan.years_read(s, years))
        return
    if plan.roles is None or index is None:
        return
    coverage_role = next(
        (cov for cov, graph in plan.roles.role_names.items() if graph == role), None
    )
    read = years if isinstance(years, TimeWindow) else None
    latest = latest_election(plan, years)
    found = index.series_years(
        variables=plan.members,
        bound=plan.roles.bound,
        served=counted_rows(plan, latest),
        excluded=coverage_exclusions(plan),
        first_year=read.start_year if read is not None else None,
        last_year=read.end_year if read is not None else None,
        latest=latest,
        include=opt_in(years),
    )
    if found is None or coverage_role is None:
        return
    epoch = index.horizon.epoch_year
    for (_sv, recipient, donor), bits in zip(found.keys(), found.year_bits(), strict=True):
        entity = recipient if coverage_role == "recipient" else donor
        if entity != ABSENT_ENTITY:
            yield entity, frozenset(epoch + i for i in range(bits.bit_length()) if bits >> i & 1)


def coverage_kept_years(
    conversion: CountedConversion, role_names: Mapping[CoverageRole, str]
) -> KeptYears:
    """`conversion`'s kept years for a coverage observation group, given its recipient and provider,
    each placed on the graph role `role_names` names for it. They depend on the entities on the
    conversion's deflator and target roles alone, so each combination of those is read once."""
    recipient_role = role_names.get("recipient")
    donor_role = role_names.get("donor")
    read_roles = {conversion.deflator_role, conversion.target_role} - {None}
    reads_recipient, reads_donor = recipient_role in read_roles, donor_role in read_roles

    @cache
    def of_entities(recipient: str | None, donor: str | None) -> frozenset[int] | None:
        return conversion.kept_years(
            {
                role: dcid
                for role, dcid in ((recipient_role, recipient), (donor_role, donor))
                if role is not None and dcid is not None and dcid != ABSENT_ENTITY
            }
        )

    def kept(recipient: str, donor: str) -> frozenset[int] | None:
        return of_entities(recipient if reads_recipient else None, donor if reads_donor else None)

    return kept
