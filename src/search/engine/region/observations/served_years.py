"""The omission of a preview with no point in the years a composite's component serves."""

from __future__ import annotations

from dfo_apis.search.models.parts.warning_codes import OBSERVATIONS_NO_POINTS
from dfo_apis.search.models.spec.observations import SpecObservations, omitted_observations


def year_count(years: frozenset[int]) -> str:
    return f"{len(years)} year" if len(years) == 1 else f"{len(years)} years"


def no_points_in_served_years(
    years: frozenset[int],
    *,
    dispatched: int,
    empty: int,
    hard_failed: int | None = None,
    facet_rejected: int | None = None,
) -> SpecObservations:
    return omitted_observations(
        OBSERVATIONS_NO_POINTS,
        f"the observation preview shows no series: none of the {dispatched} series it "
        f"read holds a point in the {year_count(years)} it previews."
        if dispatched
        else "the observation preview read no rows: no series of the answer holds a point "
        f"in the {year_count(years)} it previews.",
        dispatched=dispatched,
        empty=empty,
        hard_failed=hard_failed,
        facet_rejected=facet_rejected,
    )
