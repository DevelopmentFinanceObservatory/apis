"""Leave out of an answer the reads and menus that route 4 of `/v2` does not show
(`unshown_left_out`).

A composite component and a merge of parts can still read previews. The `/v2` options route sets
`slot_menus_left_out` instead, dropping slot menus alone.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from itertools import islice
from typing import TYPE_CHECKING, get_args

from dfo_apis.search.models.terms.identity import IdentityFacetValueRequest
from dfo_apis.search.models.terms.vocab import FacetAxis
from dfo_apis.search.retrieval.plans.plan_kinds import PairPlan
from dfo_apis.search.retrieval.plans.plan_series import has_points
from dfo_apis.search.retrieval.units.departures import MODELLED_MEASUREMENT_METHODS
from dfo_apis.search.runtime import answer_profile
from dfo_data_tools.indexes.source_facts.member_folds import status_of
from search.engine.region.definition_request import posted_facet_filter

if TYPE_CHECKING:
    from dfo_apis.search.models.spec.spec import Spec
    from dfo_apis.search.models.terms.identity import IdentityFacetBinding
    from dfo_apis.search.retrieval.plans.plan_kinds import ReadPlan
    from search.engine.region.observations.dispatch import PreviewRead


def facet_menu_axes() -> tuple[FacetAxis, ...]:
    return ("provenance",) if answer_profile.current().unshown_left_out else get_args(FacetAxis)


def shows_preview(read: PreviewRead, spec: Spec) -> bool:
    """With unshown reads left out, only an answer serving one series or stating something else from
    its preview reads it.
    """
    return not answer_profile.current().unshown_left_out or _states_more(read) or _serves_one(spec)


def composite_reads_early(
    spec: Spec, components: Iterable[Mapping[str, IdentityFacetBinding] | None]
) -> bool:
    """Whether a composite is certain to read its preview before any component plan is resolved.
    `unit_per_series` takes variable names from the preview, since a composite has no plan to
    name them.
    """
    return (
        not answer_profile.current().unshown_left_out
        or _serves_one(spec)
        or any(facet.selection == "per_series" for facet in spec.resolved.facets.values())
        or any(_binds_more(facets) for facets in components)
    )


def shows_composite_preview(components: Iterable[PreviewRead | None]) -> bool:
    """For a composite that `composite_reads_early` leaves undecided. A None component lost its plan
    and can state anything.
    """
    return any(read is None or _states_more(read) for read in components)


def _serves_one(spec: Spec) -> bool:
    download = spec.resolved.download
    return download is not None and download.series == 1


def _binds_more(facets: Mapping[str, IdentityFacetBinding] | None) -> bool:
    bindings = dict(facets or {})
    return (
        isinstance(bindings.get("unit"), IdentityFacetValueRequest)
        or posted_facet_filter(bindings) is not None
    )


def reads_preview_early(read: PreviewRead) -> bool:
    """Others wait for the series count, so a preview left out sends no request."""
    return (
        not answer_profile.current().unshown_left_out
        or _states_more(read)
        or not _holds_several(read.plan)
    )


def _holds_several(plan: ReadPlan | None) -> bool:
    """A bulk plan names no series, so it counts as several."""
    if plan is None:
        return False
    if not isinstance(plan, PairPlan):
        return True
    return len(list(islice((s for s in plan.series if has_points(s.group, plan.years)), 2))) > 1


def _states_more(read: PreviewRead) -> bool:
    """Whether the answer states something from its preview beside one series' reading.

    A place the UN front door refuses does not need a preview: the plan's reads name every such
    place and note the refusal, cached reads included.
    """
    plan = read.plan
    if read.unit_request is not None or read.elected is not None or read.facet_filter:
        return True
    if plan is None:
        return False
    if plan.roles is not None and plan.years == "latest":
        return True
    return any(
        method in MODELLED_MEASUREMENT_METHODS or status_of(method, provenance) == "estimated"
        for method, provenance in set(_served_methods(plan))
    )


def _served_methods(plan: ReadPlan) -> Iterable[tuple[str | None, str | None]]:
    facets = (
        (facet for series in plan.series for facet in series.group)
        if isinstance(plan, PairPlan)
        else plan.candidates.values()
    )
    return ((facet.measurement_method, facet.provenance_id) for facet in facets)


__all__ = [
    "composite_reads_early",
    "facet_menu_axes",
    "reads_preview_early",
    "shows_composite_preview",
    "shows_preview",
]
