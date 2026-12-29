"""Leave out of an answer the reads and menus route 4 of `/v2` does not show.

A route 4 part shows an observation only as the preview of its one series, lists no slot,
unit or method option, and shows no observation of a suggestion. An answer whose profile sets
`unshown_left_out` therefore:

- reads a preview only where the part shows it or states something from it, or where its figures
  are compared by it with source rows named as wrong (`AnswerProfile.compared_variables`):
  `shows_preview` for an answer of one table, and `composite_reads_early` and
  `shows_composite_preview` for a composite, whose preview is composed from its components';
- builds the provenance menu alone of its facet menus (`facet_menu_axes`), since a part's
  `sources` list the publishers that menu names (`sources.wire`);
- counts and lists no slot menu, reads no family for the values one would list
  (`promote_shape._family_axis_sample`), and builds no facet menu for a set of candidates;
- previews no nearest-real suggestion.

Two answers read a preview without that test. A component of a composite reads its own where
the composite reads one (`composite_answer._resubmit`). A merge of parts of one table reads
the preview of its identity where a part read one and the merge has no plan to read it by: none
was rebuilt, or the parts read theirs under another filter, unit, set of places or cut of party
totals (`same_shape._merged_preview_read`).

Version 1 routes leave it unset and show all of these. So does the options route of `/v2` for a
constraint slot, and for any other option of a dataset whose members the code index decides. For
the others it sets `slot_menus_left_out`, which leaves out the slot menus alone.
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
from search.engine.region.resubmit_request import posted_facet_filter
from search.engine.withheld_previews import serves_one

if TYPE_CHECKING:
    from dfo_apis.search.models.spec.spec import Spec
    from dfo_apis.search.models.terms.identity import IdentityFacetBinding
    from dfo_apis.search.retrieval.plans.plan_kinds import ReadPlan
    from search.engine.region.observations.dispatch import PreviewRead


def facet_menu_axes() -> tuple[FacetAxis, ...]:
    """The axes an answer builds facet menus for: every one, or the provenance alone where the
    answer leaves the unshown out."""
    return ("provenance",) if answer_profile.current().unshown_left_out else get_args(FacetAxis)


def shows_preview(read: PreviewRead, spec: Spec) -> bool:
    """Whether the answer `spec` reads its preview `read`. Every answer does outside
    `unshown_left_out`. With it set, an answer does that serves one series, by the count its
    part states (`ResolvedSpec.download`), that states something else from the preview
    (`_states_more`), or that is compared by it (`_is_compared`)."""
    return (
        not answer_profile.current().unshown_left_out
        or _states_more(read)
        or _serves_one(spec)
        or _is_compared(spec)
    )


def composite_reads_early(
    spec: Spec, components: Iterable[Mapping[str, IdentityFacetBinding] | None]
) -> bool:
    """Whether the composite answer `spec` is certain to read its preview before any plan of
    its components is resolved. `components` are the facet bindings of each component
    previewing a year. Every composite is certain to outside `unshown_left_out`. With it set,
    one is that:

    - serves one series, which its part shows;
    - is compared by its preview (`_is_compared`);
    - has a facet selected per series, since the `unit_per_series` warning takes the names of
      the variables from the preview, as a composite has no plan of its own to name them
      (`spec_build._per_series_members`);
    - has a component whose bindings filter its facets or convert its values, so its plan
      passes `_states_more`.

    Any other waits for its components' plans (`shows_composite_preview`)."""
    return (
        not answer_profile.current().unshown_left_out
        or _serves_one(spec)
        or _is_compared(spec)
        or any(facet.selection == "per_series" for facet in spec.resolved.facets.values())
        or any(_binds_more(facets) for facets in components)
    )


def shows_composite_preview(components: Iterable[PreviewRead | None]) -> bool:
    """Whether a composite answer that `composite_reads_early` leaves undecided reads its
    preview: some component's answer states more from its own (`_states_more`). `components`
    are what each component previewing a year would read, None for one whose plan was lost,
    which can state anything."""
    return any(read is None or _states_more(read) for read in components)


def _serves_one(spec: Spec) -> bool:
    """Whether the part of `spec` counts one series, whose latest reading it shows."""
    download = spec.resolved.download
    return download is not None and download.series == 1


def _is_compared(spec: Spec) -> bool:
    """Whether `spec` can serve a variable with source rows named as wrong, so that only its preview
    says whether what it states was read from one. A composite does not state the variables of all its
    tables, so it is compared while any row is named."""
    return serves_one(spec, answer_profile.current().compared_variables)


def _binds_more(facets: Mapping[str, IdentityFacetBinding] | None) -> bool:
    """Whether a resubmit binding `facets` reads its preview under a facet filter or a unit
    request (`PreviewRead.facet_filter`, `PreviewRead.unit_request`)."""
    bindings = dict(facets or {})
    return (
        isinstance(bindings.get("unit"), IdentityFacetValueRequest)
        or posted_facet_filter(bindings) is not None
    )


def reads_preview_early(read: PreviewRead) -> bool:
    """Whether the preview `read` can start before the Spec states its series
    (`shows_preview`): the answer is certain to read it, or its plan holds at most one series.
    Any other waits for that count, so a preview the answer leaves out sends no request."""
    return (
        not answer_profile.current().unshown_left_out
        or _states_more(read)
        or not _holds_several(read.plan)
    )


def _holds_several(plan: ReadPlan | None) -> bool:
    """Whether `plan` holds more than one series with a point in its years. A bulk plan names
    no series, so it counts as several. The walk stops at the second."""
    if plan is None:
        return False
    if not isinstance(plan, PairPlan):
        return True
    return len(list(islice((s for s in plan.series if has_points(s.group, plan.years)), 2))) > 1


def _states_more(read: PreviewRead) -> bool:
    """Whether the answer states something from its preview beside the reading of one series:

    - a converted answer: `deflator_projected`, `observations_no_matching_source` and a
      `modelled_values` departure for a projected rate;
    - an answer whose facets are filtered: `observations_no_matching_source`;
    - the latest year of a flow between places: the preview can restate the headline, which
      the missing year in `coverage.held_back` is read from
      (`observations.fetch._restated_headline`);
    - an answer that can serve a modelled or estimated point: a `modelled_values` departure.

    A place the UN front door refuses needs no preview. The reads that elect the plan name
    every place a preview names, through the same client, which notes a refused place on each
    read, a cached one included (`region.un_system`).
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
    """The measurement method and provenance of every facet a read of `plan` can serve."""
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
