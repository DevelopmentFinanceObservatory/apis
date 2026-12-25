"""Leave out of an answer the reads and menus route 4 of `/v2` does not show.

A route 4 part shows an observation only as the preview of its one series, lists no slot,
unit or method option, and shows no observation of a suggestion. An answer run inside
`leaving_unshown_out` therefore:

- reads a preview only where the part shows it or states something from it (`shows_preview`);
- builds the provenance menu alone of its facet menus (`facet_menu_axes`), since a part's
  `sources` list the publishers that menu names (`sources.wire`);
- counts and lists no slot menu, reads no family for the values one would list
  (`promote_shape._family_axis_sample`), and builds no facet menu for a set of candidates;
- previews no nearest-real suggestion.

Two answers read a preview without that test. A composite reads each component's, since its
own preview, and what it states from it, is built from them
(`composite_answer.read_composite_preview`). A merge of parts reads the preview of its
identity where a part read one and the merge has no plan to read it by: none was rebuilt, or
the parts read theirs under another filter, unit, set of places or cut of party totals
(`same_shape._merged_preview_read`).

Version 1 routes run outside it and show all of these. So does the options route of `/v2` for a
constraint slot, and for any other option of a dataset whose members the code index decides. For
the others it runs inside `leaving_slot_menus_out`, which leaves out the slot menus alone.
"""

from __future__ import annotations

from collections.abc import Generator, Iterable
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import islice
from typing import TYPE_CHECKING, get_args

from dfo_apis.search.models.terms.vocab import FacetAxis
from dfo_apis.search.retrieval.plans.plan_kinds import PairPlan
from dfo_apis.search.retrieval.plans.plan_series import has_points
from dfo_apis.search.retrieval.units.departures import MODELLED_MEASUREMENT_METHODS
from dfo_data_tools.indexes.source_facts.member_folds import status_of

if TYPE_CHECKING:
    from dfo_apis.search.models.spec.spec import Spec
    from dfo_apis.search.retrieval.plans.plan_kinds import ReadPlan
    from search.engine.region.observations.dispatch import PreviewRead

_LEFT_OUT: ContextVar[bool] = ContextVar("unshown_left_out", default=False)
_SLOT_MENUS_LEFT_OUT: ContextVar[bool] = ContextVar("slot_menus_left_out", default=False)


@contextmanager
def leaving_unshown_out(leave_out: bool = True) -> Generator[None]:
    """Mark the answers the block runs as answers that leave out what route 4 does not show.
    With `leave_out` false the block's answers read everything, as a component of a composite
    does, whose preview the composite's preview is built from."""
    token = _LEFT_OUT.set(leave_out)
    try:
        yield
    finally:
        _LEFT_OUT.reset(token)


def leaves_unshown_out() -> bool:
    """Whether the running request's answers leave out what route 4 does not show
    (`leaving_unshown_out`)."""
    return _LEFT_OUT.get()


@contextmanager
def leaving_slot_menus_out(leave_out: bool = True) -> Generator[None]:
    """Mark the answers the block runs as answers that list no slot menu and read no family for
    one, while they build every facet menu."""
    token = _SLOT_MENUS_LEFT_OUT.set(leave_out)
    try:
        yield
    finally:
        _SLOT_MENUS_LEFT_OUT.reset(token)


def leaves_slot_menus_out() -> bool:
    """Whether the running request's answers list no slot menu: inside
    `leaving_slot_menus_out`, and wherever they leave the unshown out."""
    return _SLOT_MENUS_LEFT_OUT.get() or leaves_unshown_out()


def facet_menu_axes() -> tuple[FacetAxis, ...]:
    """The axes an answer builds facet menus for: every one, or the provenance alone where the
    answer leaves the unshown out."""
    return ("provenance",) if leaves_unshown_out() else get_args(FacetAxis)


def shows_preview(read: PreviewRead, spec: Spec) -> bool:
    """Whether the answer `spec` reads its preview `read`. Every answer does outside
    `leaving_unshown_out`. Inside it, an answer does that serves one series, by the count its
    part states (`ResolvedSpec.download`), or that states something else from the preview
    (`_states_more`)."""
    if not leaves_unshown_out() or _states_more(read):
        return True
    download = spec.resolved.download
    return download is not None and download.series == 1


def reads_preview_early(read: PreviewRead) -> bool:
    """Whether the preview `read` can start before the Spec states its series
    (`shows_preview`): the answer is certain to read it, or its plan holds at most one series.
    Any other waits for that count, so a preview the answer leaves out sends no request."""
    return not leaves_unshown_out() or _states_more(read) or not _holds_several(read.plan)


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
      `coverage.places` and the missing year in `coverage.held_back` are read from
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
    "facet_menu_axes",
    "leaves_slot_menus_out",
    "leaves_unshown_out",
    "leaving_slot_menus_out",
    "leaving_unshown_out",
    "reads_preview_early",
    "shows_preview",
]
