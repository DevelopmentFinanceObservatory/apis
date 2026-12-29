"""Build resolved scopes from member dcids and graph labels and types.

`build_scope` is pure. `fetch_scope_members` reads labels and types side by side over the
union of member dcids, so a response with scopes waits for one graph call, however many
specs it has. An answer's scope members are the ones its read plan serves
(`stated_scope_members`), the list coverage counts its breadth dimension from.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

from dfo_apis.search.models.spec.resolved_facts import ResolvedScope
from dfo_apis.search.models.terms.entity import ResolvedEntity
from dfo_apis.search.models.terms.vocab import EntityRoleKey
from dfo_apis.search.retrieval.plans.coverage import scope_members
from dfo_data_tools.materialise.reads.place_scope import scope_places
from dfo_data_tools.platform.runtime.executor import submit_with_context

if TYPE_CHECKING:
    from collections.abc import Iterable

    from dfo_apis.search.models.spec.options import SlotOptions
    from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
    from dfo_apis.search.retrieval.materialise.results import Materialised
    from dfo_apis.search.retrieval.plans.plan_kinds import ReadPlan
    from search.engine.events import SlotOptionsEvent


def scope_axis(mat_result: Materialised) -> EntityRoleKey:
    """Return `discovered_scope.axis`, or `observationAbout` for a standard scope."""
    if mat_result.discovered_scope is not None:
        return mat_result.discovered_scope.axis
    return "observationAbout"


def scope_unsettled(mat_result: Materialised) -> bool:
    """Whether the default place scope of any statistical variable the answer asked for is a
    countries fallback this request alone took (`Materialised.default_scope`)."""
    return mat_result.default_scope is not None and not mat_result.default_scope.settled


def build_scope(
    axis: EntityRoleKey,
    member_dcids: list[str],
    labels: dict[str, str],
    types: dict[str, str],
    *,
    unsettled: bool = False,
) -> ResolvedScope:
    """Build a scope. Missing labels or types remain `None`. A place scope
    (`observationAbout`) is in `scope_places` order, by dcid with Earth last, as the datasets
    door states a default scope. A discovered role scope is sorted by dcid. `unsettled` is
    `scope_unsettled` of the answer's resolve."""
    ordered = scope_places(member_dcids) if axis == "observationAbout" else sorted(member_dcids)
    return ResolvedScope(
        axis=axis,
        members=[
            ResolvedEntity(
                ref=dcid,
                label=labels.get(dcid),
                entity_type=types.get(dcid),
                role=axis,
            )
            for dcid in ordered
        ],
        unsettled=unsettled,
    )


def stated_menus[MenuT: (SlotOptions, SlotOptionsEvent)](
    menus: Iterable[MenuT], *, unsettled: bool
) -> list[MenuT]:
    """`menus`, whose options state no rows and no coverage where their answer's scope is
    `unsettled` (`scope_unsettled`): a mint of a pick reads the places the answer lacks too.
    An option that had rows is still marked `SlotOption.counted`."""
    if not unsettled:
        return list(menus)
    uncounted = {"served_rows": None, "served_rows_exact": None, "coverage": None}
    return [
        menu.model_copy(
            update={
                "options": [
                    o.model_copy(update=uncounted | {"counted": o.counted or bool(o.served_rows)})
                    for o in menu.options
                ]
            }
        )
        for menu in menus
    ]


def stated_scope_members(mat_result: Materialised, plan: ReadPlan | None) -> list[str] | None:
    """The members an answer lists as its defaulted scope: those `plan`, its read plan under
    the request's facet filter, serves (`coverage.scope_members`), so the list has the
    members the coverage breadth dimension counts. A carrier with no plan lists the members
    its resolver recorded. None when no scope was defaulted."""
    if mat_result.scope_member_dcids is None:
        return None
    if plan is None or mat_result.coverage_form is None:
        return mat_result.scope_member_dcids
    return scope_members(plan, mat_result.coverage_form)


def fetch_scope_members(
    member_dcids: list[str], *, graph: EngineGraphClient
) -> tuple[dict[str, str], dict[str, str]]:
    """Fetch labels and first types in two batches, side by side. Empty input does not make
    any graph calls. Both batches end before the call returns or raises, and a failed label
    batch is raised ahead of a failed type batch.

    Callers pass the union of all specs' member dcids once per response.
    """
    if not member_dcids:
        return {}, {}
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="scope-types") as pool:
        types = submit_with_context(pool, graph.node_types_batch, member_dcids)
        labels = graph.node_labels_batch(member_dcids)
    return labels, {dcid: found[0] for dcid, found in types.result().items()}
