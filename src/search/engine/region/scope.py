"""Build resolved scopes from member dcids and graph labels and types.

`build_scope` is pure. Labels and types are read once over the union of member dcids, so a response
waits for one graph call however many specs it has. An answer's scope members are the ones its read
plan serves, which coverage counts its breadth from.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from dfo_apis.search.models.spec.resolved_facts import ResolvedScope
from dfo_apis.search.models.terms.entity import ResolvedEntity
from dfo_apis.search.models.terms.vocab import EntityRoleKey
from dfo_apis.search.retrieval.plans.coverage import scope_members
from dfo_data_tools.materialise.reads.place_scope import scope_places
from search.engine.region.refs import side_by_side

if TYPE_CHECKING:
    from collections.abc import Iterable

    from dfo_apis.search.models.spec.options import SlotOptions
    from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
    from dfo_apis.search.retrieval.materialise.results import Materialised
    from dfo_apis.search.retrieval.plans.plan_kinds import ReadPlan


def scope_axis(mat_result: Materialised) -> EntityRoleKey:
    if mat_result.discovered_scope is not None:
        return mat_result.discovered_scope.axis
    return "observationAbout"


def scope_unsettled(mat_result: Materialised) -> bool:
    """Whether any asked `StatVar`'s default place scope is a countries fallback this request alone
    took.
    """
    return mat_result.default_scope is not None and not mat_result.default_scope.settled


def build_scope(
    axis: EntityRoleKey,
    member_dcids: list[str],
    labels: dict[str, str],
    types: dict[str, str],
    *,
    unsettled: bool = False,
) -> ResolvedScope:
    """A place scope is ordered by `scope_places` (Earth last), as the datasets door states it. A
    role scope is sorted by dcid.
    """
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


def stated_menus(menus: Iterable[SlotOptions], *, unsettled: bool) -> list[SlotOptions]:
    """Drop rows and coverage where the scope is unsettled, since a mint of a pick reads places the
    answer lacks too.
    """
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
    """The members `plan` serves, so they match those coverage counts. A carrier with no plan lists
    those its resolver recorded.
    """
    if mat_result.scope_member_dcids is None:
        return None
    if plan is None or mat_result.coverage_form is None:
        return mat_result.scope_member_dcids
    return scope_members(plan, mat_result.coverage_form)


def fetch_scope_members(
    member_dcids: list[str], *, graph: EngineGraphClient
) -> tuple[dict[str, str], dict[str, str]]:
    """Callers pass the union of all specs' members once per response."""
    if not member_dcids:
        return {}, {}
    labels, types = side_by_side(
        lambda: graph.node_labels_batch(member_dcids),
        lambda: graph.node_types_batch(member_dcids),
    )
    return labels, {dcid: found[0] for dcid, found in types.items()}
