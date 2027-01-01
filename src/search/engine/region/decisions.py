"""Gates for set references and the places a Spec binds."""

from __future__ import annotations

import logging

from dfo_apis.search.families.places.place import default_place_scope_message
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import PLACE_SCOPE_DEFAULTED
from dfo_apis.search.models.terms.grammar import GraphRef
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.runtime.degraded_reads import DegradedReads
from dfo_data_tools.materialise.reads.place_scope import DefaultPlaceScope
from search.engine.region.place_set import PlaceSet

logger = logging.getLogger(__name__)


def detect_set_ref(
    *,
    value_dcids: list[str],
    graph: EngineGraphClient,
) -> GraphRef | None:
    """The taxonomy parent whose full child set equals the members, else None. Call on what/how axes
    only.
    """
    if len(value_dcids) < 2:
        return None
    arcs = graph.node_arcs_batch(value_dcids)
    parent: str | None = None
    for dcid in value_dcids:
        member_arcs = arcs.get(dcid) or {}
        parent_nodes = member_arcs.get("isPartOf", {}).get("nodes", [])
        parent_dcids = [n["dcid"] for n in parent_nodes if "dcid" in n]
        if len(parent_dcids) != 1:
            return None
        p = parent_dcids[0]
        if parent is None:
            parent = p
        elif p != parent:
            return None
    if parent is None:
        return None
    children = set(graph.child_dcids(parent))
    if children != set(value_dcids):
        return None
    label = graph.node_labels_batch([parent]).get(parent)
    if label is None:
        return None
    return GraphRef(ref=parent, label=label)


class PlaceSetRefusedError(Exception):
    """A shape cannot bind its place sets. An elected shape answers no data, and any other is
    dropped.
    """


class PlaceSetTooLargeError(PlaceSetRefusedError):
    """A shape's places exceed `SearchSettings.max_child_places`, counted as distinct dcids per role
    and summed.
    """

    def __init__(self, *, count: int, bound: int) -> None:
        super().__init__(f"{count} places exceed the bound of {bound}")
        self.count = count
        self.bound = bound


class PartyReadingWithdrawn(Exception):
    """A party reading cannot answer, so the part is resolved again without it, keeping the record
    `lost` without the scopes it consulted.
    """

    def __init__(self, *, lost: DegradedReads | None = None) -> None:
        super().__init__("party reading withdrawn")
        self.lost = lost if lost is not None else DegradedReads()


class PlaceSetNotAdmittedError(PlaceSetRefusedError):
    """Sets with no reading that every role they fill admits, in query order."""

    def __init__(self, place_sets: tuple[PlaceSet, ...]) -> None:
        super().__init__(f"no admitted reading for {', '.join(s.name for s in place_sets)}")
        self.place_sets = place_sets


def place_scope_defaulted_warning(scope: DefaultPlaceScope) -> Warning:
    return Warning(
        code=PLACE_SCOPE_DEFAULTED,
        severity="warn",
        message=default_place_scope_message(scope),
    )
