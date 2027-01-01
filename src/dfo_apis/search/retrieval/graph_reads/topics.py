from __future__ import annotations

from dfo_apis.search.retrieval.clients.graph import EngineGraphClient, stand_in
from dfo_apis.search.runtime.config import settings
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.origin_catalogue.tables.topic_walk import walk_topics


def is_topic_candidate(sv_dcid: str, sv_type: str | None) -> bool:
    """Falls back to the "/topic/" dcid substring when `sv_type` is None."""
    if sv_type is not None:
        return sv_type == "Topic"
    return "/topic/" in sv_dcid


def expand_topics(
    root_dcids: list[str],
    *,
    graph: EngineGraphClient,
    max_depth: int = settings().topic_expand_max_depth,
    max_members: int = settings().topic_expand_max_members,
) -> dict[str, str]:
    catalogue = current_catalogue()
    standing: dict[str, str] = {}
    for leaf, root in topic_leaves(
        root_dcids, graph=graph, max_depth=max_depth, max_members=max_members
    ).items():
        dcid = stand_in(leaf, catalogue=catalogue)
        if dcid is not None:
            standing.setdefault(dcid, root)
    return standing


def topic_leaves(
    root_dcids: list[str],
    *,
    graph: EngineGraphClient,
    max_depth: int = settings().topic_expand_max_depth,
    max_members: int = settings().topic_expand_max_members,
) -> dict[str, str]:
    """Expand roots into leaf statistical variables, as `{leaf_dcid: root_dcid}` in walk order.

    The origin catalogue job runs the same walk. A leaf neither admitted nor superseded is dropped
    before it counts towards `max_members`, and an oversized root is dropped whole.
    """
    catalogue = current_catalogue()
    leaf_to_root: dict[str, str] = {}
    for root, leaves in walk_topics(
        root_dcids,
        graph=graph,
        max_depth=max_depth,
        max_members=max_members,
        admit=lambda dcid: (
            catalogue.is_superseded(dcid) or catalogue.admit_candidate(dcid) is not None
        ),
    ).items():
        # Each `__` segment adds a constraint, so this puts general members first when scores tie.
        for leaf in sorted(leaves, key=lambda dcid: dcid.count("__")):
            leaf_to_root.setdefault(leaf, root)
    return leaf_to_root
