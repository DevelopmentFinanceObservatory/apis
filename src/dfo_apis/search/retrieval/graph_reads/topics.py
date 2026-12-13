"""Identify Topic candidates and expand them to member statistical variables."""

from __future__ import annotations

from dfo_apis.search.retrieval.clients.graph import EngineGraphClient, stand_in
from dfo_apis.search.runtime.config import settings
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.origin_catalogue.tables.topic_walk import walk_topics


def is_topic_candidate(sv_dcid: str, sv_type: str | None) -> bool:
    """True when sv_dcid is a Topic node.

    Prefers the authoritative typeOf value. Falls back to the "/topic/"
    dcid-substring heuristic when sv_type is None (offline fixtures/fallback
    paths with no recall-side type info).
    """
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
    """The leaves `topic_leaves` reaches from `root_dcids`, as they stand (`stand_in`), each
    with its root: a superseded leaf as its successor, one with no successor dropped, and the
    first leaf standing as a dcid keeping it."""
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
    """Expand roots into their leaf statistical variables with `walk_topics`, which the origin catalogue
    job also runs to build its topic table, each leaf under its dcid.

    The walk reads arcs through `graph`, whose origin client expands a Topic listed in the bound
    catalogue's DFO or UN topic tables to its leaves in one level and no graph
    read (`dfo_data_tools.indexes.origin_catalogue.serving.graph`). Any other root reads the graph: SDG indicator topics
    reach leaves through three container hops, and batched arc reads keep graph round trips
    at ``max_depth`` regardless of root count. A leaf the bound catalogue
    neither admits nor supersedes is dropped before it counts towards its root's
    ``max_members`` cap; a superseded leaf counts, whatever it stands as, as it counted while
    its provenance was admitted. An oversized root is dropped without affecting others, and a
    root that does not keep any leaf contributes none. Shared containers are attributed to each root
    that reaches them.

    Returns ``{leaf_dcid: root_dcid}`` in walk order, the first root in ``root_dcids``
    winning when roots share a leaf. The keys are the leaves `derive.derive_shapes`
    confirms, and `expand_topics` gives what they stand as.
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
        # DCIDs encode added constraints as ``__`` segments. Fewer segments
        # puts general members first when the bind-aware tie-break scores tie.
        for leaf in sorted(leaves, key=lambda dcid: dcid.count("__")):
            leaf_to_root.setdefault(leaf, root)
    return leaf_to_root
