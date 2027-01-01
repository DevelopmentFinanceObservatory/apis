"""The walk from Topic roots to their member variables, shared by Search and the catalogue job so
both see the same members.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Final, Protocol

TOPIC_EXPAND_MAX_DEPTH: Final[int] = 4
"""Four levels cover the deepest observed SDG chain."""

TOPIC_EXPAND_MAX_MEMBERS: Final[int] = 50
"""Topic and StatVarPeerGroup nodes can have thousands of members."""

_MEMBER_ARCS: Final[tuple[str, ...]] = ("relevantVariable", "member")

# SDG taxonomy containers use relevantVariable and member arcs at different levels.
_CONTAINER_TYPES: Final[frozenset[str]] = frozenset({"Topic", "StatVarPeerGroup"})


class ArcsReader(Protocol):
    """Reads each dcid's `->*` arcs; an absent node maps to `None`."""

    def node_arcs_batch(self, dcids: list[str]) -> Mapping[str, dict | None]: ...


def is_container_child(dcid: str, types: list[str] | None) -> bool:
    """Falls back to dcid substrings when the arc states no types, as in offline fixtures."""
    if types:
        return any(t in _CONTAINER_TYPES for t in types)
    return "/topic/" in dcid or "/svpg/" in dcid


def walk_topics(
    root_dcids: list[str],
    *,
    graph: ArcsReader,
    max_depth: int = TOPIC_EXPAND_MAX_DEPTH,
    max_members: int | None = TOPIC_EXPAND_MAX_MEMBERS,
    admit: Callable[[str], bool] | None = None,
) -> dict[str, list[str]]:
    """Each root's leaf variables, breadth first, batching each level across roots.

    A root with more than `max_members` leaves is dropped (`None` for no cap); a root with none maps
    to `[]`. A leaf `admit` rejects is not counted, and containers are walked regardless.
    """
    root_order = list(dict.fromkeys(root_dcids))
    visited: dict[str, set[str]] = {root: {root} for root in root_order}
    frontier: dict[str, list[str]] = {root: [root] for root in root_order}
    seen_leaves: dict[str, set[str]] = {root: set() for root in root_order}
    leaves: dict[str, list[str]] = {root: [] for root in root_order}
    declined: set[str] = set()

    for _ in range(max_depth):
        active_roots = [r for r in root_order if r not in declined and frontier[r]]
        if not active_roots:
            break
        merged_frontier = list(dict.fromkeys(dcid for r in active_roots for dcid in frontier[r]))
        arcs_by_dcid = graph.node_arcs_batch(merged_frontier)
        for r in active_roots:
            next_frontier: list[str] = []
            if _walk_level(
                frontier[r],
                arcs_by_dcid,
                visited=visited[r],
                seen_leaves=seen_leaves[r],
                leaves=leaves[r],
                next_frontier=next_frontier,
                max_members=max_members,
                admit=admit,
            ):
                declined.add(r)
                frontier[r] = []
            else:
                frontier[r] = next_frontier

    return {r: leaves[r] for r in root_order if r not in declined}


def _walk_level(
    frontier: list[str],
    arcs_by_dcid: Mapping[str, dict | None],
    *,
    visited: set[str],
    seen_leaves: set[str],
    leaves: list[str],
    next_frontier: list[str],
    max_members: int | None,
    admit: Callable[[str], bool] | None,
) -> bool:
    """Returns whether the root passed `max_members`."""
    for dcid in frontier:
        arcs = arcs_by_dcid.get(dcid)
        if arcs is None:
            continue
        for arc_name in _MEMBER_ARCS:
            for node in arcs.get(arc_name, {}).get("nodes", []):
                child = node.get("dcid")
                if child is None or child in visited or child in seen_leaves:
                    continue
                if is_container_child(child, node.get("types")):
                    visited.add(child)
                    next_frontier.append(child)
                    continue
                seen_leaves.add(child)
                if admit is not None and not admit(child):
                    continue
                leaves.append(child)
                if max_members is not None and len(leaves) > max_members:
                    return True
    return False


__all__ = [
    "TOPIC_EXPAND_MAX_DEPTH",
    "TOPIC_EXPAND_MAX_MEMBERS",
    "ArcsReader",
    "is_container_child",
    "walk_topics",
]
