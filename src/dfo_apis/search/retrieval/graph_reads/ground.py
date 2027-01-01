"""Confirm graph nodes before minting `GraphRef` values."""

from __future__ import annotations

import contextlib

from dfo_apis.search.models.terms.grammar import GraphRef
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.runtime.errors import GroundingMiss


def ref_from_label(dcid: str, label: str | None) -> GraphRef:
    if label is None:
        raise GroundingMiss(dcid)
    return GraphRef(ref=dcid, label=label)


def graphref(dcid: str, *, graph: EngineGraphClient) -> GraphRef:
    """Raises `GroundingMiss` for an absent node and `EngineInfraError` for a transport failure."""
    return ref_from_label(dcid, graph.node_label(dcid))


def graphrefs(dcids: list[str], *, graph: EngineGraphClient) -> list[GraphRef]:
    """Confirm each dcid in input order, dropping absent nodes."""
    result: list[GraphRef] = []
    for dcid in dcids:
        with contextlib.suppress(GroundingMiss):
            result.append(graphref(dcid, graph=graph))
    return result
