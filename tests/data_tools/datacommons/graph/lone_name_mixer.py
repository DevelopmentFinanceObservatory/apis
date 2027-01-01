"""A fake `/v2/node` with the dev mixer's fault: a read naming one dcid can lose arcs, such as the
name of `country/JPN`. Naming it twice reads it whole. The fake is harsher: every lone read loses
every name.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping, Sequence

import httpx

from dfo_data_tools.datacommons.graph.client import GraphClient


def _requested(spec: str) -> tuple[str, ...]:
    body = spec.removeprefix("->")
    if body.startswith("[") and body.endswith("]"):
        return tuple(body[1:-1].split(","))
    return (body,)


def wire_nodes(payload: dict) -> list[str]:
    """An outgoing read of one dcid goes out as `[d, d]` and reads as `[d]`; any other list must
    have no repeat, so a fake built on this sees any other doubling.
    """
    nodes = payload["nodes"]
    if payload.get("property", "").startswith("->") and len(nodes) == 2 and nodes[0] == nodes[1]:
        return [nodes[0]]
    assert len(set(nodes)) == len(nodes), f"a /v2/node read repeats a dcid: {nodes!r}"
    return list(nodes)


def lone_name_mixer(
    names: Mapping[str, str],
    requests: list[dict] | None = None,
    *,
    unnamed: Collection[str] = (),
) -> httpx.MockTransport:
    """A read whose `nodes` has one entry answers without the `name` arc, whatever its spec. An
    unknown dcid gets an empty entry.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if requests is not None:
            requests.append(payload)
        nodes = wire_nodes(payload)
        spec = payload["property"]
        every = spec == "->*"
        lone = len(payload["nodes"]) == 1
        named = not lone and (every or "name" in _requested(spec))
        data: dict[str, dict] = {}
        for dcid in nodes:
            if dcid not in names and dcid not in unnamed:
                data[dcid] = {}
                continue
            arcs: dict[str, dict] = {}
            if every or "typeOf" in _requested(spec):
                arcs["typeOf"] = {"nodes": [{"dcid": "Place", "provenanceId": "dc/base/Place"}]}
            if named and dcid in names:
                arcs["name"] = {"nodes": [{"provenanceId": "dc/base/Place", "value": names[dcid]}]}
            data[dcid] = {"arcs": arcs} if arcs else {}
        return httpx.Response(200, json={"data": data})

    return httpx.MockTransport(handler)


def lone_name_client(
    names: Mapping[str, str],
    requests: list[dict] | None = None,
    *,
    unnamed: Collection[str] = (),
    **kwargs,
) -> GraphClient:
    kwargs.setdefault("duplicate_lone_node_reads", True)
    return GraphClient(
        base_url="http://fake/core/api",
        transport=lone_name_mixer(names, requests, unnamed=unnamed),
        label_cache_size=100,
        type_cache_size=100,
        arcs_cache_size=100,
        **kwargs,
    )


def paging_mixer(
    edges: Mapping[str, Sequence[tuple[str, str]]],
    *,
    page_size: int,
    requests: list[dict] | None = None,
) -> httpx.MockTransport:
    """Pages `->*` as the mixer's Spanner page builder does (`nodeEdgesToNodeResponse`): it counts
    edges over the requested list, duplicates kept, so a doubled node can lose an edge.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if requests is not None:
            requests.append(payload)
        nodes = payload["nodes"]
        limit = payload.get("limit", page_size)
        offset = int(payload.get("nextToken") or 0)
        rows = [(node, edge) for node in sorted(set(nodes)) for edge in edges.get(node, ())]
        fetched: dict[str, list[tuple[str, str]]] = {}
        for node, edge in rows[offset : offset + limit + 1]:
            fetched.setdefault(node, []).append(edge)
        body: dict = {"data": {}}
        counted = 0
        for node in sorted(nodes):
            node_edges = fetched.get(node)
            if node_edges is None:
                body["data"][node] = {}
                continue
            counted += len(node_edges)
            if counted == limit + 1 and "nextToken" not in body:
                node_edges = node_edges[:-1]
                body["nextToken"] = str(offset + limit)
            arcs: dict[str, dict] = {}
            for prop, target in node_edges:
                arcs.setdefault(prop, {"nodes": []})["nodes"].append({"dcid": target})
            body["data"][node] = {"arcs": arcs}
        return httpx.Response(200, json=body)

    return httpx.MockTransport(handler)
