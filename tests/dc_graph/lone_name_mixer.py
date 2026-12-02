"""A fake `/v2/node` that answers names the way the dev mixer does.

The dev mixer answers a `->name` read naming one dcid with an empty entry for some named nodes
(`country/JPN`, `country/UKR`, `country/SWE` among them), and a `->*` read naming one of them
leaves its `name` arc out. A read naming several dcids names them, and so does a read naming the
one dcid twice, which the mixer answers under that dcid once. `lone_name_mixer` serves `names`
with that fault.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping

import httpx

from dc_graph import GraphClient


def _requested(spec: str) -> tuple[str, ...]:
    """The properties of an outgoing arc spec: `->p` or `->[p1,p2]`."""
    body = spec.removeprefix("->")
    if body.startswith("[") and body.endswith("]"):
        return tuple(body[1:-1].split(","))
    return (body,)


def lone_name_mixer(
    names: Mapping[str, str],
    requests: list[dict] | None = None,
    *,
    unnamed: Collection[str] = (),
) -> httpx.MockTransport:
    """`/v2/node` holding each node of `names` with that one name and a `typeOf` arc to
    `Place`, and each of `unnamed` with the `typeOf` arc alone. A `->name` or `->*` read whose
    `nodes` list holds one entry answers without the `name` arc; every other read naming `name`
    or `->*` names the node. Each distinct requested dcid is answered once, an unknown one with
    an empty entry. Each request body is appended to `requests` when given."""

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if requests is not None:
            requests.append(payload)
        nodes = payload["nodes"]
        spec = payload["property"]
        every = spec == "->*"
        lone = len(nodes) == 1 and spec in ("->name", "->*")
        named = not lone and (every or "name" in _requested(spec))
        data: dict[str, dict] = {}
        for dcid in dict.fromkeys(nodes):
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
    """A `GraphClient` with label, type and arcs caches over `lone_name_mixer`."""
    return GraphClient(
        base_url="http://fake/core/api",
        transport=lone_name_mixer(names, requests, unnamed=unnamed),
        label_cache_size=100,
        type_cache_size=100,
        arcs_cache_size=100,
        **kwargs,
    )
