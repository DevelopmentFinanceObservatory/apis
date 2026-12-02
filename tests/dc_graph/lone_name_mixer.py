"""A fake `/v2/node` that answers names the way the dev mixer does.

The dev mixer answers a `->name` read naming one dcid with an empty entry for some named nodes
(`country/JPN`, `country/UKR`, `country/SWE` among them), and a `->*` read naming one of them
alone leaves its `name` arc out, while reads naming several dcids and a `->[name]` read name
them. `lone_name_mixer` serves `names` with that fault.
"""

from __future__ import annotations

import json
from collections.abc import Mapping

import httpx

from dc_graph import GraphClient


def _requested(spec: str) -> tuple[str, ...]:
    """The properties of an outgoing arc spec: `->p` or `->[p1,p2]`."""
    body = spec.removeprefix("->")
    if body.startswith("[") and body.endswith("]"):
        return tuple(body[1:-1].split(","))
    return (body,)


def lone_name_mixer(
    names: Mapping[str, str], requests: list[dict] | None = None
) -> httpx.MockTransport:
    """`/v2/node` holding each node of `names` with that one name and a `typeOf` arc to
    `Place`. A `->name` read naming one dcid answers it with an empty entry, and a `->*` read
    naming one dcid answers its `typeOf` arc alone; every other read naming `name` or `->*`
    names it. Every node read answers each requested dcid, so an unknown dcid gets an empty
    entry. Each request body is appended to `requests` when given."""

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if requests is not None:
            requests.append(payload)
        nodes = payload["nodes"]
        spec = payload["property"]
        alone = len(nodes) == 1
        every = spec == "->*"
        named = not (alone and spec in ("->name", "->*")) and (every or "name" in _requested(spec))
        data: dict[str, dict] = {}
        for dcid in nodes:
            if dcid not in names:
                data[dcid] = {}
                continue
            arcs: dict[str, dict] = {}
            if every or "typeOf" in _requested(spec):
                arcs["typeOf"] = {"nodes": [{"dcid": "Place", "provenanceId": "dc/base/Place"}]}
            if named:
                arcs["name"] = {"nodes": [{"provenanceId": "dc/base/Place", "value": names[dcid]}]}
            data[dcid] = {"arcs": arcs} if arcs else {}
        return httpx.Response(200, json={"data": data})

    return httpx.MockTransport(handler)


def lone_name_client(
    names: Mapping[str, str], requests: list[dict] | None = None, **kwargs
) -> GraphClient:
    """A `GraphClient` with label and arcs caches over `lone_name_mixer(names, requests)`."""
    return GraphClient(
        base_url="http://fake/core/api",
        transport=lone_name_mixer(names, requests),
        label_cache_size=100,
        arcs_cache_size=100,
        **kwargs,
    )
