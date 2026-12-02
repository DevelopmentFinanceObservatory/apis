"""A fake `/v2/node` that answers names the way the dev mixer does.

The dev mixer answers a `->name` read naming one dcid with an empty entry for some named nodes
(`country/JPN`, `country/UKR`, `country/SWE` among them), while a `->name` read naming several
dcids and a `->[name]` read name them. `lone_name_mixer` serves `names` with that fault.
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
    """`/v2/node` holding each node of `names` with that one name and nothing else. A `->name`
    read naming one dcid answers it with an empty entry; every other read naming `name` names
    it. Every node read answers each requested dcid, so an unknown dcid gets an empty entry. Each
    request body is appended to `requests` when given."""

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if requests is not None:
            requests.append(payload)
        nodes = payload["nodes"]
        spec = payload["property"]
        lone_bare_name = spec == "->name" and len(nodes) == 1
        data: dict[str, dict] = {}
        for dcid in nodes:
            if lone_bare_name or "name" not in _requested(spec) or dcid not in names:
                data[dcid] = {}
                continue
            data[dcid] = {
                "arcs": {
                    "name": {"nodes": [{"provenanceId": "dc/base/Place", "value": names[dcid]}]}
                }
            }
        return httpx.Response(200, json={"data": data})

    return httpx.MockTransport(handler)


def lone_name_client(
    names: Mapping[str, str], requests: list[dict] | None = None, **kwargs
) -> GraphClient:
    """A `GraphClient` with a label cache over `lone_name_mixer(names, requests)`."""
    return GraphClient(
        base_url="http://fake/core/api",
        transport=lone_name_mixer(names, requests),
        label_cache_size=100,
        **kwargs,
    )
