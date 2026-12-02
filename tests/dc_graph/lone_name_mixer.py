"""A fake `/v2/node` that answers names the way the dev mixer does.

The dev mixer answers a `->name` read naming one dcid with an empty entry for some named nodes
(`country/JPN`, `country/UKR`, `country/SWE` among them), and a `->*` read naming one of them
alone leaves its `name` arc out, while reads naming several dcids and a `->[name]` read name
them. `lone_name_mixer` serves `names` with that fault.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Collection, Mapping

import httpx

from dc_graph import NAME_ARC, GraphClient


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
    name_status: int | None = None,
    every_delay: float = 0.0,
) -> httpx.MockTransport:
    """`/v2/node` holding each node of `names` with that one name and a `typeOf` arc to
    `Place`, and each of `unnamed` with the `typeOf` arc alone. A `->name` read naming one dcid
    answers it with an empty entry, and a `->*` read naming one dcid answers its `typeOf` arc
    alone; every other read naming `name` or `->*` names it. Every node read answers each
    requested dcid, so an unknown dcid gets an empty entry. With `name_status`, a `NAME_ARC`
    read answers that HTTP status; a `->*` read waits `every_delay` seconds before it answers.
    Each request body is appended to `requests` when given."""

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if requests is not None:
            requests.append(payload)
        nodes = payload["nodes"]
        spec = payload["property"]
        if name_status is not None and spec == NAME_ARC:
            return httpx.Response(name_status, content=b"refused")
        if every_delay and spec == "->*":
            threading.Event().wait(every_delay)
        alone = len(nodes) == 1
        every = spec == "->*"
        named = not (alone and spec in ("->name", "->*")) and (every or "name" in _requested(spec))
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
    name_status: int | None = None,
    every_delay: float = 0.0,
    **kwargs,
) -> GraphClient:
    """A `GraphClient` with label, type and arcs caches and one attempt per read over
    `lone_name_mixer`."""
    return GraphClient(
        base_url="http://fake/core/api",
        transport=lone_name_mixer(
            names, requests, unnamed=unnamed, name_status=name_status, every_delay=every_delay
        ),
        label_cache_size=100,
        type_cache_size=100,
        arcs_cache_size=100,
        max_attempts=1,
        **kwargs,
    )
