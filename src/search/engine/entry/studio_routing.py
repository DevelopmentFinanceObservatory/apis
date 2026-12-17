"""Whether a raw_text request routes to Studio, and what its log line reports of the route.

A raw_text request that sets `RawTextInput.studio_routing` while `Settings.studio_router` is
``on`` routes (`routes`): the reading's analysis decides the route (`parser_read`,
`parsed.studio_route`). ``off`` answers such a request as one without the field, which turns
routing off without a client deploy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import dfo_apis.search.runtime.config as config  # module-attribute access for runtime-resolved values
from dfo_apis.search.models.doors.request import RawTextInput, ResolveInput
from dfo_apis.search.models.doors.response import StudioRoute

type Decision = Literal["auto", "offer", "none"]


def asks_for_routing(inp: ResolveInput) -> bool:
    """Whether `inp` is raw text that set `studio_routing`."""
    return isinstance(inp, RawTextInput) and inp.studio_routing


def routes(inp: ResolveInput) -> bool:
    """Whether `inp` routes: it asks for routing (`asks_for_routing`) while
    `Settings.studio_router` is ``on``."""
    return asks_for_routing(inp) and config.settings().studio_router == "on"


@dataclass(slots=True)
class RouteRecord:
    """What a routed request's `resolve` log line reports of its routing.

    `decision` is the route's mode, ``none`` when it routed nothing. `extract_kind` is the
    reading's kind, None on a cache hit or before the read returned. `served` is ``read`` for
    a route the request's own reading decided, ``cached`` on a layer-1 hit on a stored answer,
    ``shared`` on a layer-1 follower given a leader's answer it did not store, ``off`` on a
    request that set `studio_routing` while `Settings.studio_router` is ``off``, and None
    before the read returned.
    """

    decision: Decision | None = None
    extract_kind: str | None = None
    served: Literal["read", "cached", "shared", "off"] | None = None

    @classmethod
    def router_off(cls) -> RouteRecord:
        """The record of a request that asked for routing while the router is off."""
        return cls(decision="none", served="off")

    def note(self, kind: str, route: StudioRoute | None) -> None:
        """Record the route a reading of `kind` takes."""
        self.decision = route.mode if route is not None else "none"
        self.extract_kind = kind
        self.served = "read"

    def note_cached(self, route: StudioRoute | None, *, shared: bool) -> None:
        """Record the route a layer-1 hit replays, `shared` when a leader's answer that was
        not stored served it."""
        self.decision = route.mode if route is not None else "none"
        self.served = "shared" if shared else "cached"

    def log_fields(self) -> dict[str, object]:
        """The record as the `resolve` line's `studio_route` object."""
        return {
            "decision": self.decision,
            "extract_kind": self.extract_kind,
            "served": self.served,
        }
