"""Whether a raw_text request routes to Studio, and what its log line reports of the route.

`Settings.studio_router` set to ``off`` turns routing off without a client deploy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import dfo_apis.search.runtime.config as config  # module-attribute access for runtime-resolved values
from dfo_apis.search.models.request import RawTextInput, ResolveInput
from dfo_apis.search.models.response import StudioRoute

type Decision = Literal["auto", "offer", "none"]


def asks_for_routing(inp: ResolveInput) -> bool:
    return isinstance(inp, RawTextInput) and inp.studio_routing


def routes(inp: ResolveInput) -> bool:
    return asks_for_routing(inp) and config.settings().studio_router == "on"


@dataclass(slots=True)
class RouteRecord:
    """What a routed request's `resolve` log line reports of its routing.

    `served` is ``read`` for a route the request's reading decided, ``cached`` for a stored answer,
    ``shared`` for a leader's unstored answer, ``off`` while the router is off, and None before the
    read returns.
    """

    decision: Decision | None = None
    extract_kind: str | None = None
    served: Literal["read", "cached", "shared", "off"] | None = None

    @classmethod
    def router_off(cls) -> RouteRecord:
        return cls(decision="none", served="off")

    def note(self, kind: str, route: StudioRoute | None) -> None:
        self.decision = route.mode if route is not None else "none"
        self.extract_kind = kind
        self.served = "read"

    def note_cached(self, route: StudioRoute | None, *, shared: bool) -> None:
        self.decision = route.mode if route is not None else "none"
        self.served = "shared" if shared else "cached"

    def log_fields(self) -> dict[str, object]:
        return {
            "decision": self.decision,
            "extract_kind": self.extract_kind,
            "served": self.served,
        }
