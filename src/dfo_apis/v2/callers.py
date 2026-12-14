"""Who calls a `/v2` route, and in which tier of the contract's limits (`x-limits`).

Until `/v2` verifies tokens, the tier comes from what v1 already recognises:

- `first-party`: the request has a Datasets principal header with any grant
  (`dfo_apis.datasets.admission.principals.Principals.parse`), the shared secret `ai`, the
  website and the replay probe send.
- `signed-in`: an upstream that has `DFO_CALLER_PRINCIPAL` vouches for an account caller
  (`user:`), the key the website derives for a request made with an API key
  (`dfo_data_tools.platform.wire.caller.resolve_caller`).
- `anonymous`: everything else, a vouched Studio conversation (`conversation:`) included. The
  contract counts a relayed visitor in the tier of the token the relay sends, and a
  conversation key carries no signed-in user's token, so it counts as a guest.

The caller key is what per-caller counts (queued jobs, open waits) count under: a first-party
principal's label, else the resolved caller key, else `unresolved` for a caller the service
cannot name, as v1's analysis share does.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from fastapi import Request

from dfo_apis.datasets.admission.principals import Principals
from dfo_data_tools.platform.runtime.config import CallerSettings
from dfo_data_tools.platform.wire.caller import (
    CallerHeaderInvalid,
    CallerUnresolved,
    resolve_caller,
)

UNRESOLVED_CALLER = "unresolved"


class Tier(StrEnum):
    ANONYMOUS = "anonymous"
    SIGNED_IN = "signed-in"
    FIRST_PARTY = "first-party"


@dataclass(frozen=True, slots=True)
class V2Caller:
    """The caller of one request: its tier and the key its counts go under."""

    tier: Tier
    key: str

    @property
    def anonymous(self) -> bool:
        return self.tier is Tier.ANONYMOUS


def v2_caller(request: Request, *, principals: Principals, caller: CallerSettings) -> V2Caller:
    """The caller of `request`, as the module docstring describes."""
    principal = principals.parse(request)
    if principal.grants and principal.label is not None:
        return V2Caller(tier=Tier.FIRST_PARTY, key=principal.label)
    try:
        resolved = resolve_caller(request, caller)
    except (CallerUnresolved, CallerHeaderInvalid):
        return V2Caller(tier=Tier.ANONYMOUS, key=UNRESOLVED_CALLER)
    tier = Tier.SIGNED_IN if resolved.kind == "account" else Tier.ANONYMOUS
    return V2Caller(tier=tier, key=resolved.key)


__all__ = ["UNRESOLVED_CALLER", "Tier", "V2Caller", "v2_caller"]
