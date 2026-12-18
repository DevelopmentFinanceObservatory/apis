"""Who calls a `/v2` route, and in which tier of the contract's limits (`x-limits`).

A verified website visitor takes precedence over Datasets grants and vouched caller keys.

A vouched Studio conversation counts under the caller it serves, which the harness names in
`x-dfo-end-caller` (`END_CALLER_HEADER`): the `user:` account or `ip:` visitor the website
identified for the turn. An account is `signed-in` and a visitor `anonymous`, keyed as the
website named them, so a Studio call spends the limit a call to `/v2` through the website
spends. A conversation that names no end caller counts as an anonymous caller keyed by the
conversation. The conversation stays the request's caller in its delivery log line.

The caller key is what per-caller counts (queued jobs, open waits, daily counts) count under.
It is a first-party principal's label, else the resolved caller key, with an anonymous caller's IPv6
address keyed by its /56 (`IPV6_PREFIX`, the contract's `x-limits`). Otherwise it is `unresolved` for a
caller the service cannot name by address, as v1's analysis share does. A key an upstream names
in `x-dfo-caller` is the upstream's digest, taken as named.

A request whose `x-dfo-caller-principal` matches no configured `DFO_CALLER_PRINCIPAL` has
a credential that fails its check, so it answers `401 unauthenticated`. A vouched request
whose `x-dfo-caller` is missing, repeated or malformed answers `400 request_invalid`, as v1
answers it, and so does a conversation whose `x-dfo-end-caller` is repeated or is not a
`user:` or `ip:` key. `x-dfo-end-caller` beside any other caller is ignored.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Collection
from dataclasses import dataclass
from enum import StrEnum

from fastapi import Request

from dfo_apis.datasets.admission.principals import Principals
from dfo_apis.v2.access import ADDRESS_KEY, Visitor, relayed, token_verifier, verify_bearer
from dfo_apis.v2.problems import ProblemError
from dfo_data_tools.platform.runtime.config import CallerSettings
from dfo_data_tools.platform.wire.caller import (
    CALLER_HEADER,
    CALLER_KEY_DIGEST_LENGTH,
    CALLER_KEY_PREFIXES,
    CALLER_PRINCIPAL_HEADER,
    VERIFIED_VISITOR_LOG_FIELDS,
    CallerHeaderInvalid,
    CallerUnresolved,
    resolve_address_key,
    resolve_caller,
)

UNRESOLVED_CALLER = "unresolved"
IPV6_PREFIX = 56
END_CALLER_HEADER = "x-dfo-end-caller"

_ACCOUNT_PREFIX = CALLER_KEY_PREFIXES["account"]
_END_CALLER = re.compile(
    rf"(?:{_ACCOUNT_PREFIX}|{CALLER_KEY_PREFIXES['address']})[0-9a-f]{{{CALLER_KEY_DIGEST_LENGTH}}}"
)


class Tier(StrEnum):
    ANONYMOUS = "anonymous"
    SIGNED_IN = "signed-in"
    FIRST_PARTY = "first-party"


@dataclass(frozen=True, slots=True)
class V2Caller:
    """The caller of one request: its tier and the key its counts go under."""

    tier: Tier
    key: str
    subject: str | None = None
    address_key: str | None = None
    scopes: frozenset[str] = frozenset()
    token: bool = False

    @property
    def count_keys(self) -> tuple[str, ...]:
        """The distinct subject and address buckets that must both admit the request."""
        if self.address_key is None or self.address_key == self.key:
            return (self.key,)
        return self.key, self.address_key

    def may(self, scope: str) -> bool:
        """Whether the visitor or legacy tier grants this scope."""
        if self.token:
            return scope in self.scopes
        return not self.anonymous and scope in {"builds", "components"}

    @property
    def anonymous(self) -> bool:
        return self.tier is Tier.ANONYMOUS


def v2_caller(request: Request, *, principals: Principals, caller: CallerSettings) -> V2Caller:
    """The caller of `request`, as the module docstring describes.

    Raises:
        ProblemError: `401 unauthenticated` for a caller principal that fails its check, and
            `400 request_invalid` for a vouched request with no well-formed caller.
    """
    if visitor := _verified_visitor(request):
        return _visitor_caller(request, visitor, principals=principals, caller=caller)
    principal = principals.parse(request)
    if principal.grants and principal.label is not None:
        return V2Caller(tier=Tier.FIRST_PARTY, key=principal.label)
    try:
        resolved = resolve_caller(request, caller, ipv6_prefix=IPV6_PREFIX)
    except CallerHeaderInvalid:
        raise ProblemError(
            "request_invalid",
            detail="A vouched request names its caller in one well-formed x-dfo-caller header.",
        ) from None
    except CallerUnresolved:
        if request.headers.getlist(CALLER_PRINCIPAL_HEADER):
            raise ProblemError(
                "unauthenticated", detail="The x-dfo-caller-principal header is not valid."
            ) from None
        return V2Caller(tier=Tier.ANONYMOUS, key=UNRESOLVED_CALLER)
    if resolved.kind == "conversation":
        return _end_caller(request) or V2Caller(tier=Tier.ANONYMOUS, key=resolved.key)
    tier = Tier.SIGNED_IN if resolved.kind == "account" else Tier.ANONYMOUS
    return V2Caller(tier=tier, key=resolved.key)


def _verified_visitor(request: Request) -> Visitor | None:
    visitor = verify_bearer(request, *token_verifier())
    if visitor is not None:
        setattr(
            request.state,
            VERIFIED_VISITOR_LOG_FIELDS,
            {
                "token_tier": visitor.tier,
                "token_kid": visitor.kid,
                "token_jti": visitor.jti,
                "sub": visitor.sub,
            },
        )
    return visitor


def _visitor_caller(
    request: Request, visitor: Visitor, *, principals: Principals, caller: CallerSettings
) -> V2Caller:
    tier = {
        "guest": Tier.ANONYMOUS,
        "user": Tier.SIGNED_IN,
        "first-party": Tier.FIRST_PARTY,
    }[visitor.tier]
    address = None
    if tier is Tier.ANONYMOUS:
        if relayed(request, caller=caller, grants=principals.parse(request).grants):
            address = visitor.adr
        elif request.headers.getlist(CALLER_PRINCIPAL_HEADER):
            logging.getLogger(__name__).error("Guest caller principal refused")
            raise ProblemError(
                "unauthenticated", detail="The x-dfo-caller-principal header is not valid."
            )
        else:
            address = address_caller(request, caller).key
    return V2Caller(
        tier=tier,
        key=visitor.sub,
        subject=visitor.sub,
        scopes=visitor.scopes,
        address_key=address,
        token=True,
    )


def address_caller(
    request: Request, settings: CallerSettings, *, grants: Collection[object] = ()
) -> V2Caller:
    """Resolve the anonymous address window without consulting the visitor credential."""
    if relayed(request, caller=settings, grants=grants):
        for header in (END_CALLER_HEADER, CALLER_HEADER):
            if address := _named_address(request, header):
                return V2Caller(Tier.ANONYMOUS, address)
    try:
        key = resolve_address_key(request, settings, ipv6_prefix=IPV6_PREFIX)
    except CallerUnresolved:
        key = UNRESOLVED_CALLER
    return V2Caller(Tier.ANONYMOUS, key)


def _named_address(request: Request, header: str) -> str | None:
    values = request.headers.getlist(header)
    return values[0] if len(values) == 1 and ADDRESS_KEY.fullmatch(values[0]) else None


def component_caller(
    request: Request, *, principals: Principals, caller: CallerSettings
) -> V2Caller:
    """Identify a component writer, including a tokenless request vouched for by a relay.

    A tokenless writer is anonymous and ownerless even when its relay holds a Datasets grant.
    """
    if visitor := _verified_visitor(request):
        return _visitor_caller(request, visitor, principals=principals, caller=caller)
    if not relayed(request, caller=caller, grants=principals.parse(request).grants):
        raise ProblemError("unauthenticated", detail="A component write needs a visitor token.")
    end_callers = request.headers.getlist(END_CALLER_HEADER)
    address = _named_address(request, END_CALLER_HEADER if end_callers else CALLER_HEADER)
    if address is None:
        raise ProblemError(
            "request_invalid", detail="A tokenless component write needs the end caller's address."
        )
    return V2Caller(Tier.ANONYMOUS, address)


def _end_caller(request: Request) -> V2Caller | None:
    """The caller a vouched conversation serves (`END_CALLER_HEADER`), or `None` when it
    names none.

    Raises:
        ProblemError: `400 request_invalid` for a repeated or malformed end caller.
    """
    values = request.headers.getlist(END_CALLER_HEADER)
    if not values:
        return None
    if len(values) != 1 or not _END_CALLER.fullmatch(values[0]):
        raise ProblemError(
            "request_invalid",
            detail="A Studio conversation names the caller it serves in one well-formed "
            "x-dfo-end-caller header.",
        )
    tier = Tier.SIGNED_IN if values[0].startswith(_ACCOUNT_PREFIX) else Tier.ANONYMOUS
    return V2Caller(tier=tier, key=values[0])


__all__ = [
    "END_CALLER_HEADER",
    "IPV6_PREFIX",
    "UNRESOLVED_CALLER",
    "Tier",
    "V2Caller",
    "address_caller",
    "component_caller",
    "v2_caller",
]
