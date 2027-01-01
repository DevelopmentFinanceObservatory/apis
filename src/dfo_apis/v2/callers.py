"""Who calls a `/v2` route, and in which tier of the contract's limits (`x-limits`).

`resolve` is the one resolver, and the trust rules are data (`TRUST_RULES`, `SITE_RULES`). A relayed
or end-caller header is ignored or refused without the proof beside it. A key's caller is its
account exactly as its user token names it, so that the two share components, scopes and counts.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from types import MappingProxyType

from fastapi import Request

from dfo_apis.datasets.admission.ledger import Tier
from dfo_apis.datasets.admission.principals import Grant, Principal, Principals
from dfo_apis.v2.access import (
    ADDRESS_KEY,
    USER_SCOPES,
    Visitor,
    relayed,
    token_verifier,
    verify_bearer,
)
from dfo_apis.v2.api_keys import KeyedAccount, presented_key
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
    DeliverySurface,
    account_key,
    named_surface,
    resolve_address_key,
    resolve_caller,
)

UNRESOLVED_CALLER = "unresolved"
UNNAMED_CONVERSATIONS = "conversation:unnamed"
"""The one spend key of every conversation that names no end caller. A key for each would be no
limit, since anyone can open another conversation.
"""
IPV6_PREFIX = 56
END_CALLER_HEADER = "x-dfo-end-caller"

_ACCOUNT_PREFIX = CALLER_KEY_PREFIXES["account"]
_END_CALLER = re.compile(
    rf"(?:{_ACCOUNT_PREFIX}|{CALLER_KEY_PREFIXES['address']})[0-9a-f]{{{CALLER_KEY_DIGEST_LENGTH}}}"
)
_STATE = "v2_callers"


class Credential(StrEnum):
    """A kind of credential a `/v2` caller is proved by."""

    GUEST_TOKEN = "guest_token"
    USER_TOKEN = "user_token"
    FIRST_PARTY_TOKEN = "first_party_token"
    API_KEY = "api_key"
    DATASETS_GRANT = "datasets_grant"
    RELAYED_ACCOUNT = "relayed_account"
    RELAYED_ADDRESS = "relayed_address"
    MCP_ADDRESS = "mcp_address"
    STUDIO_ACCOUNT = "studio_account"
    STUDIO_ADDRESS = "studio_address"
    CONVERSATION = "conversation"
    ADDRESS = "address"


TRUST_RULES: Mapping[Credential, Tier] = MappingProxyType(
    {
        Credential.GUEST_TOKEN: Tier.ANONYMOUS,
        Credential.USER_TOKEN: Tier.SIGNED_IN,
        Credential.FIRST_PARTY_TOKEN: Tier.FIRST_PARTY,
        Credential.API_KEY: Tier.SIGNED_IN,
        Credential.DATASETS_GRANT: Tier.FIRST_PARTY,
        Credential.RELAYED_ACCOUNT: Tier.SIGNED_IN,
        Credential.RELAYED_ADDRESS: Tier.ANONYMOUS,
        # Claude and ChatGPT call from addresses their users share.
        Credential.MCP_ADDRESS: Tier.ANONYMOUS,
        Credential.STUDIO_ACCOUNT: Tier.SIGNED_IN,
        Credential.STUDIO_ADDRESS: Tier.ANONYMOUS,
        Credential.CONVERSATION: Tier.ANONYMOUS,
        Credential.ADDRESS: Tier.ANONYMOUS,
    }
)
"""A change to a trust rule also changes its rows in `tests/apis/v2/test_caller_resolution.py`."""

_ADDRESS_CREDENTIALS = frozenset(
    {
        Credential.ADDRESS,
        Credential.RELAYED_ADDRESS,
        Credential.MCP_ADDRESS,
        Credential.STUDIO_ADDRESS,
    }
)
_TOKEN_CREDENTIALS: Mapping[str, Credential] = MappingProxyType(
    {
        "guest": Credential.GUEST_TOKEN,
        "user": Credential.USER_TOKEN,
        "first-party": Credential.FIRST_PARTY_TOKEN,
    }
)


class Site(StrEnum):
    """A place that resolves the caller of a request."""

    ROUTE = "route"
    COMPONENT_WRITE = "component_write"
    RATE_WINDOW = "rate_window"


class Source(StrEnum):
    """A step of a site's resolution."""

    API_KEY = "api_key"
    VISITOR_TOKEN = "visitor_token"
    DATASETS_GRANT = "datasets_grant"
    VOUCHED_CALLER = "vouched_caller"
    RELAYED_ADDRESS = "relayed_address"
    CLIENT_ADDRESS = "client_address"
    REFUSE = "refuse"


SITE_RULES: Mapping[Site, tuple[Source, ...]] = MappingProxyType(
    {
        Site.ROUTE: (
            Source.API_KEY,
            Source.VISITOR_TOKEN,
            Source.DATASETS_GRANT,
            Source.VOUCHED_CALLER,
            Source.CLIENT_ADDRESS,
        ),
        Site.COMPONENT_WRITE: (
            Source.API_KEY,
            Source.VISITOR_TOKEN,
            Source.RELAYED_ADDRESS,
            Source.REFUSE,
        ),
        Site.RATE_WINDOW: (Source.RELAYED_ADDRESS, Source.CLIENT_ADDRESS),
    }
)
"""The first source that names a caller wins. The sites disagree on the same headers: a Datasets
grant is first-party at a route and vouches only for a visitor address at a component write.
"""


@dataclass(frozen=True, slots=True)
class V2Caller:
    tier: Tier
    key: str
    subject: str | None = None
    address_key: str | None = None
    scopes: frozenset[str] = frozenset()
    token: bool = False
    credential: Credential = Credential.ADDRESS
    keyed: KeyedAccount | None = None
    spend_key: str | None = None

    @property
    def address(self) -> str | None:
        """`None` for a caller not known by address."""
        return self.address_key or (self.key if self.credential in _ADDRESS_CREDENTIALS else None)

    @property
    def spend_keys(self) -> tuple[str, ...]:
        """The distinct keys whose model spend in the day must each admit the request."""
        if self.credential is Credential.MCP_ADDRESS:
            return (mcp_address_key(self.key),)
        return self.hourly_spend_keys

    @property
    def hourly_spend_keys(self) -> tuple[str, ...]:
        """An address has one key here whether it asks itself or through the public MCP server, so
        the two together are held to one part of the hour.
        """
        keys = (self.spend_key or self.key, self.address if self.anonymous else None)
        return tuple(dict.fromkeys(key for key in keys if key is not None))

    def may(self, scope: str) -> bool:
        if self.token:
            return scope in self.scopes
        return not self.anonymous and scope in {"builds", "components"}

    @property
    def anonymous(self) -> bool:
        return self.tier is Tier.ANONYMOUS


def mcp_address_key(address: str) -> str:
    return f"mcp {address}"


def _proved(credential: Credential, key: str) -> V2Caller:
    return V2Caller(TRUST_RULES[credential], key, credential=credential)


@dataclass(frozen=True, slots=True)
class _Inputs:
    caller: CallerSettings
    principals: Principals | None = None
    given_grants: Collection[object] = ()

    def principal(self, request: Request) -> Principal | None:
        return self.principals.parse(request) if self.principals is not None else None

    def grants(self, request: Request) -> Collection[object]:
        principal = self.principal(request)
        return principal.grants if principal is not None else self.given_grants


def resolve(
    request: Request, site: Site, *, principals: Principals, caller: CallerSettings
) -> V2Caller:
    """Raises `access.BearerRefused` for a visitor credential or API key that fails its check, and
    `ProblemError` (`401`, `400`, or `503` for a key that could not be checked).
    """
    return _memoised(request, site, _Inputs(caller=caller, principals=principals))


def _memoised(request: Request, site: Site, inputs: _Inputs) -> V2Caller:
    memo: dict[Site, V2Caller] = getattr(request.state, _STATE, None) or {}
    if site in memo:
        return memo[site]
    resolved = _resolve(request, site, inputs)
    memo[site] = resolved
    setattr(request.state, _STATE, memo)
    return resolved


def _resolve(request: Request, site: Site, inputs: _Inputs) -> V2Caller:
    caller = inputs.caller
    for source in SITE_RULES[site]:
        match source:
            case Source.API_KEY:
                if account := presented_key(request):
                    return _keyed_caller(request, account, caller)
            case Source.VISITOR_TOKEN:
                if visitor := _verified_visitor(request):
                    return _visitor_caller(request, visitor, inputs)
            case Source.DATASETS_GRANT:
                # A relaying service is not the caller: the caller it relays for is charged. This
                # applies with `DFO_PUBLIC_EDGE` off too, or every relayed visitor would be
                # first-party.
                if request.headers.getlist(CALLER_PRINCIPAL_HEADER):
                    continue
                principal = inputs.principal(request)
                if principal is not None and principal.grants and principal.label is not None:
                    return _proved(Credential.DATASETS_GRANT, principal.label)
            case Source.VOUCHED_CALLER:
                if request.headers.getlist(CALLER_PRINCIPAL_HEADER):
                    return _vouched_caller(request, caller)
            case Source.RELAYED_ADDRESS:
                if found := _relayed_address(request, site, inputs):
                    return found
            case Source.CLIENT_ADDRESS:
                return _address(request, caller)
            case Source.REFUSE:
                raise ProblemError(
                    "unauthenticated", detail="A component write needs a visitor token."
                )
    raise AssertionError(f"site {site} has no final source")


def _vouched_caller(request: Request, caller: CallerSettings) -> V2Caller:
    """Raises `ProblemError` (`401` for a bad caller principal, `400` for a bad caller)."""
    try:
        resolved = resolve_caller(request, caller, ipv6_prefix=IPV6_PREFIX)
    except CallerHeaderInvalid:
        raise ProblemError(
            "request_invalid",
            detail="A vouched request names its caller in one well-formed x-dfo-caller header.",
        ) from None
    except CallerUnresolved:
        raise ProblemError(
            "unauthenticated", detail="The x-dfo-caller-principal header is not valid."
        ) from None
    match resolved.kind:
        case "conversation":
            return _end_caller(request) or replace(
                _proved(Credential.CONVERSATION, resolved.key), spend_key=UNNAMED_CONVERSATIONS
            )
        case "account":
            return _proved(Credential.RELAYED_ACCOUNT, resolved.key)
        case _:
            mcp = named_surface(request) is DeliverySurface.mcp
            return _proved(
                Credential.MCP_ADDRESS if mcp else Credential.RELAYED_ADDRESS, resolved.key
            )


def _relayed_address(request: Request, site: Site, inputs: _Inputs) -> V2Caller | None:
    """`None` when no relay vouches. Raises `ProblemError` (`400`) for a relayed component write
    that names no visitor address.
    """
    if not relayed(request, caller=inputs.caller, grants=inputs.grants(request)):
        return None
    if site is Site.COMPONENT_WRITE:
        end_callers = request.headers.getlist(END_CALLER_HEADER)
        address = _named_address(request, END_CALLER_HEADER if end_callers else CALLER_HEADER)
        if address is None:
            raise ProblemError(
                "request_invalid",
                detail="A tokenless component write needs the end caller's address.",
            )
        return _proved(Credential.RELAYED_ADDRESS, address)
    for header in (END_CALLER_HEADER, CALLER_HEADER):
        if address := _named_address(request, header):
            return _proved(Credential.RELAYED_ADDRESS, address)
    return None


def _address(request: Request, settings: CallerSettings) -> V2Caller:
    try:
        key = resolve_address_key(request, settings, ipv6_prefix=IPV6_PREFIX)
    except CallerUnresolved:
        key = UNRESOLVED_CALLER
    return _proved(Credential.ADDRESS, key)


def _account_spend_key(account: str, settings: CallerSettings) -> str | None:
    hmac_key = settings.caller_hmac_key.get_secret_value()
    return account_key(account, hmac_key=hmac_key) if hmac_key else None


def _keyed_caller(request: Request, account: KeyedAccount, settings: CallerSettings) -> V2Caller:
    setattr(
        request.state,
        VERIFIED_VISITOR_LOG_FIELDS,
        {"token_tier": "api-key", "api_key_id": account.key_id, "sub": account.account},
    )
    return V2Caller(
        tier=TRUST_RULES[Credential.API_KEY],
        key=account.account,
        subject=account.account,
        scopes=USER_SCOPES,
        token=True,
        credential=Credential.API_KEY,
        keyed=account,
        spend_key=_account_spend_key(account.account, settings),
    )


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


def _visitor_caller(request: Request, visitor: Visitor, inputs: _Inputs) -> V2Caller:
    credential = _TOKEN_CREDENTIALS[visitor.tier]
    tier = TRUST_RULES[credential]
    address = None
    if tier is Tier.ANONYMOUS:
        if relayed(request, caller=inputs.caller, grants=inputs.grants(request)):
            address = visitor.adr
        elif request.headers.getlist(CALLER_PRINCIPAL_HEADER):
            logging.getLogger(__name__).error("Guest caller principal refused")
            raise ProblemError(
                "unauthenticated", detail="The x-dfo-caller-principal header is not valid."
            )
        else:
            address = _address(request, inputs.caller).key
    return V2Caller(
        tier=tier,
        key=visitor.sub,
        subject=visitor.sub,
        scopes=visitor.scopes,
        address_key=address,
        token=True,
        credential=credential,
        spend_key=(
            _account_spend_key(visitor.sub, inputs.caller) if tier is Tier.SIGNED_IN else None
        ),
    )


def _named_address(request: Request, header: str) -> str | None:
    values = request.headers.getlist(header)
    return values[0] if len(values) == 1 and ADDRESS_KEY.fullmatch(values[0]) else None


def _end_caller(request: Request) -> V2Caller | None:
    """`None` when the conversation names no end caller. Raises `ProblemError` (`400`)."""
    values = request.headers.getlist(END_CALLER_HEADER)
    if not values:
        return None
    if len(values) != 1 or not _END_CALLER.fullmatch(values[0]):
        raise ProblemError(
            "request_invalid",
            detail="A Studio conversation names the caller it serves in one well-formed "
            "x-dfo-end-caller header.",
        )
    account = values[0].startswith(_ACCOUNT_PREFIX)
    return _proved(Credential.STUDIO_ACCOUNT if account else Credential.STUDIO_ADDRESS, values[0])


def v2_caller(request: Request, *, principals: Principals, caller: CallerSettings) -> V2Caller:
    return resolve(request, Site.ROUTE, principals=principals, caller=caller)


def component_caller(
    request: Request, *, principals: Principals, caller: CallerSettings
) -> V2Caller:
    return resolve(request, Site.COMPONENT_WRITE, principals=principals, caller=caller)


def address_caller(
    request: Request, settings: CallerSettings, *, grants: Collection[object] = ()
) -> V2Caller:
    return _memoised(request, Site.RATE_WINDOW, _Inputs(caller=settings, given_grants=grants))


def resolved_caller(state: Mapping[str, object]) -> V2Caller | None:
    """The route's caller, else the component writer's, else the address window's."""
    memo = state.get(_STATE)
    if not isinstance(memo, dict):
        return None
    for site in (Site.ROUTE, Site.COMPONENT_WRITE, Site.RATE_WINDOW):
        if (found := memo.get(site)) is not None:
            return found
    return None


def admit_operation(
    request: Request, *, principals: Principals, grant: Grant = Grant.refresh
) -> Principal:
    """Return the service principal if it has the requested grant.

    The `x-dfo-service-token` alone proves it: a relay header or visitor token cannot authorise an
    operation. Raises `ProblemError` (`401`, or `403` without the grant).
    """
    principal = principals.parse(request)
    if principal.service_account is None:
        raise ProblemError(
            "unauthenticated",
            detail="This operation needs a service account's ID token in x-dfo-service-token.",
        )
    if grant not in principal.grants:
        raise ProblemError("forbidden", detail=f"This operation needs the {grant} grant.")
    return principal


def publishes(request: Request, caller: V2Caller, *, principals: Principals) -> bool:
    """A service's request it relays for a visitor may not."""
    if caller.token:
        return caller.tier is Tier.FIRST_PARTY
    if caller.credential is not Credential.DATASETS_GRANT:
        return False
    return Grant.publish in principals.parse(request).grants


__all__ = [
    "END_CALLER_HEADER",
    "IPV6_PREFIX",
    "SITE_RULES",
    "TRUST_RULES",
    "UNNAMED_CONVERSATIONS",
    "UNRESOLVED_CALLER",
    "Credential",
    "Site",
    "Source",
    "Tier",
    "V2Caller",
    "address_caller",
    "admit_operation",
    "component_caller",
    "publishes",
    "resolve",
    "resolved_caller",
    "v2_caller",
]
