"""Who calls a `/v2` route, and in which tier of the contract's limits (`x-limits`).

`resolve` is the one resolver: every `/v2` route, limiter and door that needs a caller calls
it, through `v2_caller`, `component_caller` or `address_caller`, and gets one typed `V2Caller`
or a refusal. The trust rules are data. `TRUST_RULES` maps each kind of credential
(`Credential`) to the tier it yields, with what proves it beside each row, and `SITE_RULES` says, for each place
that resolves a caller (`Site`), which sources it reads and in what order. The resolver
memoises its answer per site on the request, so every reader at one site sees one caller.

At the `ROUTE` site (`v2_caller`), a verified API key comes first (`api_keys.presented_key`),
where this service verifies keys, then a verified website visitor token, then a
Datasets principal with any grant on a request without `x-dfo-caller-principal`, then a caller a
relay vouches for with that header in `x-dfo-caller`, then the client address. `x-dfo-caller`
without the proof beside it is ignored. A vouched Studio
conversation counts under the caller it serves, which the harness names in `x-dfo-end-caller`
(`END_CALLER_HEADER`): the `user:` account or `ip:` visitor the website identified for the
turn. A conversation that names no end caller counts as an anonymous caller keyed by the
conversation. `x-dfo-end-caller` beside any other caller is ignored.

At the `COMPONENT_WRITE` site (`component_caller`), an API key or a visitor token comes first. A
tokenless
writer needs a relay, vouched by a Datasets grant or the caller principal, that names the
visitor's `ip:` address, in `x-dfo-end-caller` when present and `x-dfo-caller` otherwise. It is
anonymous and ownerless, even when its relay has a Datasets grant.

At the `RATE_WINDOW` site (`address_caller`), a refused request is counted for its rate headers
under the address a relay names, else the client address. It names no caller to serve.

A private operation checks the required grant before reading the request.
When the relay also vouches for a visitor, the visitor's key determines the limit.
A visitor token still takes precedence.

The caller key is what per-caller counts (queued jobs, open waits, daily counts) count under.
It is a first-party principal's label, else the resolved caller key, with an anonymous caller's
IPv6 address keyed by its /56 (`IPV6_PREFIX`). Otherwise it is `unresolved` for a caller the
service cannot name by address, as v1's analysis share does. A key an upstream names in
`x-dfo-caller` is the upstream's digest, taken as named.

A key's caller is its account, exactly as the account's user token names it, so the two share
their components, scopes and, unless the account has raised limits, their counts
(`limits.ledger.caller_limits`).

A caller's model spend counts under `V2Caller.spend_keys` by day and, for an anonymous caller, under
`V2Caller.hourly_spend_keys` by clock hour, which can differ from the keys of its other counts. An account's is the `user:` digest a relay names it by, computed here from its id
with `DFO_CALLER_HMAC_KEY`, so its keys, its website token and the questions Studio relays for it
share one row. Without that setting the account's id is the key, and relayed questions have a
row of their own. Conversations that name no end caller share one row (`UNNAMED_CONVERSATIONS`),
since anyone can open another.

A visitor credential that fails its check answers `401` (`access.verify_bearer`), and so does a key
the website does not know. A request
whose `x-dfo-caller-principal` matches no configured `DFO_CALLER_PRINCIPAL` answers `401
unauthenticated` at a route when no visitor token precedes it, and with a
guest token when no Datasets grant vouches for the relay. A vouched request whose
`x-dfo-caller` is missing, repeated or malformed answers `400 request_invalid`, as v1 answers
it, and so does a conversation whose `x-dfo-end-caller` is repeated or is not a `user:` or
`ip:` key.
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
from dfo_apis.datasets.runtime.config import PrincipalSource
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
"""The spend key of every conversation that names no end caller."""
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
        # A website-signed ES256 token with tier claim `guest`.
        Credential.GUEST_TOKEN: Tier.ANONYMOUS,
        # A website-signed ES256 token with tier claim `user`.
        Credential.USER_TOKEN: Tier.SIGNED_IN,
        # A website-signed ES256 token with tier claim `first-party`.
        Credential.FIRST_PARTY_TOKEN: Tier.FIRST_PARTY,
        # A key whose tag this service verified and whose account the website named.
        Credential.API_KEY: Tier.SIGNED_IN,
        # A Datasets principal with any grant: an `x-dfo-principal` secret, or in account mode
        # a verified `x-dfo-service-token` of an allowlisted service account.
        Credential.DATASETS_GRANT: Tier.FIRST_PARTY,
        # A `user:` digest in `x-dfo-caller`, vouched by `x-dfo-caller-principal`.
        Credential.RELAYED_ACCOUNT: Tier.SIGNED_IN,
        # An `ip:` digest a relay names, vouched by `x-dfo-caller-principal` or, at a component
        # write and the rate window, a Datasets grant.
        Credential.RELAYED_ADDRESS: Tier.ANONYMOUS,
        # An `ip:` digest in `x-dfo-caller` beside `x-dfo-surface: mcp`, both vouched by
        # `x-dfo-caller-principal`. Claude and ChatGPT call from addresses their users share.
        Credential.MCP_ADDRESS: Tier.ANONYMOUS,
        # A `user:` digest in `x-dfo-end-caller` beside a vouched `conversation:` caller.
        Credential.STUDIO_ACCOUNT: Tier.SIGNED_IN,
        # An `ip:` digest in `x-dfo-end-caller` beside a vouched `conversation:` caller.
        Credential.STUDIO_ADDRESS: Tier.ANONYMOUS,
        # A vouched `conversation:` caller that names no end caller.
        Credential.CONVERSATION: Tier.ANONYMOUS,
        # No credential: the X-Forwarded-For entry `DFO_TRUSTED_PROXY_HOPS` names.
        Credential.ADDRESS: Tier.ANONYMOUS,
    }
)
"""The tier each credential yields, in both principal modes. Changing a trust rule is one row
here and its rows in `tests/apis/v2/test_caller_resolution.py`."""

_ADDRESS_CREDENTIALS = frozenset(
    {
        Credential.ADDRESS,
        Credential.RELAYED_ADDRESS,
        Credential.MCP_ADDRESS,
        Credential.STUDIO_ADDRESS,
    }
)
"""The credentials whose caller key is an address."""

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
"""The sources each site reads, the first that names a caller winning. The sites disagree for
the same headers. A Datasets grant is first-party at a route and vouches only for a visitor
address at a component write."""


@dataclass(frozen=True, slots=True)
class V2Caller:
    """The caller of one request: its tier, the key its counts go under, and the credential
    that proved it."""

    tier: Tier
    key: str
    subject: str | None = None
    address_key: str | None = None
    scopes: frozenset[str] = frozenset()
    token: bool = False
    credential: Credential = Credential.ADDRESS
    keyed: KeyedAccount | None = None
    """The account and limits of the API key that proved the caller, when one did."""
    spend_key: str | None = None
    """The key its model spend counts under in place of `key`, when the two differ."""

    @property
    def address(self) -> str | None:
        """The key of the address the caller is at: a guest's, or the caller key of one known by
        address alone. `None` for any other caller."""
        return self.address_key or (self.key if self.credential in _ADDRESS_CREDENTIALS else None)

    @property
    def spend_keys(self) -> tuple[str, ...]:
        """The distinct keys whose model spend in the day must each admit the request (module
        docstring)."""
        if self.credential is Credential.MCP_ADDRESS:
            return (mcp_address_key(self.key),)
        return self.hourly_spend_keys

    @property
    def hourly_spend_keys(self) -> tuple[str, ...]:
        """The same for the clock hour. An address has one key here whether it asks itself or
        through the public MCP server, so the two together hold it to one part of the hour."""
        keys = (self.spend_key or self.key, self.address if self.anonymous else None)
        return tuple(dict.fromkeys(key for key in keys if key is not None))

    def may(self, scope: str) -> bool:
        """Whether the visitor or legacy tier grants this scope."""
        if self.token:
            return scope in self.scopes
        return not self.anonymous and scope in {"builds", "components"}

    @property
    def anonymous(self) -> bool:
        return self.tier is Tier.ANONYMOUS


def mcp_address_key(address: str) -> str:
    """The key that counts an address's calls through the public MCP server in a day, apart from
    the visitors who ask there themselves."""
    return f"mcp {address}"


def _proved(credential: Credential, key: str) -> V2Caller:
    """A tokenless caller proved by `credential`, in the tier `TRUST_RULES` gives it."""
    return V2Caller(TRUST_RULES[credential], key, credential=credential)


@dataclass(frozen=True, slots=True)
class _Inputs:
    """What a site reads besides the headers: the Datasets principals, or the grants a caller
    of `address_caller` already parsed."""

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
    """The caller of `request` at `site`, read by `SITE_RULES` and resolved once per site.

    Raises:
        access.BearerRefused: `401` for a visitor credential or an API key that fails its check.
        ProblemError: `401 unauthenticated` for a caller principal that fails its check, or a
            tokenless component write no relay vouches for, and `400 request_invalid` for a
            vouched request with no well-formed caller. `503 upstream_unavailable` for a key
            that could not be checked.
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
                # A service that relays a request sends the caller it relays for. The proof of
                # that caller is checked below, and the caller is charged in place of the service.
                # This applies with `DFO_PUBLIC_EDGE` off too: a rule that waited for it would make
                # every relayed visitor first-party while the relays already send a service token.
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
    """The caller a request with `x-dfo-caller-principal` names.

    Raises:
        ProblemError: `401 unauthenticated` for a caller principal that matches no configured
            secret, and `400 request_invalid` for a missing, repeated or malformed caller.
    """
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
    """The visitor address a relay names, or `None` when no relay vouches for the request.

    Raises:
        ProblemError: `400 request_invalid` for a relayed component write that names no
            visitor address.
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
    """The key a relay names `account` by, or `None` when no HMAC key is set to compute it."""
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
    account = values[0].startswith(_ACCOUNT_PREFIX)
    return _proved(Credential.STUDIO_ACCOUNT if account else Credential.STUDIO_ADDRESS, values[0])


def v2_caller(request: Request, *, principals: Principals, caller: CallerSettings) -> V2Caller:
    """The caller of `request` at a route (`Site.ROUTE`)."""
    return resolve(request, Site.ROUTE, principals=principals, caller=caller)


def component_caller(
    request: Request, *, principals: Principals, caller: CallerSettings
) -> V2Caller:
    """The writer of a component (`Site.COMPONENT_WRITE`)."""
    return resolve(request, Site.COMPONENT_WRITE, principals=principals, caller=caller)


def address_caller(
    request: Request, settings: CallerSettings, *, grants: Collection[object] = ()
) -> V2Caller:
    """The address window of a refused request (`Site.RATE_WINDOW`), with the Datasets
    `grants` the request carries."""
    return _memoised(request, Site.RATE_WINDOW, _Inputs(caller=settings, given_grants=grants))


def resolved_caller(state: Mapping[str, object]) -> V2Caller | None:
    """The caller a request resolved, read from its scope's `state`: the route's, else the
    component writer's, else the address window's, or `None` when no site resolved one."""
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

    `DATASETS_PRINCIPAL_SOURCE` selects which credential to check, either the
    `x-dfo-principal` secret or the `x-dfo-service-token`. A relay header or
    visitor token cannot authorise the operation. The component drawing route
    checks the visitor separately through `resolve` at `Site.ROUTE`.

    Raises:
        ProblemError: `401 unauthenticated` for a request with no principal proof that passes
            its check (no secret that matches a configured one, or no verified service account),
            and `403 forbidden` for a proof without the requested grant.
    """
    principal = principals.parse(request)
    proved = (
        principal.service_account is not None
        if principal.source is PrincipalSource.ACCOUNT
        else bool(principal.grants)
    )
    if not proved:
        raise ProblemError(
            "unauthenticated", detail="This operation needs a first-party principal proof."
        )
    if grant not in principal.grants:
        raise ProblemError("forbidden", detail=f"This operation needs the {grant} grant.")
    return principal


def publishes(request: Request, caller: V2Caller, *, principals: Principals) -> bool:
    """Whether `caller` may use the first-party answer options: a first-party token, or a
    service's request for itself with the `publish` grant. One it relays for a visitor may not."""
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
