"""Who calls a `/v2` route, and in which tier of the contract's limits (`x-limits`).

`resolve` is the one resolver: every `/v2` route, limiter and door that needs a caller calls
it, through `v2_caller`, `component_caller` or `address_caller`, and gets one typed `V2Caller`
or a refusal. The trust rules are data. `TRUST_RULES` maps each kind of credential
(`Credential`) to what proves it and the tier it yields, and `SITE_RULES` says, for each place
that resolves a caller (`Site`), which sources it reads and in what order. The resolver
memoises its answer per site on the request, so every reader at one site sees one caller.

At the `ROUTE` site (`v2_caller`), a verified website visitor token comes first, then a
Datasets principal with any grant, then a caller a relay vouches for with
`x-dfo-caller-principal` in `x-dfo-caller`, then the client address. A vouched Studio
conversation counts under the caller it serves, which the harness names in `x-dfo-end-caller`
(`END_CALLER_HEADER`): the `user:` account or `ip:` visitor the website identified for the
turn. A conversation that names no end caller counts as an anonymous caller keyed by the
conversation. `x-dfo-end-caller` beside any other caller is ignored.

At the `COMPONENT_WRITE` site (`component_caller`), a visitor token comes first. A tokenless
writer needs a relay, vouched by a Datasets grant or the caller principal, that names the
visitor's `ip:` address, in `x-dfo-end-caller` when present and `x-dfo-caller` otherwise. It is
anonymous and ownerless, even when its relay has a Datasets grant.

At the `RATE_WINDOW` site (`address_caller`), a refused request is counted for its rate headers
under the address a relay names, else the client address. It names no caller to serve.

A first-party operation under `/internal/presentation/` or `/internal/graph/` admits its
caller by `admit_operation`: a Datasets principal proof holding the `refresh` grant. The
component drawing alone then reads a visitor token, through `resolve` at the `ROUTE` site.

The caller key is what per-caller counts (queued jobs, open waits, daily counts) count under.
It is a first-party principal's label, else the resolved caller key, with an anonymous caller's
IPv6 address keyed by its /56 (`IPV6_PREFIX`). Otherwise it is `unresolved` for a caller the
service cannot name by address, as v1's analysis share does. A key an upstream names in
`x-dfo-caller` is the upstream's digest, taken as named.

A visitor credential that fails its check answers `401` (`access.verify_bearer`). A request
whose `x-dfo-caller-principal` matches no configured `DFO_CALLER_PRINCIPAL` answers `401
unauthenticated` at a route when no visitor token or Datasets grant precedes it, and with a
guest token when no Datasets grant vouches for the relay. A vouched request whose
`x-dfo-caller` is missing, repeated or malformed answers `400 request_invalid`, as v1 answers
it, and so does a conversation whose `x-dfo-end-caller` is repeated or is not a `user:` or
`ip:` key.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType

from fastapi import Request

from dfo_apis.datasets.admission.ledger import Tier
from dfo_apis.datasets.admission.principals import Grant, Principal, Principals
from dfo_apis.datasets.runtime.config import PrincipalSource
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
_STATE = "v2_callers"


class Credential(StrEnum):
    """A kind of credential a `/v2` caller is proved by."""

    GUEST_TOKEN = "guest_token"
    USER_TOKEN = "user_token"
    FIRST_PARTY_TOKEN = "first_party_token"
    DATASETS_GRANT = "datasets_grant"
    RELAYED_ACCOUNT = "relayed_account"
    RELAYED_ADDRESS = "relayed_address"
    STUDIO_ACCOUNT = "studio_account"
    STUDIO_ADDRESS = "studio_address"
    CONVERSATION = "conversation"
    ADDRESS = "address"


class Proof(StrEnum):
    """What a credential's holder presented to prove it."""

    VISITOR_TOKEN = "visitor_token"
    DATASETS_PRINCIPAL = "datasets_principal"
    RELAY = "relay"
    ADDRESS = "address"


@dataclass(frozen=True, slots=True)
class TrustRule:
    """What proves one kind of credential, the tier it yields, and the kind of proof."""

    proved_by: str
    tier: Tier
    proof: Proof


TRUST_RULES: Mapping[Credential, TrustRule] = MappingProxyType(
    {
        Credential.GUEST_TOKEN: TrustRule(
            "a website-signed ES256 token with tier claim `guest`",
            Tier.ANONYMOUS,
            Proof.VISITOR_TOKEN,
        ),
        Credential.USER_TOKEN: TrustRule(
            "a website-signed ES256 token with tier claim `user`",
            Tier.SIGNED_IN,
            Proof.VISITOR_TOKEN,
        ),
        Credential.FIRST_PARTY_TOKEN: TrustRule(
            "a website-signed ES256 token with tier claim `first-party`",
            Tier.FIRST_PARTY,
            Proof.VISITOR_TOKEN,
        ),
        Credential.DATASETS_GRANT: TrustRule(
            "a Datasets principal with any grant: an `x-dfo-principal` secret, or in account "
            "mode a verified `x-dfo-service-token` of an allowlisted service account",
            Tier.FIRST_PARTY,
            Proof.DATASETS_PRINCIPAL,
        ),
        Credential.RELAYED_ACCOUNT: TrustRule(
            "a `user:` digest in `x-dfo-caller`, vouched by `x-dfo-caller-principal`",
            Tier.SIGNED_IN,
            Proof.RELAY,
        ),
        Credential.RELAYED_ADDRESS: TrustRule(
            "an `ip:` digest a relay names, vouched by `x-dfo-caller-principal` or, outside a "
            "route, a Datasets grant",
            Tier.ANONYMOUS,
            Proof.RELAY,
        ),
        Credential.STUDIO_ACCOUNT: TrustRule(
            "a `user:` digest in `x-dfo-end-caller` beside a vouched `conversation:` caller",
            Tier.SIGNED_IN,
            Proof.RELAY,
        ),
        Credential.STUDIO_ADDRESS: TrustRule(
            "an `ip:` digest in `x-dfo-end-caller` beside a vouched `conversation:` caller",
            Tier.ANONYMOUS,
            Proof.RELAY,
        ),
        Credential.CONVERSATION: TrustRule(
            "a vouched `conversation:` caller that names no end caller",
            Tier.ANONYMOUS,
            Proof.RELAY,
        ),
        Credential.ADDRESS: TrustRule(
            "no credential: the X-Forwarded-For entry `DFO_TRUSTED_PROXY_HOPS` names",
            Tier.ANONYMOUS,
            Proof.ADDRESS,
        ),
    }
)
"""The tier each credential yields in both principal modes, and how it is proved. Changing a
trust rule is one row here and its row in `tests/apis/v2/test_caller_resolution.py`."""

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

    VISITOR_TOKEN = "visitor_token"
    DATASETS_GRANT = "datasets_grant"
    VOUCHED_CALLER = "vouched_caller"
    RELAYED_ADDRESS = "relayed_address"
    CLIENT_ADDRESS = "client_address"
    REFUSE = "refuse"


SITE_RULES: Mapping[Site, tuple[Source, ...]] = MappingProxyType(
    {
        Site.ROUTE: (
            Source.VISITOR_TOKEN,
            Source.DATASETS_GRANT,
            Source.VOUCHED_CALLER,
            Source.CLIENT_ADDRESS,
        ),
        Site.COMPONENT_WRITE: (Source.VISITOR_TOKEN, Source.RELAYED_ADDRESS, Source.REFUSE),
        Site.RATE_WINDOW: (Source.RELAYED_ADDRESS, Source.CLIENT_ADDRESS),
    }
)
"""The sources each site reads, the first that names a caller winning. The sites disagree for
the same headers: a Datasets grant is first-party at a route and vouches only for a visitor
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
    def proof(self) -> Proof:
        """How the caller was proved (`TRUST_RULES`)."""
        return TRUST_RULES[self.credential].proof

    @property
    def anonymous(self) -> bool:
        return self.tier is Tier.ANONYMOUS


def _proved(credential: Credential, key: str) -> V2Caller:
    """A tokenless caller proved by `credential`, in the tier `TRUST_RULES` gives it."""
    return V2Caller(TRUST_RULES[credential].tier, key, credential=credential)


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
        access.BearerRefused: `401` for a visitor credential that fails its check.
        ProblemError: `401 unauthenticated` for a caller principal that fails its check, or a
            tokenless component write no relay vouches for, and `400 request_invalid` for a
            vouched request with no well-formed caller.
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
            case Source.VISITOR_TOKEN:
                if visitor := _verified_visitor(request):
                    return _visitor_caller(request, visitor, inputs)
            case Source.DATASETS_GRANT:
                principal = inputs.principal(request)
                if principal is not None and principal.grants and principal.label is not None:
                    return _proved(Credential.DATASETS_GRANT, principal.label)
            case Source.VOUCHED_CALLER:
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
        return _proved(Credential.ADDRESS, UNRESOLVED_CALLER)
    vouched = bool(request.headers.getlist(CALLER_PRINCIPAL_HEADER))
    match resolved.kind:
        case "conversation":
            return _end_caller(request) or _proved(Credential.CONVERSATION, resolved.key)
        case "account":
            return _proved(Credential.RELAYED_ACCOUNT, resolved.key)
        case _:
            credential = Credential.RELAYED_ADDRESS if vouched else Credential.ADDRESS
            return _proved(credential, resolved.key)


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
    tier = TRUST_RULES[credential].tier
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


@dataclass(frozen=True, slots=True)
class Admitted:
    """A first-party operation's caller: the visitor its token names, when the operation
    reads one and the request carries it, else `None`."""

    visitor: V2Caller | None = None


def admit_operation(
    request: Request,
    *,
    principals: Principals,
    caller: CallerSettings,
    reads_visitor: bool = False,
) -> Admitted:
    """Admit `request` to a first-party operation under `/internal/presentation/` or
    `/internal/graph/`: the Datasets principal proof `principals` reads by
    `DATASETS_PRINCIPAL_SOURCE`, the `x-dfo-principal` secret or the `x-dfo-service-token`, must
    hold the `refresh` grant. No relay header or visitor token admits. An operation that
    `reads_visitor`, the component drawing alone, then reads the visitor token through
    `resolve` at `Site.ROUTE`, so an owner reads an unpublished card.

    Raises:
        ProblemError: `401 unauthenticated` for a request with no principal proof that
            checks: no secret that matches a configured one, or no verified service account;
            `403 forbidden` for a proof without the `refresh` grant.
        access.BearerRefused: `401` for a visitor token that fails its check, where the
            operation reads one.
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
    if Grant.refresh not in principal.grants:
        raise ProblemError("forbidden", detail="This operation needs the refresh grant.")
    if not reads_visitor:
        return Admitted()
    resolved = resolve(request, Site.ROUTE, principals=principals, caller=caller)
    return Admitted(resolved if resolved.token else None)


def publishes(request: Request, caller: V2Caller, *, principals: Principals) -> bool:
    """Whether `caller` may use the first-party answer options: a first-party token, or a
    tokenless request with the `publish` grant."""
    if caller.token:
        return caller.tier is Tier.FIRST_PARTY
    return Grant.publish in principals.parse(request).grants


__all__ = [
    "END_CALLER_HEADER",
    "IPV6_PREFIX",
    "SITE_RULES",
    "TRUST_RULES",
    "UNRESOLVED_CALLER",
    "Admitted",
    "Credential",
    "Proof",
    "Site",
    "Source",
    "Tier",
    "TrustRule",
    "V2Caller",
    "address_caller",
    "admit_operation",
    "component_caller",
    "publishes",
    "resolve",
    "resolved_caller",
    "v2_caller",
]
