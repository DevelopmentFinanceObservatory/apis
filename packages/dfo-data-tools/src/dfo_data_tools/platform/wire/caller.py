"""Who called: the identity token's claims for logs, and the `Caller` a limit counts against.

Cloud Run strips the token's signature, so its claims are unverified and authorise nothing. No
header value reaches a log line, and no raw address is stored.

An address key must equal the one the website computes (its `src/lib/proxy/caller.ts`), so a client
has one key on either path. `request.client` is unused, because `ProxyHeadersMiddleware` sets it
from the leftmost X-Forwarded-For entry, which the client writes.

A principal that does not match is refused, not counted by the website's address.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import ipaddress
import json
import logging
import re
from collections.abc import Mapping
from contextvars import ContextVar, Token
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

from dfo_data_tools.platform.runtime.config import CallerSettings
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from dfo_data_tools.platform.telemetry.job_output import key_digest
from dfo_data_tools.platform.wire.problem import Refusal

if TYPE_CHECKING:
    from starlette.requests import Request

SERVERLESS_AUTHORIZATION_HEADER = "x-serverless-authorization"
AUTHORIZATION_HEADER = "authorization"
CLIENT_HEADER = "X-DFO-Client"
"""Browsers may send this cross-origin."""

_CLIENT_FORMAT = re.compile(
    r"(?P<name>[^/\s()]+)/(?P<version>[^\s()]+)(?: \((?P<runtime>[^()]+)\))?"
)

_MAX_FIELD_LENGTH = 256
_MAX_CREDENTIAL_LENGTH = 4096
"""A longer value is junk, and decoding it would let a crafted payload exhaust the JSON parser's
recursion limit.
"""

_log = logging.getLogger("dfo_platform.request")
_caller_log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class CallerIdentity:
    token_present: bool
    email: str | None = None
    aud: str | None = None


def _clip(value: str) -> str:
    return value[:_MAX_FIELD_LENGTH]


def _clean(value: str) -> str:
    return _clip("".join(ch for ch in value if ch.isprintable()).strip())


def _claim(claims: Mapping[str, object], name: str) -> str | None:
    value = claims.get(name)
    return _clip(value) if isinstance(value, str) else None


def _unverified_claims(credential: str) -> Mapping[str, object]:
    if len(credential) > _MAX_CREDENTIAL_LENGTH:
        return {}
    segments = credential.split(".")
    if len(segments) < 2:
        return {}
    payload = segments[1]
    try:
        claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    except (ValueError, RecursionError):
        # ValueError covers bad base64, UTF-8 and JSON. RecursionError covers too deep a payload.
        return {}
    return claims if isinstance(claims, dict) else {}


def caller_identity_from_headers(headers: Mapping[str, str]) -> CallerIdentity:
    """Never raises. `headers` must look up names case-insensitively."""
    value = (
        headers.get(SERVERLESS_AUTHORIZATION_HEADER, "").strip()
        or headers.get(AUTHORIZATION_HEADER, "").strip()
    )
    if not value:
        return CallerIdentity(token_present=False)
    scheme, _, credential = value.partition(" ")
    claims = _unverified_claims(credential.strip() if scheme.lower() == "bearer" else "")
    return CallerIdentity(
        token_present=True, email=_claim(claims, "email"), aud=_claim(claims, "aud")
    )


def client_fields_from_headers(headers: Mapping[str, str]) -> dict[str, str]:
    raw = headers.get(CLIENT_HEADER)
    value = _clean(raw) if raw is not None else ""
    if not value:
        return {}
    fields = {"client_header": value}
    if match := _CLIENT_FORMAT.fullmatch(value):
        fields["client_name"] = match["name"]
        fields["client_version"] = match["version"]
        if match["runtime"] is not None:
            fields["client_runtime"] = match["runtime"]
    return fields


_OPENING_ID = re.compile(
    r"(?P<route>(?<!/internal)/(?i:shares?|embed|components|s)/+|(?=(?:cmp|comp|cps)_))(?P<id>[^/:]+)"
)
"""The routes under `/internal/components/` name no id that opens a page."""
_COMPONENT_ID = re.compile(r"(?:cmp|comp|cps)_[0-9A-HJKMNP-TV-Z]{26}")
"""The form of the ids `dfo_apis.presentation.store.ids` mints."""


def logged_path(path: str) -> str:
    """An id that opens a page prints as its digest. Only an exact component or composition id takes
    a component's digest length, since a longer digest of any other text could give away a
    share's id with a character added.
    """

    def digest(match: re.Match[str]) -> str:
        kind = "component" if _COMPONENT_ID.fullmatch(match["id"]) else "share"
        return match["route"] + key_digest(kind, match["id"])

    return _OPENING_ID.sub(digest, path)


def log_request_received(*, trace_id: str, method: str, path: str, in_flight: int) -> None:
    _log.info(
        "request_received",
        extra={
            JSON_FIELDS_ATTR: {
                "trace_id": trace_id,
                "http_method": method,
                "http_path": logged_path(path),
                "in_flight": in_flight,
            }
        },
    )


VERIFIED_VISITOR_LOG_FIELDS = "verified_visitor_log_fields"
SERVICE_ACCOUNT_LOG_FIELDS = "service_account_log_fields"
WITHHOLD_CLAIMS = "withhold_claimed_identity"
"""Set true where nothing in front of the service checks the ID token, so the client wrote its
claims.
"""


def log_request(
    *,
    method: str,
    path: str,
    status: int | None,
    headers: Mapping[str, str],
    verified_visitor: Mapping[str, str] | None = None,
    service_account: Mapping[str, object] | None = None,
    withhold_claims: bool = False,
) -> None:
    caller = caller_identity_from_headers(headers)
    claims = {} if withhold_claims else {"caller_email": caller.email, "caller_aud": caller.aud}
    user_agent = headers.get("user-agent")
    _log.info(
        "request",
        extra={
            JSON_FIELDS_ATTR: {
                "http_method": method,
                "http_path": logged_path(path),
                "http_status": status,
                "user_agent": _clip(user_agent) if user_agent is not None else None,
                "caller_token_present": caller.token_present,
                **claims,
                **client_fields_from_headers(headers),
                **(verified_visitor or {}),
                **(service_account or {}),
            }
        },
    )


CALLER_HEADER = "x-dfo-caller"
CALLER_PRINCIPAL_HEADER = "x-dfo-caller-principal"
FORWARDED_FOR_HEADER = "x-forwarded-for"

ADDRESS_KEY_PREFIX = "ip:"
"""Reference rows keyed by a caller start with it, which tells them from `secret-sha256:`
principals.
"""
USER_KEY_PREFIX = "user:"
CONVERSATION_KEY_PREFIX = "conversation:"
type CallerKind = Literal["address", "account", "conversation"]
CALLER_KEY_PREFIXES: Mapping[CallerKind, str] = MappingProxyType(
    {
        "address": ADDRESS_KEY_PREFIX,
        "account": USER_KEY_PREFIX,
        "conversation": CONVERSATION_KEY_PREFIX,
    }
)
"""A pin reference an open caller makes is keyed by a prefix and its digest."""
CALLER_KEY_DIGEST_LENGTH = 32
_DIGEST_LENGTH = CALLER_KEY_DIGEST_LENGTH
_ADDRESS_KEY = re.compile(rf"{ADDRESS_KEY_PREFIX}[0-9a-f]{{{_DIGEST_LENGTH}}}")
_USER_KEY = re.compile(rf"{USER_KEY_PREFIX}[0-9a-f]{{{_DIGEST_LENGTH}}}")
_CONVERSATION_KEY = re.compile(rf"{CONVERSATION_KEY_PREFIX}[0-9a-f]{{{_DIGEST_LENGTH}}}")
TURN_HEADER = "x-dfo-turn"
_TURN_ID = re.compile(r"tr_[0-9a-f]{16}")


@dataclass(frozen=True, slots=True)
class Caller:
    kind: CallerKind
    key: str


class CallerHeaderInvalid(Refusal):
    """An upstream vouched for a request with `CALLER_PRINCIPAL_HEADER` but did not send any single
    well-formed `CALLER_HEADER`. Counting it by address would put every client of the site on
    one limit, so it answers 400."""

    code = "request_invalid"

    def __init__(self) -> None:
        super().__init__(
            f"the request carries a valid {CALLER_PRINCIPAL_HEADER} but no single "
            f"{CALLER_HEADER} of the form ip:<32 lowercase hex digits>, "
            "user:<32 lowercase hex digits> or conversation:<32 lowercase hex digits>"
        )


class CallerUnresolved(Refusal):
    """This service cannot name a caller, because a presented `x-dfo-caller-principal` does not
    match `DFO_CALLER_PRINCIPAL`, `DFO_CALLER_HMAC_KEY` is unset, or the X-Forwarded-For entry
    `DFO_TRUSTED_PROXY_HOPS` names is missing or not an address. Each is a deployment fault a
    retry does not clear, so it answers non-retryable `internal_error` (500) on every door, and
    is logged. `service_unavailable` would tell the client a retry is expected to succeed."""

    code = "internal_error"

    def __init__(self, reason: str) -> None:
        super().__init__(f"this service cannot name the caller a write counts against: {reason}")


def fold_address(
    address: ipaddress.IPv4Address | ipaddress.IPv6Address, *, ipv6_prefix: int = 64
) -> str:
    """The text a caller digest hashes, which must match the website's `limiterBucket`.

    IPv6 folds to its block of `ipv6_prefix` bits, at most 64.
    """
    if not 0 < ipv6_prefix <= 64:
        raise ValueError(f"ipv6_prefix {ipv6_prefix} is outside 1 to 64")
    if isinstance(address, ipaddress.IPv4Address):
        return str(address)
    if address.ipv4_mapped is not None:
        return str(address.ipv4_mapped)
    # The integer drops any zone id, which `exploded` cannot parse back on Python 3.12.
    dropped = 128 - ipv6_prefix
    value = int(address) >> dropped << dropped
    groups = ":".join(f"{(value >> shift) & 0xFFFF:x}" for shift in (112, 96, 80, 64))
    return f"{groups}::/{ipv6_prefix}"


def address_key(address: str, *, hmac_key: str, ipv6_prefix: int = 64) -> str:
    folded = fold_address(ipaddress.ip_address(address), ipv6_prefix=ipv6_prefix)
    digest = hmac.new(hmac_key.encode(), folded.encode(), hashlib.sha256).hexdigest()
    return ADDRESS_KEY_PREFIX + digest[:_DIGEST_LENGTH]


def account_key(account: str, *, hmac_key: str) -> str:
    """Must match the website's `resolveAccountCaller`."""
    text = USER_KEY_PREFIX + account
    digest = hmac.new(hmac_key.encode(), text.encode(), hashlib.sha256).hexdigest()
    return USER_KEY_PREFIX + digest[:_DIGEST_LENGTH]


def _single(request: Request, header: str) -> str | None:
    values = request.headers.getlist(header)
    return values[0] if len(values) == 1 else None


def _vouched(request: Request, settings: CallerSettings) -> bool:
    secret = settings.caller_principal.get_secret_value()
    presented = _single(request, CALLER_PRINCIPAL_HEADER)
    return (
        bool(secret)
        and presented is not None
        and hmac.compare_digest(presented.encode(), secret.encode())
    )


def _principal_mismatch(settings: CallerSettings) -> CallerUnresolved:
    configured = bool(settings.caller_principal.get_secret_value())
    reason = (
        f"{CALLER_PRINCIPAL_HEADER} does not match DFO_CALLER_PRINCIPAL"
        if configured
        else f"{CALLER_PRINCIPAL_HEADER} is present and DFO_CALLER_PRINCIPAL is unset"
    )
    _caller_log.error("caller principal refused: %s", reason)
    return CallerUnresolved(reason)


def resolve_caller(request: Request, settings: CallerSettings, *, ipv6_prefix: int = 64) -> Caller:
    """Name the caller of `request` for a limit. A key an upstream names is taken as named.

    Raises:
        CallerHeaderInvalid: The principal matches, and `x-dfo-caller` is missing, repeated or
            malformed.
        CallerUnresolved: The principal does not match, or an address caller has no HMAC key or
            no usable X-Forwarded-For entry.
    """
    if request.headers.getlist(CALLER_PRINCIPAL_HEADER):
        if not _vouched(request, settings):
            raise _principal_mismatch(settings)
        named = _single(request, CALLER_HEADER)
        if named is not None and _ADDRESS_KEY.fullmatch(named):
            return Caller(kind="address", key=named)
        if named is not None and _USER_KEY.fullmatch(named):
            return Caller(kind="account", key=named)
        if named is not None and _CONVERSATION_KEY.fullmatch(named):
            return Caller(kind="conversation", key=named)
        raise CallerHeaderInvalid()
    return Caller(
        kind="address", key=resolve_address_key(request, settings, ipv6_prefix=ipv6_prefix)
    )


def resolve_address_key(
    request: Request, settings: CallerSettings, *, ipv6_prefix: int = 64
) -> str:
    """Raises:
    CallerUnresolved: `DFO_CALLER_HMAC_KEY` is unset, or the trusted X-Forwarded-For entry is
        missing or not an IP address.
    """
    hmac_key = settings.caller_hmac_key.get_secret_value()
    if not hmac_key:
        raise CallerUnresolved("DFO_CALLER_HMAC_KEY is unset")
    # Each proxy appends the address it saw, to the one header or as a further line.
    entries = [
        entry.strip()
        for value in request.headers.getlist(FORWARDED_FOR_HEADER)
        for entry in value.split(",")
    ]
    position = len(entries) - 1 - settings.trusted_proxy_hops
    address = entries[position] if position >= 0 else ""
    try:
        return address_key(address, hmac_key=hmac_key, ipv6_prefix=ipv6_prefix)
    except ValueError:
        raise CallerUnresolved(
            f"X-Forwarded-For holds {len(entries)} entries, and the one "
            f"DFO_TRUSTED_PROXY_HOPS={settings.trusted_proxy_hops} places from the right is "
            "missing or not an IP address"
        ) from None


SURFACE_HEADER = "x-dfo-surface"
USER_AGENT_HEADER = "x-dfo-user-agent"
MCP_CLIENT_HEADER = "x-dfo-mcp-client"
_MCP_CLIENT_NAME = re.compile(r"[ !#-\[\]-~]{1,128}")
"""Must match dfo-ai's `common.caller.MCP_CLIENT_NAME`."""
MCP_CLIENT_INVALID = "invalid"
MINT_ADMISSION_HEADER = "X-DFO-Mint-Admission"
"""Marks a mint that warms data no caller waits on yet."""
MINT_ADMISSION_BACKGROUND = "background"


class DeliverySurface(StrEnum):
    """Where a delivered request came from. `direct` is a request no principal vouches for, and
    `unknown` a vouched one that names no valid surface."""

    website = "website"
    api = "api"
    studio = "studio"
    mcp = "mcp"
    direct = "direct"
    unknown = "unknown"


_NAMEABLE_SURFACES = frozenset(
    {DeliverySurface.website, DeliverySurface.api, DeliverySurface.studio, DeliverySurface.mcp}
)
type CallerSource = Literal["vouched", "address", "none"]
type Admission = Literal["foreground", "background"]


@dataclass(frozen=True, slots=True)
class DeliveryIdentity:
    """Who a request delivers data to, as its delivery log line names them.

    `upstream` is the unverified `email` claim of the ID token.
    """

    caller: str | None
    caller_source: CallerSource
    upstream: str | None
    surface: DeliverySurface
    client: str | None
    user_agent: str | None
    admission: Admission
    turn_id: str | None
    mcp_client: str | None


UNRESOLVED_IDENTITY = DeliveryIdentity(
    caller=None,
    caller_source="none",
    upstream=None,
    surface=DeliverySurface.unknown,
    client=None,
    user_agent=None,
    admission="foreground",
    turn_id=None,
    mcp_client=None,
)


def named_surface(request: Request) -> DeliverySurface:
    """A claim until the caller principal beside it is checked."""
    named = (_single(request, SURFACE_HEADER) or "").strip().lower()
    return DeliverySurface(named) if named in _NAMEABLE_SURFACES else DeliverySurface.unknown


def _client_token(request: Request) -> str | None:
    match = _CLIENT_FORMAT.fullmatch(_clean(request.headers.get(CLIENT_HEADER, "")))
    return f"{match['name']}/{match['version']}" if match else None


def _mcp_client_of(request: Request) -> str | None:
    values = request.headers.getlist(MCP_CLIENT_HEADER)
    if not values:
        return None
    name = values[0].strip() if len(values) == 1 else None
    if name == "":
        return None
    return name if name is not None and _MCP_CLIENT_NAME.fullmatch(name) else MCP_CLIENT_INVALID


def _caller_of(
    request: Request, settings: CallerSettings, *, vouched: bool
) -> tuple[str | None, CallerSource]:
    """A vouched request's address is the upstream's, so without a valid `x-dfo-caller` it names no
    caller.
    """
    if vouched:
        named = _single(request, CALLER_HEADER)
        if named is not None and (
            _ADDRESS_KEY.fullmatch(named)
            or _USER_KEY.fullmatch(named)
            or _CONVERSATION_KEY.fullmatch(named)
        ):
            return named, "vouched"
        return None, "none"
    try:
        return resolve_address_key(request, settings), "address"
    except CallerUnresolved:
        return None, "none"


def delivery_identity(request: Request, settings: CallerSettings) -> DeliveryIdentity:
    """Never raises. A principal that does not match reads as none, so the request is `direct`."""
    try:
        admission: Admission = (
            "background"
            if request.headers.get(MINT_ADMISSION_HEADER, "").strip().lower()
            == MINT_ADMISSION_BACKGROUND
            else "foreground"
        )
        vouched = _vouched(request, settings)
        caller, source = _caller_of(request, settings, vouched=vouched)
        conversation = caller is not None and caller.startswith(CONVERSATION_KEY_PREFIX)
        if not vouched:
            surface = DeliverySurface.direct
        elif conversation:
            surface = DeliverySurface.studio
        else:
            surface = named_surface(request)
        turn = _single(request, TURN_HEADER)
        turn_id = turn if conversation and turn and _TURN_ID.fullmatch(turn) else None
        forwarded = _clean(request.headers.get(USER_AGENT_HEADER, "")) if vouched else ""
        own = _clean(request.headers.get("user-agent", ""))
        mcp_client = (
            _mcp_client_of(request)
            if vouched
            and caller is not None
            and (_ADDRESS_KEY.fullmatch(caller) or _USER_KEY.fullmatch(caller))
            else None
        )
        return DeliveryIdentity(
            caller=caller,
            caller_source=source,
            upstream=caller_identity_from_headers(request.headers).email,
            surface=surface,
            client=_client_token(request),
            user_agent=None if conversation else (forwarded or own or None),
            admission=admission,
            turn_id=turn_id,
            mcp_client=mcp_client,
        )
    except Exception as exc:
        # A log line's identity must not fail the request it describes.
        _caller_log.warning("delivery identity unresolved: %s", type(exc).__name__)
        return UNRESOLVED_IDENTITY


_delivery_identity: ContextVar[DeliveryIdentity] = ContextVar(
    "dfo_delivery_identity", default=UNRESOLVED_IDENTITY
)


def set_delivery_identity(identity: DeliveryIdentity) -> Token[DeliveryIdentity]:
    return _delivery_identity.set(identity)


def reset_delivery_identity(token: Token[DeliveryIdentity]) -> None:
    _delivery_identity.reset(token)


def current_delivery_identity() -> DeliveryIdentity:
    return _delivery_identity.get()
