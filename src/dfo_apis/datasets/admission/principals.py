"""Admit callers by a shared principal secret or an allowlisted Google service account.

In secret mode, callers name themselves in one header, `DATASETS_PRINCIPAL_HEADER` (default `x-dfo-principal`),
whose value is a shared secret the calling service sets itself. Nothing in this service or in
front of it sets, replaces, or removes the header, so knowing a secret is what admits a caller.
Each configured secret has one grant:

- `DATASETS_FIRST_PARTY_PRINCIPAL` has `publish`, which opens the publish and recipe routes.
  `ai` sends it.
- `DATASETS_PIN_FIRST_PARTY_PRINCIPAL` has `pin`, whose pins spend no caller limit. The
  pin route admits every caller and does not require any grant. The website sends it.
- `LIVE_REFRESH_PRINCIPAL` has `refresh`, which opens the frame refresh and the Presentation
  render routes. The website and `ai` both send it.
- `PRESENTATION_SHARE_IMPORT_PRINCIPAL` has `share_import`, which opens the Presentation share
  import route, whose door refuses a caller lacking it with its refusal. The website's share
  migration job sends it.
- `VERIFY_PRINCIPAL` has `verify`, which opens an analysis request with `verify` set and the
  Presentation share sample, both refusing a caller lacking it with `verify_not_permitted`.
  The replay probe sends it.

A secret configured under two names has both grants, and an empty secret has none.
`Principals.parse` reads one request's header into a `Principal`, comparing the value with every
configured secret in constant time, so a response time reveals neither which secret matched nor
a prefix of one. A missing or repeated header names nobody. `Principals.require` returns the
check a route runs before FastAPI reads its body, refusing a principal that lacks the grant with
the grant's 403 refusal. In account mode, only the verified workload ID token grants access.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import re
from collections.abc import Callable, Coroutine, Mapping
from dataclasses import dataclass, field
from typing import Any, Self

from anyio import CapacityLimiter
from anyio.to_thread import run_sync
from fastapi import Request, Response
from starlette.types import ASGIApp, Receive, Scope, Send

from dfo_apis.datasets.admission.oidc import LiveOidcVerifier, OidcRejected, OidcUnavailable
from dfo_apis.datasets.runtime.config import Grant, PrincipalSettings, PrincipalSource
from dfo_data_tools.platform.web.json_body import CheckedBodyRoute
from dfo_data_tools.platform.web.version import PLATFORM_CAPABILITY_VERSION
from dfo_data_tools.platform.wire.caller import SERVICE_ACCOUNT_LOG_FIELDS
from dfo_data_tools.platform.wire.codes import PLATFORM_CODE_CATALOGUE
from dfo_data_tools.platform.wire.problem import BACKPRESSURE_HEADERS, Envelope, Refusal

logger = logging.getLogger(__name__)


SERVICE_TOKEN_HEADER = "x-dfo-service-token"
_COMPACT_JWT = re.compile(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+){2}")
_SERVICE_ACCOUNT_EMAIL = re.compile(r"[a-z0-9._-]+@[a-z0-9.-]+\.gserviceaccount\.com")
ACCOUNT_LABEL_PATTERN = f"account:{_SERVICE_ACCOUNT_EMAIL.pattern}"
_MAX_SERVICE_TOKEN = 16_384
_VERIFIER = LiveOidcVerifier()
_VERIFICATION_THREADS = 4
_PLATFORM_ENVELOPE = Envelope(PLATFORM_CODE_CATALOGUE, PLATFORM_CAPABILITY_VERSION)


class PublishNotPermitted(Refusal):
    """The caller lacks the `publish` grant."""

    code = "publish_not_permitted"

    def __init__(self, *, presented: bool = False) -> None:
        self.presented = presented
        detail = "the publish permission is not granted to this caller"
        if not presented:
            detail = f"no principal header was presented; {detail}"
        super().__init__(detail)


class RefreshNotPermitted(Refusal):
    """The caller lacks the `refresh` grant."""

    code = "refresh_not_permitted"

    def __init__(self, *, presented: bool = False) -> None:
        self.presented = presented
        detail = "live refresh is restricted to its first-party principal"
        if not presented:
            detail = f"no principal header was presented; {detail}"
        super().__init__(detail)


class VerifyNotPermitted(Refusal):
    """The caller lacks the `verify` grant."""

    code = "verify_not_permitted"

    def __init__(self, *, presented: bool = False) -> None:
        self.presented = presented
        detail = "verification is restricted to its first-party principal"
        if not presented:
            detail = f"no principal header was presented; {detail}"
        super().__init__(detail)


@dataclass(frozen=True)
class Principal:
    """The caller that one request names. `presented` is the header's value, the first of several
    when it repeats, and `None` when it is absent. In account mode a marker records credential
    presence, and `service_account` names the verified identity. `presented` stays out of repr.
    """

    presented: str | None = field(repr=False)
    grants: frozenset[Grant]
    service_account: str | None = None
    source: PrincipalSource = PrincipalSource.SECRET

    @property
    def label(self) -> str | None:
        """A stable service-account name or secret digest for logs and stored rows."""
        if self.source is PrincipalSource.ACCOUNT:
            return f"account:{self.service_account}" if self.service_account else None
        if self.presented is None:
            return None
        return f"secret-sha256:{hashlib.sha256(self.presented.encode()).hexdigest()[:16]}"

    def refusal(self, grant: Grant) -> Refusal:
        """The 403 a route needing `grant` answers this caller with."""
        match grant:
            case Grant.publish:
                return PublishNotPermitted(presented=self.presented is not None)
            case Grant.pin:
                raise ValueError("the pin route admits every caller, so no route requires `pin`")
            case Grant.refresh:
                return RefreshNotPermitted(presented=self.presented is not None)
            case Grant.verify:
                return VerifyNotPermitted(presented=self.presented is not None)
            case Grant.records:
                raise ValueError("the v2 record operations raise their own refusal")
            case Grant.component_accounts:
                raise ValueError("the website account operations raise their own refusal")
            case Grant.share_import:
                raise ValueError(
                    "the share import route raises its own refusal "
                    "(`dfo_apis.presentation.shares.access.ShareImportNotPermitted`)"
                )


@dataclass(frozen=True)
class Principals:
    """Resolve first-party grants from the configured credential source."""

    header: str
    secrets: tuple[tuple[str, Grant], ...] = field(repr=False)
    source: PrincipalSource = PrincipalSource.SECRET
    accounts: Mapping[Grant, frozenset[str]] = field(default_factory=dict)
    audience: str = ""
    verifier: LiveOidcVerifier = field(default=_VERIFIER, repr=False)

    @classmethod
    def resolve(
        cls,
        *,
        settings: PrincipalSettings,
        principal_header: str | None = None,
        publish: frozenset[str] | None = None,
        pin: frozenset[str] | None = None,
        refresh: frozenset[str] | None = None,
        share_import: frozenset[str] | None = None,
        verify: frozenset[str] | None = None,
        record_reads: bool = False,
    ) -> Self:
        """Default the header and each grant's secrets to `settings`."""
        by_grant = {
            Grant.publish: publish if publish is not None else {settings.first_party_principal},
            Grant.pin: pin if pin is not None else {settings.pin_first_party_principal},
            Grant.refresh: refresh if refresh is not None else {settings.live_refresh_principal},
            Grant.share_import: (
                share_import
                if share_import is not None
                else {settings.presentation_share_import_principal}
            ),
            Grant.verify: verify if verify is not None else {settings.verify_principal},
        }
        # General routes can take any grant as proof of a first-party caller. Keep the
        # records credential out of that set, including when a workload token is authoritative.
        accounts = dict(settings.principal_accounts)
        if record_reads:
            by_grant[Grant.records] = {settings.records_principal}
        else:
            accounts.pop(Grant.records, None)
        return cls(
            header=principal_header if principal_header is not None else settings.principal_header,
            secrets=tuple(
                (secret, grant) for grant, secrets in by_grant.items() for secret in sorted(secrets)
            ),
            source=settings.principal_source,
            accounts=accounts,
            audience=settings.service_token_audience,
        )

    def parse(self, request: Request) -> Principal:
        """Resolve the authoritative grant and record its service account during rollout."""
        if self.source is PrincipalSource.SECRET and not self.audience:
            return self._secret(request)

        identity = self._service_account(request)
        account_grants = frozenset(
            grant for grant, emails in self.accounts.items() if identity.email in emails
        )
        if self.source is PrincipalSource.SECRET:
            principal = self._secret(request)
        else:
            principal = Principal(
                presented=(
                    SERVICE_TOKEN_HEADER
                    if identity.present
                    else self.header
                    if self.header in request.headers
                    else None
                ),
                grants=account_grants,
                service_account=identity.email,
                source=PrincipalSource.ACCOUNT,
            )
        if self.audience:
            setattr(
                request.state,
                SERVICE_ACCOUNT_LOG_FIELDS,
                {
                    "service_account": identity.label,
                    "principal_grants": sorted(principal.grants),
                    "principal_account_grants": sorted(account_grants),
                    "principal_source": self.source.value,
                },
            )
        if self.source is PrincipalSource.ACCOUNT and identity.unavailable:
            raise OidcUnavailable()
        return principal

    def _service_account(self, request: Request) -> _ServiceAccount:
        cached: dict[str, _ServiceAccount] | None = getattr(request.state, "service_accounts", None)
        if cached is None:
            cached = request.state.service_accounts = {}
        if self.audience not in cached:
            cached[self.audience] = self._verify_service_account(request)
        return cached[self.audience]

    def _verify_service_account(self, request: Request) -> _ServiceAccount:
        values = request.headers.getlist(SERVICE_TOKEN_HEADER)
        if not values:
            return _ServiceAccount(present=False)
        if not self.audience or len(values) != 1:
            return _ServiceAccount(present=True)
        value = values[0]
        if len(value) > _MAX_SERVICE_TOKEN or not _COMPACT_JWT.fullmatch(value):
            return _ServiceAccount(present=True)
        try:
            email = self.verifier.verified_email(value, audience=self.audience)
        except OidcUnavailable:
            return _ServiceAccount(present=True, unavailable=True)
        except OidcRejected:
            return _ServiceAccount(present=True)
        if not _SERVICE_ACCOUNT_EMAIL.fullmatch(email):
            return _ServiceAccount(present=True)
        return _ServiceAccount(present=True, email=email)

    def _secret(self, request: Request) -> Principal:
        presented = request.headers.getlist(self.header)
        if len(presented) != 1:
            if presented:
                logger.warning(
                    "principal check saw %d values for the %r principal header on one "
                    "request; refusing rather than trusting either one",
                    len(presented),
                    self.header,
                )
            return Principal(presented=presented[0] if presented else None, grants=frozenset())
        value = presented[0].encode()
        grants: set[Grant] = set()
        # Every secret is compared, with no early exit, so the time does not depend on which
        # secret matched. An empty secret matches nothing.
        for secret, grant in self.secrets:
            if secret and hmac.compare_digest(value, secret.encode()):
                grants.add(grant)
        return Principal(presented=presented[0], grants=frozenset(grants))

    def require(self, grant: Grant) -> Callable[[Request], Principal]:
        """The check a route needing `grant` runs on each request before reading its body. It
        returns the caller's `Principal`.

        Raises:
            PublishNotPermitted, RefreshNotPermitted, VerifyNotPermitted: The caller lacks
                `grant`.
        """

        def check(request: Request) -> Principal:
            principal = self.parse(request)
            if grant not in principal.grants:
                raise principal.refusal(grant)
            return principal

        return check


@dataclass(frozen=True, slots=True, kw_only=True)
class _ServiceAccount:
    present: bool
    email: str | None = None
    unavailable: bool = False

    @property
    def label(self) -> str:
        if self.email is not None:
            return self.email
        if self.unavailable:
            return "unavailable"
        return "invalid" if self.present else "absent"


def service_account_unavailable_response(detail: str) -> Response:
    """The platform refusal when a service credential cannot be checked."""
    return _PLATFORM_ENVELOPE.response(
        status=503,
        code="service_unavailable",
        detail=detail,
        retryable=True,
        headers=BACKPRESSURE_HEADERS,
    )


class ObserveServiceAccount:
    """Verify service credentials off the event loop before a route reads its grants."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        principals: Principals,
        unavailable: Callable[[str, str], Response] | None = None,
    ) -> None:
        self.app = app
        self.principals = principals
        self._unavailable = unavailable
        self._verification = CapacityLimiter(_VERIFICATION_THREADS)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            request = Request(scope)
            try:
                if SERVICE_TOKEN_HEADER in request.headers:
                    await run_sync(self.principals.parse, request, limiter=self._verification)
                else:
                    self.principals.parse(request)
            except OidcUnavailable as exc:
                response = (
                    self._unavailable(scope["path"], str(exc))
                    if self._unavailable is not None
                    else service_account_unavailable_response(str(exc))
                )
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


def granted_route_class(check: Callable[[Request], Principal]) -> type[CheckedBodyRoute]:
    """A route class that runs `check` before FastAPI validates the path or reads a body, and
    leaves the admitted caller in `request.state.principal`. Build a door's `APIRouter` with it
    so every route on the router is gated. A body with text the store cannot hold is refused
    (`CheckedBodyRoute`)."""

    class _GrantedRoute(CheckedBodyRoute):
        def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
            handler = super().get_route_handler()

            async def check_then_handle(request: Request) -> Response:
                request.state.principal = check(request)
                return await handler(request)

            return check_then_handle

    return _GrantedRoute


__all__ = [
    "ACCOUNT_LABEL_PATTERN",
    "SERVICE_TOKEN_HEADER",
    "Grant",
    "ObserveServiceAccount",
    "Principal",
    "Principals",
    "PublishNotPermitted",
    "RefreshNotPermitted",
    "VerifyNotPermitted",
    "granted_route_class",
]
