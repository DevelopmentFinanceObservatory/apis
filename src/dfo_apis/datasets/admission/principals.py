"""Admit first-party callers by the Google service account their ID token proves.

A calling service sends a Google ID token in `x-dfo-service-token`, and nothing else on a request
names a first-party caller. `DATASETS_SERVICE_TOKEN_AUDIENCE` is the audience the token has to be
for, and `DATASETS_PRINCIPAL_ACCOUNTS` lists the accounts that hold each grant:

- `publish` opens the planner's scope reader, `POST /internal/search/stated-scope`, and the
  first-party answer options of `POST /v2/search/resolve`, such as `skip_cache`. `ai` holds it.
- `pin` opens no route of its own. Like every grant but `records`, it makes its holder a
  first-party caller.
- `refresh` opens the first-party operations under `/internal/presentation`, `/internal/graph` and
  `/internal/search`, save the scope reader. The website and `ai` both hold it.
- `verify` opens the check of a stored calculation, `POST
  /internal/datasets/records/{id}/versions/{cv}/verify`, and the component sample. The replay
  probe holds it.
- `records` opens the record readers alone (`Principals.resolve` with `record_reads`).
- `component_accounts` opens the website's account operations.

`Principals.parse` reads one request into a `Principal`. A token that is missing, repeated,
malformed, for another audience or of an unlisted account has no grant, and without an audience
no token has one. `check_first_party_callers` says whether a service has any caller to admit.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Coroutine, Mapping
from dataclasses import dataclass, field
from typing import Any, Self

from anyio import CapacityLimiter
from anyio.to_thread import run_sync
from fastapi import Request, Response
from starlette.types import ASGIApp, Receive, Scope, Send

from dfo_apis.datasets.admission.oidc import LiveOidcVerifier, OidcRejected, OidcUnavailable
from dfo_apis.datasets.runtime.config import SERVICE_ACCOUNT_EMAIL, Grant, PrincipalSettings
from dfo_data_tools.platform.web.json_body import CheckedBodyRoute
from dfo_data_tools.platform.web.version import PLATFORM_CAPABILITY_VERSION
from dfo_data_tools.platform.wire.caller import SERVICE_ACCOUNT_LOG_FIELDS
from dfo_data_tools.platform.wire.codes import PLATFORM_CODE_CATALOGUE
from dfo_data_tools.platform.wire.problem import BACKPRESSURE_HEADERS, Envelope

SERVICE_TOKEN_HEADER = "x-dfo-service-token"
_COMPACT_JWT = re.compile(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+){2}")
_MAX_SERVICE_TOKEN = 16_384
_VERIFIER = LiveOidcVerifier()
_VERIFICATION_THREADS = 4
_PLATFORM_ENVELOPE = Envelope(PLATFORM_CODE_CATALOGUE, PLATFORM_CAPABILITY_VERSION)


@dataclass(frozen=True)
class Principal:
    """The caller one request proves. `service_account` is the account its service token was
    verified for, and `None` when it proves none."""

    grants: frozenset[Grant]
    service_account: str | None = None

    @property
    def label(self) -> str | None:
        """The account's name for logs and stored rows."""
        return f"account:{self.service_account}" if self.service_account else None


def check_first_party_callers(
    settings: PrincipalSettings, *, needed_by: str, record_reads: bool = False
) -> None:
    """Refuse settings that admit no first-party caller. An account that holds `records` alone
    counts only with `record_reads`, as in `Principals.resolve`.

    Raises:
        RuntimeError: naming `needed_by` and the setting at fault.
    """
    if not settings.service_token_audience.strip():
        raise RuntimeError(f"{needed_by} needs DATASETS_SERVICE_TOKEN_AUDIENCE")
    accounts = Principals.resolve(settings=settings, record_reads=record_reads).accounts
    if not any(accounts.values()):
        idle = "share_import" if record_reads else "records or share_import"
        raise RuntimeError(
            f"{needed_by} needs an account in DATASETS_PRINCIPAL_ACCOUNTS with a grant other than {idle}"
        )


def _granting_accounts(settings: PrincipalSettings) -> dict[Grant, frozenset[str]]:
    """The accounts of each grant that opens something, which `share_import` does not."""
    return {
        grant: accounts
        for grant, accounts in settings.principal_accounts.items()
        if grant is not Grant.share_import
    }


@dataclass(frozen=True)
class Principals:
    """Resolve first-party grants from the service account a request proves."""

    accounts: Mapping[Grant, frozenset[str]] = field(default_factory=dict)
    audience: str = ""
    verifier: LiveOidcVerifier = field(default=_VERIFIER, repr=False)

    @classmethod
    def resolve(cls, *, settings: PrincipalSettings, record_reads: bool = False) -> Self:
        """The accounts and audience of `settings`. General routes can take any grant as proof of
        a first-party caller, so the `records` accounts count only with `record_reads`."""
        accounts = _granting_accounts(settings)
        if not record_reads:
            accounts.pop(Grant.records, None)
        return cls(accounts=accounts, audience=settings.service_token_audience)

    def parse(self, request: Request) -> Principal:
        """The grants of the service account `request` proves.

        Raises:
            OidcUnavailable: Google's certificates could not be read to check its token.
        """
        identity = self._service_account(request)
        principal = Principal(
            grants=frozenset(
                grant for grant, emails in self.accounts.items() if identity.email in emails
            ),
            service_account=identity.email,
        )
        if self.audience:
            setattr(
                request.state,
                SERVICE_ACCOUNT_LOG_FIELDS,
                {
                    "service_account": identity.label,
                    "principal_grants": sorted(principal.grants),
                },
            )
        if identity.unavailable:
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
        if not SERVICE_ACCOUNT_EMAIL.fullmatch(email):
            return _ServiceAccount(present=True)
        return _ServiceAccount(present=True, email=email)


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
    "SERVICE_TOKEN_HEADER",
    "Grant",
    "ObserveServiceAccount",
    "Principal",
    "Principals",
    "check_first_party_callers",
    "granted_route_class",
]
