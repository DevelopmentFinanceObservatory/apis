"""Admit first-party callers by the Google service account their ID token proves.

Only the token in `x-dfo-service-token` names a first-party caller. A token that is missing,
repeated, malformed, for another audience or of an unlisted account has no grant, and without
`DATASETS_SERVICE_TOKEN_AUDIENCE` no token has one.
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
    """`service_account` is `None` when the request proves none."""

    grants: frozenset[Grant]
    service_account: str | None = None

    @property
    def label(self) -> str | None:
        return f"account:{self.service_account}" if self.service_account else None


def check_first_party_callers(
    settings: PrincipalSettings, *, needed_by: str, record_reads: bool = False
) -> None:
    """Raises:
    RuntimeError: The settings admit no first-party caller.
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
    """`share_import` opens nothing, so it is left out."""
    return {
        grant: accounts
        for grant, accounts in settings.principal_accounts.items()
        if grant is not Grant.share_import
    }


@dataclass(frozen=True)
class Principals:
    accounts: Mapping[Grant, frozenset[str]] = field(default_factory=dict)
    audience: str = ""
    verifier: LiveOidcVerifier = field(default=_VERIFIER, repr=False)

    @classmethod
    def resolve(cls, *, settings: PrincipalSettings, record_reads: bool = False) -> Self:
        """Any grant proves a first-party caller on general routes, so `records` accounts count only
        with `record_reads`.
        """
        accounts = _granting_accounts(settings)
        if not record_reads:
            accounts.pop(Grant.records, None)
        return cls(accounts=accounts, audience=settings.service_token_audience)

    def parse(self, request: Request) -> Principal:
        """Raises:
        OidcUnavailable: Google's certificates could not be read to check the token.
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
    return _PLATFORM_ENVELOPE.response(
        status=503,
        code="service_unavailable",
        detail=detail,
        retryable=True,
        headers=BACKPRESSURE_HEADERS,
    )


class ObserveServiceAccount:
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
    """A route class that runs `check` before FastAPI validates the path or reads a body. Build a
    door's `APIRouter` with it so that every route is gated.
    """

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
