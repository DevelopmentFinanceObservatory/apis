"""Cloud Run ID tokens for the eval and the scripts that call a deployed apis service.

A deployed apis service admits only callers with ``roles/run.invoker``. Cloud Run reads
the caller's ID token from ``X-Serverless-Authorization``, and the token's audience must be
the service's origin. ``apis_auth()`` returns the one ``httpx.Auth`` every eval client and
script shares, and it sends that header on every ``https`` request.

The service itself reads the same token from ``X-DFO-Service-Token``, which is how it knows a
first-party caller. A request to an ``/internal/`` path carries it, and so does one whose sender
asks for it with ``extensions=FIRST_PARTY``, as the runner does for every question. The service
counts a question sent without it as a guest's, whatever the account holds. No other request
carries it, since at its public address the service refuses an account without a grant that shows
a token, and serves the same request without one.

Plain ``http`` gets neither header, so a local app or an in-process app sees none.
``gcloud run services proxy`` on localhost signs a request for Cloud Run alone. To use the
first-party routes behind it, and to ask as a first-party caller, set ``DFO_APIS_AUDIENCE`` to the
service's own URL: the requests to this machine that prove an account then carry a token for that
audience.

The token comes from ``DFO_APIS_ID_TOKEN`` when it is set. Otherwise the process's one
``dfo_data_tools.platform.cloud_run_auth.IdTokenMinter`` mints it for the request's origin from
Application Default Credentials and refreshes it before it expires, so a run can outlast one
token. That module lists the credentials that can mint.

A token that cannot be had, or a request answered with 401 or 403, which is Cloud Run or the
service refusing the caller, raises ``ApisAuthError``, whether or not the request carried a
token. Every case expects an answer, so a refusal is a fault in the eval's setup. The error
subclasses no ``httpx`` error, so no eval path scores it, as a wrong answer or as an
infrastructure loss.
"""

from __future__ import annotations

import asyncio
import functools
import os
from collections.abc import AsyncGenerator, Generator, Mapping
from types import MappingProxyType
from typing import Any, override

import httpx

from dfo_data_tools.platform.cloud_run_auth import (
    TOKEN_HEADER,
    CloudRunAuthError,
    IdTokenMinter,
    id_token_minter,
)

TOKEN_ENV = "DFO_APIS_ID_TOKEN"
AUDIENCE_ENV = "DFO_APIS_AUDIENCE"
SERVICE_TOKEN_HEADER = "x-dfo-service-token"
FIRST_PARTY: Mapping[str, Any] = MappingProxyType({"dfo_first_party": True})
"""The httpx request extensions of a request to a public path that proves the service account."""
_REFUSED_STATUSES = frozenset({401, 403})
_NO_IDENTITY_HINT = (
    f"set {TOKEN_ENV} or authenticate as a service account. `gcloud run services proxy` and an "
    "http://localhost URL reach the public routes without either; the first-party routes behind "
    f"it still need a service account's token, for the service URL {AUDIENCE_ENV} names"
)
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


class ApisAuthError(Exception):
    """No ID token could be had for an apis origin, or the service refused the caller."""


def auth_error(exc: Exception) -> ApisAuthError | None:
    """The ``ApisAuthError`` that ``exc`` is, or that it holds as a task group's error."""
    if isinstance(exc, ExceptionGroup):
        return next((found for inner in exc.exceptions if (found := auth_error(inner))), None)
    return exc if isinstance(exc, ApisAuthError) else None


class ApisAuth(httpx.Auth):
    """Adds an ID token for the request's origin to every ``https`` request, and one for
    ``local_audience`` to a request to this machine that proves the account. Raises
    ``ApisAuthError`` when no token can be had or any request gets 401 or 403.

    ``minter`` defaults to the process's one minter.
    """

    def __init__(
        self,
        *,
        static_token: str | None = None,
        minter: IdTokenMinter | None = None,
        local_audience: str | None = None,
    ) -> None:
        self._static_token = static_token
        self._local_audience = local_audience
        self._minter = minter or id_token_minter()

    @override
    def sync_auth_flow(self, request: httpx.Request) -> Generator[httpx.Request, httpx.Response]:
        audience = self._request_audience(request)
        if audience is not None:
            _attach(request, self._token(audience, request))
        response = yield request
        _check(response, audience)

    @override
    async def async_auth_flow(
        self, request: httpx.Request
    ) -> AsyncGenerator[httpx.Request, httpx.Response]:
        audience = self._request_audience(request)
        if audience is not None:
            # Minting and refreshing block on HTTP, so they leave the event loop.
            token = (
                self._static_token
                or self._minter.fresh(audience)
                or await asyncio.to_thread(self._token, audience, request)
            )
            _attach(request, token)
        response = yield request
        _check(response, audience)

    def audience(self, url: httpx.URL) -> str | None:
        """The audience a service account is proved for at ``url``, or None when no token is
        sent there."""
        if url.scheme == "https":
            port = f":{url.port}" if url.port is not None else ""
            return f"https://{url.host}{port}"
        # A token crosses no network in the clear.
        return self._local_audience if url.host in _LOOPBACK_HOSTS else None

    def _request_audience(self, request: httpx.Request) -> str | None:
        """The audience of the token ``request`` needs, or None when it needs none."""
        if request.url.scheme != "https" and not _proves_account(request):
            return None
        return self.audience(request.url)

    def _token(self, audience: str, request: httpx.Request) -> str:
        if self._static_token:
            return self._static_token
        try:
            return self._minter.token(audience, request=request)
        except CloudRunAuthError as exc:
            raise ApisAuthError(f"{exc}; {_NO_IDENTITY_HINT}") from exc


def _attach(request: httpx.Request, token: str) -> None:
    if request.url.scheme == "https":
        request.headers[TOKEN_HEADER] = f"Bearer {token}"
    if _proves_account(request):
        request.headers[SERVICE_TOKEN_HEADER] = token


def _proves_account(request: httpx.Request) -> bool:
    """Whether ``request`` shows the service which account sends it."""
    return request.url.path.startswith("/internal/") or bool(
        request.extensions.get("dfo_first_party")
    )


@functools.cache
def apis_auth() -> ApisAuth:
    """The process's one ``ApisAuth``.

    ``DFO_APIS_ID_TOKEN`` and ``DFO_APIS_AUDIENCE`` are read on the first call.
    """
    return ApisAuth(
        static_token=os.environ.get(TOKEN_ENV) or None,
        local_audience=os.environ.get(AUDIENCE_ENV, "").strip().rstrip("/") or None,
    )


def _check(response: httpx.Response, audience: str | None) -> None:
    if response.status_code not in _REFUSED_STATUSES:
        return
    refused = f"{response.request.url} refused the caller with HTTP {response.status_code}"
    if audience is None:
        raise ApisAuthError(
            f"{refused}: no ID token was sent. Behind `gcloud run services proxy`, set "
            f"{AUDIENCE_ENV} to the service's own URL. An eval of an app that admits the test "
            "accounts takes --test-accounts"
        )
    raise ApisAuthError(
        f"{refused}: it needs roles/run.invoker on the service, the token's audience must be "
        f"{audience}, and a first-party route needs the caller's account in "
        "DATASETS_PRINCIPAL_ACCOUNTS"
    )
