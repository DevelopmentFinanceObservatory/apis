"""Cloud Run ID tokens for the eval and scripts that call a deployed apis service.

`X-DFO-Service-Token` marks a first-party caller. It is sent to `/internal/` paths and where a
request asks for it, since a public address refuses an account with no grant that shows a token.
Plain `http` gets no token, except a first-party request to this machine when `DFO_APIS_AUDIENCE`
names the service behind a local proxy. A failure to authenticate raises `ApisAuthError`, not an
`httpx` error, so that no eval path scores it.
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
_REFUSED_STATUSES = frozenset({401, 403})
_NO_IDENTITY_HINT = (
    f"set {TOKEN_ENV} or authenticate as a service account. `gcloud run services proxy` and an "
    "http://localhost URL reach the public routes without either; the first-party routes behind "
    f"it still need a service account's token, for the service URL {AUDIENCE_ENV} names"
)
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


class ApisAuthError(Exception):
    """No ID token could be had, or the service refused the caller."""


def auth_error(exc: Exception) -> ApisAuthError | None:
    """The `ApisAuthError` that `exc` is or, as a task group's error, contains."""
    if isinstance(exc, ExceptionGroup):
        return next((found for inner in exc.exceptions if (found := auth_error(inner))), None)
    return exc if isinstance(exc, ApisAuthError) else None


class ApisAuth(httpx.Auth):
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
            token = (
                self._static_token
                or self._minter.fresh(audience)
                or await asyncio.to_thread(self._token, audience, request)
            )
            _attach(request, token)
        response = yield request
        _check(response, audience)

    def audience(self, url: httpx.URL) -> str | None:
        if url.scheme == "https":
            port = f":{url.port}" if url.port is not None else ""
            return f"https://{url.host}{port}"
        return self._local_audience if url.host in _LOOPBACK_HOSTS else None

    def _request_audience(self, request: httpx.Request) -> str | None:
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
    return request.url.path.startswith("/internal/") or bool(
        request.extensions.get("dfo_first_party")
    )


@functools.cache
def apis_auth() -> ApisAuth:
    """`DFO_APIS_ID_TOKEN` and `DFO_APIS_AUDIENCE` are read on the first call."""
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
