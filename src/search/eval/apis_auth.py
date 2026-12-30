"""Cloud Run ID tokens for the eval and the scripts that call a deployed apis service.

A deployed apis service admits only callers with ``roles/run.invoker``. Cloud Run reads
the caller's ID token from ``X-Serverless-Authorization``, and the token's audience must be
the service's origin. ``apis_auth()`` returns the one ``httpx.Auth`` every eval client and
script shares, and it sends that header on every ``https`` request.

The service itself reads the same token from ``X-DFO-Service-Token``, which is how it knows a
first-party caller. Only a request that needs a grant carries it (``_needs_grant``): one to an
``/internal/`` path, and a question that sets ``skip_cache``. At its public address the service
refuses any other route to an account without a grant that shows a token, and serves the same
request without one.

Plain ``http`` gets neither header, so a local app or an in-process app sees none.
``gcloud run services proxy`` on localhost signs a request for Cloud Run alone. To use the
first-party routes behind it, set ``DFO_APIS_AUDIENCE`` to the service's own URL: requests to
this machine that need a grant then carry a token for that audience.

The token comes from ``DFO_APIS_ID_TOKEN`` when it is set. Otherwise the process's one
``dfo_data_tools.platform.cloud_run_auth.IdTokenMinter`` mints it for the request's origin from
Application Default Credentials and refreshes it before it expires, so a run can outlast one
token. That module lists the credentials that can mint.

A token that cannot be had, or a tokened request answered with 401 or 403, which is Cloud Run
or the service refusing the caller, raises ``ApisAuthError``. It subclasses no ``httpx``
error, so no eval path scores it as an infrastructure loss.
"""

from __future__ import annotations

import asyncio
import functools
import json
import os
from collections.abc import AsyncGenerator, Generator
from typing import override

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
_REFUSED_STATUSES = frozenset({401, 403})
_NO_IDENTITY_HINT = (
    f"set {TOKEN_ENV} or authenticate as a service account. `gcloud run services proxy` and an "
    "http://localhost URL reach the public routes without either; the first-party routes behind "
    f"it still need a service account's token, for the service URL {AUDIENCE_ENV} names"
)
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_RESOLVE_PATH = "/v2/search/resolve"


class ApisAuthError(RuntimeError):
    """No ID token could be had for an apis origin, or the service refused the one sent."""


class ApisAuth(httpx.Auth):
    """Adds an ID token for the request's origin to every ``https`` request, and one for
    ``local_audience`` to a request to this machine that needs a grant. Raises
    ``ApisAuthError`` when no token can be had or a request sent with one gets 401 or 403.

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
        if request.url.scheme != "https" and not _needs_grant(request):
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
    if _needs_grant(request):
        request.headers[SERVICE_TOKEN_HEADER] = token


def _needs_grant(request: httpx.Request) -> bool:
    """Whether the service answers ``request`` for a first-party caller alone."""
    if request.url.path.startswith("/internal/"):
        return True
    if request.url.path != _RESOLVE_PATH:
        return False
    try:
        body = json.loads(request.content)
    except ValueError:
        return False
    return isinstance(body, dict) and bool(body.get("skip_cache"))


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
    if audience is not None and response.status_code in _REFUSED_STATUSES:
        raise ApisAuthError(
            f"{response.request.url} refused the ID token with HTTP {response.status_code}: the "
            f"caller needs roles/run.invoker on the service, the token's audience must be {audience}, "
            "and a first-party route needs the caller's account in DATASETS_PRINCIPAL_ACCOUNTS"
        )
