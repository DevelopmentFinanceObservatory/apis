"""What the service checks of each request while its public address is open.

`DFO_PUBLIC_EDGE` says that anyone can reach this service through Cloudflare and the load
balancer, with no Google check of the caller in front of it. The checks Cloud Run made then
move here:

- The client's address is the one `CF-Connecting-IP` names. Cloudflare writes that header on every
  request it forwards, and the load balancer refuses a request that did not come through
  Cloudflare. Every `X-Forwarded-For` entry is dropped for it, so no entry a client wrote can
  name the caller. A request without one well-formed `CF-Connecting-IP` has no address and
  shares the bucket of callers that cannot be told apart.
- A header that names a caller for somebody else (`x-dfo-caller`, `x-dfo-caller-principal` and
  `x-dfo-end-caller`) is taken off the request before any layer reads it, and put back once a
  verified service account with a grant is known to have sent it. A leaked relay secret then
  names nobody, in the logs and the capacity classes included.
- Every path outside `/v2`, `/v`, `/robots.txt` and the probes needs such a service account. A
  request that shows none is answered as an unknown path, and so is a probe that came through
  Cloudflare. A service token this service does not admit answers 401 on every path.
- Every response carries `X-Robots-Tag: noindex`, errors, redirects and preflights included, and
  `/robots.txt` asks crawlers to fetch nothing.
- The request log leaves out the `email` and `aud` of the caller's ID token, which nothing has
  checked. `service_account` names the verified account.

The service refuses to start with the setting on and without what those checks need
(`check_settings`). Off, the default, nothing here is installed.
"""

from __future__ import annotations

import ipaddress
from dataclasses import replace

from fastapi import FastAPI
from starlette.datastructures import Headers, MutableHeaders
from starlette.requests import Request
from starlette.responses import PlainTextResponse, Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from dfo_apis.datasets.admission.principals import SERVICE_TOKEN_HEADER, Principals
from dfo_apis.datasets.runtime.config import PrincipalSettings, PrincipalSource
from dfo_apis.serving_refresh import REFRESH_PATH
from dfo_apis.v2.callers import END_CALLER_HEADER
from dfo_apis.v2.problems import problem_response
from dfo_data_tools.platform.runtime.config import CallerSettings
from dfo_data_tools.platform.web.app import within_prefix
from dfo_data_tools.platform.wire.caller import (
    CALLER_HEADER,
    CALLER_PRINCIPAL_HEADER,
    FORWARDED_FOR_HEADER,
    WITHHOLD_CLAIMS,
    delivery_identity,
    reset_delivery_identity,
    set_delivery_identity,
)

CLIENT_ADDRESS_HEADER = "cf-connecting-ip"
RELAY_HEADERS = frozenset({CALLER_HEADER, CALLER_PRINCIPAL_HEADER, END_CALLER_HEADER})
"""The headers that name a caller other than the sender."""
_RELAY_STATE = "relay_headers"
"""Request state for the relay headers `ClientAddress` took off the request."""
PUBLIC_PREFIXES = ("/v2", "/v")
ROBOTS_PATH = "/robots.txt"
ROBOTS_HEADER = "X-Robots-Tag"


def check_settings(*, principals: PrincipalSettings | None, caller: CallerSettings) -> None:
    """Refuse a public address that could not tell its callers apart.

    Raises:
        RuntimeError: naming the setting at fault.
    """
    if principals is None or principals.principal_source is not PrincipalSource.ACCOUNT:
        raise RuntimeError("DFO_PUBLIC_EDGE needs DATASETS_PRINCIPAL_SOURCE=account")
    if not any(principals.principal_accounts.values()):
        raise RuntimeError("DFO_PUBLIC_EDGE needs an account in DATASETS_PRINCIPAL_ACCOUNTS")
    if not caller.caller_hmac_key.get_secret_value():
        raise RuntimeError("DFO_PUBLIC_EDGE needs DFO_CALLER_HMAC_KEY")
    if caller.trusted_proxy_hops:
        raise RuntimeError(
            "DFO_PUBLIC_EDGE reads the address Cloudflare names, so leave DFO_TRUSTED_PROXY_HOPS unset"
        )


def _is_probe(path: str) -> bool:
    """Whether Cloud Run probes `path`. The probe is made without a credential, and no probe path
    answers with data."""
    return path == REFRESH_PATH or within_prefix(path, "/readyz")


def _is_relay_header(name: bytes) -> bool:
    return name.decode("latin-1").lower() in RELAY_HEADERS


class ClientAddress:
    """Name each request's client by `CF-Connecting-IP`, set its relay headers aside for
    `RequireServiceAccount`, and mark each response `noindex`, outside every other layer."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        named = Headers(scope=scope).getlist(CLIENT_ADDRESS_HEADER)
        relay = [header for header in scope["headers"] if _is_relay_header(header[0])]
        headers = [
            (name, value)
            for name, value in scope["headers"]
            if not _is_relay_header(name) and name.lower() != FORWARDED_FOR_HEADER.encode()
        ]
        if len(named) == 1 and _is_address(named[0]):
            headers.append((FORWARDED_FOR_HEADER.encode(), named[0].strip().encode()))
        state = {**scope.get("state", {}), _RELAY_STATE: relay, WITHHOLD_CLAIMS: True}

        async def respond(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)[ROBOTS_HEADER] = "noindex"
            await send(message)

        await self.app({**scope, "headers": headers, "state": state}, receive, respond)


def _is_address(value: str) -> bool:
    try:
        ipaddress.ip_address(value.strip())
    except ValueError:
        return False
    return True


class RequireServiceAccount:
    """Refuse first-party paths without a verified service account that has a grant, and give
    the requests of one that has it their relay headers back. Installed inside
    `ObserveServiceAccount`, which verifies the account, and `ClientAddress`, which set the
    relay headers aside.

    `principals` counts every grant, `records` included (`Principals.resolve` with
    `record_reads`). The routes resolve the caller themselves, so admission here makes nobody
    first-party there. `caller` is the settings the platform names each request's delivery identity under.
    That identity is bound again here, since the platform's layer runs before the account is
    known."""

    def __init__(self, app: ASGIApp, *, principals: Principals, caller: CallerSettings) -> None:
        self.app = app
        self._principals = principals
        self._caller = caller

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request = Request(scope)
        principal = self._principals.parse(request)
        if principal.grants:
            relay = scope["state"][_RELAY_STATE]
            scope = {**scope, "headers": [*scope["headers"], *relay]}
        elif refused := _refusal(request):
            await refused(scope, receive, send)
            return
        identity = replace(
            delivery_identity(Request(scope), self._caller), upstream=principal.service_account
        )
        bound = set_delivery_identity(identity)
        try:
            await self.app(scope, receive, send)
        finally:
            reset_delivery_identity(bound)


def _refusal(request: Request) -> Response | None:
    """What a request without an admitted service account is refused with, if it is."""
    if SERVICE_TOKEN_HEADER in request.headers:
        return problem_response(
            "unauthenticated", detail="The service account is not one this service admits."
        )
    path = request.scope["path"]
    # Cloud Run's probes come to the container directly, so one that came through Cloudflare is
    # somebody else asking for work.
    probe = _is_probe(path) and CLIENT_ADDRESS_HEADER not in request.headers
    if (
        probe
        or path == ROBOTS_PATH
        or any(within_prefix(path, prefix) for prefix in PUBLIC_PREFIXES)
    ):
        return None
    return problem_response("not_found", detail="No operation is at this path.")


def install_robots(app: FastAPI) -> None:
    """Serve a `/robots.txt` that disallows every path."""

    @app.get(ROBOTS_PATH, include_in_schema=False)
    async def robots() -> Response:
        return PlainTextResponse(
            "User-agent: *\nDisallow: /\n", headers={"Cache-Control": "public, max-age=3600"}
        )


def install_client_address(app: FastAPI) -> None:
    """Put `ClientAddress` outside the platform's stack, whose outermost layer names each
    request's caller for its logs. Call before the first request, while the stack is unbuilt."""
    build = app.build_middleware_stack
    app.build_middleware_stack = lambda: ClientAddress(build())  # type: ignore[method-assign]


__all__ = [
    "PUBLIC_PREFIXES",
    "RequireServiceAccount",
    "check_settings",
    "install_client_address",
    "install_robots",
]
