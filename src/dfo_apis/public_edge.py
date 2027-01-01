"""Request checks while `DFO_PUBLIC_EDGE` opens the service to anyone through Cloudflare.

- The client address is `CF-Connecting-IP` alone and `X-Forwarded-For` is dropped. The service
  cannot tell who wrote the header, so ingress must accept the load balancer alone.
- Relay headers naming a caller are removed before any layer reads them, and restored only for a
  verified service account with a grant, so a leaked relay secret names nobody.
- Paths outside `/v2`, `/v` and the probes need that account; others answer as unknown paths.
- Every response is `noindex`. No `/robots.txt`, as a blocked crawler never sees the header.
- The request log omits the ID token's unchecked `email` and `aud`.
"""

from __future__ import annotations

import ipaddress
from dataclasses import replace

from fastapi import FastAPI
from starlette.datastructures import Headers, MutableHeaders
from starlette.requests import Request
from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from dfo_apis.datasets.admission.principals import (
    SERVICE_TOKEN_HEADER,
    Principals,
    check_first_party_callers,
)
from dfo_apis.datasets.runtime.config import PrincipalSettings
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
_RELAY_STATE = "relay_headers"
PUBLIC_PREFIXES = ("/v2", "/v")
ROBOTS_HEADER = "X-Robots-Tag"


def check_settings(*, principals: PrincipalSettings, caller: CallerSettings) -> None:
    """Raises `RuntimeError`, naming the setting, when callers could not be told apart."""
    check_first_party_callers(principals, needed_by="DFO_PUBLIC_EDGE", record_reads=True)
    if not caller.caller_hmac_key.get_secret_value():
        raise RuntimeError("DFO_PUBLIC_EDGE needs DFO_CALLER_HMAC_KEY")
    if caller.trusted_proxy_hops:
        raise RuntimeError(
            "DFO_PUBLIC_EDGE reads the address Cloudflare names, so leave DFO_TRUSTED_PROXY_HOPS unset"
        )


def _is_probe(path: str) -> bool:
    """Cloud Run probes without a credential, and no probe path answers with data."""
    return path == REFRESH_PATH or within_prefix(path, "/readyz")


def _is_relay_header(name: bytes) -> bool:
    return name.decode("latin-1").lower() in RELAY_HEADERS


class ClientAddress:
    """Outermost layer, so no other layer sees a client-written address or relay header."""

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
    """Refuse first-party paths without a verified service account that has a grant.

    Install inside `ObserveServiceAccount`, which verifies the account, and `ClientAddress`. Any
    grant admits, `records` included, but routes resolve the caller themselves. `caller` is bound
    again because the platform binds delivery identity before the account is known.
    """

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
    if SERVICE_TOKEN_HEADER in request.headers:
        return problem_response(
            "unauthenticated", detail="The service account is not one this service admits."
        )
    path = request.scope["path"]
    # Cloud Run probes the container directly, so a probe through Cloudflare is somebody else.
    probe = _is_probe(path) and CLIENT_ADDRESS_HEADER not in request.headers
    if probe or any(within_prefix(path, prefix) for prefix in PUBLIC_PREFIXES):
        return None
    return problem_response("not_found", detail="No operation is at this path.")


def install_client_address(app: FastAPI) -> None:
    """Call before the first request, while the middleware stack is unbuilt."""
    build = app.build_middleware_stack
    app.build_middleware_stack = lambda: ClientAddress(build())  # type: ignore[method-assign]


__all__ = [
    "PUBLIC_PREFIXES",
    "RequireServiceAccount",
    "check_settings",
    "install_client_address",
]
