"""What the service checks of each request while its own public address is open.

`DFO_PUBLIC_EDGE` says that anyone can reach this service through Cloudflare and the load
balancer, with no Google check of the caller in front of it. The checks Cloud Run made then
move here:

- The client's address is the one `CF-Connecting-IP` names. Cloudflare writes that header on every
  request it forwards, and the load balancer refuses a request that did not come through
  Cloudflare. Every `X-Forwarded-For` entry is dropped for it, so no entry a client wrote can
  name the caller. A request without one well-formed `CF-Connecting-IP` has no address and
  shares the bucket of callers that cannot be told apart.
- A header that names a caller for somebody else (`x-dfo-caller`, `x-dfo-caller-principal` and
  `x-dfo-end-caller`) is dropped unless a verified service account with a grant sent the
  request. A leaked relay secret then names nobody.
- Every path outside `/v2`, `/v`, `/robots.txt` and the probes needs such a service account. A request that
  shows none is answered as an unknown path.

The service refuses to start with the setting on and without what those checks need
(`check_settings`). Off, the default, nothing here is installed.
"""

from __future__ import annotations

import ipaddress

from fastapi import FastAPI
from starlette.datastructures import Headers
from starlette.requests import Request
from starlette.types import ASGIApp, Receive, Scope, Send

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
)

CLIENT_ADDRESS_HEADER = "cf-connecting-ip"
RELAY_HEADERS = frozenset({CALLER_HEADER, CALLER_PRINCIPAL_HEADER, END_CALLER_HEADER})
"""The headers that name a caller other than the sender."""
PUBLIC_PREFIXES = ("/v2", "/v")
_PUBLIC_PATHS = frozenset({REFRESH_PATH, "/readyz", "/robots.txt"})
"""The paths Cloud Run probes and `robots.txt`, whose readers send no credential. None of them
answers data."""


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


def _is_public(path: str) -> bool:
    return (
        path in _PUBLIC_PATHS
        or path.startswith("/readyz/")
        or any(within_prefix(path, prefix) for prefix in PUBLIC_PREFIXES)
    )


def _without(scope: Scope, names: frozenset[str]) -> list[tuple[bytes, bytes]]:
    dropped = {name.encode("latin-1") for name in names}
    return [(name, value) for name, value in scope["headers"] if name.lower() not in dropped]


class ClientAddress:
    """Name each request's client by `CF-Connecting-IP`, outside every other layer."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            named = Headers(scope=scope).getlist(CLIENT_ADDRESS_HEADER)
            headers = _without(scope, frozenset({FORWARDED_FOR_HEADER}))
            if len(named) == 1 and _is_address(named[0]):
                headers.append((FORWARDED_FOR_HEADER.encode(), named[0].strip().encode()))
            scope = {**scope, "headers": headers}
        await self.app(scope, receive, send)


def _is_address(value: str) -> bool:
    try:
        ipaddress.ip_address(value.strip())
    except ValueError:
        return False
    return True


class RequireServiceAccount:
    """Drop relay headers and refuse first-party paths without a verified service account that
    has a grant. Installed inside `ObserveServiceAccount`, which verifies the account."""

    def __init__(self, app: ASGIApp, *, principals: Principals) -> None:
        self.app = app
        self._principals = principals

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request = Request(scope)
        if self._principals.parse(request).grants:
            await self.app(scope, receive, send)
            return
        # Cloud Run's own probe comes to the container directly, so a refresh that came through
        # Cloudflare is somebody else asking for work.
        probe_from_outside = (
            scope["path"] == REFRESH_PATH and CLIENT_ADDRESS_HEADER in request.headers
        )
        if probe_from_outside or not _is_public(scope["path"]):
            if SERVICE_TOKEN_HEADER in request.headers:
                refused = problem_response(
                    "unauthenticated", detail="The service account is not one this service admits."
                )
            else:
                refused = problem_response("not_found", detail="No operation is at this path.")
            await refused(scope, receive, send)
            return
        # A new list, since the outer layers log from the headers the request came with.
        await self.app({**scope, "headers": _without(scope, RELAY_HEADERS)}, receive, send)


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
]
