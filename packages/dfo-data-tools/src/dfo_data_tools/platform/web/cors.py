"""Starlette's `CORSMiddleware` with public paths and merged expose lists.

Every `GET` or `HEAD` reply on a public path allows any origin, including a refusal made before
routing, so a page can tell a share taken down from a retryable fault. Its `GET` preflight also
allows any origin and `If-None-Match`. Other methods and preflights follow `CORSMiddleware`.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from starlette.datastructures import Headers, MutableHeaders
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import PlainTextResponse, Response
from starlette.routing import compile_path
from starlette.types import ASGIApp, Message, Receive, Scope, Send

__all__ = ["PlatformCORSMiddleware"]

_EXPOSE = "Access-Control-Expose-Headers"
_PUBLIC_METHODS = ("GET",)
_PUBLIC_READ_METHODS = frozenset({"GET", "HEAD"})
_PUBLIC_REQUEST_HEADER = "if-none-match"


class PlatformCORSMiddleware(CORSMiddleware):
    """`public_paths` are route paths as a router declares them."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        public_paths: Sequence[str] = (),
        public_read_headers: Sequence[str] = (),
        allow_origins: Sequence[str] = (),
        allow_methods: Sequence[str] = ("GET",),
        allow_headers: Sequence[str] = (),
        expose_headers: Sequence[str] = (),
        max_age: int = 600,
    ) -> None:
        super().__init__(
            app,
            allow_origins=allow_origins,
            allow_methods=allow_methods,
            allow_headers=allow_headers,
            expose_headers=expose_headers,
            max_age=max_age,
        )
        self._public_paths: tuple[re.Pattern[str], ...] = tuple(
            compile_path(path)[0] for path in public_paths
        )
        # `CORSMiddleware` keeps its allowed request headers lowercased, the safelisted included.
        self._public_request_headers = sorted(
            {
                *self.allow_headers,
                _PUBLIC_REQUEST_HEADER,
                *(name.lower() for name in public_read_headers),
            }
        )
        self._public_preflight_headers = {
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": ", ".join(_PUBLIC_METHODS),
            "Access-Control-Allow-Headers": ", ".join(self._public_request_headers),
            "Access-Control-Max-Age": str(max_age),
        }

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not self._is_public(scope["path"]):
            await super().__call__(scope, receive, send)
            return
        if scope["method"] == "OPTIONS":
            headers = Headers(scope=scope)
            if "origin" in headers and headers.get("access-control-request-method") in (
                _PUBLIC_METHODS
            ):
                await self._public_preflight(headers)(scope, receive, send)
                return
        if scope["method"] in _PUBLIC_READ_METHODS:
            await super().__call__(scope, receive, _allowing_any_origin(send))
            return
        await super().__call__(scope, receive, send)

    def _is_public(self, path: str) -> bool:
        return any(public.match(path) for public in self._public_paths)

    def _public_preflight(self, request_headers: Headers) -> Response:
        requested = request_headers.get("access-control-request-headers")
        if requested is not None and any(
            name.lower() not in self._public_request_headers for name in _names(requested)
        ):
            return PlainTextResponse(
                "Disallowed CORS headers", status_code=400, headers=self._public_preflight_headers
            )
        return PlainTextResponse("OK", status_code=200, headers=self._public_preflight_headers)

    async def send(self, message: Message, send: Send, request_headers: Headers) -> None:
        if message["type"] != "http.response.start":
            await send(message)
            return
        message.setdefault("headers", [])
        own = MutableHeaders(scope=message).get(_EXPOSE)

        async def merged(start: Message) -> None:
            headers = MutableHeaders(scope=start)
            if own:
                names = _names(headers.get(_EXPOSE, ""))
                seen = {name.lower() for name in names}
                names += [name for name in _names(own) if name.lower() not in seen]
                headers[_EXPOSE] = ", ".join(names)
            fold_vary(headers)
            await send(start)

        await super().send(message, merged, request_headers)


def fold_vary(headers: MutableHeaders) -> None:
    """`CORSMiddleware` appends `Origin` to every reply, so a route that names it would list it
    twice.
    """
    names: list[str] = []
    for name in _names(",".join(headers.getlist("vary"))):
        if name.lower() not in {seen.lower() for seen in names}:
            names.append(name)
    if names:
        headers["Vary"] = ", ".join(names)


def _allowing_any_origin(send: Send) -> Send:
    async def send_allowing_any_origin(message: Message) -> None:
        if message["type"] == "http.response.start":
            message.setdefault("headers", [])
            MutableHeaders(scope=message)["Access-Control-Allow-Origin"] = "*"
        await send(message)

    return send_allowing_any_origin


def _names(header: str) -> list[str]:
    return [name.strip() for name in header.split(",") if name.strip()]
