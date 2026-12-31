"""`HEAD` on `/v2`, answered as the `GET` of the same path without its body."""

from __future__ import annotations

from contextvars import ContextVar
from typing import Literal

from starlette.types import ASGIApp, Message, Receive, Scope, Send

_method: ContextVar[Literal["GET", "HEAD"]] = ContextVar("v2_read_method", default="GET")


def read_method() -> Literal["GET", "HEAD"]:
    """The method the caller sent. The request a route sees is a `GET` for both."""
    return _method.get()


class HeadAsGet:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "HEAD":
            await self.app(scope, receive, send)
            return

        async def without_body(message: Message) -> None:
            if message["type"] == "http.response.body":
                message = {**message, "body": b""}
            await send(message)

        token = _method.set("HEAD")
        try:
            await self.app({**scope, "method": "GET"}, receive, without_body)
        finally:
            _method.reset(token)
