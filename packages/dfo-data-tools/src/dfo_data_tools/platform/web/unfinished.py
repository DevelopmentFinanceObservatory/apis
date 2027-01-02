"""End the connection of a stream that failed, leaving its body unfinished.

`BaseHTTPMiddleware` ends the body before it raises the wrapped app's error, so a client would read
a cut stream as a whole one.
"""

from __future__ import annotations

from starlette.types import ASGIApp, Message, Receive, Scope, Send

_UNFINISHED = "response_body_unfinished"


def mark_unfinished(scope: Scope) -> None:
    scope.setdefault("state", {})[_UNFINISHED] = True


class UnfinishedBodyMiddleware:
    """Must wrap every `BaseHTTPMiddleware`."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def send_unless_cut(message: Message) -> None:
            ends = message["type"] == "http.response.body" and not message.get("more_body", False)
            if not (ends and scope.get("state", {}).get(_UNFINISHED)):
                await send(message)

        await self.app(scope, receive, send_unless_cut)
