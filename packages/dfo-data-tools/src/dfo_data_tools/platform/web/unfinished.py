"""End the connection of a stream that failed with its body unfinished.

`BaseHTTPMiddleware` sends the end of the body before it raises the error of the app it wraps, so
a client reads a cut stream as a whole one.
"""

from __future__ import annotations

from starlette.types import ASGIApp, Message, Receive, Scope, Send

_UNFINISHED = "response_body_unfinished"


def mark_unfinished(scope: Scope) -> None:
    """Say that the response to the request `scope` raises before its body is complete."""
    scope.setdefault("state", {})[_UNFINISHED] = True


class UnfinishedBodyMiddleware:
    """Withhold the end of a body its route marked (`mark_unfinished`), so the server closes the
    connection without one. It wraps every `BaseHTTPMiddleware`."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def send_unless_cut(message: Message) -> None:
            ends = message["type"] == "http.response.body" and not message.get("more_body", False)
            if not (ends and scope.get("state", {}).get(_UNFINISHED)):
                await send(message)

        await self.app(scope, receive, send_unless_cut)
