"""The one definition of a sent model request, which the Gemini client (`llm_clients`) and
the Jev client (`jev_client`) share. A request counts as sent once httpcore's
`send_request_headers.started` trace event fires for it. A request that failed while it
waited for the pool or opened its connection never reached that event, so the provider never
saw it and it cannot bill.

A transport attaches a `SentRequests` to every request it sends (`attach`), as the request's
httpcore `trace` extension. httpcore and httpcore2 call the extension alike.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

type Trace = Callable[[str, dict[str, Any]], Awaitable[None]]


class SentRequests:
    """The count of requests traced here whose headers began to send. `then`, when given,
    receives every trace event after it is counted."""

    def __init__(self, *, then: Trace | None = None) -> None:
        self.count = 0
        self._then = then

    async def trace(self, event: str, info: dict[str, Any]) -> None:
        if event.endswith("send_request_headers.started"):
            self.count += 1
        if self._then is not None:
            await self._then(event, info)

    def attach(self, extensions: MutableMapping[str, Any]) -> bool:
        """Trace the request whose `extensions` these are into this count, and say whether
        it now is. A request that already has another trace keeps it."""
        if extensions.get("trace") not in (None, self.trace):
            return False
        extensions["trace"] = self.trace
        return True


__all__ = ["SentRequests", "Trace"]
