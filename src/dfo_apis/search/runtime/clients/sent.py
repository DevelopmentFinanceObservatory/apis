"""A model request counts as sent once httpcore starts sending its headers. One that failed waiting
for the pool or connecting never reached the provider and cannot bill.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any


class SentRequests:
    def __init__(self) -> None:
        self.count = 0

    async def trace(self, event: str, _info: dict[str, Any]) -> None:
        if event.endswith("send_request_headers.started"):
            self.count += 1

    def attach(self, extensions: MutableMapping[str, Any]) -> bool:
        """Count this request, and say whether it is traced. A request with another trace keeps it."""
        if extensions.get("trace") not in (None, self.trace):
            return False
        extensions["trace"] = self.trace
        return True


__all__ = ["SentRequests"]
