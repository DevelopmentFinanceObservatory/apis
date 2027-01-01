"""One value per event loop, for client pools and semaphores bound to the loop that made them."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable


class LoopLocal[T]:
    """A `T` per event loop, thread-safe. Values of closed loops are dropped."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._values: dict[asyncio.AbstractEventLoop, T] = {}

    def get(self, build: Callable[[], T]) -> T:
        loop = asyncio.get_running_loop()
        with self._lock:
            for closed in [known for known in self._values if known.is_closed()]:
                del self._values[closed]
            value = self._values.get(loop)
            if value is None:
                value = self._values[loop] = build()
            return value

    def pop(self) -> T | None:
        with self._lock:
            return self._values.pop(asyncio.get_running_loop(), None)
