"""Holds the event loop past the timer of `deadline._await_read`, on either event loop."""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any

# The timer `_await_read` arms while the loop is held, and how long the loop stays held once
# the read has ended, which leaves the timer due when the loop runs again.
_TIMER_S = 0.01
_OVERRUN_S = 0.05


class HeldLoop:
    """Holds the loop in each `_await_read` until the read's thread has ended and the timer is
    due. The hold is queued behind the read's start and runs in the same pass, before any
    timer can, so a slow machine changes nothing. The read's own budget plays no part, and a
    test sets one no machine reaches. `loops` has the type of each loop held."""

    def __init__(self) -> None:
        self.loops: list[str] = []
        self._threads: list[threading.Event] = []
        self._to_thread, self._wait = asyncio.to_thread, asyncio.wait

    def __getattr__(self, name: str) -> Any:
        return getattr(asyncio, name)

    async def to_thread(self, func: Any, /, *args: Any, **kwargs: Any) -> Any:
        ended = threading.Event()
        self._threads.append(ended)

        def run() -> Any:
            try:
                return func(*args, **kwargs)
            finally:
                ended.set()

        return await self._to_thread(run)

    async def wait(self, tasks: Any, *, timeout: float) -> Any:
        loop = asyncio.get_running_loop()
        self.loops.append(type(loop).__module__.partition(".")[0])
        loop.call_soon(self._hold)
        return await self._wait(tasks, timeout=min(timeout, _TIMER_S))

    def _hold(self) -> None:
        for ended in self._threads:
            ended.wait(30)
        time.sleep(_OVERRUN_S)
