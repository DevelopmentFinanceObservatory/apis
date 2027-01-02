from __future__ import annotations

import asyncio
import threading
import time
from typing import Any

# `await_read`'s timer, and how long the loop stays held after the read so the timer is due.
_TIMER_S = 0.01
_OVERRUN_S = 0.05


class HeldLoop:
    """The hold is queued behind the read's start and runs before any timer can, so a slow machine
    changes nothing. A test sets a read budget no machine reaches.
    """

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
