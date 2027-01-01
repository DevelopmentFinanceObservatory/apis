from __future__ import annotations

import asyncio
import contextvars
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any


class InlineReads:
    """Runs each related read on the starting thread, under a copy of its context."""

    def start(self, read: Callable[[], Any], *, deadline: float) -> asyncio.Future[Any]:
        return settled(asyncio.get_running_loop().create_future(), read)

    def submit(self, read: Callable[[], Any]) -> Future[Any]:
        return settled(Future(), read)


def settled[F: Future | asyncio.Future](future: F, read: Callable[[], Any]) -> F:
    try:
        future.set_result(contextvars.copy_context().run(read))
    except Exception as exc:
        future.set_exception(exc)
    return future
