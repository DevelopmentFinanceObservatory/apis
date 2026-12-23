"""Runs a read that the service gives a thread of its own on the thread that starts it."""

from __future__ import annotations

import asyncio
import contextvars
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any


class InlineReads:
    """Runs each related read on the thread that starts it, under a copy of its context, and
    returns it settled."""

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
