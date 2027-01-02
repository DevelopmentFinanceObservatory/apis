"""Request-scoped concurrency limits, bound through a `ContextVar`."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from contextvars import ContextVar

from dfo_apis.search.runtime.config import settings


class MissingConcurrencyScope(RuntimeError):
    """A helper ran with no request scope bound, which is a programming error."""


class RequestScope:
    """One request's shared concurrency limit.

    `thread_permits` and `continuation_permits` are separate semaphores at the same limit, for reads
    made under a part leg that already has a permit. Their work waits on no other permit, so a leg
    cannot deadlock on itself.
    """

    __slots__ = (
        "_withheld_read_claimed",
        "continuation_permits",
        "semaphore",
        "thread_permits",
    )

    def __init__(self) -> None:
        self.semaphore = asyncio.Semaphore(settings().max_variable_concurrency)
        self.thread_permits = threading.BoundedSemaphore(settings().max_variable_concurrency)
        self.continuation_permits = asyncio.BoundedSemaphore(settings().max_variable_concurrency)
        self._withheld_read_claimed = False

    def claim_withheld_read(self) -> bool:
        """True for the first caller in this request only. Call it on the event loop."""
        if self._withheld_read_claimed:
            return False
        self._withheld_read_claimed = True
        return True


_scope: ContextVar[RequestScope | None] = ContextVar("_search_concurrency_scope", default=None)


@asynccontextmanager
async def scoped_concurrency() -> AsyncGenerator[RequestScope]:
    scope = RequestScope()
    token = _scope.set(scope)
    try:
        yield scope
    finally:
        _scope.reset(token)


def current_scope() -> RequestScope:
    scope = _scope.get()
    if scope is None:
        raise MissingConcurrencyScope(
            "no request-scoped concurrency bound -- call this from inside "
            "core.resolve_events, or open one with scoped_concurrency() for "
            "a direct call below it"
        )
    return scope


def bounded_semaphore() -> asyncio.Semaphore:
    return current_scope().semaphore


def continuation_semaphore() -> asyncio.Semaphore:
    """The limit on composite continuation resolves. Outside any request scope it returns a fresh
    semaphore and never raises.
    """
    scope = _scope.get()
    if scope is None:
        return asyncio.BoundedSemaphore(settings().max_variable_concurrency)
    return scope.continuation_permits
