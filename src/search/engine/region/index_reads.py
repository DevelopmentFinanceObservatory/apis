"""Scheduling for CPU-heavy catalogue reads during a memo-enabled resolve."""

from __future__ import annotations

import asyncio
import copy
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from typing import TYPE_CHECKING, Concatenate

from dfo_apis.search.runtime import durable_memo

if TYPE_CHECKING:
    from search.engine.region.state import ResolveState


_shared_loop: ContextVar[bool] = ContextVar("memo_shared_loop", default=False)


@contextmanager
def scheduling_index_reads(*, shared_loop: bool) -> Generator[None]:
    """Parsed and uncached requests share the loop with memo lookups."""
    token = _shared_loop.set(shared_loop)
    try:
        yield
    finally:
        _shared_loop.reset(token)


async def read_index[**P, T](read: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> T:
    """Let completed memo lookups resume while other requests scan the index.

    The default executor bounds the workers and to_thread carries the request's
    release and source bindings. Only submit reads. Apply results to the part
    on the event loop so cancellation cannot leave a worker updating the part.
    """
    if not _shared_loop.get() and durable_memo.current() is None:
        return read(*args, **kwargs)
    return await asyncio.to_thread(read, *args, **kwargs)


async def read_part_index[**P, T](
    read: Callable[Concatenate[ResolveState, P], T],
    state: ResolveState,
    /,
    *args: P.args,
    **kwargs: P.kwargs,
) -> T:
    """Isolate the two side effects of ranking and binding until the read succeeds.

    Binding places can settle a region and held_codes_of builds a lazy cache.
    Give the worker its own copies so a cancelled read cannot settle the region
    or populate the part's cache later.
    """
    if not _shared_loop.get() and durable_memo.current() is None:
        return read(state, *args, **kwargs)
    part = copy.copy(state)
    scope = state.scope_selection
    part.scope_selection = replace(scope, records=scope.records.copy())
    part.shape_held_codes = {}
    result = await asyncio.to_thread(read, part, *args, **kwargs)
    for axis, record in part.scope_selection.records.items():
        if axis not in scope.records:
            scope.write(record)
    # Preserve the constraints already computed in a previous phase.
    for key, entry in part.shape_held_codes.items():
        state.shape_held_codes.setdefault(key, entry)
    return result
