"""The code and measure indexes a request reads, and memos for values derived from one code index.

Both are serving views of the bound graph release, so none outlives its release.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import cast

from dfo_data_tools.indexes.binding.release import current_release, current_views
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import MeasureIndex


def get_index() -> CodeIndex:
    """Raises `ReleaseNotBound` when no release is bound."""
    return current_views().code_index


def dataset_of(provenance: str) -> str:
    """`provenance` itself for a plain table."""
    return get_index().dataset_of(provenance)


def get_measure_index() -> MeasureIndex:
    return current_views().measure_index


def per_index[T](build: Callable[[CodeIndex], T]) -> Callable[[CodeIndex], T]:
    """Memoise `build` on the code index for as long as it lives. The index stores its values
    (`CodeIndex.memos`), so a value may reference it.
    """

    def cached(index: CodeIndex) -> T:
        memos = cast("dict[object, T]", index.memos)
        if cached not in memos:
            memos[cached] = build(index)
        return memos[cached]

    return cached


_READ_TIMES_PER_INDEX = 3
"""Requests on the old and new release alternate on one carried index while a swap drains, and a
third covers a swap that opens before the drain ends.
"""


def per_index_read[T](build: Callable[[CodeIndex], T]) -> Callable[[CodeIndex], T]:
    """Memoise `build` also on the release's read time, for a value that reports the index's
    lineage, since one index serves every release with an equal `code_index_blocks` part.
    """
    held_by_index = per_index(lambda _index: dict[str, T]())
    lock = threading.Lock()

    def cached(index: CodeIndex) -> T:
        read_at = current_release().exported_at
        held = held_by_index(index)
        with lock:
            if read_at in held:
                return held[read_at]
        value = build(index)
        with lock:
            value = held.setdefault(read_at, value)
            while len(held) > _READ_TIMES_PER_INDEX:
                del held[next(iter(held))]
        return value

    return cached


__all__ = ["dataset_of", "get_index", "get_measure_index", "per_index", "per_index_read"]
