"""The code and measure indexes a request reads, `dataset_of`, the dataset a provenance's rows
include, `per_index`, the memo for values derived from one code index, and `per_index_read`, the
memo for values that also report the index's lineage.

Both indexes are the serving views of the graph release bound to the current context
(`dfo_data_tools.release.serving.service.ReleaseViews`), so a request reads its release's indexes and none
outlives the release. A script reads them the same way, under the release `GRAPH_RELEASE_URI`
names (`dfo_data_tools.indexes.binding.release.bound_served_release`).
"""

from __future__ import annotations

import threading
import weakref
from collections.abc import Callable

from dfo_data_tools.indexes.binding.release import current_release, current_views
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import MeasureIndex


def get_index() -> CodeIndex:
    """Return the bound release's code index. Raises `dfo_data_tools.indexes.binding.release.ReleaseNotBound`
    when no release is bound."""
    return current_views().code_index


def dataset_of(provenance: str) -> str:
    """The id of the declared dataset `provenance` is a member of in the bound release's code
    index (`CodeIndex.dataset_of`), or `provenance` itself for a plain table. Raises as
    `get_index` does."""
    return get_index().dataset_of(provenance)


def get_measure_index() -> MeasureIndex:
    """Return the bound release's measure index. Raises as `get_index` does.

    A deployment with no measure family has an empty `axes` tuple.
    """
    return current_views().measure_index


def per_index[T](build: Callable[[CodeIndex], T]) -> Callable[[CodeIndex], T]:
    """Memoise `build` on the code index it is called with, for as long as that index lives.

    The index a request reads can change between requests, so a value derived from it is
    cached per index. Entries are keyed on the index object, as
    `dfo_data_tools.indexes.code_index.views.members` keys its views, since in-memory indexes share placeholder content
    hashes, and each entry is dropped when its index is collected. `build` must return a value
    that does not have its index, or the entry would keep the index alive.
    """
    values: dict[int, T] = {}

    def cached(index: CodeIndex) -> T:
        key = id(index)
        if key not in values:
            values[key] = build(index)
            weakref.finalize(index, values.pop, key, None)
        return values[key]

    return cached


_READ_TIMES_PER_INDEX = 3
"""How many read times `per_index_read` holds a value for per index: while a swap drains,
requests bound to the old and the new release alternate on one carried index, and a third
covers a swap that opens before the previous drain ends."""


def per_index_read[T](build: Callable[[CodeIndex], T]) -> Callable[[CodeIndex], T]:
    """Memoise `build` as `per_index` does, and also on the bound release's read time
    (`dfo_data_tools.release.serving.service.Release.exported_at`), for a value that reports the index's lineage.

    One index serves every release whose `code_index_blocks` part is equal, and its lineage is
    the serving release's, so a value naming it is stored per index and read time. Each index
    has the values of the last `_READ_TIMES_PER_INDEX` read times it was called under and
    drops the oldest first. Raises `dfo_data_tools.indexes.binding.release.ReleaseNotBound` when no release is
    bound.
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
