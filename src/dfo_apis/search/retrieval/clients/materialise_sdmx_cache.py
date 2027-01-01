"""Generation-keyed cache for the materialise SDMX client's `stream_data_batches` reads.

Batches are stored only once the consumer exhausts the stream, so every entry is a complete read. An
entry's weight includes key and bookkeeping, so empty reads still cost something.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal

import cachetools
import httpx
import pyarrow as pa

from dfo_apis.search.runtime.budgets.heap_weight import heap_bytes
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.datacommons.sdmx.query import Among, ContainedIn, EntityFilter
from dfo_data_tools.platform.generation.protocol import GenerationProvider
from dfo_data_tools.platform.generation.provider import UNKNOWN_GENERATION
from dfo_data_tools.platform.generation.stamp import ttu_from_stamp_key

type _EntitiesKey = tuple[tuple[str, tuple[str, ...] | ContainedIn], ...]


def entities_key(dcids: EntityFilter) -> tuple[str, ...] | ContainedIn:
    """A population and a list naming its members read, and key, the same rows."""
    if isinstance(dcids, ContainedIn):
        return dcids
    if isinstance(dcids, Among):
        return dcids.members
    return tuple(dcids)


type _ReadKey = tuple[
    str,
    tuple[str, ...],
    _EntitiesKey,
    tuple[str, ...] | None,
    str | tuple[str, ...] | None,
    tuple[str, ...] | None,
    int | None,
    int | None,
]
type _Read = tuple[tuple[str, ...], tuple[pa.RecordBatch, ...]]

# Measured at about 220 bytes per `cachetools.TLRUCache` entry on CPython 3.12.
_BOOKKEEPING_BYTES = 256


@dataclass(frozen=True, slots=True)
class _Entry:
    read: _Read
    size: int


def _entry_bytes(entry: _Entry) -> int:
    return entry.size


class CachingMaterialiseSdmxClient(SdmxClient):
    """`SdmxClient` whose `stream_data_batches` reads are cached across requests.

    The key keeps the caller's order, which can change row order, and omits `deadline`.
    `max_bytes=0` turns the cache off, and a read over `max_entry_bytes` is served but not kept.
    """

    def __init__(
        self,
        *,
        base_url: str,
        token: str | None,
        timeout: float,
        transport: httpx.BaseTransport | None,
        chunk_concurrency: int,
        total_concurrency: threading.BoundedSemaphore,
        max_bytes: int,
        max_entry_bytes: int,
        generation: GenerationProvider = UNKNOWN_GENERATION,
        timer: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(
            base_url=base_url,
            token=token,
            timeout=timeout,
            transport=transport,
            chunk_concurrency=chunk_concurrency,
            total_concurrency=total_concurrency,
        )
        self._generation = generation
        self._max_bytes = max_bytes
        self._max_entry_bytes = min(max_entry_bytes, max_bytes)
        self._reads: cachetools.TLRUCache[_ReadKey, _Entry] = cachetools.TLRUCache(
            maxsize=max_bytes, ttu=ttu_from_stamp_key, timer=timer, getsizeof=_entry_bytes
        )
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    def stats(self) -> Mapping[str, int]:
        with self._lock:
            return {
                "hits": self._hits,
                "misses": self._misses,
                "entries": len(self._reads),
                "bytes": int(self._reads.currsize),
            }

    def clear(self) -> None:
        with self._lock:
            self._reads.clear()

    @contextmanager
    def stream_data_batches(
        self,
        *,
        variables: Sequence[str],
        entities: Mapping[str, EntityFilter],
        facet_ids: Sequence[str] | None = None,
        time_period: Literal["LATEST"] | Sequence[str] | None = None,
        roles: Sequence[str] | None = None,
        max_rows: int | None = None,
        max_bytes: int | None = None,
        deadline: float | None = None,
    ) -> Generator[tuple[tuple[str, ...], Iterator[pa.RecordBatch]]]:
        if self._max_bytes == 0:
            with super().stream_data_batches(
                variables=variables,
                entities=entities,
                facet_ids=facet_ids,
                time_period=time_period,
                roles=roles,
                max_rows=max_rows,
                max_bytes=max_bytes,
                deadline=deadline,
            ) as streamed:
                yield streamed
            return
        key: _ReadKey = (
            self._generation.stamp().key,
            tuple(variables),
            tuple((role, entities_key(dcids)) for role, dcids in entities.items()),
            None if facet_ids is None else tuple(facet_ids),
            time_period
            if time_period is None or isinstance(time_period, str)
            else tuple(time_period),
            None if roles is None else tuple(roles),
            max_rows,
            max_bytes,
        )
        with self._lock:
            cached = self._reads.get(key)
            if cached is None:
                self._misses += 1
            else:
                self._hits += 1
        if cached is not None:
            cached_roles, batches = cached.read
            yield cached_roles, iter(batches)
            return
        with super().stream_data_batches(
            variables=variables,
            entities=entities,
            facet_ids=facet_ids,
            time_period=time_period,
            roles=roles,
            max_rows=max_rows,
            max_bytes=max_bytes,
            deadline=deadline,
        ) as (read_roles, read_batches):
            yield read_roles, self._recorded(key, read_roles, read_batches)

    def _recorded(
        self, key: _ReadKey, roles: tuple[str, ...], batches: Iterator[pa.RecordBatch]
    ) -> Iterator[pa.RecordBatch]:
        """Drop the kept batches once they pass the per-entry cap, so an oversized read keeps only
        the batch in flight.
        """
        kept: list[pa.RecordBatch] = []
        size = 0
        for batch in batches:
            size += batch.nbytes
            if size > self._max_entry_bytes:
                kept.clear()
            else:
                kept.append(batch)
            yield batch
        if size > self._max_entry_bytes:
            return
        read = (roles, tuple(kept))
        weight = heap_bytes((key, read)) + _BOOKKEEPING_BYTES
        if weight > self._max_entry_bytes:
            return
        with self._lock:
            self._reads[key] = _Entry(read=read, size=weight)
