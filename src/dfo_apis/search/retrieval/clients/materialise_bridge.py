"""Adapters between Search clients and the shared `dfo_data_tools.materialise` core."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import httpx

import dfo_apis.search.runtime.config as config  # module-attribute access for runtime-resolved values
from dfo_apis.search.retrieval.clients.materialise_sdmx_cache import CachingMaterialiseSdmxClient
from dfo_apis.search.retrieval.clients.sdmx import SDMX_TOTAL_SEMAPHORE
from dfo_apis.search.runtime.errors import GraphDeadlineFailure, GraphInfraError
from dfo_data_tools.datacommons.graph.errors import (
    GraphDeadlineExceededError,
    GraphReadError,
)
from dfo_data_tools.datacommons.graph.wire.facets import (
    Facet,
)
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.platform.generation.protocol import GenerationProvider
from dfo_data_tools.platform.generation.provider import UNKNOWN_GENERATION
from dfo_data_tools.platform.runtime.executor import submit_with_context
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline

logger = logging.getLogger(__name__)


def build_materialise_sdmx_client(
    *,
    base: str | None = None,
    timeout: float | None = None,
    transport: httpx.BaseTransport | None = None,
    generation: GenerationProvider = UNKNOWN_GENERATION,
) -> CachingMaterialiseSdmxClient:
    """Both SDMX clients share `SDMX_TOTAL_SEMAPHORE`."""
    _base = (base or config.settings().graph_base).rstrip("/")
    _timeout = timeout if timeout is not None else config.settings().graph_timeout_s
    return CachingMaterialiseSdmxClient(
        base_url=f"{_base}/core/api",
        token=config.settings().graph_token or None,
        timeout=_timeout,
        transport=transport,
        chunk_concurrency=config.settings().sdmx_chunk_concurrency,
        total_concurrency=SDMX_TOTAL_SEMAPHORE,
        max_bytes=config.settings().materialise_sdmx_cache_max_bytes,
        max_entry_bytes=config.settings().materialise_sdmx_cache_max_entry_bytes,
        generation=generation,
    )


# Maximum (`StatVar`, entity) pairs per facet probe. A non-empty pair costs about 150 bytes and
# dense indicators might reach 1,000, so this keeps a POST under the 32 MiB response cap.
FACET_PROBE_MAX_PAIRS_PER_POST = 25_000

FACET_PROBE_SEMAPHORE = threading.BoundedSemaphore(config.settings().facet_probe_total_concurrency)
"""Process-wide limit on concurrent facet probes, each holding a permit only during its POST.
Deadline expiry raises `GraphDeadlineExceededError`, other wait timeouts `GraphReadError`.
"""


def observation_facets_via_materialise(
    *,
    stat_vars: Sequence[str],
    entities: Sequence[str],
    materialise_graph: GraphReader,
    needs_dates: bool = False,
    deadline: float | None = None,
) -> dict[str, dict[str, list[Facet]]]:
    """Facet summaries as `{stat_var: {entity: [Facet]}}`, with dates and values under
    `needs_dates`.

    The reader has no pair cap, so variables are chunked by `FACET_PROBE_MAX_PAIRS_PER_POST`. The
    first failure in submission order wins. Raises `GraphDeadlineFailure` or `GraphInfraError`.
    """
    stat_vars_list = list(stat_vars)
    entities_list = list(entities)
    if not stat_vars_list or not entities_list:
        return {}

    deadline = bounded_deadline(deadline)
    chunk_size = max(1, FACET_PROBE_MAX_PAIRS_PER_POST // len(entities_list))
    chunks = [stat_vars_list[i : i + chunk_size] for i in range(0, len(stat_vars_list), chunk_size)]

    def _fetch_chunk(chunk: list[str]) -> dict[str, dict[str, list[Facet]]]:
        if deadline is None:
            wait = config.settings().graph_timeout_s
        else:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise GraphDeadlineExceededError(
                    "facet-probe deadline already passed before acquiring a permit"
                )
            wait = min(config.settings().graph_timeout_s, remaining)
        if not FACET_PROBE_SEMAPHORE.acquire(timeout=wait):
            if deadline is not None and deadline - time.monotonic() <= 0:
                raise GraphDeadlineExceededError(
                    f"facet-probe permit not acquired within {wait}s "
                    "(process-wide semaphore held by other in-flight facet probes) "
                    "and the request deadline has passed"
                )
            raise GraphReadError(
                f"facet-probe permit not acquired within {wait}s "
                "(process-wide semaphore held by other in-flight facet probes)"
            )
        try:
            return materialise_graph.observation_facets_batch_many(
                stat_vars=chunk, entities=entities_list, needs_dates=needs_dates, deadline=deadline
            )
        finally:
            FACET_PROBE_SEMAPHORE.release()

    try:
        if len(chunks) == 1:
            by_stat_var = _fetch_chunk(chunks[0])
        else:
            by_stat_var = {}
            max_workers = min(len(chunks), config.settings().facet_probe_total_concurrency)
            pool = ThreadPoolExecutor(max_workers=max_workers)
            try:
                futures = [submit_with_context(pool, _fetch_chunk, chunk) for chunk in chunks]
                # No local may name a future whose result was read: its error references this frame
                # through its traceback, which would keep the facets in memory until a garbage
                # collection.
                while futures:
                    by_stat_var.update(futures.pop(0).result())
            finally:
                pool.shutdown(wait=True, cancel_futures=True)
    except GraphReadError as exc:
        if isinstance(exc, GraphDeadlineExceededError):
            if isinstance(exc, GraphDeadlineFailure):
                raise
            raise GraphDeadlineFailure(str(exc), upstream_status=exc.upstream_status) from exc
        raise GraphInfraError(str(exc), upstream_status=exc.upstream_status) from exc

    return by_stat_var
