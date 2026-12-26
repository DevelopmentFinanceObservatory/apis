"""Dependencies shared by the Graph doors and published during the surface lifespan.

The node, sources, and resolve doors share the graph reader and the bounded
DCP-read executor, which refuses a read when every worker is busy instead of
queueing it. Resolve also uses the resolver and generation provider.
Resolvekit owns a separate single-worker executor. The sources door reads
currency from the bound release's coverage, and keeps the
source documents it reads in `provenance_docs`. A variable's facet
profile comes from the process's shared `FacetProfileCache` for its source
(`dfo_data_tools.materialise.facets.shared_profiles`), whose flights run on an executor no request
runs on. The national currencies and node facts a
variable's availability reads beside its profile (`CardReadCaches`) run their
flights on the DCP-read executor. The node routes keep the envelopes they build in
`node_entries`, which guards every operation with its lock. The schema routes keep
their built bodies in `schema`, whose one build runs on the DCP-read executor. The UN terms
route reads the UN deployment's client and keeps its body in `un_terms`, on a dedicated executor. The node view route reads the mixer's and the UN deployment's clients and keeps
each view in `node_views`, built and read on two dedicated executors, so it does not take any DCP-read
worker.

This module has the bundle and the doors' one way onto the executor,
`run_dcp_read`, to keep door imports separate from the composition root,
which imports every door.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import BrokenExecutor, Executor, Future, ThreadPoolExecutor
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from time import perf_counter
from typing import TYPE_CHECKING, Annotated, Any, Protocol, override

from fastapi import Depends

from dfo_apis.graph.config import (
    DCP_QUEUE_WAIT_WARN_SECONDS,
    GRAPH_SCHEMA_CHECK_CONCURRENCY,
)
from dfo_apis.graph.reader import GraphNodeReader
from dfo_apis.graph.reads.node_cache import NodeEntryCache
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from dfo_data_tools.indexes.entity_resolution.pack.membership import MembershipPolicy
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from dfo_data_tools.materialise.facets.facet_profile import FacetProfileCache
from dfo_data_tools.platform.generation.protocol import GenerationProvider
from dfo_data_tools.platform.runtime.executor import SaturationTrackingExecutor, submit_with_context
from dfo_data_tools.platform.single_flight_cache import SingleFlightCache
from dfo_data_tools.platform.web.state import StateSlot

if TYPE_CHECKING:
    # `card_reads` imports this module's executor refusals.
    from dfo_apis.graph.operations.schema import (
        NodeViewEntry,
        NodeViewKey,
        NodeViewMiss,
        SchemaEntry,
        SchemaKey,
        UnTermsEntry,
        UsageKey,
    )
    from dfo_apis.graph.operations.schema_search import SchemaSearchDeps
    from dfo_apis.graph.reads.card_reads import CardReadCaches
    from dfo_apis.graph.schema.node_view import NodeViewReader
    from dfo_apis.graph.schema.origin_usage import OriginUsageKey
    from dfo_apis.graph.schema.un_terms import UnTermsReader
    from dfo_data_tools.indexes.series_coverage.shared import ServedCoverage
    from dfo_data_tools.materialise.reads.provenance_doc import ProvenanceDoc
    from dfo_data_tools.platform.web.static_response import FrozenJSON


logger = logging.getLogger(__name__)


class GraphDepsNotSet(Exception):
    """A request arrived before lifespan setup. The surface classifies this as retryable 503."""

    def __init__(self) -> None:
        super().__init__("Graph dependencies are not set: the surface's lifespan has not run")


@dataclass(slots=True)
class UnTerms:
    """The UN terms route's state: the UN deployment's client, the cache of the body built
    from it under one key (the cache's generation stamp is the UN deployment's), the event
    that stops a build at shutdown, and the last body the route served, which it answers while
    a later generation's build runs. Only the event loop writes `served`."""

    reader: UnTermsReader
    cache: SingleFlightCache[str, UnTermsEntry]
    stop: threading.Event = field(default_factory=threading.Event)
    served: FrozenJSON | None = None


@dataclass(frozen=True, slots=True)
class NodeViews:
    """The node view route's state: the mixer's client and the caches of the views read from
    it and of its refusals, keyed under the mixer's generation, and the UN deployment's
    client and its two caches, keyed under the UN deployment's
    (`dfo_data_tools.indexes.origin_catalogue.serving.graph_reads.UnGeneration`). `reads` runs the views' reads, apart from the
    flights the view caches run on. `un_reader`, `un` and `un_misses` are `None` on a surface
    with no UN reader, which reads no node from the UN deployment."""

    mixer: NodeViewReader
    base: SingleFlightCache[NodeViewKey, NodeViewEntry]
    base_misses: SingleFlightCache[NodeViewKey, NodeViewMiss]
    reads: Executor
    un_reader: NodeViewReader | None = None
    un: SingleFlightCache[NodeViewKey, NodeViewEntry] | None = None
    un_misses: SingleFlightCache[NodeViewKey, NodeViewMiss] | None = None


@dataclass(frozen=True, slots=True)
class GraphDeps:
    graph: GraphNodeReader
    resolver: EntityResolver
    dcp_executor: ThreadPoolExecutor
    generation: GenerationProvider
    # Source documents keyed by `(dcid, origin catalogue build id)` and `generation`'s stamp,
    # read on `dcp_executor`.
    provenance_docs: SingleFlightCache[tuple[str, str], ProvenanceDoc]
    coverage: ServedCoverage
    # The schema routes' built bodies or kept refusal, keyed by generation token and code
    # index, built on `dcp_executor`.
    schema: SingleFlightCache[SchemaKey, SchemaEntry]
    # The usage body, keyed by code index and coverage build.
    dataset_usage: SingleFlightCache[UsageKey, FrozenJSON]
    # The base and UN usage bodies, keyed by origin and the release's content key under the
    # catalogue build's stamp.
    origin_usage: SingleFlightCache[OriginUsageKey, FrozenJSON]
    # The executor every `POST /api/graph/schema/check` job runs on, apart from
    # `dcp_executor`, with `GRAPH_SCHEMA_CHECK_CONCURRENCY` workers.
    check_executor: DcpReadExecutor
    # The process's shared facet profiles on a live surface. An injected graph uses a separate
    # only when the surface was given a profile graph and availability reader, else `None`.
    profile_cache: FacetProfileCache | None = None
    # The national currencies and node facts a variable's availability reads beside its
    # profile, on the DCP-read executor. Set whenever `profile_cache` is.
    card_reads: CardReadCaches | None = None
    # The envelopes the node routes built, keyed by generation stamp, table builds and dcid.
    node_entries: NodeEntryCache = field(default_factory=NodeEntryCache)
    # The UN terms route's reader and cache, `None` on a surface with no UN reader, which
    # serves no UN terms.
    un_terms: UnTerms | None = None
    # The node view route's readers and caches, `None` on a surface with no mixer reader for
    # it, which answers the route 503.
    node_views: NodeViews | None = None
    # The search route's indicator resolver, executor and answer cache.
    schema_search: SchemaSearchDeps | None = None


class DcpExecutorShutDown(Exception):
    """The DCP-read executor refused new work because it is shut down, as during lifespan
    teardown. The surface classifies this as retryable 503."""

    def __init__(self) -> None:
        super().__init__("the Graph surface's DCP-read executor is shut down")


class DcpExecutorSaturated(Exception):
    """Every worker of the DCP-read executor is busy, so the read is refused instead of
    queued. The surface classifies this as retryable 503."""

    def __init__(self) -> None:
        super().__init__("every worker of the Graph surface's DCP-read executor is busy")


class DcpReadExecutor(SaturationTrackingExecutor):
    """The Graph surface's DCP-read executor. It admits at most one read per worker and
    refuses the next with `DcpExecutorSaturated`, and refuses work after shutdown with
    `DcpExecutorShutDown`. Every graph read therefore answers retryable 503 at once,
    whether it comes from a door through `run_dcp_read` or from one of the resolver's
    sequential reads, so a resolve admitted at its first read can be refused at a later one.

    A slot is taken at submit and released with the parent's in-flight count, when the read
    returns or the parent refuses the submit. A running read therefore has its worker's
    slot until it finishes, even after its request has timed out.
    """

    saturation_consequence = "new reads are refused"

    def __init__(self, *, max_workers: int, thread_name_prefix: str, **kwargs: Any) -> None:
        super().__init__(max_workers=max_workers, thread_name_prefix=thread_name_prefix, **kwargs)
        self._admission = threading.BoundedSemaphore(max_workers)

    @override
    def submit(self, fn, /, *args: Any, **kwargs: Any):  # type: ignore[override]
        if not self._admission.acquire(blocking=False):
            raise DcpExecutorSaturated()
        try:
            return super().submit(fn, *args, **kwargs)
        except BrokenExecutor:
            raise
        except RuntimeError:
            # `ThreadPoolExecutor.submit` raises a bare `RuntimeError` after shutdown.
            raise DcpExecutorShutDown() from None

    @override
    def _release_slot(self, _future: Future | None) -> None:
        # Free admission first, so a caller that sees the in-flight count drop can submit.
        self._admission.release()
        super()._release_slot(_future)


def new_check_executor() -> DcpReadExecutor:
    """The executor of the schema check jobs: `GRAPH_SCHEMA_CHECK_CONCURRENCY` workers, each
    reserved for a check until its job returns."""
    return DcpReadExecutor(
        max_workers=GRAPH_SCHEMA_CHECK_CONCURRENCY, thread_name_prefix="graph-schema-check"
    )


async def run_dcp_read[**P, R](
    executor: ThreadPoolExecutor, fn: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs
) -> R:
    """Run `fn` on the DCP-read executor under the caller's context and await its result.

    A `DcpReadExecutor` with every worker busy raises `DcpExecutorSaturated` here. A
    running call keeps its worker until it returns, even after a door's `wait_for`
    timeout has given up on it. Logs and re-raises `BrokenExecutor`. The call logs its
    wait for a worker (`log_queue_wait`).
    """
    timed = log_queue_wait(fn)
    try:
        future = submit_with_context(executor, timed, *args, **kwargs)
    except BrokenExecutor:
        logger.error(
            "the Graph surface's DCP-read executor is permanently broken; "
            "every read submitted to it will fail the same way",
            exc_info=True,
        )
        raise
    return await asyncio.wrap_future(future)


def log_queue_wait[**P, R](fn: Callable[P, R], /) -> Callable[P, R]:
    """`fn` wrapped to log, as it starts, the time since the wrap. Wrap `fn` as it is
    submitted to the DCP-read executor, so the time is its queue wait. The line is DEBUG, or
    WARNING with the threshold when the wait passed `DCP_QUEUE_WAIT_WARN_SECONDS`."""
    name = getattr(fn, "__qualname__", type(fn).__qualname__)
    submitted = perf_counter()

    @functools.wraps(fn)
    def run(*args: P.args, **kwargs: P.kwargs) -> R:
        waited_ms = (perf_counter() - submitted) * 1000
        threshold_ms = DCP_QUEUE_WAIT_WARN_SECONDS * 1000
        if waited_ms > threshold_ms:
            logger.warning(
                "DCP read %s waited %.0f ms for a worker, past the %.0f ms queue-wait threshold",
                name,
                waited_ms,
                threshold_ms,
            )
        else:
            logger.debug("DCP read %s waited %.0f ms for a worker", name, waited_ms)
        return fn(*args, **kwargs)

    return run


class ObservationRead(Protocol):
    """The admitted observations used to report the years at one place."""

    def __call__(
        self,
        stat_vars: Sequence[str],
        entities: Sequence[str],
        needs_dates: bool,
        *,
        deadline: float | None = None,
    ) -> dict[str, dict[str, list[Facet]]]: ...


@dataclass(frozen=True, slots=True)
class GraphRuntime:
    """The Graph surface's shared read dependencies and its request binding."""

    deps: GraphDeps
    membership: MembershipPolicy | None
    admission: Admission
    request_scope: Callable[[], AbstractContextManager[None]] = nullcontext
    read_observations: ObservationRead | None = None


class GraphDepsCell:
    """Publish the Graph runtime to the separate v2 app for the surface's lifespan."""

    def __init__(self) -> None:
        self._runtime: GraphRuntime | None = None

    @property
    def is_set(self) -> bool:
        return self._runtime is not None

    def get(self) -> GraphRuntime:
        if self._runtime is None:
            raise GraphDepsNotSet()
        return self._runtime

    def set(self, runtime: GraphRuntime) -> None:
        self._runtime = runtime

    def clear(self) -> None:
        self._runtime = None


# A distinct slot name keeps composed surfaces separate. Missing dependencies map to 503.
GRAPH_DEPS_SLOT: StateSlot[GraphDeps] = StateSlot("graph_deps", unset_exception=GraphDepsNotSet)

# `Annotated` avoids a `Depends(...)` call in a default argument (ruff B008).
GraphDepsDep = Annotated[GraphDeps, Depends(GRAPH_DEPS_SLOT)]
