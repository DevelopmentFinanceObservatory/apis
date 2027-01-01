"""Dependencies the Graph operations share, and `run_dcp_read`, the operations' one way onto the
DCP-read executor. Kept apart from the composition root, which imports the operations.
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
from typing import TYPE_CHECKING, Any, Protocol, override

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
    """The surface classifies this as a retryable 503."""

    def __init__(self) -> None:
        super().__init__("Graph dependencies are not set: the surface's lifespan has not run")


@dataclass(slots=True)
class UnTerms:
    """Only the event loop writes `served`."""

    reader: UnTermsReader
    cache: SingleFlightCache[str, UnTermsEntry]
    stop: threading.Event = field(default_factory=threading.Event)
    served: FrozenJSON | None = None


@dataclass(frozen=True, slots=True)
class NodeViews:
    """The UN members are `None` on a surface with no UN reader."""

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
    provenance_docs: SingleFlightCache[tuple[str, str], ProvenanceDoc]
    coverage: ServedCoverage
    schema: SingleFlightCache[SchemaKey, SchemaEntry]
    dataset_usage: SingleFlightCache[UsageKey, FrozenJSON]
    origin_usage: SingleFlightCache[OriginUsageKey, FrozenJSON]
    check_executor: DcpReadExecutor
    # `None` for an injected graph given no profile graph and availability reader.
    profile_cache: FacetProfileCache | None = None
    # Set whenever `profile_cache` is.
    card_reads: CardReadCaches | None = None
    node_entries: NodeEntryCache = field(default_factory=NodeEntryCache)
    un_terms: UnTerms | None = None
    # `None` answers the route 503.
    node_views: NodeViews | None = None
    schema_search: SchemaSearchDeps | None = None


class DcpExecutorShutDown(Exception):
    """A retryable 503."""

    def __init__(self) -> None:
        super().__init__("the Graph surface's DCP-read executor is shut down")


class DcpExecutorSaturated(Exception):
    """Refused instead of queued, a retryable 503."""

    def __init__(self) -> None:
        super().__init__("every worker of the Graph surface's DCP-read executor is busy")


class DcpReadExecutor(SaturationTrackingExecutor):
    """Admits at most one read per worker and refuses the next, so a resolve admitted at its first
    read can be refused at a later one. A running read keeps its slot until it finishes, even
    after its request has timed out.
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
    return DcpReadExecutor(
        max_workers=GRAPH_SCHEMA_CHECK_CONCURRENCY, thread_name_prefix="graph-schema-check"
    )


async def run_dcp_read[**P, R](
    executor: ThreadPoolExecutor, fn: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs
) -> R:
    """A running call keeps its worker until it returns, even after a door's timeout."""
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
    """Wrap `fn` as it is submitted, so the logged time is its queue wait."""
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
    deps: GraphDeps
    membership: MembershipPolicy | None
    admission: Admission
    request_scope: Callable[[], AbstractContextManager[None]] = nullcontext
    read_observations: ObservationRead | None = None


class GraphDepsCell:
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


# A distinct slot name keeps composed surfaces separate.
GRAPH_DEPS_SLOT: StateSlot[GraphDeps] = StateSlot("graph_deps", unset_exception=GraphDepsNotSet)
