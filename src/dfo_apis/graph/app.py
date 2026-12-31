"""Compose the Graph API's routes, dependencies, and error classifiers into one surface.

The lifespan acquires the graph generation first, then builds one shared graph
reader keyed on it, which routes `undata/` dcids to the UN System Data Commons
and reads UN availability from that deployment's SDMX root. It also builds the
bounded DCP-read executor that refuses a read when every worker is busy. It
acquires the process's shared facet profile cache (`dfo_data_tools.materialise.facets.shared_profiles`)
over the same API root for graph reads and the mixer's SDMX availability, which
Search and Datasets share when mounted beside it and naming the same roots.
Beside it sit the caches of the national currencies and node facts a variable's
availability reads, whose flights run on the DCP-read executor, and a small
executor for the drivers that read node facts in chunks after a request answers.
It publishes the shared resolver's membership policy, which the node, resolve
and members doors classify groups and regions by. Surface
construction loads the origin catalogue, so a missing or unloadable
`ORIGIN_CATALOGUE_URI` fails startup, and each request binds its loaded
snapshot. Resolve confirmation and region reads, node reads, and
source-document reads share them. Each request also binds the release service's served
release, so an unset `GRAPH_RELEASE_URI` or an unreadable release fails startup. Resolvekit
matching uses its single-worker executor. The sources door reads currency and granularity
from the bound release's coverage.

Routes: `GET /healthz`, `GET /capabilities`, `GET /json-schema`, `POST /resolve`,
`GET /node/{dcid}`, `POST /nodes`, `GET /node/{dcid}/members`, `GET /roots`,
`GET /documentation/{dcid}`, `GET /sources`, `GET /schema`, `GET /schema/terms`,
`GET /schema/terms/un_system`, `GET /schema/usage`, `GET /schema/usage/base`,
`GET /schema/usage/un_system`, `GET /schema/node/{dcid}`, `GET /schema/search`,
`POST /schema/check`, `GET /variables` and `GET /variables/table`, all under `/api/graph`.
`GET /variables` and `GET /variables/table` are public paths any origin may read.
`GET /schema`, `GET /schema/terms` and `POST /schema/check` share one build per graph
generation and code index, stored in a cache the lifespan registers beside the source-document
and node-envelope caches. `GET /schema/usage` reads each Provenance node's name and
description in one batch and keeps its body per code index and coverage build in a cache
registered the same way. `GET /schema/usage/base` and `GET /schema/usage/un_system` read the
origin catalogue and the bound graph release and keep each body per catalogue build and
release. `GET /schema/node/{dcid}` keeps each node view it reads from the mixer in a cache
registered the same way, and each it reads from the UN deployment in one keyed by that
deployment's generation. With `warm_before_ready` a live surface loads the release's published
schema, usage, UN terms and variables during startup and before each release swap.
By default a live surface starts building the schema document as its lifespan
completes and serves while it builds, waiting for the build at most
`SCHEMA_FLIGHT_TIMEOUT_SECONDS` (60 s), the build's own deadline. A request that arrives during the build joins it. An
unfinished build logs, and the first request after it joins it or builds again. A failed build logs, and the first request builds again, unless the build refused under a
known generation with a truncated term listing or a document with no DFO node: the entry keeps
that refusal, and every request answers it 500 with no build. Beside it, and under the same
bound, it builds the UN terms body when the bound catalogue serves the UN origin
(`warm_un_terms`), and the variables rows and table of the bound builds (`warm_variables`),
which a request under the same builds joins and a later build makes on its first request. An
injected graph builds on the first request.

Door classifiers return `ProblemSpec`. The door whose route raised classifies
first (`dfo_data_tools.platform.web.doors.classify_by_door`), so a graph read failure is logged
by its door, and the platform renders RFC 9457 responses. Callers reach the API through the
website's proxy, which answers `429` once an IP passes its limit, 120 calls a minute on
`/api/*` by default, counted in a fixed window that every proxy instance shares in Postgres. A
call whose count fails goes through. The proxy passes `Authorization` upstream unread.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import logging
import time
from collections.abc import Callable, Coroutine, Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager

from fastapi import FastAPI

from dfo_apis.graph.config import (
    GRAPH_NODE_POOL_SIZE,
    GRAPH_NODE_TIMEOUT_SECONDS,
    GRAPH_SDMX_TIMEOUT_SECONDS,
    SCHEMA_FLIGHT_TIMEOUT_SECONDS,
    GraphSettings,
)
from dfo_apis.graph.operations.node import NODE_ADMISSION_STATE, NODE_MEMBERSHIP_SLOT
from dfo_apis.graph.operations.runtime import RuntimeFailure, runtime_failure
from dfo_apis.graph.operations.schema import (
    NODE_VIEW_FLIGHT_WORKERS,
    UN_NODE_VIEW_MISS_TTL_SECONDS,
    new_node_view_cache,
    new_node_view_miss_cache,
    new_schema_cache,
    warm_schema,
    warm_un_terms,
)
from dfo_apis.graph.operations.schema_search import (
    IndicatorResolver,
    SchemaSearchCache,
    SchemaSearchDeps,
    new_search_executor,
)
from dfo_apis.graph.operations.sources import new_provenance_doc_cache
from dfo_apis.graph.operations.variables import warm_variables
from dfo_apis.graph.reader import GraphNodeReader
from dfo_apis.graph.reads.card_reads import CardReadCaches
from dfo_apis.graph.reads.code_lookup import CodeIndexCodes
from dfo_apis.graph.reads.deps import (
    GRAPH_DEPS_SLOT,
    DcpExecutorSaturated,
    DcpExecutorShutDown,
    DcpReadExecutor,
    GraphDeps,
    GraphDepsCell,
    GraphDepsNotSet,
    GraphRuntime,
    NodeViews,
    ObservationRead,
    UnTerms,
    new_check_executor,
)
from dfo_apis.graph.reads.node_cache import NodeEntryCache
from dfo_apis.graph.schema.node_view import READS_AT_ONCE, NodeViewReader
from dfo_apis.graph.schema.origin_usage import CatalogueGeneration
from dfo_apis.graph.schema.un_terms import UnTermsReader
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.binding.release import (
    ServedRevisions,
    bound_release,
    bound_served_release,
)
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from dfo_data_tools.indexes.entity_resolution.resolver import (
    EntityResolver,
)
from dfo_data_tools.indexes.entity_resolution.shared import (
    SharedResolver,
    acquire_shared,
    follow_swaps,
    release_shared,
)
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
from dfo_data_tools.indexes.origin_catalogue.serving.graph import (
    OriginGraphClient,
)
from dfo_data_tools.indexes.origin_catalogue.serving.graph_options import (
    ARCS_CACHE_SIZE,
    LABEL_TYPE_CACHE_SIZE,
    OBS_CACHE_SIZE,
    OBS_PROPERTIES_CACHE_SIZE,
    build_graph_client,
)
from dfo_data_tools.indexes.origin_catalogue.serving.graph_reads import (
    UnGeneration,
)
from dfo_data_tools.indexes.origin_catalogue.serving.service import (
    CatalogueService,
    get_catalogue_service,
)
from dfo_data_tools.indexes.series_coverage.shared import ServedCoverage, get_coverage_service
from dfo_data_tools.materialise.facets.facet_profile import (
    FLIGHT_TIMEOUT_S,
    MAX_BYTES,
    PROFILE_CACHE_MAXSIZE,
    FacetProfileCache,
    ProfileGraphReader,
)
from dfo_data_tools.materialise.facets.shared_profiles import (
    FACET_READ_WORKERS,
    PROFILE_WORKERS,
    ProfileSource,
    SharedProfiles,
    acquire_shared_profiles,
    release_shared_profiles,
)
from dfo_data_tools.materialise.reads.place_scope import AvailabilityReader
from dfo_data_tools.platform.generation.protocol import (
    GenerationProvider,
)
from dfo_data_tools.platform.generation.provider import (
    UNKNOWN_GENERATION,
    GraphGeneration,
)
from dfo_data_tools.platform.generation.registry import (
    RegistrationHandle,
)
from dfo_data_tools.platform.generation.shared import acquire_shared as acquire_shared_generation
from dfo_data_tools.platform.generation.shared import release_shared as release_shared_generation
from dfo_data_tools.platform.runtime.heap import clear_frames
from dfo_data_tools.platform.web.app import Surface
from dfo_data_tools.platform.web.doors import DoorContribution, classify_by_door, flatten
from dfo_data_tools.platform.web.state import STARTUP_BUILD_SLOT
from dfo_data_tools.platform.web.version import PLATFORM_CAPABILITY_VERSION
from dfo_data_tools.platform.wire.codes import CodeCatalogue
from dfo_data_tools.platform.wire.problem import BACKPRESSURE_HEADERS, ProblemSpec
from dfo_data_tools.release.format import Manifest
from dfo_data_tools.release.serving.service import Release, ReleaseService, get_release_service

logger = logging.getLogger(__name__)

# The names and types of the units, methods and places variable cards read: a name and a
# types tuple each, about 6 MiB when full.
_CARD_FACTS_CACHE_SIZE = 20_000
# On the dev graph a 500-dcid chunk of names and types reads in 0.2 to 0.5 s, the 3,536
# places of the countries and US counties in 1.9 s, and the national currencies in about
# 3.5 s (14 s once, cold). The graph stalls 2 to 4 s about once a minute. A detached read
# stops at 30 s, twice the slowest read seen, which covers a 5,000-place scope.
_CARD_FACTS_CHUNK_SIZE = 500
_CARD_DETACHED_TIMEOUT_SECONDS = 30.0
# Each facts driver has one DCP-read worker at a time, so two leave the rest for requests.
_CARD_DRIVERS = 2

# Also cap this wait when the skills build finished quickly.
_DOCUMENT_STARTUP_SECONDS = 45.0


async def _warm(deps: GraphDeps, *, timeout_s: float) -> None:
    """Build the schema document and the UN terms body together, each waiting at most
    `timeout_s` (`warm_schema`, `warm_un_terms`), and beside them the variables rows and
    table (`warm_variables`)."""
    await asyncio.gather(
        warm_schema(deps, timeout_s=timeout_s),
        warm_un_terms(deps, timeout_s=timeout_s),
        warm_variables(deps.coverage),
    )


def _run_to_end(work: Coroutine[object, object, None]) -> None:
    """Run `work` on an event loop of its own, for a swap callback on a worker thread.

    An error leaves with its finished frames cleared: its traceback refers to the frame of
    `asyncio.run`, whose task refers back to the error and, through its context, to the
    catalogue or release the swap refused. The traceback's lines stay for the log."""
    try:
        asyncio.run(work, loop_factory=asyncio.SelectorEventLoop)
    except BaseException as exc:
        clear_frames(exc)
        raise


def _classify_runtime_exception(exc: BaseException) -> ProblemSpec | None:
    failure = runtime_failure(exc)
    if failure is None:
        return None
    return ProblemSpec(
        status=503,
        code="service_unavailable",
        detail=failure.value,
        retryable=True,
        headers=BACKPRESSURE_HEADERS if failure is RuntimeFailure.BUSY else None,
    )


def graph_surface(
    *,
    with_doors: bool = True,
    warm_before_ready: bool = False,
    cold_on_mixer_mismatch: bool = False,
    cold_on_missing: bool = False,
    warm_deadline: float | None = None,
    graph: GraphNodeReader | None = None,
    resolver: EntityResolver | None = None,
    node_pool_size: int | None = None,
    coverage: ServedCoverage | None = None,
    profile_graph: ProfileGraphReader | None = None,
    availability: AvailabilityReader | None = None,
    un_graph: UnTermsReader | None = None,
    un_generation: GenerationProvider | None = None,
    view_graph: NodeViewReader | None = None,
    un_view_graph: NodeViewReader | None = None,
    indicators: IndicatorResolver | None = None,
    deps_cell: GraphDepsCell | None = None,
    read_observations: ObservationRead | None = None,
) -> Surface:
    """Build the Graph surface. `with_doors=False` keeps the lifecycle for the native routes.

    With warm startup, the deployed app sets `cold_on_mixer_mismatch` so a revision
    change or unknown token defers warming without loading stale documents. Standalone
    surfaces reject this mismatch by default. The deployed app can also advance past
    a missing intermediate catalogue and release pair after both pointers moved.
    `cold_on_missing` also permits cold starts and swaps for absent or mismatched pairs.
    `warm_deadline` lets the deployed service recover from optional cache failures.
    Inject `graph` or `resolver` to bypass their live startup resources.
    `node_pool_size` sets the bounded DCP executor's worker count. `None` uses
    `GRAPH_NODE_POOL_SIZE`. `coverage`
    feeds the sources door's currency and granularity, and defaults to the bound release's
    coverage (`dfo_data_tools.indexes.series_coverage.shared.ReleaseCoverage`). `profile_graph` and `availability`
    populate a separate facet profile cache on a dedicated executor, for an
    injected graph. A live surface ignores them and acquires the process's shared cache, and
    an injected graph runs without a profile cache unless both are given. An injected
    resolver leaves the membership policy for its caller to publish. `un_graph` feeds the UN
    terms route for an injected graph. A live surface ignores it and reads the UN deployment's
    client, and an injected graph without it serves no UN terms. `un_generation` stamps the
    UN terms cache, `dfo_data_tools.indexes.origin_catalogue.serving.graph_reads.UnGeneration` when `None`, the UN node view
    cache and the search answers that read the UN deployment. `view_graph` and `un_view_graph` feed the node view route's mixer and UN reads for an
    injected graph. A live surface ignores them and reads the mixer's and the UN deployment's
    clients. An injected graph without `view_graph` answers the route 503, and one without
    `un_view_graph` reads no node view from the UN deployment. `indicators` feeds the search
    route's indicator resolves for an injected graph. A live surface ignores it and resolves
    through its graph client, and an injected graph without it reports its indicator legs
    unavailable.
    """
    catalogue = get_catalogue_service()
    release = get_release_service()
    resolved_coverage = coverage if coverage is not None else get_coverage_service()
    doors: tuple[DoorContribution, ...] = ()
    codes: CodeCatalogue = {}
    capability_version = PLATFORM_CAPABILITY_VERSION
    if with_doors:
        from dfo_apis.graph.capability.codes import GRAPH_CODE_CATALOGUE
        from dfo_apis.graph.capability.health import build_health_door
        from dfo_apis.graph.capability.json_schema import build_json_schema_door
        from dfo_apis.graph.capability.version import GRAPH_CAPABILITY_VERSION
        from dfo_apis.graph.doors.members import build_members_door
        from dfo_apis.graph.doors.node import build_node_door
        from dfo_apis.graph.doors.resolve import build_resolve_door
        from dfo_apis.graph.doors.schema import build_schema_door
        from dfo_apis.graph.doors.schema_search import build_schema_search_door
        from dfo_apis.graph.doors.sources import build_sources_door
        from dfo_apis.graph.doors.variables import build_variables_door

        codes = GRAPH_CODE_CATALOGUE
        capability_version = GRAPH_CAPABILITY_VERSION
        # Distinct literal prefixes keep documentation and node routes disjoint. The members
        # route goes ahead of the node route, whose dcid convertor accepts slashes and would
        # take `<dcid>/members` as one dcid. The health and node doors read the code index as
        # they are built, so the doors are built under the release a request would bind.
        with bound_served_release(release):
            doors = (
                build_health_door(),
                build_json_schema_door(),
                build_resolve_door(),
                build_sources_door(),
                build_schema_door(),
                build_schema_search_door(),
                build_members_door(),
                build_variables_door(),
                build_node_door(),
            )

    router = flatten(doors)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # Read live settings only for a live reader. Injected graphs do not need any environment.
        # Fresh locals make repeated lifespan entries independent.
        live_reader: OriginGraphClient | None = None
        shared_profiles: SharedProfiles | None = None
        shared_resolver: SharedResolver | None = None
        shared_generation: GenerationProvider | None = None
        generation_registration: RegistrationHandle | None = None
        doc_cache_registration: RegistrationHandle | None = None
        node_entries_registration: RegistrationHandle | None = None
        schema_registration: RegistrationHandle | None = None
        usage_registration: RegistrationHandle | None = None
        dcp_executor: DcpReadExecutor | None = None
        check_executor: DcpReadExecutor | None = None
        usage_executor: ThreadPoolExecutor | None = None
        un_terms_executor: ThreadPoolExecutor | None = None
        un_terms: UnTerms | None = None
        origin_usage_executor: ThreadPoolExecutor | None = None
        node_view_executor: ThreadPoolExecutor | None = None
        node_view_reads: ThreadPoolExecutor | None = None
        node_views_registration: RegistrationHandle | None = None
        search_executor: DcpReadExecutor | None = None
        search_registration: RegistrationHandle | None = None
        stop_following_entities: Callable[[], None] | None = None
        profile_executor: ThreadPoolExecutor | None = None
        profile_reads: ThreadPoolExecutor | None = None
        card_reads: CardReadCaches | None = None
        graph_dcp_base_url: str | None = None

        async def _release_owned() -> None:
            """Drain queued and running DCP reads and schema check jobs off-loop, then wait for
            running card-read drivers, whose next read the shut DCP executor refuses. Release the
            shared profile
            cache, or cancel the injected surface's queued profile flights and facet reads and
            wait for running ones. Close registrations, release the resolver, then generation, then
            close the graph reader last. Release only resources this lifespan owns. Injected
            graph, resolver and availability objects remain caller-owned.
            """
            if un_terms is not None:
                # First, so a UN build stops before its next request while the other
                # executors drain.
                un_terms.stop.set()
            if dcp_executor is not None:
                await asyncio.to_thread(dcp_executor.shutdown, wait=True)
            if check_executor is not None:
                await asyncio.to_thread(check_executor.shutdown, wait=True)
            if usage_executor is not None:
                await asyncio.to_thread(usage_executor.shutdown, wait=True)
            if un_terms_executor is not None:
                await asyncio.to_thread(un_terms_executor.shutdown, wait=True, cancel_futures=True)
            if origin_usage_executor is not None:
                await asyncio.to_thread(
                    origin_usage_executor.shutdown, wait=True, cancel_futures=True
                )
            if node_view_executor is not None:
                await asyncio.to_thread(node_view_executor.shutdown, wait=True, cancel_futures=True)
            if node_view_reads is not None:
                await asyncio.to_thread(node_view_reads.shutdown, wait=True, cancel_futures=True)
            if search_executor is not None:
                await asyncio.to_thread(search_executor.shutdown, wait=True, cancel_futures=True)
            if card_reads is not None:
                await asyncio.to_thread(card_reads.close)
            if shared_profiles is not None:
                await asyncio.to_thread(release_shared_profiles, shared_profiles)
            if profile_executor is not None:
                await asyncio.to_thread(profile_executor.shutdown, wait=True, cancel_futures=True)
            if profile_reads is not None:
                await asyncio.to_thread(profile_reads.shutdown, wait=True, cancel_futures=True)
            if doc_cache_registration is not None:
                doc_cache_registration.close()
            if node_entries_registration is not None:
                node_entries_registration.close()
            if schema_registration is not None:
                schema_registration.close()
            if usage_registration is not None:
                usage_registration.close()
            if node_views_registration is not None:
                node_views_registration.close()
            if search_registration is not None:
                search_registration.close()
            if generation_registration is not None:
                generation_registration.close()
            if stop_following_entities is not None:
                stop_following_entities()
            if shared_resolver is not None:
                release_shared(shared_resolver)
            if shared_generation is not None:
                release_shared_generation(shared_generation)
            if live_reader is not None:
                live_reader.close()

        try:
            settings = GraphSettings.from_env() if graph is None else None
            if settings is not None:
                graph_dcp_base_url = settings.dcp_base_url

            resolved_generation: GenerationProvider = UNKNOWN_GENERATION
            # A live reader keys its caches on the generation, and a live resolver its
            # cache, so either acquires it. Only injected graph and resolver skip it.
            if graph is None or resolver is None:
                # The first generation read is synchronous, so acquire it off the event loop.
                # An injected graph has no DCP base URL to cross-check.
                shared_generation = await asyncio.to_thread(
                    functools.partial(
                        acquire_shared_generation,
                        catalogue=catalogue,
                        release=ServedRevisions(release),
                        expected_graph_base=graph_dcp_base_url,
                    )
                )
                resolved_generation = shared_generation

            if settings is not None:
                live_reader = build_graph_client(
                    base_url=settings.dcp_base_url,
                    token=settings.dcp_token,
                    generation=resolved_generation,
                    un_base_url=settings.un_base_url,
                    un_availability=SdmxClient(
                        base_url=settings.un_base_url, timeout=GRAPH_SDMX_TIMEOUT_SECONDS
                    ),
                    label_cache_size=LABEL_TYPE_CACHE_SIZE,
                    type_cache_size=LABEL_TYPE_CACHE_SIZE,
                    arcs_cache_size=ARCS_CACHE_SIZE,
                    obs_properties_cache_size=OBS_PROPERTIES_CACHE_SIZE,
                    obs_cache_size=OBS_CACHE_SIZE,
                )
                # The mixer serves SDMX under the same API root as its graph reads.
                shared_profiles = acquire_shared_profiles(
                    source=ProfileSource(
                        graph_base_url=settings.dcp_base_url,
                        sdmx_base_url=settings.dcp_base_url,
                        un_base_url=settings.un_base_url,
                        token=settings.dcp_token or None,
                    ),
                    generation=resolved_generation,
                )
            resolved_graph = live_reader if live_reader is not None else graph
            assert resolved_graph is not None

            effective_pool_size = (
                node_pool_size if node_pool_size is not None else GRAPH_NODE_POOL_SIZE
            )
            dcp_executor = DcpReadExecutor(
                max_workers=effective_pool_size, thread_name_prefix="graph-dcp"
            )
            check_executor = new_check_executor()

            resolved_resolver = resolver
            # Injected resolvers skip shared acquisition. The live resolver's graph
            # confirmation reads use this surface's bounded DCP executor.
            if resolver is None:
                assert shared_generation is not None
                # The resolver's entity pack has the served release's records, and follows
                # each swap that brings other records.
                with bound_served_release(release):
                    shared_resolver = acquire_shared()
                stop_following_entities = follow_swaps(shared_resolver, release)
                resolver_instance = EntityResolver(
                    graph=resolved_graph,
                    shared=shared_resolver,
                    graph_executor=dcp_executor,
                    generation=shared_generation,
                    codes=CodeIndexCodes(get_index),
                    code_index=get_index,
                )
                generation_registration = shared_generation.register(
                    "graph_api.entity_resolver",
                    stats=resolver_instance.stats,
                    clear=resolver_instance.clear,
                )
                resolved_resolver = resolver_instance

            provenance_docs = new_provenance_doc_cache(
                executor=dcp_executor, generation=resolved_generation
            )
            doc_cache_registration = resolved_generation.register(
                "graph_api.provenance_docs",
                stats=provenance_docs.stats,
                clear=provenance_docs.clear,
            )
            node_entries = NodeEntryCache(generation=resolved_generation)
            node_entries_registration = resolved_generation.register(
                "graph_api.node_entries", stats=node_entries.stats, clear=node_entries.clear
            )
            # A candidate catalogue has already populated these bounded caches by the time
            # generation receives the swap. Each cache key includes the bound build id.
            register_document = resolved_generation.register
            # A request still bound to the previous catalogue can finish after preparation.
            # Allow both sets of usage documents so that request cannot evict the new one.
            prepare_documents_before_swap = warm_before_ready and live_reader is not None
            usage_generations = 2 if prepare_documents_before_swap else 1
            if prepare_documents_before_swap and isinstance(resolved_generation, GraphGeneration):
                register_document = functools.partial(
                    resolved_generation.register, clear_on_catalogue_swap=False
                )
            schema = new_schema_cache(
                entries=2, executor=dcp_executor, generation=resolved_generation
            )
            schema_registration = register_document(
                "graph_api.schema", stats=schema.stats, clear=schema.clear
            )
            # A single-flight cache needs a pool no caller runs on.
            usage_executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="graph-dataset-usage"
            )
            dataset_usage = new_schema_cache(
                entries=usage_generations, executor=usage_executor, generation=resolved_generation
            )
            usage_registration = register_document(
                "graph_api.dataset_usage", stats=dataset_usage.stats, clear=dataset_usage.clear
            )
            un_reader = live_reader.un_graph() if live_reader is not None else un_graph
            if un_reader is not None:
                # Keyed by the UN deployment's generation, so a mixer generation change
                # leaves it in place.
                un_terms_executor = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="graph-un-terms"
                )
                un_terms = UnTerms(
                    reader=un_reader,
                    cache=new_schema_cache(
                        entries=1,
                        executor=un_terms_executor,
                        generation=un_generation if un_generation is not None else UnGeneration(),
                    ),
                )
            # A single-flight cache needs a pool no caller runs on.
            origin_usage_executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="graph-origin-usage"
            )
            origin_usage = new_schema_cache(
                entries=2 * usage_generations,
                executor=origin_usage_executor,
                generation=CatalogueGeneration(),
            )
            mixer_view = live_reader.mixer_graph() if live_reader is not None else view_graph
            un_view = live_reader.un_graph() if live_reader is not None else un_view_graph
            node_views: NodeViews | None = None
            if mixer_view is not None:
                # A single-flight cache needs a pool no caller runs on. One flight per worker, so
                # a miss past them is refused at once. Each flight's reads queue on a pool
                # sized for every flight's first round at once.
                node_view_executor = DcpReadExecutor(
                    max_workers=NODE_VIEW_FLIGHT_WORKERS, thread_name_prefix="graph-node-view"
                )
                node_view_reads = ThreadPoolExecutor(
                    max_workers=NODE_VIEW_FLIGHT_WORKERS * READS_AT_ONCE,
                    thread_name_prefix="graph-node-view-read",
                )
                base_views = new_node_view_cache(
                    executor=node_view_executor, generation=resolved_generation
                )
                base_misses = new_node_view_miss_cache(generation=resolved_generation)

                def clear_node_views() -> None:
                    base_views.clear()
                    base_misses.clear()

                node_views_registration = resolved_generation.register(
                    "graph_api.node_views", stats=base_views.stats, clear=clear_node_views
                )
                un_view_generation = un_generation if un_generation is not None else UnGeneration()
                node_views = NodeViews(
                    mixer=mixer_view,
                    base=base_views,
                    base_misses=base_misses,
                    reads=node_view_reads,
                    un_reader=un_view,
                    un=None
                    if un_view is None
                    else new_node_view_cache(
                        executor=node_view_executor, generation=un_view_generation
                    ),
                    un_misses=None
                    if un_view is None
                    else new_node_view_miss_cache(
                        generation=un_view_generation, ttl_s=UN_NODE_VIEW_MISS_TTL_SECONDS
                    ),
                )

            search_executor = new_search_executor()
            search_cache = SchemaSearchCache(generation=resolved_generation)
            search_registration = resolved_generation.register(
                "graph_api.schema_search", stats=search_cache.stats, clear=search_cache.clear
            )
            schema_search = SchemaSearchDeps(
                indicators=live_reader if live_reader is not None else indicators,
                executor=search_executor,
                cache=search_cache,
                un_generation=un_generation if un_generation is not None else UnGeneration(),
            )

            profile_cache: FacetProfileCache | None = None
            if shared_profiles is not None:
                profile_cache = shared_profiles.cache
            elif profile_graph is not None and availability is not None:
                # A single-flight cache needs a pool no caller runs on.
                profile_executor = ThreadPoolExecutor(
                    max_workers=PROFILE_WORKERS, thread_name_prefix="graph-profile"
                )
                profile_reads = ThreadPoolExecutor(
                    max_workers=FACET_READ_WORKERS, thread_name_prefix="graph-profile-facets"
                )
                profile_cache = FacetProfileCache(
                    graph=profile_graph,
                    availability=availability,
                    executor=profile_executor,
                    reads=profile_reads,
                    generation=resolved_generation,
                    flight_timeout_s=FLIGHT_TIMEOUT_S,
                    maxsize=PROFILE_CACHE_MAXSIZE,
                    max_bytes=MAX_BYTES,
                )
            if profile_cache is not None:
                card_reads = CardReadCaches(
                    graph=resolved_graph,
                    executor=dcp_executor,
                    drivers=_CARD_DRIVERS,
                    generation=resolved_generation,
                    maxsize=_CARD_FACTS_CACHE_SIZE,
                    chunk_size=_CARD_FACTS_CHUNK_SIZE,
                    chunk_timeout_s=GRAPH_NODE_TIMEOUT_SECONDS,
                    detached_timeout_s=_CARD_DETACHED_TIMEOUT_SECONDS,
                )
        except BaseException:
            await _release_owned()
            raise

        assert resolved_resolver is not None
        deps = GraphDeps(
            graph=resolved_graph,
            resolver=resolved_resolver,
            dcp_executor=dcp_executor,
            check_executor=check_executor,
            generation=resolved_generation,
            provenance_docs=provenance_docs,
            node_entries=node_entries,
            schema=schema,
            dataset_usage=dataset_usage,
            un_terms=un_terms,
            origin_usage=origin_usage,
            node_views=node_views,
            schema_search=schema_search,
            coverage=resolved_coverage,
            profile_cache=profile_cache,
            card_reads=card_reads,
        )
        GRAPH_DEPS_SLOT.set(_app, deps)
        policy = None if shared_resolver is None else shared_resolver.policy
        if policy is not None:
            NODE_MEMBERSHIP_SLOT.set(_app, policy)
        if deps_cell is not None:
            admission = Admission(
                deps.graph, graph_executor=dcp_executor, generation=deps.generation
            )
            setattr(_app.state, NODE_ADMISSION_STATE, (deps, admission))
            deps_cell.set(
                GraphRuntime(
                    deps,
                    policy,
                    admission,
                    request_scope,
                    live_reader.observation_facets_batch
                    if live_reader is not None
                    else read_observations,
                )
            )
        warming: asyncio.Task[None] | None = None
        stop_preparing = contextlib.ExitStack()
        try:
            warm_in_background = not warm_before_ready
            if live_reader is not None and warm_before_ready:
                from dfo_apis.graph.release_documents import (
                    MissingPair,
                    MixerMismatch,
                    PairMismatch,
                    install,
                    load,
                    release_pointer_moved,
                    stage,
                )
                from dfo_data_tools.indexes.binding.release import release_uri

                if not release_uri():
                    raise RuntimeError("GRAPH_RELEASE_URI is required to load Graph documents")

                @contextmanager
                def allow_cold(
                    *, startup: bool = False, catalogue_swap: bool = False
                ) -> Generator[None]:
                    # Only optional warm work belongs inside this boundary. Core
                    # resources, settings and the swap guards must still succeed.
                    try:
                        yield
                    except Exception as exc:
                        recover = (
                            warm_deadline is not None
                            or (isinstance(exc, MixerMismatch) and cold_on_mixer_mismatch)
                            or (isinstance(exc, (MissingPair, PairMismatch)) and cold_on_missing)
                            or (
                                isinstance(exc, MissingPair)
                                and cold_on_mixer_mismatch
                                and catalogue_swap
                                and release_pointer_moved()
                            )
                        )
                        if not recover:
                            raise
                        action = "starting cold" if startup else "swapping cold"
                        logger.warning("Graph cache warmup failed, %s", action, exc_info=True)

                def stage_documents(manifest: Manifest) -> Callable[[Release], None]:
                    snapshot = catalogue.snapshot()
                    bundle = None
                    with allow_cold():
                        if cold_on_mixer_mismatch and isinstance(catalogue, CatalogueService):
                            snapshot = catalogue.snapshot_current()
                        with bound_catalogue(snapshot):
                            bundle = stage(deps, manifest)

                    def commit(candidate: Release) -> None:
                        if (
                            isinstance(catalogue, CatalogueService)
                            and catalogue.loaded_build_id() != snapshot.build_id
                        ):
                            raise RuntimeError("Graph catalogue changed during release preparation")
                        if bundle is None:
                            return
                        with bound_catalogue(snapshot), bound_release(candidate), allow_cold():
                            _run_to_end(install(deps, bundle))

                    return commit

                def prepare_catalogue(candidate: Catalogue) -> None:
                    with (
                        bound_catalogue(candidate),
                        bound_served_release(release),
                        allow_cold(catalogue_swap=True),
                    ):
                        _run_to_end(load(deps, startup=False))

                if isinstance(release, ReleaseService):
                    if isinstance(catalogue, CatalogueService):
                        stop_preparing.callback(
                            release.register_swap_guard(catalogue.hold_for_release_swap)
                        )
                    stop_preparing.callback(release.stage_swap(stage_documents))
                if isinstance(catalogue, CatalogueService):
                    stop_preparing.callback(catalogue.before_serve(prepare_catalogue))
                with bound_catalogue(catalogue.snapshot()), bound_served_release(release):
                    warm_in_background = True
                    with allow_cold(startup=True):
                        budget = (
                            None
                            if warm_deadline is None
                            else min(
                                _DOCUMENT_STARTUP_SECONDS,
                                max(0.0, warm_deadline - time.monotonic()),
                            )
                        )
                        async with asyncio.timeout(budget):
                            await load(deps)
                        warm_in_background = False
            if live_reader is not None and warm_in_background:
                # Run beside serving, so the Datasets surface answers without waiting for the
                # schema. A schema request joins the running build's flight, or answers a
                # retryable 503 `schema_building` past its deadline. Cloud Run throttles the
                # CPU of an instance with no request in flight. The first
                # `GET /internal/refresh` stays open for this task, so the build has CPU. On a
                # service with no probe and no traffic the build can run past its deadline,
                # and the first request then builds again.
                # The task binds the release itself: it would keep one bound around it, in the
                # context it copies, until the app stops.
                async def warm() -> None:
                    with bound_catalogue(catalogue.snapshot()), bound_served_release(release):
                        await _warm(deps, timeout_s=SCHEMA_FLIGHT_TIMEOUT_SECONDS)

                warming = asyncio.create_task(warm(), name="graph-schema-warm")
                STARTUP_BUILD_SLOT.set(_app, warming)
            yield
        finally:
            stop_preparing.close()
            NODE_MEMBERSHIP_SLOT.clear(_app)
            GRAPH_DEPS_SLOT.clear(_app)
            STARTUP_BUILD_SLOT.clear(_app)
            if deps_cell is not None:
                deps_cell.clear()
            if hasattr(_app.state, NODE_ADMISSION_STATE):
                delattr(_app.state, NODE_ADMISSION_STATE)
            if warming is not None:
                warming.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await warming
            await _release_owned()

    @contextmanager
    def request_scope() -> Generator[None]:
        with bound_catalogue(catalogue.snapshot()), bound_served_release(release):
            yield

    return Surface(
        name="graph",
        description="Resolve names to graph nodes and read nodes, members, sources and documentation.",
        prefix="/api/graph",
        router=router,
        capability_version=capability_version,
        codes=codes,
        classify=classify_by_door(doors, _classify_runtime_exception),
        exception_types=(
            GraphDepsNotSet,
            DcpExecutorSaturated,
            DcpExecutorShutDown,
            *(exc_type for door in doors for exc_type in door.exception_types),
        ),
        exception_exemplars=(
            GraphDepsNotSet(),
            DcpExecutorSaturated(),
            DcpExecutorShutDown(),
            *(exemplar for door in doors for exemplar in door.exception_exemplars),
        ),
        lifespan=lifespan,
        registry_endpoints={
            key: endpoint for door in doors for key, endpoint in door.registry_endpoints.items()
        },
        request_scope=request_scope,
        public_paths=frozenset(path for door in doors for path in door.public_paths),
    )
