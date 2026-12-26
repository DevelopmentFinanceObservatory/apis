"""Build Search's `Surface` or a standalone FastAPI app. The lifespan publishes `SearchDeps`.
Requests before startup receive `service_unavailable` (503).

Resolve supports opt-in SSE. Other requests receive buffered JSON. Options requests resolve
identity and role checks before cache lookup.

The surface returns RFC 9457 refusals. Infrastructure details stay server-side. Code-less
routing failures use generic details to prevent ID probing. Query length is checked before LLM
or graph calls, and unsupported doors return 501.

Resolve has one budget per request (`request_budget`): a soft deadline `request_timeout_s` from
its start, where the fan-out answers with what it has, and a hard cap `finalise_grace_s` later
(at least `resubmit_full_read_timeout_s` for a dataset_resubmit, whose member walk may run past
the soft deadline). The hard cap ends buffered JSON with a 504 and SSE with a terminal `error`,
and bounds every graph and SDMX read the request makes. SSE ends with a partial `done` after a
soft timeout or a terminal `error` for pipeline failures.
Options shares one deadline across two worker-thread hops. Cancellation
detaches a running thread, which keeps its executor slot until it finishes.
Upstream timeouts bound stalled calls.
"""

from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import functools
import logging
import os
import threading
import time
from collections.abc import AsyncGenerator, Callable, Coroutine, Generator, Mapping
from concurrent.futures import Future
from contextlib import (
    AbstractContextManager,
    AsyncExitStack,
    ExitStack,
    asynccontextmanager,
    contextmanager,
)
from typing import Any

from fastapi import APIRouter, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.routing import APIRoute

import dfo_apis.search.runtime.clients.llm as _llm_mod
import dfo_data_tools.platform.generation.config as generation_config
from dfo_apis.search.families.dataset_content import withdrawn_names
from dfo_apis.search.families.values.walked_members import prepare_index_views
from dfo_apis.search.models.capability_schema import schema_payload
from dfo_apis.search.models.request import (
    RawTextInput,
    ResolveOptions,
    ResolveRequest,
)
from dfo_apis.search.models.stated_scope import (
    StatedScopeRequest,
    StatedScopeResponse,
)
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.graph_client import LiveGraphClient
from dfo_apis.search.retrieval.clients.materialise_bridge import build_materialise_sdmx_client
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient, LiveSdmxClient
from dfo_apis.search.retrieval.clients.sdmx_cache import CachingSdmxClient
from dfo_apis.search.retrieval.units.conversion_catalogue import (
    ConversionCatalogue,
    ConversionCatalogueService,
    bound_conversion_catalogue,
    load_conversion_catalogue,
)
from dfo_apis.search.runtime.clients.llm import LLM
from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM, build_memo
from dfo_apis.search.runtime.clients.spend import unmetered
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.degraded_reads import note_degraded_read
from dfo_apis.search.runtime.durable_memo import Memo
from dfo_apis.search.runtime.errors import (
    EngineInfraError,
    EngineInputError,
    GraphInfraError,
    LLMInfraError,
    classify_refusal,
)
from dfo_apis.search.runtime.response_cache import ResponseCache, reduced_cache_layers
from dfo_apis.stores.specs.issued import admitting
from dfo_apis.stores.specs.v2 import FamilyUnplaced
from dfo_apis.v2.problems import problem_response
from dfo_data_tools.datacommons.graph.read_policy import interactive_graph_reads
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.binding.release import (
    ServedRevisions,
    bound_release,
    bound_served_release,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index, per_index_read
from dfo_data_tools.indexes.entity_resolution.admission import (
    Admission,
)
from dfo_data_tools.indexes.entity_resolution.resolver import (
    EntityResolver,
)
from dfo_data_tools.indexes.entity_resolution.shared import (
    SharedResolver,
    acquire_shared,
    follow_swaps,
    release_shared,
)
from dfo_data_tools.indexes.origin_catalogue.serving.service import (
    CatalogueService,
    get_catalogue_service,
    release_catalogue_service,
)
from dfo_data_tools.indexes.series_coverage.shared import get_coverage_service
from dfo_data_tools.indexes.skills_index.config import SKILLS_INDEX_FIRST_BUILD_WAIT_SECONDS
from dfo_data_tools.indexes.skills_index.shared import (
    SharedSkillsIndex,
    acquire_shared_index,
    release_shared_index,
)
from dfo_data_tools.materialise.facets.candidates import (
    VariableBreadthReader,
    bound_variable_breadth,
)
from dfo_data_tools.materialise.facets.shared_profiles import (
    ProfileSource,
    acquire_shared_profiles,
    release_shared_profiles,
)
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache, RateTableInvalidError
from dfo_data_tools.materialise.reads import place_scope
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.vocabulary.errors import UpstreamVersionChangedError
from dfo_data_tools.platform.generation.protocol import GenerationProvider
from dfo_data_tools.platform.generation.provider import GraphGeneration
from dfo_data_tools.platform.generation.shared import acquire_shared as acquire_shared_generation
from dfo_data_tools.platform.generation.shared import release_shared as release_shared_generation
from dfo_data_tools.platform.memo import memo_enabled
from dfo_data_tools.platform.runtime.config import parse_cors_origins
from dfo_data_tools.platform.runtime.request_deadline import request_deadline
from dfo_data_tools.platform.telemetry.cloud_logging import log_event
from dfo_data_tools.platform.web.app import Surface
from dfo_data_tools.platform.web.app import create_app as platform_create_app
from dfo_data_tools.platform.web.doors import path_registry_endpoints
from dfo_data_tools.platform.web.static_response import FrozenJSON, freeze_public_json
from dfo_data_tools.platform.wire.problem import ProblemSpec
from dfo_data_tools.release.serving.service import (
    Release,
    ReleaseService,
    get_release_service,
    release_release_service,
)
from search.catalogue.service import search_catalogue_service
from search.engine.capabilities import build_capabilities
from search.engine.codes import SEARCH_CODE_CATALOGUE
from search.engine.core import (
    resolve_async,
)
from search.engine.definition_rows import (
    DefinitionWriter,
    definition_rows_enabled,
)
from search.engine.deps import (
    SEARCH_DEPS_SLOT,
    SearchDeps,
    SearchDepsCell,
    SearchDocuments,
    pipeline_deps,
    refresh_generation,
    search_deps,
)
from search.engine.entry import entity_guard
from search.engine.options.options_response_cache import (
    OptionsResponseCache,
)
from search.engine.options.population_memo import OptionsPopulationMemo
from search.engine.region.place_options import PlaceOptionsPool
from search.engine.resolve_trace import drain_resolve_traces
from search.engine.response_cache_memo import PartMemo
from search.engine.sources.mint import warm_target_rows
from search.engine.stated_scopes import read_scopes
from search.engine.withheld_figures import WithdrawnReader

logger = logging.getLogger(__name__)


class _SearchCapacity(Exception):
    """The shared class admission refused another concurrent Search resolve."""


def classify_search_exception(exc: BaseException) -> ProblemSpec | None:
    """Return a Search `ProblemSpec`, naming the line it logs, or defer to platform
    classification. It logs nothing: the platform logs the line on the JSON route and
    `_logged_classification` on the stream. Platform classification handles routing 404/405
    errors.
    """
    if isinstance(exc, _SearchCapacity):
        return ProblemSpec(
            status=503,
            code="service_unavailable",
            retryable=True,
            detail="Search is at capacity. Retry shortly.",
            headers={"Retry-After": "1"},
        )
    return classify_refusal(exc)


def search_documents() -> SearchDocuments:
    """Freeze the public schema, and the capability document of the index `get_index()` returns. Build
    errors propagate."""

    @per_index_read
    def capabilities(index: CodeIndex) -> FrozenJSON:
        return freeze_public_json(build_capabilities(index).model_dump(mode="json"), max_age=300)

    capabilities(get_index())
    return SearchDocuments(
        schema=freeze_public_json(schema_payload(), max_age=300), capabilities=capabilities
    )


STATED_SCOPE_FIRST_PARTY_PATH = "/api/search/stated-scope-read"


def _stated_scope_route_class(admits: Callable[[Request], bool]) -> type[APIRoute]:
    """A route class that answers a caller `admits` refuses with the `/v2` `forbidden`
    problem, before FastAPI reads the body."""

    class _FirstPartyRoute(APIRoute):
        def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
            handler = super().get_route_handler()

            async def check_then_handle(request: Request) -> Response:
                if not admits(request):
                    return problem_response(
                        "forbidden", detail="This caller may not use this operation."
                    )
                return await handler(request)

            return check_then_handle

    return _FirstPartyRoute


def read_stated_scopes_first_party(
    body: StatedScopeRequest,
) -> JSONResponse:
    """`read_stated_scopes` for a first-party caller, with the same readings
    answered `no-store`. The route admits only the callers `search_surface`'s `stated_scope_admits` accepts."""
    return JSONResponse(
        read_scopes(body).model_dump(mode="json"),
        headers={"Cache-Control": "no-store"},
    )


def _logged(message: str, release: Callable[..., object], *args: object) -> None:
    release(*args)
    logger.info(message)


def _register(
    registrations: ExitStack,
    generation: GenerationProvider,
    name: str,
    *,
    stats: Callable[[], Mapping[str, int]],
    clear: Callable[[], None],
    after_release_serve: bool = False,
) -> None:
    """Register a cache with `generation`. `after_release_serve` marks a clear that starts a
    reload binding the served release, which a provider following the release runs once the
    new release serves (`GraphGeneration.register`)."""
    handle = (
        generation.register(name, stats=stats, clear=clear, after_release_serve=True)
        if after_release_serve and isinstance(generation, GraphGeneration)
        else generation.register(name, stats=stats, clear=clear)
    )
    registrations.callback(handle.close)


def _build_response_cache(
    registrations: ExitStack, generation: GenerationProvider, *, reduced_layers: bool
) -> ResponseCache:
    cache = ResponseCache(reduced_layers=reduced_layers)
    logger.info(
        "ResponseCache built (enabled=%s max_bytes=%d max_entry_bytes=%d "
        "known_max_age_s=%.0f unknown_max_age_s=%.0f)",
        settings().response_cache_enabled,
        settings().response_cache_max_bytes,
        settings().response_cache_max_entry_bytes,
        generation_config.GRAPH_CACHE_MAX_AGE_SECONDS,
        generation_config.GRAPH_CACHE_UNKNOWN_GENERATION_MAX_AGE_SECONDS,
    )
    # Refresh invokes clear from a worker thread. Schedule clear on this loop because the cache
    # lock is loop-bound.
    loop = asyncio.get_running_loop()

    def _stats() -> Mapping[str, int]:
        return dataclasses.asdict(cache.stats())

    def _clear() -> None:
        loop.call_soon_threadsafe(cache.clear_sync)

    _register(registrations, generation, "search.response_cache", stats=_stats, clear=_clear)
    return cache


def _build_part_memo(registrations: ExitStack, generation: GenerationProvider) -> PartMemo:
    memo = PartMemo()
    logger.info(
        "PartMemo built (enabled=%s max_bytes=%d max_entry_bytes=%d)",
        settings().response_cache_enabled,
        settings().response_cache_memo_max_bytes,
        settings().response_cache_memo_max_entry_bytes,
    )
    # Refresh calls stats and clear from its thread. `stats` takes the memo's lock. Clear
    # runs on this loop.
    loop = asyncio.get_running_loop()

    def _clear() -> None:
        loop.call_soon_threadsafe(memo.clear)

    _register(
        registrations, generation, "search.response_cache_memo", stats=memo.stats, clear=_clear
    )
    return memo


async def _build_resolver() -> SharedResolver:
    """Keep the loop free for startup I/O and release a late result on cancellation."""
    task = asyncio.create_task(asyncio.to_thread(acquire_shared))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:

        def discard(done: asyncio.Task[SharedResolver]) -> None:
            if not done.cancelled() and done.exception() is None:
                release_shared(done.result())

        task.add_done_callback(discard)
        raise


def _definition_rows(owned: AsyncExitStack) -> DefinitionWriter | None:
    """The writer of answers' definition rows while `DFO_V2_DEFINITION_ROWS` is on, closed with
    `owned`. Independent of the answer memo: the memo is a saving, and `/v2` route 8 reads
    the rows."""
    if not definition_rows_enabled():
        return None
    from dfo_apis.stores.database.definition_rows import DefinitionRows
    from dfo_apis.stores.specs.identity import canonical_row

    writer = DefinitionRows(canonical=canonical_row)
    owned.push_async_callback(writer.aclose)
    return writer


def _withdrawn_datasets(owned: AsyncExitStack) -> WithdrawnReader | None:
    """The reader of the withdrawn datasets, closed with `owned`, its first read started. None
    where the process has no Datasets store (`stores.database.provider.shared_pool`), which
    then serves no stored version."""
    if not os.environ.get("DATASET_STORE_RUNTIME_DB_USER"):
        logger.warning(
            "withdrawn_datasets_unchecked: DATASET_STORE_RUNTIME_DB_USER is unset, so answers "
            "show the figures of withdrawn datasets"
        )
        return None
    from dfo_apis.stores.database.withdrawn_datasets import WithdrawnDatasets

    reader = WithdrawnDatasets(named=withdrawn_names)
    owned.push_async_callback(reader.aclose)
    reader.prime()
    return reader


async def _open_search_deps(
    owned: AsyncExitStack,
    registrations: ExitStack,
    *,
    documents: SearchDocuments,
    graph: EngineGraphClient | None,
    resolver: EntityResolver | None,
    admission: Admission | None,
    llm: SupportsLLM | None,
    sdmx: EngineSdmxClient | None,
    materialise_graph: GraphReader | None,
    materialise_sdmx: MaterialiseSdmxClient | None,
    rate_cache: RateTableCache | None,
    skills_index: SharedSkillsIndex | None,
    response_cache: ResponseCache | None,
    part_memo: PartMemo | None,
    options_response_cache: OptionsResponseCache | None,
    population_memo: OptionsPopulationMemo | None,
    place_options_pool: PlaceOptionsPool | None,
    generation: GenerationProvider | None,
    catalogue: CatalogueService,
    release: ReleaseService,
    conversion_catalogue: ConversionCatalogueService | None,
    warm_before_ready: bool = False,
) -> SearchDeps:
    """Build missing dependencies and return the bundle. The `owned` stack closes clients in
    reverse registration order. Exit generation registrations first so refresh callbacks cannot
    reach closed caches. Injected instances are neither registered nor released.
    """
    # Read once, first, so the part memo and layer 2 follow one value and a bad one stops startup.
    reduced_layers = reduced_cache_layers()

    # The Gemini key check runs beside the rest of startup and is awaited before the app
    # serves. A startup step that fails first cancels it. The done callback reads its outcome
    # so that a failed check left unawaited logs nothing.
    key_check: asyncio.Task[None] | None = None
    if llm is None:
        key_check = asyncio.create_task(_llm_mod.warm())
        key_check.add_done_callback(lambda task: task.cancelled() or task.exception())
        owned.callback(key_check.cancel)

    # Acquire the provider before its caches. The source read can block.
    if generation is None:
        generation = await asyncio.to_thread(
            functools.partial(
                acquire_shared_generation,
                catalogue=catalogue,
                release=ServedRevisions(release),
                expected_graph_base=settings().graph_base,
            )
        )
        owned.callback(
            _logged, "graph generation provider released", release_shared_generation, generation
        )
        logger.info("graph generation provider acquired (service base: %s)", settings().graph_base)

    # The code index's views are built on first read, so build them before serving, from the
    # index a request would read. `to_thread` includes the binding into the worker thread.
    # Each release the service swaps in builds the rows its sources mint from before it
    # serves (`_warm_sources`).
    with bound_served_release(release) as served:
        await asyncio.to_thread(prepare_index_views)
        await asyncio.to_thread(_warm_sources, served)
    owned.callback(release.before_serve(_warm_sources))

    # The parser entity guard's country and region names, read once; startup fails when they cannot be.
    await asyncio.to_thread(entity_guard.place_names)
    shared_resolvekit: SharedResolver | None = None
    if resolver is None:
        # The resolver's entity pack has the served release's records, and follows each swap
        # that brings other records.
        with bound_served_release(release):
            shared_resolvekit = await _build_resolver() if warm_before_ready else acquire_shared()
        owned.callback(_logged, "EntityResolver released", release_shared, shared_resolvekit)
        owned.callback(follow_swaps(shared_resolvekit, release))

    if materialise_sdmx is None:
        caching_materialise_sdmx = build_materialise_sdmx_client(generation=generation)
        owned.callback(_logged, "materialise SdmxClient closed", caching_materialise_sdmx.close)
        logger.info("materialise SdmxClient started (graph: %s)", settings().graph_base)
        _register(
            registrations,
            generation,
            "search.materialise_sdmx",
            stats=caching_materialise_sdmx.stats,
            clear=caching_materialise_sdmx.clear,
        )
        materialise_sdmx = caching_materialise_sdmx

    if sdmx is None:
        # Share one process-wide SDMX cache across resolve, options, and resubmit.
        caching_sdmx = CachingSdmxClient(LiveSdmxClient(), generation=generation)
        owned.callback(_logged, "LiveSdmxClient closed", caching_sdmx.close)
        logger.info("LiveSdmxClient started (graph: %s)", settings().graph_base)
        _register(
            registrations,
            generation,
            "search.sdmx",
            stats=caching_sdmx.stats,
            clear=caching_sdmx.clear,
        )
        sdmx = caching_sdmx

    live_graph: LiveGraphClient | None = None
    if graph is None:
        live_graph = LiveGraphClient.from_search_settings(settings(), generation=generation)
        owned.callback(_logged, "LiveGraphClient closed", live_graph.close)
        # Naming the graph target at boot makes a wrong graph_base visible
        # before it surfaces as opaque 503s mid-request.
        logger.info("LiveGraphClient started (graph: %s)", settings().graph_base)
        _register(
            registrations,
            generation,
            "search.graph_client",
            stats=live_graph.stats,
            clear=live_graph.clear,
        )
        graph = live_graph

    if rate_cache is None:
        rate_cache = RateTableCache()
        logger.info("RateTableCache built")

    # Runs beside the rest of startup; waited for, within a bound, before the app serves.
    conversion_loading = _start_conversion_catalogue_load(
        owned,
        registrations,
        conversion_catalogue,
        generation=generation,
        catalogue=catalogue,
        release=release,
        graph=graph,
        reader=materialise_graph if materialise_graph is not None else live_graph,
        sdmx=materialise_sdmx,
        rate_cache=rate_cache,
    )

    # The default place scope's memo is process-wide and keys on the generation stamp, so a
    # clear only frees its entries.
    _register(
        registrations,
        generation,
        "search.default_place_scope",
        stats=place_scope.memo_stats,
        clear=place_scope.clear_memo,
    )
    if os.environ.get("DATASET_STORE_RUNTIME_DB_USER"):
        from dfo_apis.stores.database.capped_place_lists import open_capped_place_lists

        owned.enter_context(open_capped_place_lists())

    if response_cache is None:
        response_cache = _build_response_cache(
            registrations, generation, reduced_layers=reduced_layers
        )
        if memo_enabled():
            from dfo_apis.stores.database.answer_memo import AnswerMemo
            from search.engine.memo_keys import engine_digest

            await asyncio.to_thread(engine_digest)
            store = AnswerMemo()
            owned.push_async_callback(store.aclose)
            response_cache.durable = Memo(store)
    else:
        response_cache.reduced_layers = reduced_layers

    definition_rows = _definition_rows(owned)
    withdrawn_datasets = _withdrawn_datasets(owned)

    if part_memo is None and not reduced_layers:
        part_memo = _build_part_memo(registrations, generation)

    if options_response_cache is None:
        options_response_cache = OptionsResponseCache(generation=generation)
        logger.info(
            "OptionsResponseCache built (enabled=%s max_entries=%d "
            "known_max_age_s=%.0f unknown_max_age_s=%.0f)",
            settings().options_response_cache_enabled,
            settings().options_response_cache_max_entries,
            generation_config.GRAPH_CACHE_MAX_AGE_SECONDS,
            generation_config.GRAPH_CACHE_UNKNOWN_GENERATION_MAX_AGE_SECONDS,
        )
        _register(
            registrations,
            generation,
            "search.options_response_cache",
            stats=options_response_cache.stats,
            clear=options_response_cache.clear,
        )

    if population_memo is None:
        population_memo = OptionsPopulationMemo(generation=generation)
        logger.info(
            "OptionsPopulationMemo built (enabled=%s max_entries=%d "
            "known_max_age_s=%.0f unknown_max_age_s=%.0f)",
            settings().options_population_cache_enabled,
            settings().options_population_cache_max_entries,
            generation_config.GRAPH_CACHE_MAX_AGE_SECONDS,
            generation_config.GRAPH_CACHE_UNKNOWN_GENERATION_MAX_AGE_SECONDS,
        )
        _register(
            registrations,
            generation,
            "search.options_population_memo",
            stats=population_memo.stats,
            clear=population_memo.clear,
        )

    if place_options_pool is None:
        place_options_pool = PlaceOptionsPool.build(
            max_workers=settings().place_options_workers,
            options_cache=options_response_cache,
        )
        # Running jobs can outlive `shutdown()`. Release the pool before their clients.
        owned.callback(_logged, "PlaceOptionsPool shut down", place_options_pool.shutdown)
        logger.info("PlaceOptionsPool built (max_workers=%d)", settings().place_options_workers)

    # A missing or unreadable catalogue leaves the service empty, so startup never waits on it.
    search_catalogue = await asyncio.to_thread(search_catalogue_service)
    if search_catalogue is not None:
        owned.callback(_logged, "SearchCatalogueService closed", search_catalogue.close)

    if resolver is None:
        assert shared_resolvekit is not None
        resolver = EntityResolver(
            graph=graph, shared=shared_resolvekit, generation=generation, code_index=get_index
        )
        logger.info("EntityResolver started")
        _register(
            registrations,
            generation,
            "search.entity_resolver",
            stats=resolver.stats,
            clear=resolver.clear,
        )

    if admission is None:
        admission = Admission(graph=graph, generation=generation)
        logger.info("Admission started")
        _register(
            registrations,
            generation,
            "search.admission",
            stats=admission.stats,
            clear=admission.clear,
        )

    if skills_index is None:
        # EngineGraphClient satisfies SkillsGraph structurally, but the two
        # Protocols name separately defined SubjectsPage classes.
        skills_index = await acquire_shared_index(
            graph=graph,  # ty: ignore[invalid-argument-type]
            catalogue=catalogue.snapshot,
            release=release,
            # The first build runs beside serving, so the Datasets and Graph surfaces answer
            # without waiting for it. A resolve that asks for skills waits for it (`resolve`).
            wait_for_first_build=False,
        )
        # Stop the index refresh task before closing the graph it reads.
        owned.push_async_callback(_release_skills_index, skills_index)
        logger.info("SharedSkillsIndex started")

    variable_breadth: VariableBreadthReader | None = None
    if live_graph is not None and materialise_graph is None:
        # An answer naming one place breaks a facet tie on each facet's places across the
        # whole variable, read from these profiles as a Datasets mint reads them.
        # The process's shared profile cache, shared with Graph and Datasets when they name
        # the same roots, reads Search's graph root for both graph and SDMX availability, as
        # `materialise_sdmx` does.
        api_root = f"{settings().graph_base.rstrip('/')}/core/api"
        profiles = acquire_shared_profiles(
            source=ProfileSource(
                graph_base_url=api_root,
                sdmx_base_url=api_root,
                un_base_url=settings().un_graph_base_url,
                token=settings().graph_token or None,
            ),
            generation=generation,
        )
        owned.push_async_callback(
            asyncio.to_thread,
            _logged,
            "facet profile cache released",
            release_shared_profiles,
            profiles,
        )
        variable_breadth = profiles.breadth(get_coverage_service().snapshot)

    if llm is None:
        assert key_check is not None
        # A missing key, or one Gemini rejects, fails startup, so Cloud Run keeps serving the
        # previous revision. Any other failure of the check logs a WARNING and the app serves,
        # its searches answering 503 until Gemini answers (`llm.warm`).
        try:
            await key_check
        except LLMInfraError:
            logger.critical("LLM warm-up failed; check GEMINI_API_KEY", exc_info=True)
            raise
        # A zero memo limit disables the memo.
        llm = LLM(memo=build_memo())
        logger.info(
            "LLM memo built (max_bytes=%d max_entry_bytes=%d ttl_s=%.0f)",
            settings().llm_memo_max_bytes,
            settings().llm_memo_max_entry_bytes,
            settings().llm_memo_ttl_s,
        )

    if conversion_loading is not None:
        await _wait_for_conversion_catalogue(conversion_loading)

    return search_deps(
        graph=graph,
        resolver=resolver,
        llm=llm,
        sdmx=sdmx,
        documents=documents,
        live_graph=live_graph,
        generation=generation,
        admission=admission,
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        rate_cache=rate_cache,
        skills_index=skills_index,
        response_cache=response_cache,
        part_memo=part_memo,
        options_response_cache=options_response_cache,
        population_memo=population_memo,
        place_options_pool=place_options_pool,
        search_catalogue=search_catalogue,
        variable_breadth=variable_breadth,
        definition_rows=definition_rows,
        withdrawn_datasets=withdrawn_datasets,
    )


def _note_breadth_fallback() -> None:
    """Note a tie the whole-variable breadth would have decided, left to the unit's name
    because the breadth was not read, so the resolution's region is marked degraded and its
    answer is not cached (`dfo_data_tools.materialise.facets.candidates.bound_variable_breadth`'s `on_fallback`)."""
    note_degraded_read("whole-variable breadth")


_CONVERSION_CATALOGUE_LOAD_S = 120.0
"""The bound on one conversion catalogue load's graph and SDMX reads."""

_CONVERSION_CATALOGUE_STARTUP_WAIT_S = 15.0
"""How long startup waits for the first conversion catalogue load to end: about eight times
a cold load's 1.9 s, so a slow upstream delays boot by 15 s at most. When the load fails or
outlasts the wait, the app serves, its currency answers warn `unit_conversion_unavailable`,
and the load goes on, retried, in the background."""


def _start_conversion_catalogue_load(
    owned: AsyncExitStack,
    registrations: ExitStack,
    service: ConversionCatalogueService | None,
    *,
    generation: GenerationProvider,
    catalogue: CatalogueService,
    release: ReleaseService,
    graph: EngineGraphClient,
    reader: GraphReader | None,
    sdmx: MaterialiseSdmxClient,
    rate_cache: RateTableCache,
) -> ConversionCatalogueService | None:
    """Start loading the conversion catalogue on the service's thread, register a reload on
    graph generation changes, and stop the thread when `owned` closes. Return the service,
    or None when there is no service to load, or no graph reader to load it with, which
    logs an ERROR: answers then state no unit_conversion."""
    if service is None:
        return None
    if reader is None:
        logger.error("no materialise graph reader; answers state no unit_conversion")
        return None

    def load() -> ConversionCatalogue:
        with bound_catalogue(catalogue.snapshot()), bound_served_release(release):
            return load_conversion_catalogue(
                graph=graph,
                reader=reader,
                sdmx=sdmx,
                cache=rate_cache,
                deadline=time.monotonic() + _CONVERSION_CATALOGUE_LOAD_S,
            )

    owned.callback(_logged, "conversion catalogue loading stopped", service.close)
    _register(
        registrations,
        generation,
        "search.conversion_catalogue",
        stats=service.stats,
        clear=service.reload_in_background,
        after_release_serve=True,
    )
    service.start(load)
    return service


async def _wait_for_conversion_catalogue(service: ConversionCatalogueService) -> None:
    """Wait at most `_CONVERSION_CATALOGUE_STARTUP_WAIT_S` for the first catalogue load to
    end, and log a WARNING when the app starts serving without a catalogue."""
    if not await asyncio.to_thread(service.wait_first_load, _CONVERSION_CATALOGUE_STARTUP_WAIT_S):
        logger.warning(
            "conversion catalogue not loaded at startup (bound %.0f s); serving without it "
            "while it loads in the background",
            _CONVERSION_CATALOGUE_STARTUP_WAIT_S,
        )


@contextmanager
def _request_scope(
    catalogue: CatalogueService,
    release: ReleaseService,
    conversion_catalogue: ConversionCatalogueService | None,
    variable_breadth: VariableBreadthReader | None,
) -> Generator[None]:
    """Bind the origin catalogue's and the conversion catalogue's loaded snapshots, the
    served graph release, and the process's whole-variable breadth reader, for one request,
    and run it `UNMETERED`, since a v1 request reserves no model spend."""
    conversion = conversion_catalogue.snapshot() if conversion_catalogue is not None else None
    with (
        unmetered(),
        bound_catalogue(catalogue.snapshot()),
        bound_served_release(release),
        bound_conversion_catalogue(conversion),
        interactive_graph_reads(),
        # Search stores no election, so a tie an unread breadth would have decided falls
        # back to the unit's name and marks the answer degraded.
        bound_variable_breadth(
            variable_breadth, refuse_unread=False, on_fallback=_note_breadth_fallback
        ),
    ):
        yield


async def _release_skills_index(skills_index: SharedSkillsIndex) -> None:
    await release_shared_index(skills_index)
    logger.info("SharedSkillsIndex released")


def _warm_sources(release: Release) -> None:
    """Build the rows `release`'s sources mint from (`sources.mint.warm_target_rows`) before
    the release serves, so its first request mints from memory. A failure is logged and the
    release still serves: each mint then builds the rows it reads."""
    try:
        with bound_release(release):
            warm_target_rows(release.views.code_index)
    except Exception:
        logger.exception("the sources of release %s were not warmed", release.release_id)


def _require_jev_key() -> None:
    """Refuse to serve when `Settings.binder` is ``jev`` or ``shadow`` and no TypeSafe key
    is set, since every call routed to Jev would then fall back to Gemini."""
    config = settings()
    if config.binder in ("jev", "shadow") and not config.jev_api_key.get_secret_value():
        raise RuntimeError(f"SEARCH_BINDER={config.binder} needs TYPESAFE_API_KEY; it is unset")


def _load_catalogue_and_release() -> tuple[CatalogueService, ReleaseService]:
    """The origin catalogue and graph release services, the release loading on a daemon thread
    under the caller's context while the catalogue loads on this one, since each first load
    downloads its artefact.

    A failing or interrupted catalogue load raises at once and abandons the release load, which process
    exit does not wait for. When an abandoned load finishes, it gives back the release service
    it acquired, or logs its error as `search_startup_stage_failed`. A failing release
    load raises its error once the catalogue has loaded and gives back the catalogue service."""
    release: Future[ReleaseService] = Future()
    context = contextvars.copy_context()

    def load_release() -> None:
        release.set_running_or_notify_cancel()
        try:
            loaded = context.run(lambda: _timed_load("graph_release", get_release_service))
            release.set_result(loaded)
        except BaseException as exc:
            release.set_exception(exc)

    threading.Thread(target=load_release, name="graph-release-load", daemon=True).start()
    try:
        catalogue = _timed_load("origin_catalogue", get_catalogue_service)
    except BaseException:
        # An interrupt abandons the load too, so a process that retries startup has no
        # second release lease.
        release.add_done_callback(_abandon_release_load)
        raise
    try:
        return catalogue, release.result()
    except BaseException:
        release_catalogue_service(catalogue)
        raise


def _abandon_release_load(release: Future[ReleaseService]) -> None:
    """Gives back the service an abandoned release load acquired, or logs its error."""
    if (error := release.exception()) is None:
        release_release_service(release.result())
        return
    log_event(
        logger,
        logging.ERROR,
        "search_startup_stage_failed",
        exc_info=error,
        stage="graph_release",
        error=type(error).__name__,
    )


def _timed_load[T](stage: str, load: Callable[[], T]) -> T:
    """`load()`, logged as one `search_startup_stage` line with its duration."""
    started = time.monotonic()
    result = load()
    log_event(
        logger,
        logging.INFO,
        "search_startup_stage",
        stage=stage,
        duration_ms=round((time.monotonic() - started) * 1000),
    )
    return result


async def _warm_skills(index: SharedSkillsIndex, *, deadline: float | None) -> None:
    """Wait for one build attempt without taking ownership of the refresh task."""
    budget = None if deadline is None else min(45.0, max(0.0, deadline - time.monotonic()))
    try:
        async with asyncio.timeout(budget):
            if await index.ready(timeout_s=SKILLS_INDEX_FIRST_BUILD_WAIT_SECONDS) is not None:
                return
    except Exception:
        if deadline is None:
            raise
        logger.exception("Skills index warmup failed. Search will start cold.")
        return
    if deadline is None:
        raise RuntimeError("The first skills index is unavailable")
    logger.warning("Starting Search without a skills index while the background builder continues")


_FIRST_SEARCH = "population of Kenya"
"""The question startup resolves (`_run_first_search`). It is a common one, and its family is
among the largest a search reads."""

_FIRST_SEARCH_TIMEOUT_S = 20.0
"""How long startup waits for the first search. With the family's walk read live it takes about
9 s, and the service listens about 75 s into a startup probe of 240 s."""


async def _run_first_search(
    deps: SearchDeps,
    request_scope: Callable[[], AbstractContextManager[None]],
    *,
    deadline: float | None,
) -> None:
    """Resolve `_FIRST_SEARCH` before the app serves, so the family tables and the member walk
    that a process's first search fills are in memory for the first visitor. The parser and
    Jev clients close a connection idle for 30 s, so a later visitor may dial those again.

    The answer is dropped. The run reads and writes no cached response, part memo or LLM memo
    (`pipeline_deps`), stores no definition row, and has no caller, so no allowance is spent.
    A failure, or a cancellation raised inside the search, is logged, and the app serves. A
    cancellation of startup itself propagates. The search ends after `_FIRST_SEARCH_TIMEOUT_S`
    or at `deadline`, the startup's, whichever comes first, and none runs past `deadline`."""
    started = time.monotonic()
    limit = started + _FIRST_SEARCH_TIMEOUT_S
    if deadline is not None:
        limit = min(limit, deadline)
    if limit <= started:
        logger.warning("no startup time is left for the first search; serving without it")
        return
    body = ResolveRequest(
        input=RawTextInput(query=_FIRST_SEARCH),
        response_options=ResolveOptions(include_observations=True),
    )
    failure: BaseException | None = None
    try:
        # The request deadline stops the reads of worker threads the timeout cannot cancel.
        with admitting("spec1"), request_scope(), request_deadline(limit):
            async with asyncio.timeout(limit - started):
                await refresh_generation(deps)
                await resolve_async(
                    body, identity_version="spec1", **pipeline_deps(deps, uncached=True)
                )
    except asyncio.CancelledError as exc:
        # A shared read whose job was cancelled raises this with startup's task uncancelled.
        task = asyncio.current_task()
        if task is None or task.cancelling():
            raise
        failure = exc
    except Exception as exc:
        failure = exc
    log_event(
        logger,
        logging.INFO if failure is None else logging.WARNING,
        "search_startup_stage" if failure is None else "search_startup_stage_failed",
        exc_info=failure,
        stage="first_search",
        duration_ms=round((time.monotonic() - started) * 1000),
        **({} if failure is None else {"error": type(failure).__name__}),
    )


def search_surface(
    *,
    with_doors: bool = True,
    warm_before_ready: bool = False,
    warm_deadline: float | None = None,
    first_search: bool = False,
    graph: EngineGraphClient | None = None,
    resolver: EntityResolver | None = None,
    admission: Admission | None = None,
    llm: SupportsLLM | None = None,
    sdmx: EngineSdmxClient | None = None,
    materialise_graph: GraphReader | None = None,
    materialise_sdmx: MaterialiseSdmxClient | None = None,
    rate_cache: RateTableCache | None = None,
    skills_index: SharedSkillsIndex | None = None,
    response_cache: ResponseCache | None = None,
    part_memo: PartMemo | None = None,
    options_response_cache: OptionsResponseCache | None = None,
    population_memo: OptionsPopulationMemo | None = None,
    place_options_pool: PlaceOptionsPool | None = None,
    generation: GenerationProvider | None = None,
    conversion_catalogue: ConversionCatalogueService | None = None,
    stated_scope_admits: Callable[[Request], bool] | None = None,
    deps_cell: SearchDepsCell | None = None,
) -> Surface:
    """Build Search's `Surface` and a lifespan that publishes `SearchDeps`.

    `stated_scope_admits` registers the first-party stated-scope read at
    `STATED_SCOPE_FIRST_PARTY_PATH` and says which callers may use it. Without it the path
    does not exist. This route can run with the legacy doors disabled.

    With `first_search`, the lifespan resolves one fixed question before the app serves
    (`_run_first_search`), unless the graph did not answer at startup.

    `deps_cell` receives the `SearchDeps` the lifespan publishes, with the request scope that every
    Search request binds, for routes mounted outside the surface. The lifespan clears it on exit.

    Arguments inject dependencies. The lifespan builds and releases missing dependencies.
    Injected instances remain caller-owned. `materialise_graph` defaults to the live graph
    client. The process-wide generation provider rejects duplicate cache registrations, so
    concurrent apps need separate injected generation providers. Each request binds the origin
    catalogue's and the conversion catalogue's loaded snapshots for its whole run, and the
    release service's served release. An injected `conversion_catalogue` is served as loaded.
    without one the lifespan loads a new one.

    Raises:
        RuntimeError: `Settings.binder` sends calls to Jev and ``TYPESAFE_API_KEY`` is
            unset (`_require_jev_key`).
    """
    _require_jev_key()
    # Fail during construction when an artefact or the graph release is missing or unreadable.
    catalogue, release = _load_catalogue_and_release()
    # The documents read the code index as they are built, so they are built under the
    # release a request would bind.
    with bound_served_release(release):
        documents = search_documents()
    owns_conversion = conversion_catalogue is None
    conversions = conversion_catalogue or ConversionCatalogueService()
    # The lifespan sets the reader it builds, so each request binds it (`_request_scope`).
    variable_breadth: VariableBreadthReader | None = None

    def request_scope() -> AbstractContextManager[None]:
        return _request_scope(catalogue, release, conversions, variable_breadth)

    @contextmanager
    def api_request_scope() -> Generator[None]:
        # The platform runs the whole request in this block, a streamed answer to its last byte.
        with admitting("spec1"), request_scope():
            yield

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        nonlocal variable_breadth
        # `registrations` exits before `owned`, on startup failure and on
        # shutdown alike.
        async with AsyncExitStack() as owned:
            with ExitStack() as registrations:
                deps = await _open_search_deps(
                    owned,
                    registrations,
                    documents=documents,
                    warm_before_ready=warm_before_ready,
                    graph=graph,
                    resolver=resolver,
                    admission=admission,
                    llm=llm,
                    sdmx=sdmx,
                    materialise_graph=materialise_graph,
                    materialise_sdmx=materialise_sdmx,
                    rate_cache=rate_cache,
                    skills_index=skills_index,
                    response_cache=response_cache,
                    part_memo=part_memo,
                    options_response_cache=options_response_cache,
                    population_memo=population_memo,
                    place_options_pool=place_options_pool,
                    generation=generation,
                    catalogue=catalogue,
                    release=release,
                    conversion_catalogue=conversions if owns_conversion else None,
                )
                if not settings().parser_service_url:
                    logger.warning(
                        "SEARCH_PARSER_SERVICE_URL is unset; the Gemini fallback (%s) reads "
                        "every raw_text query",
                        settings().parser_fallback_model,
                    )
                if warm_before_ready and deps.skills_index is not None:
                    await _warm_skills(deps.skills_index, deadline=warm_deadline)
                SEARCH_DEPS_SLOT.set(app, deps)
                variable_breadth = deps.variable_breadth
                if deps_cell is not None:
                    deps_cell.set(deps, request_scope=request_scope)
                try:
                    # Without a conversion catalogue the graph did not answer at startup, so
                    # a search would only wait on it.
                    if first_search and conversions.snapshot() is not None:
                        await _run_first_search(deps, request_scope, deadline=warm_deadline)
                    yield
                finally:
                    if deps_cell is not None:
                        deps_cell.clear()
                    variable_breadth = None
                    SEARCH_DEPS_SLOT.clear(app)
                    await drain_resolve_traces()

    router = APIRouter()
    if with_doors:
        from search.engine.v1.routes import add_routes

        add_routes(router)

    if stated_scope_admits is not None:
        router.add_api_route(
            STATED_SCOPE_FIRST_PARTY_PATH,
            read_stated_scopes_first_party,
            methods=["POST"],
            response_model=StatedScopeResponse,
            include_in_schema=False,
            route_class_override=_stated_scope_route_class(stated_scope_admits),
        )

    return Surface(
        name="search",
        description="Resolve a plain-language data question to dataset definitions and their options.",
        prefix="/api/search",
        router=router,
        capability_version=settings().capability_version,
        codes=SEARCH_CODE_CATALOGUE,
        classify=classify_search_exception,
        exception_types=(
            _SearchCapacity,
            EngineInfraError,
            EngineInputError,
            RequestValidationError,
            asyncio.TimeoutError,
            RateTableInvalidError,
            UpstreamVersionChangedError,
            FamilyUnplaced,
        ),
        exception_exemplars=(
            EngineInputError(
                "posted shape does not match the five-tuple of its members",
                code="shape_mismatch",
                status=422,
            ),
            GraphInfraError("simulated upstream failure", upstream_status=404),
            RequestValidationError(
                errors=[
                    {
                        "type": "string_type",
                        "loc": ("body", "exemplar_field"),
                        "msg": "Input should be a valid string",
                        "input": None,
                    }
                ],
                body={"exemplar_field": None},
            ),
            TimeoutError(),
            RateTableInvalidError("exemplar rate table has no lastDataRefreshDate"),
            UpstreamVersionChangedError("exemplar rate table changed version during its load"),
            FamilyUnplaced("exemplar read of two families"),
        ),
        lifespan=lifespan,
        registry_endpoints=path_registry_endpoints(
            router,
            {
                "/api/search/resolve": "search.resolve",
                "/api/search/options": "search.options",
                "/api/search/catalogue": "search.catalogue",
            },
        )
        if with_doors
        else {},
        request_scope=api_request_scope,
    )


def create_app(
    *,
    graph: EngineGraphClient | None = None,
    resolver: EntityResolver | None = None,
    admission: Admission | None = None,
    llm: SupportsLLM | None = None,
    sdmx: EngineSdmxClient | None = None,
    materialise_graph: GraphReader | None = None,
    materialise_sdmx: MaterialiseSdmxClient | None = None,
    rate_cache: RateTableCache | None = None,
    skills_index: SharedSkillsIndex | None = None,
    generation: GenerationProvider | None = None,
    deps_cell: SearchDepsCell | None = None,
) -> FastAPI:
    """Build a standalone Search app for tests and local runs. Deployed services compose
    `search_surface()` with the other API surfaces. `deps_cell` receives the `SearchDeps` the
    lifespan publishes (`search_surface`).
    """
    return platform_create_app(
        [
            search_surface(
                graph=graph,
                resolver=resolver,
                admission=admission,
                llm=llm,
                sdmx=sdmx,
                materialise_graph=materialise_graph,
                materialise_sdmx=materialise_sdmx,
                rate_cache=rate_cache,
                skills_index=skills_index,
                generation=generation,
                deps_cell=deps_cell,
            )
        ],
        cors_origins=parse_cors_origins(),
        title="Search Engine",
        version="1.0",
    )
