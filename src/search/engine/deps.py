"""Dependency bundle built by the Search lifespan and read by routes through `SearchDepsDep`.

`search_deps` applies the same fallbacks to lifespan and test-provided values. Routes outside the
Search surface, such as the `/v2` search group, read the same bundle through a `SearchDepsCell`.
`pipeline_deps` and `refresh_generation` bind the bundle for one resolve run, for the v1 resolve
route and for those routes alike.
"""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator, Callable
from contextlib import AbstractContextManager, asynccontextmanager
from dataclasses import dataclass
from typing import Annotated, NamedTuple, NotRequired, TypedDict

from fastapi import Depends

import dfo_apis.search.runtime.clients.llm as _llm_mod
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM
from dfo_apis.search.runtime.errors import EngineInfraError
from dfo_apis.search.runtime.response_cache import ResponseCache
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from dfo_data_tools.indexes.skills_index.shared import SharedSkillsIndex
from dfo_data_tools.materialise.facets.candidates import VariableBreadthReader
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.platform.generation.protocol import GenerationProvider
from dfo_data_tools.platform.generation.provider import UNKNOWN_GENERATION
from dfo_data_tools.platform.web.state import StateSlot
from dfo_data_tools.platform.web.static_response import FrozenJSON
from search.catalogue.service import SearchCatalogueService
from search.engine.definition_rows import DefinitionWriter
from search.engine.options.options_response_cache import OptionsResponseCache
from search.engine.options.population_memo import OptionsPopulationMemo
from search.engine.region.place_options import PlaceOptionsPool
from search.engine.response_cache_memo import PartMemo
from search.engine.withheld_figures import WithdrawnReader


class SearchDepsNotSet(EngineInfraError):
    """Retryable 503 `service_unavailable` when a request arrives before the Search lifespan sets
    `SEARCH_DEPS_SLOT`.
    """

    def __init__(self) -> None:
        super().__init__("Search dependencies are not set: the surface's lifespan has not run")


class SearchDocuments(NamedTuple):
    """The two public documents. The schema is frozen at surface construction. The capability
    document includes the code index's stamp and the bound release's read time, so it is frozen
    per index and read time (`dfo_data_tools.indexes.code_index.model.shared.per_index_read`), and `capabilities` takes the
    index the request reads."""

    schema: FrozenJSON
    capabilities: Callable[[CodeIndex], FrozenJSON]


@dataclass(frozen=True, slots=True)
class SearchDeps:
    """Optional dependencies are absent only where consumers define the outcome: observation
    previews fail open, the options and catalogue routes return 503, the resolver builds
    `Admission` locally, and missing caches, pools or skills index disable optimisation or
    enrichment.
    """

    graph: EngineGraphClient
    resolver: EntityResolver
    llm: SupportsLLM
    sdmx: EngineSdmxClient
    generation: GenerationProvider
    documents: SearchDocuments
    admission: Admission | None
    materialise_graph: GraphReader | None
    materialise_sdmx: MaterialiseSdmxClient | None
    rate_cache: RateTableCache | None
    skills_index: SharedSkillsIndex | None
    response_cache: ResponseCache | None
    part_memo: PartMemo | None
    options_response_cache: OptionsResponseCache | None
    population_memo: OptionsPopulationMemo | None
    place_options_pool: PlaceOptionsPool | None
    search_catalogue: SearchCatalogueService | None
    # Bound around each request, so an answer naming one place breaks a facet tie on each
    # facet's places across the whole variable. None leaves the tie to the unit's name.
    variable_breadth: VariableBreadthReader | None = None
    # Set while `DFO_V2_DEFINITION_ROWS` is on: every answer's definition rows are stored
    # before the answer is sent (`definition_rows.definitions_first`).
    definition_rows: DefinitionWriter | None = None
    # Set where the app has a Datasets store: every answer leaves out the figures of a dataset
    # whose current stored version is withdrawn (`withheld_figures`).
    withdrawn_datasets: WithdrawnReader | None = None


def search_deps(
    *,
    graph: EngineGraphClient,
    resolver: EntityResolver,
    llm: SupportsLLM,
    sdmx: EngineSdmxClient,
    documents: SearchDocuments,
    live_graph: GraphReader | None = None,
    generation: GenerationProvider | None = None,
    admission: Admission | None = None,
    materialise_graph: GraphReader | None = None,
    materialise_sdmx: MaterialiseSdmxClient | None = None,
    rate_cache: RateTableCache | None = None,
    skills_index: SharedSkillsIndex | None = None,
    response_cache: ResponseCache | None = None,
    part_memo: PartMemo | None = None,
    options_response_cache: OptionsResponseCache | None = None,
    population_memo: OptionsPopulationMemo | None = None,
    place_options_pool: PlaceOptionsPool | None = None,
    search_catalogue: SearchCatalogueService | None = None,
    variable_breadth: VariableBreadthReader | None = None,
    definition_rows: DefinitionWriter | None = None,
    withdrawn_datasets: WithdrawnReader | None = None,
) -> SearchDeps:
    """Assemble dependencies, using `live_graph` for `materialise_graph` and
    `UNKNOWN_GENERATION` for an unset generation provider. Other values pass through unchanged.

    A check for withdrawn datasets reads which dataset each source row of a cached answer
    states, so the response cache then stores it (`ResponseCache.row_identities`).
    """
    if withdrawn_datasets is not None and response_cache is not None:
        response_cache.row_identities = True
    return SearchDeps(
        graph=graph,
        resolver=resolver,
        llm=llm,
        sdmx=sdmx,
        generation=generation if generation is not None else UNKNOWN_GENERATION,
        documents=documents,
        admission=admission,
        materialise_graph=materialise_graph if materialise_graph is not None else live_graph,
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


# Each surface uses a distinct `app.state` attribute when composed on one app.
SEARCH_DEPS_SLOT: StateSlot[SearchDeps] = StateSlot("search_deps", unset_exception=SearchDepsNotSet)

# The `Annotated` form keeps the call out of an argument default (ruff B008).
SearchDepsDep = Annotated[SearchDeps, Depends(SEARCH_DEPS_SLOT)]


class PipelineDeps(TypedDict):
    """The keywords a resolve run passes `resolve_events` and `resolve_async` from `SearchDeps`.
    The binder is left to `Settings.binder`."""

    graph: EngineGraphClient
    resolver: EntityResolver
    admission: Admission | None
    llm: SupportsLLM
    sdmx: EngineSdmxClient
    materialise_graph: GraphReader | None
    materialise_sdmx: MaterialiseSdmxClient | None
    rate_cache: RateTableCache | None
    population_memo: OptionsPopulationMemo | None
    place_options_pool: PlaceOptionsPool | None
    shared_skills_index: SharedSkillsIndex | None
    response_cache: ResponseCache | None
    shared_memo_loop: NotRequired[bool]
    part_memo: PartMemo | None
    generation: GenerationProvider


def pipeline_deps(deps: SearchDeps, *, uncached: bool = False) -> PipelineDeps:
    """The clients, caches and memos one resolve run reads from `deps`.

    An `uncached` run, which measures a first-time run, reads and writes no LLM memo, cached
    response or part memo. A durable response cache shares one memo loop.
    """
    bound: PipelineDeps = {
        "graph": deps.graph,
        "resolver": deps.resolver,
        "admission": deps.admission,
        "llm": _llm_mod.uncached(deps.llm) if uncached else deps.llm,
        "sdmx": deps.sdmx,
        "materialise_graph": deps.materialise_graph,
        "materialise_sdmx": deps.materialise_sdmx,
        "rate_cache": deps.rate_cache,
        "population_memo": deps.population_memo,
        "place_options_pool": deps.place_options_pool,
        "shared_skills_index": deps.skills_index,
        "response_cache": None if uncached else deps.response_cache,
        "part_memo": None if uncached else deps.part_memo,
        "generation": deps.generation,
    }
    if getattr(deps.response_cache, "durable", None) is not None:
        bound["shared_memo_loop"] = True
    return bound


async def refresh_generation(deps: SearchDeps) -> int:
    """Refresh the generation stamp the caches key on when it is stale, and return the
    milliseconds the refresh took."""
    started = time.monotonic()
    await deps.generation.refresh_if_stale()
    return round((time.monotonic() - started) * 1000)


class SearchDepsCell:
    """The Search surface's `SearchDeps` and request scope, for routes mounted outside the
    surface.

    The surface's lifespan sets the cell once it has assembled `SearchDeps` and clears it on
    exit (`search.engine.app.search_surface`). The request scope is the one the surface binds
    around every one of its requests: the origin and conversion catalogues' snapshots, the
    served graph release and the variable breadth reader.
    """

    def __init__(self) -> None:
        self._deps: SearchDeps | None = None
        self._request_scope: Callable[[], AbstractContextManager[object]] | None = None

    @property
    def is_set(self) -> bool:
        return self._deps is not None

    def set(
        self, deps: SearchDeps, *, request_scope: Callable[[], AbstractContextManager[object]]
    ) -> None:
        """Give the routes mounted outside the surface `deps`, called before the process serves.

        The `/v2` projection reads the row identities of a cached answer, so the response cache
        `deps` shares with v1 stores them from here on (`ResponseCache.row_identities`).
        """
        if deps.response_cache is not None:
            deps.response_cache.row_identities = True
        self._deps = deps
        self._request_scope = request_scope

    def clear(self) -> None:
        self._deps = None
        self._request_scope = None

    def get(self) -> SearchDeps:
        """The bundle the lifespan set.

        Raises:
            SearchDepsNotSet: The Search surface's lifespan has not set the cell, or has exited.
        """
        if self._deps is None:
            raise SearchDepsNotSet()
        return self._deps

    @asynccontextmanager
    async def bound(self) -> AsyncGenerator[SearchDeps]:
        """Bind one request as the Search surface binds a request: enter the surface's request
        scope, refresh the generation stamp when stale, and yield the bundle.

        Raises:
            SearchDepsNotSet: The Search surface's lifespan has not set the cell, or has exited.
        """
        deps, request_scope = self._deps, self._request_scope
        if deps is None or request_scope is None:
            raise SearchDepsNotSet()
        with request_scope():
            await refresh_generation(deps)
            yield deps
