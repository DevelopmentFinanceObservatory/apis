"""Build a Search app and dependency slot for tests without entering lifespan."""

from __future__ import annotations

from fastapi import FastAPI

from dfo_apis.search.resolve.options.options_response_cache import OptionsResponseCache
from dfo_apis.search.resolve.options.place_options import PlaceOptionsPool
from dfo_apis.search.resolve.options.population_memo import OptionsPopulationMemo
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM
from dfo_apis.search.runtime.response_cache import ResponseCache
from dfo_apis.search.service.surface.app import create_app
from dfo_apis.search.service.surface.deps import SEARCH_DEPS_SLOT, search_deps
from dfo_apis.search.service.surface.request_helpers import search_documents
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from dfo_data_tools.indexes.skills_index.shared import SharedSkillsIndex
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.platform.generation.protocol import GenerationProvider
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.fixtures import FakeGraph, FakeLLM, make_resolver


def set_search_deps(
    app: FastAPI,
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
    response_cache: ResponseCache | None = None,
    options_response_cache: OptionsResponseCache | None = None,
    population_memo: OptionsPopulationMemo | None = None,
    place_options_pool: PlaceOptionsPool | None = None,
    generation: GenerationProvider | None = None,
) -> None:
    if graph is None or resolver is None or llm is None or sdmx is None:
        return
    SEARCH_DEPS_SLOT.set(
        app,
        search_deps(
            graph=graph,
            resolver=resolver,
            llm=llm,
            sdmx=sdmx,
            documents=search_documents(),
            generation=generation,
            admission=admission,
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
            rate_cache=rate_cache,
            skills_index=skills_index,
            response_cache=response_cache,
            options_response_cache=options_response_cache,
            population_memo=population_memo,
            place_options_pool=place_options_pool,
        ),
    )


def search_app(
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
    response_cache: ResponseCache | None = None,
    options_response_cache: OptionsResponseCache | None = None,
    population_memo: OptionsPopulationMemo | None = None,
    place_options_pool: PlaceOptionsPool | None = None,
    generation: GenerationProvider | None = None,
) -> FastAPI:
    app = create_app(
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
    )
    set_search_deps(
        app,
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
        options_response_cache=options_response_cache,
        population_memo=population_memo,
        place_options_pool=place_options_pool,
        generation=generation,
    )
    return app


def with_fake_search_deps(app: FastAPI) -> FastAPI:
    graph = FakeGraph()
    set_search_deps(
        app, graph=graph, resolver=make_resolver(graph), llm=FakeLLM(), sdmx=FakeSdmxClient()
    )
    return app
