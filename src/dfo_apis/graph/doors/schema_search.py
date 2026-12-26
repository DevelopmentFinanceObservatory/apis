"""Version 1 Graph schema_search routes."""

from __future__ import annotations

import time
from typing import Annotated

from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse

from dfo_apis.graph.operations.schema_search import (
    SchemaSearchRateLimited,
    SchemaSearchUnavailable,
    SearchKey,
    SearchQuery,
    _search,
    classify_schema_search_exception,
)
from dfo_apis.graph.reads.deps import (
    GraphDepsDep,
    GraphDepsNotSet,
)
from dfo_apis.graph.schema.schema_models import (
    SchemaSearch,
)
from dfo_apis.graph.wire.openapi_examples import (
    SCHEMA_SEARCH_BASE,
    SCHEMA_SEARCH_Q,
    SCHEMA_SEARCH_UN,
)
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.binding.release import served_content_key
from dfo_data_tools.platform.web.doors import DoorContribution, route_registry_endpoints


async def get_schema_search(
    deps: GraphDepsDep,
    request: Request,
    q: Annotated[SearchQuery, Query(openapi_examples=SCHEMA_SEARCH_Q)],
    base: Annotated[bool, Query(openapi_examples=SCHEMA_SEARCH_BASE)] = False,
    un: Annotated[bool, Query(openapi_examples=SCHEMA_SEARCH_UN)] = False,
) -> JSONResponse:
    started = time.monotonic()
    search = deps.schema_search
    if search is None:
        raise GraphDepsNotSet()
    await deps.generation.refresh_if_stale()
    catalogue = current_catalogue()
    reads_un = un and catalogue.un_system_enabled
    key = SearchKey(
        stamp=deps.generation.stamp().key,
        un_stamp=search.un_generation.stamp().key if reads_un else None,
        release=served_content_key(),
        origin_catalogue=catalogue.build_id,
        un_system_enabled=catalogue.un_system_enabled,
        query=q,
        base=base,
        un=un,
    )
    answer = search.cache.get(key)
    if answer is None:
        answer = await _search(deps, search, request, q, base=base, un=un, started=started)
        if not answer.unavailable:
            search.cache.put(key, answer)
    return JSONResponse(answer.model_dump(mode="json"))


def build_schema_search_door() -> DoorContribution:
    router = APIRouter()
    # `response_model` documents the body in OpenAPI. The JSONResponse passes through.
    router.add_api_route(
        "/api/graph/schema/search",
        get_schema_search,
        methods=["GET"],
        response_model=SchemaSearch,
    )
    return DoorContribution(
        router=router,
        registry_endpoints=route_registry_endpoints(router, "graph.schema"),
        classify=classify_schema_search_exception,
        exception_types=(SchemaSearchUnavailable, SchemaSearchRateLimited),
        exception_exemplars=(
            SchemaSearchUnavailable(["names", "dfo"]),
            SchemaSearchRateLimited(None),
        ),
    )
