"""Version 1 Graph schema_search routes."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse

from dfo_apis.graph.operations import explorer
from dfo_apis.graph.operations.schema_search import (
    SchemaSearchRateLimited,
    SchemaSearchUnavailable,
    SearchQuery,
    classify_schema_search_exception,
)
from dfo_apis.graph.reads.deps import (
    GraphDepsDep,
)
from dfo_apis.graph.schema.schema_models import (
    SchemaSearch,
)
from dfo_apis.graph.wire.openapi_examples import (
    SCHEMA_SEARCH_BASE,
    SCHEMA_SEARCH_Q,
    SCHEMA_SEARCH_UN,
)
from dfo_data_tools.platform.web.doors import DoorContribution, route_registry_endpoints


async def get_schema_search(
    deps: GraphDepsDep,
    request: Request,
    q: Annotated[SearchQuery, Query(openapi_examples=SCHEMA_SEARCH_Q)],
    base: Annotated[bool, Query(openapi_examples=SCHEMA_SEARCH_BASE)] = False,
    un: Annotated[bool, Query(openapi_examples=SCHEMA_SEARCH_UN)] = False,
) -> JSONResponse:
    return await explorer.get_schema_search(deps, request, q, base, un)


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
