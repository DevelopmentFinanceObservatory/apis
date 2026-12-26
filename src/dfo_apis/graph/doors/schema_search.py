"""Version 1 Graph schema_search routes."""

from __future__ import annotations

import math
from typing import Annotated

from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse

from dfo_apis.graph.doors.context import published_membership
from dfo_apis.graph.operations import explorer
from dfo_apis.graph.operations.schema import GRAPH_RATE_LIMITED_RETRY_AFTER_SECONDS
from dfo_apis.graph.operations.schema_search import (
    SchemaSearchRateLimited,
    SchemaSearchUnavailable,
    SearchQuery,
    schema_search_failure,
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
from dfo_data_tools.platform.wire.problem import Cause, ProblemSpec


def classify_schema_search_exception(exc: BaseException) -> ProblemSpec | None:
    failure = schema_search_failure(exc)
    if failure is None:
        return None
    if isinstance(failure, SchemaSearchRateLimited):
        delay = (
            failure.retry_after
            if failure.retry_after is not None
            else GRAPH_RATE_LIMITED_RETRY_AFTER_SECONDS
        )
        return ProblemSpec(
            status=503,
            code="service_unavailable",
            detail=str(failure),
            retryable=True,
            cause=Cause(code="upstream_rate_limited"),
            headers={"Retry-After": str(math.ceil(delay))},
            log="Graph schema search's every leg was answered 429",
        )
    return ProblemSpec(
        status=503,
        code="service_unavailable",
        detail=str(failure),
        retryable=True,
        log=f"Graph schema search answered with no leg: {failure}",
    )


async def get_schema_search(
    deps: GraphDepsDep,
    request: Request,
    q: Annotated[SearchQuery, Query(openapi_examples=SCHEMA_SEARCH_Q)],
    base: Annotated[bool, Query(openapi_examples=SCHEMA_SEARCH_BASE)] = False,
    un: Annotated[bool, Query(openapi_examples=SCHEMA_SEARCH_UN)] = False,
) -> JSONResponse:
    answer = await explorer.get_schema_search(deps, published_membership(request), q, base, un)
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
