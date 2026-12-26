"""Version 1 Graph resolve routes."""

from __future__ import annotations

import asyncio
from typing import Annotated

from fastapi import APIRouter, Body, Request
from fastapi.responses import JSONResponse

from dfo_apis.graph.config import GRAPH_RESOLVE_TIMEOUT_SECONDS
from dfo_apis.graph.nodes.resolve_models import (
    GraphResolveRequest,
    ResolveResponse,
)
from dfo_apis.graph.operations.node import published_membership
from dfo_apis.graph.operations.resolve import classify_resolve_exception, run_resolve
from dfo_apis.graph.reads.deps import GraphDepsDep
from dfo_apis.graph.wire.openapi_examples import RESOLVE_BODY
from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError, GraphReadError
from dfo_data_tools.indexes.entity_resolution.group_wordings import (
    EntityResolutionError,
)
from dfo_data_tools.platform.web.doors import DoorContribution, route_registry_endpoints


async def resolve(
    body: Annotated[GraphResolveRequest, Body(openapi_examples=RESOLVE_BODY)],
    deps: GraphDepsDep,
    request: Request,
) -> JSONResponse:
    response = await asyncio.wait_for(
        run_resolve(deps, body, policy=published_membership(request)),
        timeout=GRAPH_RESOLVE_TIMEOUT_SECONDS,
    )
    return JSONResponse(response.model_dump(mode="json"))


def build_resolve_door() -> DoorContribution:
    router = APIRouter()
    # `response_model` documents the results list. JSONResponse passes it through unchanged.
    router.add_api_route(
        "/api/graph/resolve",
        resolve,
        methods=["POST"],
        response_model=ResolveResponse,
    )
    return DoorContribution(
        router=router,
        registry_endpoints=route_registry_endpoints(router, "graph.resolve"),
        classify=classify_resolve_exception,
        exception_types=(
            GraphDeadlineExceededError,
            GraphReadError,
            EntityResolutionError,
        ),
        exception_exemplars=(
            GraphDeadlineExceededError("exemplar"),
            GraphReadError("exemplar", upstream_status=502),
            EntityResolutionError("exemplar"),
        ),
    )
