"""Version 1 Graph node routes."""

from __future__ import annotations

import asyncio
from datetime import date
from typing import Annotated

from fastapi import APIRouter, Body, Path, Query, Request, Response
from fastapi.responses import JSONResponse

from dfo_apis.graph.config import GRAPH_NODE_TIMEOUT_SECONDS
from dfo_apis.graph.nodes.node_models import (
    NodeResponse,
    NodesRequest,
    NodesResponse,
)
from dfo_apis.graph.operations.node import (
    DcidTooLong,
    NodeNotHeld,
    _role_properties,
    build_node_batch,
    build_node_response,
    classify_node_exception,
    request_runtime,
)
from dfo_apis.graph.reads.deps import (
    GraphDepsDep,
)
from dfo_apis.graph.wire import routing
from dfo_apis.graph.wire.openapi_examples import AS_OF, NODE_DCID, NODES_BODY
from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError, GraphReadError
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.entity_resolution.pack.membership import (
    AsOfNotRecorded,
)
from dfo_data_tools.platform.web.doors import DoorContribution, path_registry_endpoints
from dfo_data_tools.platform.web.static_response import gapped_public_json


async def get_node(
    dcid: Annotated[str, Path(openapi_examples=NODE_DCID)],
    deps: GraphDepsDep,
    request: Request,
    as_of: Annotated[date | None, Query(openapi_examples=AS_OF)] = None,
) -> Response:
    if len(dcid) > routing.DCID_MAX_LENGTH:
        raise DcidTooLong(len(dcid))
    node, transient_gap = await asyncio.wait_for(
        build_node_response(request_runtime(request, deps), dcid, as_of),
        timeout=GRAPH_NODE_TIMEOUT_SECONDS,
    )
    return gapped_public_json(node.model_dump(mode="json"), request, transient_gap=transient_gap)


async def get_nodes(
    body: Annotated[NodesRequest, Body(openapi_examples=NODES_BODY)],
    deps: GraphDepsDep,
    request: Request,
) -> JSONResponse:
    response, _ = await asyncio.wait_for(
        build_node_batch(request_runtime(request, deps), body.dcids),
        timeout=GRAPH_NODE_TIMEOUT_SECONDS,
    )
    return JSONResponse(response.model_dump(mode="json"))


def build_node_door() -> DoorContribution:
    # Load the code index now, so the first node request does not parse it.
    _role_properties(get_index())
    router = APIRouter()
    # `response_model` documents the union in OpenAPI. The handlers' responses pass through.
    router.add_api_route(
        "/api/graph/node/{dcid:dcid}",
        get_node,
        methods=["GET"],
        response_model=NodeResponse,
    )
    router.add_api_route(
        "/api/graph/nodes",
        get_nodes,
        methods=["POST"],
        response_model=NodesResponse,
    )
    return DoorContribution(
        router=router,
        registry_endpoints=path_registry_endpoints(
            router, {"/api/graph/node/{dcid:dcid}": "graph.node", "/api/graph/nodes": "graph.nodes"}
        ),
        classify=classify_node_exception,
        exception_types=(
            DcidTooLong,
            AsOfNotRecorded,
            NodeNotHeld,
            GraphDeadlineExceededError,
            GraphReadError,
        ),
        exception_exemplars=(
            DcidTooLong(routing.DCID_MAX_LENGTH + 1),
            AsOfNotRecorded("exemplar/dcid"),
            NodeNotHeld("exemplar/dcid"),
            GraphDeadlineExceededError("exemplar"),
            GraphReadError("exemplar", upstream_status=502),
        ),
    )
