"""Version 1 Graph schema routes."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Body, Path, Request, Response

from dfo_apis.graph.operations import explorer
from dfo_apis.graph.operations.schema import (
    NodeViewNotAdvancing,
    NodeViewTimedOut,
    NodeViewTooLarge,
    SchemaBuildExpired,
    SchemaBuildPending,
    SchemaCheckBusy,
    SchemaReadFailed,
    UnOriginNotServed,
    classify_schema_exception,
)
from dfo_apis.graph.reads.deps import (
    GraphDepsDep,
)
from dfo_apis.graph.schema.node_view import NodeNotHeldError
from dfo_apis.graph.schema.node_view_models import SchemaNodeView
from dfo_apis.graph.schema.schema_document import (
    SchemaListingTruncatedError,
    SchemaNoDfoDeclarationError,
)
from dfo_apis.graph.schema.schema_models import (
    DatasetUsage,
    SchemaCheckRequest,
    SchemaCheckResponse,
    SchemaDocument,
    SchemaTerms,
)
from dfo_apis.graph.schema.un_terms import (
    UnTermsListingEmptyError,
    UnTermsRateLimitedError,
)
from dfo_apis.graph.wire.openapi_examples import SCHEMA_CHECK_BODY, SCHEMA_NODE_DCID
from dfo_data_tools.datacommons.graph.errors import (
    GraphDeadlineExceededError,
    GraphReadError,
)
from dfo_data_tools.platform.web.doors import DoorContribution, path_registry_endpoints


async def get_schema(deps: GraphDepsDep, request: Request) -> Response:
    return await explorer.get_schema(deps, request)


async def get_schema_terms(deps: GraphDepsDep, request: Request) -> Response:
    return await explorer.get_schema_terms(deps, request)


async def get_un_schema_terms(deps: GraphDepsDep, request: Request) -> Response:
    return await explorer.get_un_schema_terms(deps, request)


async def post_schema_check(
    deps: GraphDepsDep,
    body: Annotated[SchemaCheckRequest, Body(openapi_examples=SCHEMA_CHECK_BODY)],
) -> Response:
    return await explorer.post_schema_check(deps, body)


async def get_schema_node(
    dcid: Annotated[str, Path(openapi_examples=SCHEMA_NODE_DCID)],
    deps: GraphDepsDep,
    request: Request,
) -> Response:
    return await explorer.get_schema_node(dcid, deps, request)


async def get_schema_usage(deps: GraphDepsDep, request: Request) -> Response:
    return await explorer.get_schema_usage(deps, request)


async def get_schema_usage_base(deps: GraphDepsDep, request: Request) -> Response:
    return await explorer.get_schema_usage_base(deps, request)


async def get_schema_usage_un_system(deps: GraphDepsDep, request: Request) -> Response:
    return await explorer.get_schema_usage_un_system(deps, request)


def build_schema_door() -> DoorContribution:
    router = APIRouter()
    # `response_model` documents the response body in OpenAPI. The handlers' responses pass
    # through.
    router.add_api_route(
        "/api/graph/schema", get_schema, methods=["GET"], response_model=SchemaDocument
    )
    router.add_api_route(
        "/api/graph/schema/terms",
        get_schema_terms,
        methods=["GET"],
        response_model=SchemaTerms,
    )
    router.add_api_route(
        "/api/graph/schema/terms/un_system",
        get_un_schema_terms,
        methods=["GET"],
        response_model=SchemaTerms,
    )
    router.add_api_route(
        "/api/graph/schema/usage",
        get_schema_usage,
        methods=["GET"],
        response_model=DatasetUsage,
    )
    router.add_api_route(
        "/api/graph/schema/usage/base",
        get_schema_usage_base,
        methods=["GET"],
        response_model=DatasetUsage,
    )
    router.add_api_route(
        "/api/graph/schema/usage/un_system",
        get_schema_usage_un_system,
        methods=["GET"],
        response_model=DatasetUsage,
    )
    router.add_api_route(
        "/api/graph/schema/node/{dcid:dcid}",
        get_schema_node,
        methods=["GET"],
        response_model=SchemaNodeView,
    )
    router.add_api_route(
        "/api/graph/schema/check",
        post_schema_check,
        methods=["POST"],
        response_model=SchemaCheckResponse,
    )
    return DoorContribution(
        router=router,
        registry_endpoints=path_registry_endpoints(
            router,
            {
                "/api/graph/schema": "graph.schema",
                "/api/graph/schema/terms": "graph.schema",
                "/api/graph/schema/terms/un_system": "graph.schema",
                "/api/graph/schema/usage": "graph.schema",
                "/api/graph/schema/usage/base": "graph.schema",
                "/api/graph/schema/usage/un_system": "graph.schema",
                "/api/graph/schema/node/{dcid:dcid}": "graph.schema_node",
                "/api/graph/schema/check": "graph.schema_check",
            },
        ),
        classify=classify_schema_exception,
        exception_types=(
            SchemaBuildPending,
            SchemaBuildExpired,
            SchemaReadFailed,
            SchemaCheckBusy,
            UnOriginNotServed,
            NodeNotHeldError,
            NodeViewTooLarge,
            NodeViewNotAdvancing,
            NodeViewTimedOut,
        ),
        exception_exemplars=(
            UnOriginNotServed(),
            NodeNotHeldError("exemplar"),
            NodeViewTooLarge("exemplar"),
            NodeViewNotAdvancing("exemplar"),
            NodeViewTimedOut(),
            SchemaCheckBusy(),
            SchemaBuildPending(),
            SchemaBuildExpired(),
            SchemaReadFailed(SchemaListingTruncatedError("exemplar")),
            SchemaReadFailed(SchemaNoDfoDeclarationError(0)),
            SchemaReadFailed(UnTermsRateLimitedError("exemplar")),
            SchemaReadFailed(UnTermsListingEmptyError("Property")),
            SchemaReadFailed(GraphDeadlineExceededError("exemplar")),
            SchemaReadFailed(GraphReadError("exemplar", upstream_status=400)),
            SchemaReadFailed(GraphReadError("exemplar", upstream_status=429)),
            SchemaReadFailed(GraphReadError("exemplar", upstream_status=503)),
        ),
    )
