"""Version 1 Graph schema routes."""

from __future__ import annotations

import math
from typing import Annotated

from fastapi import APIRouter, Body, Path, Request, Response

from dfo_apis.graph.doors.node import graph_read_problem
from dfo_apis.graph.operations import explorer
from dfo_apis.graph.operations.schema import (
    CHECK_BUSY_RETRY_AFTER_SECONDS,
    GRAPH_RATE_LIMITED_RETRY_AFTER_SECONDS,
    SCHEMA_REFUSAL_TTL_SECONDS,
    SCHEMA_RETRY_AFTER_SECONDS,
    NodeViewNotAdvancing,
    NodeViewTimedOut,
    NodeViewTooLarge,
    OriginUsageNotServed,
    SchemaBuildExpired,
    SchemaBuildPending,
    SchemaCheckBusy,
    SchemaReadFailed,
    SchemaReadKind,
    UnOriginNotServed,
    schema_failure,
    schema_read_kind,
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
from dfo_data_tools.platform.web.refusal import SERVER_ERROR_FALLBACK_CODE, TIMEOUT_DEFAULT
from dfo_data_tools.platform.wire.problem import Cause, ProblemSpec


def classify_schema_exception(exc: BaseException) -> ProblemSpec | None:
    """Classify the build's waits and read failures, which this door raises as its types,
    and the check's concurrency limit. The two retryable waits include `cause.code`
    `schema_building` or `check_busy`, so a caller can tell a build in progress from a full
    check pool."""
    failure = schema_failure(exc)
    if failure is None:
        return None
    exc = failure
    if isinstance(exc, SchemaBuildPending | SchemaCheckBusy):
        busy = isinstance(exc, SchemaCheckBusy)
        retry_after = CHECK_BUSY_RETRY_AFTER_SECONDS if busy else SCHEMA_RETRY_AFTER_SECONDS
        return ProblemSpec(
            status=503,
            code="service_unavailable",
            detail=str(exc),
            retryable=True,
            cause=Cause(code="check_busy" if busy else "schema_building"),
            headers={"Retry-After": str(retry_after)},
        )
    if isinstance(exc, UnOriginNotServed | OriginUsageNotServed | NodeNotHeldError):
        return ProblemSpec(
            status=404,
            code="not_found",
            detail=str(exc),
            retryable=False,
            cause=Cause(
                code="node_not_held" if isinstance(exc, NodeNotHeldError) else "origin_not_served"
            ),
        )
    if isinstance(exc, NodeViewTooLarge):
        return ProblemSpec(
            status=500,
            code=SERVER_ERROR_FALLBACK_CODE,
            detail=str(exc),
            retryable=False,
            cause=Cause(code="node_view_too_large"),
            log=f"Graph schema door refused a node view past its byte cap: {exc}",
        )
    if isinstance(exc, NodeViewNotAdvancing):
        return ProblemSpec(
            status=500,
            code=SERVER_ERROR_FALLBACK_CODE,
            detail=str(exc),
            retryable=False,
            cause=Cause(code="graph_not_advancing"),
            log=f"Graph schema door refused a node view whose paged read did not advance: {exc}",
        )
    if isinstance(exc, NodeViewTimedOut):
        return ProblemSpec(
            status=TIMEOUT_DEFAULT.status,
            code=TIMEOUT_DEFAULT.code,
            detail=str(exc),
            retryable=TIMEOUT_DEFAULT.retryable,
        )
    if isinstance(exc, SchemaBuildExpired):
        return ProblemSpec(
            status=TIMEOUT_DEFAULT.status,
            code=TIMEOUT_DEFAULT.code,
            detail="the schema build passed its deadline; retry",
            retryable=TIMEOUT_DEFAULT.retryable,
            log="Graph schema door's build passed its flight deadline",
        )
    if not isinstance(exc, SchemaReadFailed):
        return None
    error = exc.error
    kind = schema_read_kind(error)
    if kind is SchemaReadKind.RATE_LIMITED:
        retry_after = (
            error.retry_after
            if error.retry_after is not None
            else GRAPH_RATE_LIMITED_RETRY_AFTER_SECONDS
        )
        return ProblemSpec(
            status=503,
            code="service_unavailable",
            detail="the graph is limiting the rate of reads; retry",
            retryable=True,
            cause=Cause(code="upstream_rate_limited"),
            headers={"Retry-After": str(math.ceil(retry_after))},
            log=f"Graph schema door's graph read still answered 429: {error}",
        )
    if kind is SchemaReadKind.EMPTY_LISTING:
        retry_after = (
            error.retry_after if error.retry_after is not None else SCHEMA_REFUSAL_TTL_SECONDS
        )
        return ProblemSpec(
            status=503,
            code="service_unavailable",
            detail=str(error),
            retryable=True,
            cause=Cause(code="listing_incomplete"),
            headers={"Retry-After": str(math.ceil(retry_after))},
            log=f"Graph schema door refused a UN terms build: {error}",
        )
    if kind is SchemaReadKind.TRUNCATED:
        return ProblemSpec(
            status=500,
            code=SERVER_ERROR_FALLBACK_CODE,
            detail=str(error),
            retryable=False,
            log=f"Graph schema door refused a truncated term listing: {error}",
        )
    if kind is SchemaReadKind.MISSING_DFO:
        return ProblemSpec(
            status=500,
            code=SERVER_ERROR_FALLBACK_CODE,
            detail=str(error),
            retryable=False,
            log=f"Graph schema door refused a document no DFO provenance declares: {error}",
        )
    if kind is SchemaReadKind.DEADLINE:
        return ProblemSpec(
            status=TIMEOUT_DEFAULT.status,
            code=TIMEOUT_DEFAULT.code,
            detail="the deadline expired during the schema door's graph reads; retry",
            retryable=TIMEOUT_DEFAULT.retryable,
        )
    return graph_read_problem(error)._replace(
        log=f"Graph schema door's DCP read failed: {error}", log_traceback=True
    )


async def get_schema(deps: GraphDepsDep, request: Request) -> Response:
    return (await explorer.get_schema(deps)).respond(request)


async def get_schema_terms(deps: GraphDepsDep, request: Request) -> Response:
    return (await explorer.get_schema_terms(deps)).respond(request)


async def get_un_schema_terms(deps: GraphDepsDep, request: Request) -> Response:
    return (await explorer.get_un_schema_terms(deps)).respond(request)


async def post_schema_check(
    deps: GraphDepsDep,
    body: Annotated[SchemaCheckRequest, Body(openapi_examples=SCHEMA_CHECK_BODY)],
) -> Response:
    return Response(
        content=await explorer.post_schema_check(deps, body), media_type="application/json"
    )


async def get_schema_node(
    dcid: Annotated[str, Path(openapi_examples=SCHEMA_NODE_DCID)],
    deps: GraphDepsDep,
    request: Request,
) -> Response:
    return (await explorer.get_schema_node(dcid, deps)).respond(request)


async def get_schema_usage(deps: GraphDepsDep, request: Request) -> Response:
    return (await explorer.get_schema_usage(deps)).respond(request)


async def get_schema_usage_base(deps: GraphDepsDep, request: Request) -> Response:
    return (await explorer.get_schema_usage_base(deps)).respond(request)


async def get_schema_usage_un_system(deps: GraphDepsDep, request: Request) -> Response:
    return (await explorer.get_schema_usage_un_system(deps)).respond(request)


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
