"""Version 1 Graph schema routes."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from typing import Annotated

from fastapi import APIRouter, Body, Path, Request, Response

from dfo_apis.graph.config import (
    GRAPH_SCHEMA_CHECK_TIMEOUT_SECONDS,
)
from dfo_apis.graph.operations.schema import (
    NodeViewNotAdvancing,
    NodeViewTimedOut,
    NodeViewTooLarge,
    SchemaBuildExpired,
    SchemaBuildPending,
    SchemaCheckBusy,
    SchemaReadFailed,
    UnOriginNotServed,
    _frozen_origin_usage,
    _frozen_usage,
    _request_deadline,
    classify_schema_exception,
    frozen_node_view,
    frozen_schema,
    frozen_un_terms,
)
from dfo_apis.graph.reader import GraphNodeReader
from dfo_apis.graph.reads.deps import (
    DcpExecutorSaturated,
    GraphDepsDep,
    run_dcp_read,
)
from dfo_apis.graph.schema.node_view import NodeNotHeldError
from dfo_apis.graph.schema.node_view_models import SchemaNodeView
from dfo_apis.graph.schema.schema_check import SchemaLookup, check_rows, plan_reads
from dfo_apis.graph.schema.schema_document import (
    SchemaListingTruncatedError,
    SchemaNoDfoDeclarationError,
)
from dfo_apis.graph.schema.schema_models import (
    DatasetUsage,
    SchemaCheckRequest,
    SchemaCheckResponse,
    SchemaCheckRow,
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
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
from dfo_data_tools.platform.web.doors import DoorContribution, path_registry_endpoints


async def get_schema(deps: GraphDepsDep, request: Request) -> Response:
    frozen = await frozen_schema(deps, code_index=get_index(), deadline=_request_deadline())
    return frozen.document.respond(request)


async def get_schema_terms(deps: GraphDepsDep, request: Request) -> Response:
    frozen = await frozen_schema(deps, code_index=get_index(), deadline=_request_deadline())
    return frozen.terms.respond(request)


async def get_un_schema_terms(deps: GraphDepsDep, request: Request) -> Response:
    return (await frozen_un_terms(deps)).respond(request)


def _check_body(
    rows: Sequence[SchemaCheckRow],
    *,
    reads: frozenset[str],
    lookup: SchemaLookup,
    reader: GraphNodeReader,
    code_index: CodeIndex,
    catalogue: Catalogue,
    un_served: bool,
    generation: str | None,
    deadline: float,
) -> bytes:
    """The encoded response of one check of `rows`, the first rows of the request, from
    `check_rows` and `SchemaCheckResponse`'s JSON."""
    checked = check_rows(
        rows,
        reads=reads,
        lookup=lookup,
        reader=reader,
        code_index=code_index,
        catalogue=catalogue,
        un_served=un_served,
        generation=generation,
        deadline=deadline,
    )
    response = SchemaCheckResponse(
        generation=generation, rows_checked=checked.rows_checked, findings=checked.findings
    )
    return response.model_dump_json().encode()


async def post_schema_check(
    deps: GraphDepsDep,
    body: Annotated[SchemaCheckRequest, Body(openapi_examples=SCHEMA_CHECK_BODY)],
) -> Response:
    deadline = _request_deadline(GRAPH_SCHEMA_CHECK_TIMEOUT_SECONDS)
    code_index = get_index()
    frozen = await frozen_schema(deps, code_index=code_index, deadline=deadline)
    catalogue = current_catalogue()
    un_served = catalogue.un_system_enabled
    plan = plan_reads(body.rows, lookup=frozen.lookup, un_served=un_served)
    try:
        async with asyncio.timeout(max(0.0, deadline - time.monotonic())):
            encoded = await run_dcp_read(
                deps.check_executor,
                _check_body,
                body.rows[: plan.row_count],
                reads=plan.ids,
                lookup=frozen.lookup,
                reader=deps.graph,
                code_index=code_index,
                catalogue=catalogue,
                un_served=un_served,
                generation=frozen.generation,
                deadline=deadline,
            )
    except DcpExecutorSaturated:
        raise SchemaCheckBusy() from None
    except GraphReadError as exc:
        raise SchemaReadFailed(exc) from exc
    except TimeoutError:
        error = GraphDeadlineExceededError("the schema check passed its deadline")
        raise SchemaReadFailed(error) from None
    return Response(content=encoded, media_type="application/json")


async def get_schema_node(
    dcid: Annotated[str, Path(openapi_examples=SCHEMA_NODE_DCID)],
    deps: GraphDepsDep,
    request: Request,
) -> Response:
    return (await frozen_node_view(deps, dcid)).respond(request)


async def get_schema_usage(deps: GraphDepsDep, request: Request) -> Response:
    return (await _frozen_usage(deps)).respond(request)


async def get_schema_usage_base(deps: GraphDepsDep, request: Request) -> Response:
    return (await _frozen_origin_usage(deps, "base")).respond(request)


async def get_schema_usage_un_system(deps: GraphDepsDep, request: Request) -> Response:
    return (await _frozen_origin_usage(deps, "un_system")).respond(request)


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
