"""Version 1 Graph sources routes."""

from __future__ import annotations

import asyncio
from typing import Annotated

from fastapi import APIRouter, Path, Request, Response

from dfo_apis.graph.config import GRAPH_NODE_TIMEOUT_SECONDS
from dfo_apis.graph.doors import routing
from dfo_apis.graph.nodes.source_models import (
    SourceCatalogue,
    SourceDocumentation,
)
from dfo_apis.graph.operations.node import DcidTooLong
from dfo_apis.graph.operations.resolve import ResolveFailure, resolve_failure
from dfo_apis.graph.operations.sources import (
    _packaged_registry,
    frozen_source_catalogue,
    read_source_documentation,
    sources_failure,
)
from dfo_apis.graph.reads.deps import GraphDepsDep
from dfo_apis.graph.wire.openapi_examples import DOCUMENTATION_DCID
from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError, GraphReadError
from dfo_data_tools.indexes.binding.catalogue import (
    current_catalogue,
)
from dfo_data_tools.materialise.reads.provenance_doc import (
    NotASourceNode,
    SourceDocumentNotFound,
    TooManyChildProvenances,
)
from dfo_data_tools.platform.web.doors import DoorContribution, path_registry_endpoints
from dfo_data_tools.platform.web.refusal import TIMEOUT_DEFAULT
from dfo_data_tools.platform.web.static_response import (
    gapped_public_json,
)
from dfo_data_tools.platform.wire.problem import ProblemSpec


def classify_sources_exception(exc: BaseException) -> ProblemSpec | None:
    failure = sources_failure(exc)
    if isinstance(failure, SourceDocumentNotFound):
        return ProblemSpec(
            status=404, code="node_not_held", detail=str(failure), pointer="/dcid", retryable=False
        )
    if isinstance(failure, NotASourceNode):
        return ProblemSpec(
            status=400,
            code="request_invalid",
            detail=str(failure),
            pointer="/dcid",
            retryable=False,
        )
    if isinstance(failure, TooManyChildProvenances):
        return ProblemSpec(
            status=503,
            code="service_unavailable",
            detail=str(failure),
            retryable=False,
            log=f"Graph sources door refused a truncated child set: {failure}",
        )
    if isinstance(failure, GraphDeadlineExceededError):
        return ProblemSpec(
            status=TIMEOUT_DEFAULT.status,
            code=TIMEOUT_DEFAULT.code,
            detail="the request's deadline expired during the graph documentation read; retry",
            retryable=TIMEOUT_DEFAULT.retryable,
        )
    if isinstance(failure, GraphReadError):
        client = resolve_failure(failure) is ResolveFailure.UPSTREAM_CLIENT
        return ProblemSpec(
            status=502 if client else 503,
            code="upstream_error" if client else "service_unavailable",
            retryable=True,
            log=f"Graph sources door's DCP read failed: {failure}",
            log_traceback=True,
        )
    return None


async def get_documentation(
    dcid: Annotated[str, Path(openapi_examples=DOCUMENTATION_DCID)],
    deps: GraphDepsDep,
    request: Request,
) -> Response:
    if len(dcid) > routing.DCID_MAX_LENGTH:
        raise DcidTooLong(len(dcid))
    documentation, transient_gap = await asyncio.wait_for(
        read_source_documentation(deps, dcid), timeout=GRAPH_NODE_TIMEOUT_SECONDS
    )
    return gapped_public_json(
        documentation.model_dump(mode="json"), request, transient_gap=transient_gap
    )


async def list_sources(request: Request) -> Response:
    # This literal route does not make any graph reads.
    return frozen_source_catalogue(current_catalogue().build_id).respond(request)


def build_sources_door() -> DoorContribution:
    # Load the registry now, so an invalid one fails startup rather than the first request.
    _packaged_registry()
    router = APIRouter()
    # `response_model` documents the response body in OpenAPI.
    router.add_api_route(
        "/api/graph/documentation/{dcid:dcid}",
        get_documentation,
        methods=["GET"],
        response_model=SourceDocumentation,
    )
    router.add_api_route(
        "/api/graph/sources",
        list_sources,
        methods=["GET"],
        response_model=SourceCatalogue,
    )
    return DoorContribution(
        router=router,
        registry_endpoints=path_registry_endpoints(
            router, {"/api/graph/documentation/{dcid:dcid}": "graph.documentation"}
        ),
        classify=classify_sources_exception,
        exception_types=(
            SourceDocumentNotFound,
            NotASourceNode,
            TooManyChildProvenances,
            GraphDeadlineExceededError,
            GraphReadError,
        ),
        exception_exemplars=(
            SourceDocumentNotFound("exemplar/dcid"),
            NotASourceNode("exemplar/dcid", ("Country",)),
            TooManyChildProvenances("exemplar/dataset"),
            GraphDeadlineExceededError("exemplar"),
            GraphReadError("exemplar", upstream_status=502),
        ),
    )
