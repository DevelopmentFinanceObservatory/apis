"""Version 1 Graph variables routes."""

from __future__ import annotations

import asyncio
from typing import Annotated

from fastapi import APIRouter, Query, Request, Response

from dfo_apis.graph.operations.members import (
    ListRequestInvalid,
    limit_openapi,
    page_limit,
)
from dfo_apis.graph.operations.variables import (
    _EXPOSED,
    _PAGE_CACHE,
    _PATH,
    _TABLE_NOT_MODIFIED_RESPONSE,
    _TABLE_PATH,
    _TABLE_RESPONSE,
    VARIABLES_PAGE_DEFAULT,
    VARIABLES_PAGE_MAX,
    FilterNotHeld,
    VariablesNotServed,
    VariablesPage,
    _check_filters,
    _origin,
    _page_json,
    _position,
    bind_variables,
    classify_variables_exception,
    variables_of,
)
from dfo_apis.graph.reads.deps import GraphDepsDep
from dfo_apis.graph.wire import cursor
from dfo_apis.graph.wire.openapi_examples import (
    VARIABLES_DATASET,
    VARIABLES_ORIGIN,
    VARIABLES_SOURCE,
)
from dfo_data_tools.indexes.series_coverage.served_variables import (
    ORIGIN_GROUPS,
)
from dfo_data_tools.platform.web.doors import DoorContribution, path_registry_endpoints


async def list_variables(
    request: Request,
    deps: GraphDepsDep,
    origin: Annotated[
        str | None,
        Query(
            description="keep one origin group's StatVars",
            json_schema_extra={"enum": list(ORIGIN_GROUPS)},
            openapi_examples=VARIABLES_ORIGIN,
        ),
    ] = None,
    source: Annotated[
        str | None,
        Query(
            description="keep the StatVars any Dataset of this source holds",
            openapi_examples=VARIABLES_SOURCE,
        ),
    ] = None,
    dataset: Annotated[
        str | None,
        Query(
            description="keep the StatVars this source-index entry holds",
            openapi_examples=VARIABLES_DATASET,
        ),
    ] = None,
    cursor_token: Annotated[str | None, Query(alias="cursor")] = None,
) -> Response:
    limit = page_limit(request, default=VARIABLES_PAGE_DEFAULT, maximum=VARIABLES_PAGE_MAX)
    bound = bind_variables(deps.coverage)
    variables = await variables_of(bound)
    named = (("origin", origin), ("source", source), ("dataset", dataset))
    binding = cursor.Binding(
        node=_PATH,
        relation="variables",
        projection=None,
        as_of=None,
        order="dcid",
        filters=tuple((name, value) for name, value in named if value is not None),
        # The table's digest covers the rows and every ref the filters accept, so a cursor from
        # another build, even one naming the same builds, refuses.
        listing=variables.digest,
    )
    # A cursor from another listing refuses before any filter is read, `origin` included, as
    # its filter can name a ref this listing lacks, so the client restarts the walk. The binding
    # has the raw `origin`.
    position = _position(cursor_token, binding)
    group = _origin(origin)
    _check_filters(bound, variables, source, dataset)
    encoded = await asyncio.to_thread(
        _page_json,
        variables,
        (group, source, dataset),
        binding=binding,
        after=position,
        limit=limit,
        built_from=bound.built_from,
        accept_encoding=", ".join(request.headers.getlist("accept-encoding")),
    )
    # Every gap is permanent, so the page is public with an `ETag`.
    response = encoded.respond(request, cache_control=_PAGE_CACHE)
    response.headers["Access-Control-Expose-Headers"] = _EXPOSED
    return response


async def get_variables_table(request: Request, deps: GraphDepsDep) -> Response:
    """The Parquet table of every StatVar Search serves, under the weak `ETag` of its digest,
    the sha256 hex of its identity bytes. An `If-None-Match` naming the digest answers 304.
    The body and its digest arrive in one response, so no request can meet an instance on
    another build."""
    variables = await variables_of(bind_variables(deps.coverage))
    response = variables.table.respond(request)
    response.headers["Access-Control-Expose-Headers"] = _EXPOSED
    return response


def build_variables_door() -> DoorContribution:
    """The variables routes, both public paths. Their literal paths sit apart from the node
    route's. The table route refuses only `not_found`, a platform code, so it binds no registry
    endpoint."""
    router = APIRouter()
    # `response_model` documents the response body in OpenAPI. The handler's response passes
    # through.
    router.add_api_route(
        _PATH,
        list_variables,
        methods=["GET"],
        response_model=VariablesPage,
        openapi_extra=limit_openapi(default=VARIABLES_PAGE_DEFAULT, maximum=VARIABLES_PAGE_MAX),
    )
    router.add_api_route(
        _TABLE_PATH,
        get_variables_table,
        methods=["GET"],
        response_class=Response,
        responses={200: _TABLE_RESPONSE, 304: _TABLE_NOT_MODIFIED_RESPONSE},
    )
    return DoorContribution(
        router=router,
        registry_endpoints=path_registry_endpoints(router, {_PATH: "graph.variables"}),
        classify=classify_variables_exception,
        public_paths=frozenset((_PATH, _TABLE_PATH)),
        exception_types=(ListRequestInvalid, FilterNotHeld, VariablesNotServed),
        exception_exemplars=(
            ListRequestInvalid("/cursor", "exemplar"),
            FilterNotHeld("/source", "exemplar/dcid"),
            VariablesNotServed(),
        ),
    )
