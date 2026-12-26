"""Warm a candidate revision with fixed reads. No probe accepts input or returns data."""

from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Response

from dfo_apis.graph.operations import explorer
from dfo_apis.graph.operations.schema import (
    SCHEMA_RETRY_AFTER_SECONDS,
    SchemaBuildExpired,
    SchemaBuildPending,
    SchemaReadFailed,
    UnOriginNotServed,
)
from dfo_apis.graph.reads.deps import GraphDeps, GraphDepsCell, GraphDepsNotSet
from dfo_apis.search.models.stated_scope import StatedScopeRequest
from dfo_data_tools.platform.web.static_response import FrozenJSON
from search.engine.stated_scopes import read_scopes


def _status(ready: bool) -> Response:
    headers = {"Cache-Control": "no-store"}
    if not ready:
        headers["Retry-After"] = str(SCHEMA_RETRY_AFTER_SECONDS)
    return Response(status_code=200 if ready else 503, headers=headers)


def install_readiness_probes(app: FastAPI, graph: GraphDepsCell) -> None:
    """Use the same bound Graph release and caches as the protected Explorer reads."""

    async def document(read: Callable[[GraphDeps], Awaitable[FrozenJSON]]) -> Response:
        try:
            runtime = graph.get()
            with runtime.request_scope():
                body = await read(runtime.deps)
        except (GraphDepsNotSet, SchemaBuildPending, SchemaBuildExpired, SchemaReadFailed):
            return _status(False)
        return _status(bool(body.identity))

    @app.get("/readyz/v2/schema", include_in_schema=False)
    async def schema() -> Response:
        return await document(explorer.get_schema)

    @app.get("/readyz/v2/un-terms", include_in_schema=False)
    async def un_terms() -> Response:
        try:
            return await document(explorer.get_un_schema_terms)
        except UnOriginNotServed:
            # A deployment without the UN origin has no terms document to build.
            return _status(True)

    @app.get("/readyz/v2/stated-scope", include_in_schema=False)
    def stated_scope() -> Response:
        result = read_scopes(StatedScopeRequest(texts=["total US ODA"]))
        return _status(len(result.readings) == 1 and result.readings[0].total is True)
