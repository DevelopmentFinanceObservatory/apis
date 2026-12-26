"""Graph Explorer reads shared by the public schema and the website."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence

from fastapi import Request, Response
from fastapi.responses import JSONResponse

from dfo_apis.graph.config import (
    GRAPH_SCHEMA_CHECK_TIMEOUT_SECONDS,
)
from dfo_apis.graph.operations.schema import (
    SchemaCheckBusy,
    SchemaReadFailed,
    _frozen_origin_usage,
    _frozen_usage,
    _request_deadline,
    frozen_node_view,
    frozen_schema,
    frozen_un_terms,
)
from dfo_apis.graph.operations.schema_search import (
    SearchKey,
    SearchQuery,
    _search,
)
from dfo_apis.graph.reader import GraphNodeReader
from dfo_apis.graph.reads.deps import (
    DcpExecutorSaturated,
    GraphDeps,
    GraphDepsNotSet,
    run_dcp_read,
)
from dfo_apis.graph.schema.schema_check import SchemaLookup, check_rows, plan_reads
from dfo_apis.graph.schema.schema_models import (
    SchemaCheckRequest,
    SchemaCheckResponse,
    SchemaCheckRow,
)
from dfo_data_tools.datacommons.graph.errors import (
    GraphDeadlineExceededError,
    GraphReadError,
)
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.binding.release import served_content_key
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue


async def get_schema(deps: GraphDeps, request: Request) -> Response:
    frozen = await frozen_schema(deps, code_index=get_index(), deadline=_request_deadline())
    return frozen.document.respond(request)


async def get_schema_terms(deps: GraphDeps, request: Request) -> Response:
    frozen = await frozen_schema(deps, code_index=get_index(), deadline=_request_deadline())
    return frozen.terms.respond(request)


async def get_un_schema_terms(deps: GraphDeps, request: Request) -> Response:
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


async def post_schema_check(deps: GraphDeps, body: SchemaCheckRequest) -> Response:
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


async def get_schema_node(dcid: str, deps: GraphDeps, request: Request) -> Response:
    return (await frozen_node_view(deps, dcid)).respond(request)


async def get_schema_usage(deps: GraphDeps, request: Request) -> Response:
    return (await _frozen_usage(deps)).respond(request)


async def get_schema_usage_base(deps: GraphDeps, request: Request) -> Response:
    return (await _frozen_origin_usage(deps, "base")).respond(request)


async def get_schema_usage_un_system(deps: GraphDeps, request: Request) -> Response:
    return (await _frozen_origin_usage(deps, "un_system")).respond(request)


async def get_schema_search(
    deps: GraphDeps, request: Request, q: SearchQuery, base: bool, un: bool
) -> JSONResponse:
    started = time.monotonic()
    search = deps.schema_search
    if search is None:
        raise GraphDepsNotSet()
    await deps.generation.refresh_if_stale()
    catalogue = current_catalogue()
    reads_un = un and catalogue.un_system_enabled
    key = SearchKey(
        stamp=deps.generation.stamp().key,
        un_stamp=search.un_generation.stamp().key if reads_un else None,
        release=served_content_key(),
        origin_catalogue=catalogue.build_id,
        un_system_enabled=catalogue.un_system_enabled,
        query=q,
        base=base,
        un=un,
    )
    answer = search.cache.get(key)
    if answer is None:
        answer = await _search(deps, search, request, q, base=base, un=un, started=started)
        if not answer.unavailable:
            search.cache.put(key, answer)
    return JSONResponse(answer.model_dump(mode="json"))
