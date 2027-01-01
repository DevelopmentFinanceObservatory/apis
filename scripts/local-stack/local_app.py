"""The dfo-apis app for the local stack: Datasets, Presentation and `/v2` without Search or Cloud
Tasks, which need live services.

It accepts unsigned test-account tokens, so it must never listen beyond this machine.

Serve with `uvicorn --factory local_app:create_app --app-dir scripts/local-stack`.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Mapping

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from in_process_tasks import InProcessTaskClient
from upstream import coverage, graph_nodes, graph_reader, load_fixture, node_reply, sdmx_client

from dfo_apis.app import DatasetsLink, build_presentation_surface, datasets_link, v2_route_groups
from dfo_apis.datasets.admission.classes import install_class_admission
from dfo_apis.datasets.doors.surface import datasets_surface
from dfo_apis.stores.artifacts.signing import STORAGE_EMULATOR_ENV, emulator_media_path
from dfo_apis.v2.mount import RouteGroup, build_v2_app, mount_v2
from dfo_data_tools.indexes.binding.release import bound_served_release
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.platform.runtime.config import parse_cors_origins
from dfo_data_tools.platform.web.app import create_app as platform_create_app
from dfo_data_tools.release.serving.service import get_release_service
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import fake_catalogue_service
from tests.service_accounts import serve_local_accounts


def build_local_v2(datasets: DatasetsLink) -> FastAPI:
    """Without the search group, which needs the Search surface."""
    groups = [RouteGroup(group) for group in v2_route_groups()]
    return build_v2_app(
        [group for group in groups if group is not RouteGroup.SEARCH],
        datasets_deps=datasets.cell,
        allowed_origins=parse_cors_origins(),
    )


def create_app() -> FastAPI:
    if not os.environ.get(STORAGE_EMULATOR_ENV):
        raise RuntimeError(
            f"{STORAGE_EMULATOR_ENV} is unset; the local stack serves the GCS emulator"
        )
    serve_local_accounts()
    rate_cache = RateTableCache()
    datasets = datasets_link()
    fixture = load_fixture()
    # The coverage index reads the code index of the served release.
    with bound_served_release(get_release_service()):
        fixture_coverage = coverage(fixture)
    surfaces = [
        datasets_surface(
            graph=graph_reader(fixture),
            sdmx=sdmx_client(fixture),
            coverage=fixture_coverage,
            catalogue=fake_catalogue_service(),
            rate_cache=rate_cache,
            task_client=InProcessTaskClient(datasets.cell),
            deps_cell=datasets.cell,
        ),
        build_presentation_surface(rate_cache, datasets=datasets),
    ]
    app = platform_create_app(
        surfaces, cors_origins=parse_cors_origins(), title="DFO APIs (local stack)", version="1.0"
    )
    mount_v2(app, build_local_v2(datasets))
    install_class_admission(app)
    nodes = graph_nodes(fixture)

    async def graph_node(request: Request) -> JSONResponse:
        payload: Mapping[str, object] = await request.json()
        return JSONResponse(node_reply(nodes, payload))

    app.add_api_route(
        "/local-stack/graph/core/api/v2/node",
        graph_node,
        methods=["POST"],
        include_in_schema=False,
    )
    app.add_api_route(
        "/download/storage/v1/b/{bucket}/o/{name:path}",
        download,
        methods=["GET"],
        include_in_schema=False,
    )
    return app


async def download(bucket: str, name: str, request: Request) -> Response:
    """Stream the emulator's object with the content type and disposition the link names."""
    emulator = os.environ[STORAGE_EMULATOR_ENV].rstrip("/")
    client = httpx.AsyncClient()
    upstream = await client.send(
        client.build_request(
            "GET", emulator + emulator_media_path(bucket=bucket, object_name=name)
        ),
        stream=True,
    )
    if upstream.status_code != 200:
        body = await upstream.aread()
        await upstream.aclose()
        await client.aclose()
        return Response(
            body,
            status_code=upstream.status_code,
            media_type=upstream.headers.get("content-type"),
        )
    params = request.query_params
    headers = {
        "content-type": params.get("response-content-type")
        or upstream.headers.get("content-type", "application/octet-stream")
    }
    if disposition := params.get("response-content-disposition"):
        headers["content-disposition"] = disposition

    async def chunks() -> AsyncIterator[bytes]:
        try:
            async for chunk in upstream.aiter_bytes():
                yield chunk
        finally:
            await upstream.aclose()
            await client.aclose()

    return StreamingResponse(chunks(), headers=headers)
