"""`/v2` on the composed app: mounted only by its settings, behind the platform's outer
layers, and with its lifespan inside the app's."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import dfo_apis.app as dfo_apis_app
from dfo_apis.v2.mount import RouteGroup, build_v2_app, mount_v2

_SETTINGS = ("DFO_V2_MOUNT_SERVICE", "DFO_V2_MOUNT_DATASETS", "DFO_V2_MOUNT_JOBS")


@pytest.fixture
def composed(monkeypatch: pytest.MonkeyPatch):
    """`create_app` with a fake Search surface and no `/v2` setting on."""
    from search.engine.app import search_surface
    from tests.apis.search.support._fake_sdmx import FakeSdmxClient
    from tests.fixtures import FakeGraph, FakeLLM

    def _fake_search_surface(**kwargs: object):
        return search_surface(
            graph=FakeGraph(), llm=FakeLLM(), sdmx=FakeSdmxClient(observations={}, availability={})
        )

    monkeypatch.setattr(dfo_apis_app, "search_surface", _fake_search_surface)
    for name in (*_SETTINGS, "DFO_WORKER_SURFACE", "DFO_WARM_BEFORE_READY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DFO_BUILD_COMMIT", "c0ffee")
    return dfo_apis_app.create_app


def test_the_service_group_answers_behind_the_platform_layers_only_when_set(
    composed, monkeypatch: pytest.MonkeyPatch
) -> None:
    unmounted = TestClient(composed()).get("/v2/openapi.json")
    assert unmounted.status_code == 404
    assert "action" not in unmounted.json()

    monkeypatch.setenv("DFO_V2_MOUNT_SERVICE", "true")
    client = TestClient(composed())
    for path in ("/v2", "/v2/openapi.json"):
        response = client.get(path)
        assert response.status_code == 200
        assert response.headers["x-dfo-commit"] == "c0ffee"
        assert "etag" in response.headers
    refused = client.post("/v2")
    assert refused.status_code == 405
    assert refused.json()["code"] == "method_not_allowed"
    assert refused.headers["x-dfo-commit"] == "c0ffee"
    # v1 keeps its own routes and envelope beside /v2.
    assert client.get("/codes/request_invalid").status_code == 200


def test_any_origin_reads_the_service_and_openapi_documents_and_the_rate_headers(
    composed, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DFO_CORS_ORIGINS", raising=False)
    monkeypatch.setenv("DFO_V2_MOUNT_SERVICE", "true")
    client = TestClient(composed())
    origin = {"Origin": "https://elsewhere.example"}
    for path in ("/v2", "/v2/openapi.json"):
        read = client.get(path, headers=origin)
        assert read.status_code == 200
        assert read.headers["access-control-allow-origin"] == "*"
        exposed = {
            name.strip().lower()
            for name in read.headers["access-control-expose-headers"].split(",")
        }
        assert {"x-ratelimit-limit", "x-ratelimit-remaining", "x-ratelimit-reset"} <= exposed
        again = client.get(path, headers={**origin, "If-None-Match": read.headers["etag"]})
        assert again.status_code == 304
        assert again.headers["access-control-allow-origin"] == "*"
        preflight = client.options(
            path,
            headers={
                **origin,
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "if-none-match",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers["access-control-allow-origin"] == "*"


def test_another_group_alone_leaves_the_service_routes_unmounted(
    composed, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DFO_V2_MOUNT_DATASETS", "1")
    response = TestClient(composed()).get("/v2")
    assert response.status_code == 404
    assert response.json()["code"] == "not_found"
    assert response.headers["x-dfo-commit"] == "c0ffee"


def test_the_v2_lifespan_runs_inside_the_app_lifespan() -> None:
    events: list[str] = []

    def recording(name: str):
        @asynccontextmanager
        async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
            events.append(f"{name} enter")
            yield
            events.append(f"{name} exit")

        return lifespan

    app = FastAPI(lifespan=recording("app"))
    v2 = build_v2_app([RouteGroup.SERVICE], release_id=lambda: None)
    v2.router.lifespan_context = recording("v2")
    mount_v2(app, v2)
    with TestClient(app) as client:
        assert client.get("/v2").status_code == 200
    assert events == ["app enter", "v2 enter", "v2 exit", "app exit"]
