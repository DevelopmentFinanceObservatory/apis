"""`/v2` on the composed app: mounted only by its settings, behind the platform's outer
layers, and with its lifespan inside the app's."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import dfo_apis.app as dfo_apis_app
import dfo_apis.search.runtime.config as search_config
import dfo_apis.v2.mount as v2_mount
import search.engine.app as search_app
from dfo_apis.v2.limits.prices import PRICES, UnpricedModel
from dfo_apis.v2.mount import RouteGroup, build_v2_app, mount_v2
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.search import bound_search_deps
from dfo_data_tools.platform.generation.fake import FakeGeneration
from search.engine.deps import SEARCH_DEPS_SLOT, SearchDeps, SearchDepsCell
from tests.apis.v2.support import fake_graph_checks

_SETTINGS = (
    "DFO_V2_MOUNT_SERVICE",
    "DFO_V2_MOUNT_DATASETS",
    "DFO_V2_MOUNT_JOBS",
    "DFO_V2_MOUNT_SEARCH",
)


class _CountedGeneration(FakeGeneration):
    def __init__(self) -> None:
        super().__init__()
        self.refreshes = 0

    async def refresh_if_stale(self, *, timeout_s: float = 1.0) -> None:
        self.refreshes += 1


@pytest.fixture
def composed(monkeypatch: pytest.MonkeyPatch):
    """`create_app` with a fake Search surface and no `/v2` setting on."""
    from search.engine.app import search_surface
    from tests.apis.search.support._fake_sdmx import FakeSdmxClient
    from tests.fixtures import FakeGraph, FakeLLM, make_resolver

    def _fake_search_surface(**kwargs: object):
        graph = FakeGraph()
        return search_surface(
            graph=graph,
            resolver=make_resolver(graph),
            llm=FakeLLM(),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            skills_index=object(),  # type: ignore[arg-type]  # read by no route these tests call
            generation=_CountedGeneration(),
            deps_cell=kwargs.get("deps_cell"),  # type: ignore[arg-type]
        )

    monkeypatch.setattr(dfo_apis_app, "search_surface", _fake_search_surface)
    for name in (*_SETTINGS, "DFO_WORKER_SURFACE", "DFO_WARM_BEFORE_READY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DFO_BUILD_COMMIT", "c0ffee")
    return dfo_apis_app.create_app


def _checked_by_fake_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    """Have the composed app's `/v2` build pass the empty graph's edit checks by name, since
    `composed` runs no Datasets surface for the search group's default checks."""
    build = v2_mount.build_v2_app

    def checked(*args, **kwargs):
        return build(*args, edit_checks=fake_graph_checks(), **kwargs)

    monkeypatch.setattr(v2_mount, "build_v2_app", checked)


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


def test_the_search_group_reads_the_bundle_the_search_lifespan_sets(
    composed, monkeypatch: pytest.MonkeyPatch
) -> None:
    _checked_by_fake_graph(monkeypatch)
    cells: list[SearchDepsCell | None] = []
    build = v2_mount.build_v2_app

    def recording_build(*args, **kwargs):
        cells.append(kwargs.get("search_deps"))
        return build(*args, **kwargs)

    # The Search surface's request scope, which v1 Search requests bind, records each entry.
    scoped: list[bool] = []
    request_scope = search_app._request_scope

    def recording_scope(*args):
        scoped.append(True)
        return request_scope(*args)

    monkeypatch.setattr(search_app, "_request_scope", recording_scope)
    monkeypatch.setattr(v2_mount, "build_v2_app", recording_build)
    monkeypatch.setenv("DFO_V2_MOUNT_SEARCH", "true")
    app = composed()
    (cell,) = cells
    assert cell is not None
    assert not cell.is_set

    async def bind_one_request() -> SearchDeps:
        async with bound_search_deps(cell) as deps:
            return deps

    with TestClient(app) as client:
        assert client.get("/api/search/json-schema").status_code == 200
        assert scoped == [True]
        published = getattr(app.state, SEARCH_DEPS_SLOT.name)
        assert cell.get() is published
        refreshes = published.generation.refreshes
        assert asyncio.run(bind_one_request()) is published
        assert scoped == [True, True]
        assert published.generation.refreshes == refreshes + 1
        # The group declares no route yet.
        response = client.get("/v2/answers")
        assert (response.status_code, response.json()["code"]) == (404, "not_found")
    assert not cell.is_set


def test_the_search_group_refuses_to_start_with_an_unpriced_configured_model(
    composed, monkeypatch: pytest.MonkeyPatch
) -> None:
    _checked_by_fake_graph(monkeypatch)
    monkeypatch.delitem(PRICES, search_config.settings().engine_model)
    monkeypatch.setenv("DFO_V2_MOUNT_SEARCH", "true")
    with pytest.raises(UnpricedModel), TestClient(composed()):
        pass


def test_the_search_group_is_unmounted_without_its_setting(
    composed, monkeypatch: pytest.MonkeyPatch
) -> None:
    cells: list[SearchDepsCell | None] = []
    build = v2_mount.build_v2_app

    def recording_build(*args, **kwargs):
        cells.append(kwargs.get("search_deps"))
        return build(*args, **kwargs)

    monkeypatch.setattr(v2_mount, "build_v2_app", recording_build)
    monkeypatch.setenv("DFO_V2_MOUNT_SERVICE", "true")
    with TestClient(composed()) as client:
        assert client.get("/v2").status_code == 200
    assert cells == [None]


def test_the_search_group_refuses_to_build_without_the_search_cell() -> None:
    with pytest.raises(RuntimeError, match="search group"):
        build_v2_app([RouteGroup.SEARCH])


@pytest.mark.parametrize(
    "datasets",
    [
        None,
        # A stand-in with the members a runtime's checks read is no Datasets runtime.
        SimpleNamespace(store=object(), definition_deps=lambda: None),
    ],
    ids=["no-runtime", "runtime-stand-in"],
)
def test_the_search_group_refuses_to_build_without_a_datasets_runtime_or_edit_checks(
    datasets,
) -> None:
    with pytest.raises(RuntimeError, match="edit checks"):
        build_v2_app([RouteGroup.SEARCH], search_deps=SearchDepsCell(), datasets=datasets)


def test_the_composed_search_group_refuses_to_build_without_the_datasets_surface(
    composed, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DFO_V2_MOUNT_SEARCH", "true")
    with pytest.raises(RuntimeError, match="edit checks"):
        composed()


def test_the_search_group_fails_startup_before_the_search_lifespan_set_its_cell() -> None:
    v2 = build_v2_app(
        [RouteGroup.SEARCH], search_deps=SearchDepsCell(), edit_checks=fake_graph_checks()
    )
    with pytest.raises(RuntimeError, match="search group"), TestClient(v2):
        pass


def test_a_search_request_on_an_unset_cell_answers_service_unavailable() -> None:
    async def bind() -> None:
        async with bound_search_deps(SearchDepsCell()):
            pass

    with pytest.raises(ProblemError) as raised:
        asyncio.run(bind())
    assert raised.value.code == "service_unavailable"
