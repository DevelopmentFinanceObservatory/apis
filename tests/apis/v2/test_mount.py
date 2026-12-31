"""`/v2` on the composed app: mounted only by its settings, behind the platform's outer
layers, and with its lifespan inside the app's."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest
from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

import dfo_apis.app as dfo_apis_app
import dfo_apis.search.runtime.config as search_config
import dfo_apis.v2.mount as v2_mount
import search.engine.app as search_app
from dfo_apis.datasets.admission.principals import Grant, Principals
from dfo_apis.v2.access import scope_challenge
from dfo_apis.v2.limits.prices import PRICES, UnpricedModel
from dfo_apis.v2.mount import (
    CITATION_PREFIX,
    GRAPH_PREFIX,
    PRESENTATION_PREFIX,
    RouteGroup,
    build_v2_app,
    mount_v2,
    operation_prefixes,
)
from dfo_apis.v2.problems import ProblemError, include_routes, install_problem_handlers
from dfo_apis.v2.search import bound_search_deps
from dfo_data_tools.platform.generation.fake import FakeGeneration
from dfo_data_tools.platform.telemetry.timings import record_elapsed
from search.engine.deps import SEARCH_DEPS_SLOT, SearchDeps, SearchDepsCell
from tests.apis.v2.support import WITH_V1, fake_graph_checks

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
    return lambda: dfo_apis_app.create_app()


def _checked_by_fake_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    """Have the composed app's `/v2` build pass the empty graph's edit checks by name, since
    `composed` runs no Datasets surface for the search group's default checks."""
    build = v2_mount.build_v2_app

    def checked(*args, **kwargs):
        return build(*args, edit_checks=fake_graph_checks(), **kwargs)

    monkeypatch.setattr(v2_mount, "build_v2_app", checked)


@pytest.mark.conformance_exempt("the v2 group is unmounted, so v1 answers its paths")
def test_the_service_group_is_unmounted_without_its_setting(composed) -> None:
    unmounted = TestClient(composed()).get("/v2/openapi.json")
    assert unmounted.status_code == 404
    assert "action" not in unmounted.json()


def test_the_service_group_answers_behind_the_platform_layers_only_when_set(
    composed, monkeypatch: pytest.MonkeyPatch
) -> None:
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

    # The Search surface's request scope records the v2 binding.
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
        assert client.get("/api/search/json-schema").status_code == (200 if WITH_V1 else 404)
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


def test_the_search_group_refuses_to_start_with_a_caller_fraction_out_of_bounds(
    composed, monkeypatch: pytest.MonkeyPatch
) -> None:
    _checked_by_fake_graph(monkeypatch)
    monkeypatch.setenv("DFO_V2_MOUNT_SEARCH", "true")
    monkeypatch.setenv("DFO_SPEND_CALLER_FRACTION", "1.5")
    with pytest.raises(ValidationError, match="caller_fraction"), TestClient(composed()):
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


@pytest.mark.parametrize("opens", [False, True])
def test_startup_loads_the_identity_rules_before_the_first_request(
    monkeypatch: pytest.MonkeyPatch, opens: bool
) -> None:
    """The first reader of a new instance would otherwise wait for the load, whether or not the
    process stores new version 2 definitions. The test session loads the rules too, so only the
    call shows it."""
    loads: list[int] = []
    monkeypatch.setattr(v2_mount.identity_runtime, "opens_new_definitions", lambda: opens)
    monkeypatch.setattr(v2_mount.identity_runtime, "runtime_rules", lambda: loads.append(1))
    with TestClient(build_v2_app([RouteGroup.SERVICE])):
        assert loads == [1]


def test_a_search_request_on_an_unset_cell_answers_service_unavailable() -> None:
    async def bind() -> None:
        async with bound_search_deps(SearchDepsCell()):
            pass

    with pytest.raises(ProblemError) as raised:
        asyncio.run(bind())
    assert raised.value.code == "service_unavailable"


_OPERATIONS = (
    "/internal/presentation/catalogue",
    "/internal/presentation/components/cmp_1/drawing",
    "/internal/presentation/components/comp_1/legacy",
    "/internal/presentation/datasets/ds_1/versions/cv_1/drawing",
    "/internal/graph/nodes",
    "/internal/graph/names",
    "/internal/graph/codes",
)
_CITATIONS = ("/v/cv_1", "/v/cv_1/data")
_RUN = "/internal/datasets/operations/{operation_id}/run"


def _stand_in(groups: list[RouteGroup]) -> TestClient:
    """A composed app over a stand-in `/v2` app that serves the first-party operations and
    claims the prefixes `groups` claim, beside an outer app with the worker's run route, the
    components sample path and a catch-all."""
    v2 = FastAPI()
    install_problem_handlers(v2)
    v2.state.private_paths = frozenset({"/internal/components/sample"})
    v2.state.private_prefixes = operation_prefixes(groups)
    for path in (*_OPERATIONS, *_CITATIONS, "/internal/components/sample"):
        v2.add_api_route(path, lambda: {"by": "v2"})
    outer = FastAPI()
    outer.add_api_route(_RUN, lambda operation_id: {"by": "outer"}, methods=["POST"])
    outer.add_api_route("/{rest:path}", lambda rest: {"by": "outer"})
    mount_v2(outer, v2)
    return TestClient(outer)


@pytest.mark.conformance_exempt("a stand-in /v2 app answers {'by': ...} on the operation paths")
def test_the_first_party_operations_reach_the_v2_app() -> None:
    client = _stand_in([RouteGroup.SERVICE, RouteGroup.GRAPH])
    for path in _OPERATIONS:
        assert client.get(path).json() == {"by": "v2"}, path


@pytest.mark.parametrize(
    "path", ["/internal/presentation/other", "/internal/graph/nodes/extra", "/internal/graph/"]
)
def test_an_unknown_path_under_a_claimed_prefix_is_the_v2_apps_404(path: str) -> None:
    response = _stand_in([RouteGroup.COMPONENTS, RouteGroup.GRAPH]).get(path)
    assert response.status_code == 404
    assert response.json()["code"] == "not_found"


def test_every_other_internal_path_reaches_what_it_reaches_today() -> None:
    client = _stand_in([RouteGroup.SERVICE, RouteGroup.GRAPH])
    assert client.post("/internal/datasets/operations/op_1/run").json() == {"by": "outer"}
    assert client.get("/internal/components/sample").json() == {"by": "v2"}
    for path in (
        "/internal/components/other",
        "/internal/presentationx",
        "/internal/graph",
        "/internal/refresh",
    ):
        assert client.get(path).json() == {"by": "outer"}, path


@pytest.mark.conformance_exempt("a stand-in /v2 app answers {'by': ...} on the operation paths")
def test_the_operations_are_unreachable_with_their_groups_unmounted() -> None:
    client = _stand_in([RouteGroup.SEARCH, RouteGroup.JOBS])
    for path in _OPERATIONS:
        assert client.get(path).json() == {"by": "outer"}, path
    graph_only = _stand_in([RouteGroup.GRAPH])
    assert graph_only.get("/internal/presentation/catalogue").json() == {"by": "outer"}
    assert graph_only.get("/internal/graph/nodes").json() == {"by": "v2"}


@pytest.mark.parametrize(
    ("groups", "prefixes"),
    [
        ([RouteGroup.SERVICE], {PRESENTATION_PREFIX}),
        (
            [RouteGroup.DATASETS],
            {PRESENTATION_PREFIX, CITATION_PREFIX, "/internal/datasets/records/"},
        ),
        ([RouteGroup.COMPONENTS], {PRESENTATION_PREFIX}),
        ([RouteGroup.GRAPH], {GRAPH_PREFIX}),
        ([RouteGroup.SEARCH, RouteGroup.JOBS], {"/internal/search/"}),
    ],
)
def test_each_group_claims_the_prefix_of_its_operations(groups, prefixes) -> None:
    assert operation_prefixes(groups) == prefixes


@pytest.mark.conformance_exempt("a stand-in /v2 app answers {'by': ...} on the operation paths")
def test_the_citation_links_reach_the_v2_app_while_the_datasets_group_mounts() -> None:
    client = _stand_in([RouteGroup.DATASETS])
    for path in _CITATIONS:
        assert client.get(path).json() == {"by": "v2"}, path
    for path in ("/v/", "/v/cv_1/other", "/v/cv_1/data/more"):
        response = client.get(path)
        assert response.status_code == 404, path
        assert response.json()["code"] == "not_found"
    for path in ("/v", "/vx/cv_1", "/v2x", "/static/v/cv_1"):
        assert client.get(path).json() == {"by": "outer"}, path
    unmounted = _stand_in([RouteGroup.SERVICE, RouteGroup.COMPONENTS, RouteGroup.GRAPH])
    for path in _CITATIONS:
        assert unmounted.get(path).json() == {"by": "outer"}, path


def test_the_operation_routers_join_by_name_while_their_groups_mount(monkeypatch) -> None:

    def router(name: str, _deps: object) -> APIRouter:
        built = APIRouter()
        built.add_api_route(f"/internal/presentation/{name}", lambda: name)
        return built

    monkeypatch.setattr(v2_mount, "operation_router", router)
    app = FastAPI()
    deps = v2_mount.OperationDeps(
        cell=v2_mount.RuntimeCell(),
        presentation=lambda: None,
        legacy_frames=lambda: None,
        graph_deps=None,
    )
    v2_mount.include_operations(
        app, [RouteGroup.SERVICE, RouteGroup.DATASETS], deps, names=list(v2_mount._OPERATION_GROUPS)
    )
    assert {route.path for route in app.state.offered_routes} == {
        "/internal/presentation/catalogue",
        "/internal/presentation/dataset_drawing",
        "/internal/presentation/records",
        "/internal/presentation/stored_files",
        "/internal/presentation/citation",
    }


def test_a_route_whose_body_fastapi_would_parse_unchecked_is_not_included() -> None:
    router = APIRouter()
    router.add_api_route("/v2/later", lambda: None, methods=["POST"])
    include_routes(FastAPI(), router)

    def declared(body: dict[str, str]) -> None: ...

    router.add_api_route("/v2/later", declared, methods=["POST"])
    with pytest.raises(ValueError, match="/v2/later"):
        include_routes(FastAPI(), router)


def test_the_built_v2_app_claims_its_groups_prefixes() -> None:
    v2 = build_v2_app([RouteGroup.SERVICE], release_id=lambda: None)
    assert v2.state.private_prefixes == {PRESENTATION_PREFIX}


_RELEASE = "9f2c5e1a7b3d48e6a0c1d2e3f4a5b6c7d8e9f0a1b2c3d4e5f6a7b8c9d0e1f2a3"


def _probed() -> FastAPI:
    v2 = build_v2_app([RouteGroup.SERVICE], release_id=lambda: _RELEASE)

    def unauthenticated() -> None:
        raise ProblemError("unauthenticated")

    def over_the_cap() -> None:
        raise ProblemError("unauthenticated", headers=scope_challenge("builds"))

    def spent() -> None:
        record_elapsed("ledger", 0.0025)
        raise ProblemError("model_unavailable", cause="spend_in_flight", retry_after=5)

    v2.add_api_route("/v2/probe/unauthenticated", unauthenticated)
    v2.add_api_route("/v2/probe/scope", over_the_cap)
    v2.add_api_route("/v2/probe/spent", spent)
    return v2


@pytest.mark.conformance_exempt(
    "the probe routes are test-built", paths=("/v2/probe/unauthenticated", "/v2/probe/scope")
)
def test_every_401_sends_a_bearer_challenge() -> None:
    client = TestClient(_probed())
    assert client.get("/v2/probe/unauthenticated").headers["www-authenticate"] == (
        'Bearer realm="dfo", error="invalid_token"'
    )
    assert client.get("/v2/probe/scope").headers["www-authenticate"] == (
        'Bearer realm="dfo", error="insufficient_scope", scope="builds"'
    )
    assert "www-authenticate" not in client.get("/v2").headers


def _lines(caplog: pytest.LogCaptureFixture) -> list[dict[str, object]]:
    from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR

    return [
        getattr(record, JSON_FIELDS_ATTR)
        for record in caplog.records
        if record.getMessage() == "v2_request"
    ]


@pytest.mark.conformance_exempt("the probe route is test-built", paths=("/v2/probe/spent",))
def test_each_v2_request_writes_one_line_and_mirrors_its_phases(caplog) -> None:
    caplog.set_level("INFO", logger="dfo_apis.v2.mount")
    client = TestClient(_probed())
    served = client.get("/v2")
    spent = client.get("/v2/probe/spent", headers={"x-forwarded-for": "203.0.113.9"})
    assert served.headers["server-timing"].startswith("app;dur=")
    assert spent.headers["server-timing"].startswith("ledger;dur=2.5, app;dur=")
    first, second = _lines(caplog)
    assert first["event"] == "v2_request"
    assert (first["route"], first["method"], first["status"], first["release"]) == (
        "/v2",
        "GET",
        200,
        _RELEASE,
    )
    assert (first["code"], first["cause"]) == (None, None)
    assert isinstance(first["duration_ms"], float)
    assert (second["route"], second["status"], second["code"], second["cause"]) == (
        "/v2/probe/spent",
        503,
        "model_unavailable",
        "spend_in_flight",
    )
    assert second["ledger_ms"] == 2.5
    assert first["cpu_shared"] is second["cpu_shared"] is False
    assert "model_calls" not in first


@pytest.mark.conformance_exempt("the probe route is test-built", paths=("/v2/probe/slow",))
def test_requests_that_overlap_say_their_processor_time_is_shared(caplog) -> None:
    caplog.set_level("INFO", logger="dfo_apis.v2.mount")
    v2 = _probed()

    async def slow() -> None:
        await asyncio.sleep(0.05)

    v2.add_api_route("/v2/probe/slow", slow)

    async def both() -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=v2), base_url="http://testserver"
        ) as client:
            await asyncio.gather(client.get("/v2/probe/slow"), client.get("/v2/probe/slow"))

    asyncio.run(both())
    assert [line["cpu_shared"] for line in _lines(caplog)] == [True, True]


def test_the_service_app_refuses_to_build_with_a_setting_that_does_nothing(
    composed, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DFO_V2_COMPONENT_WRITES", "true")
    with pytest.raises(RuntimeError, match="DFO_V2_COMPONENT_WRITES"):
        composed()


def _every_group(monkeypatch: pytest.MonkeyPatch, *, writes: bool = True, off=()) -> FastAPI:
    """The `/v2` app of every group but `off`, with identity version 2 on for route 5."""
    from dfo_apis.graph.reads.deps import GraphDepsCell
    from dfo_apis.stores.specs import runtime as identity_runtime

    monkeypatch.setattr(identity_runtime, "opens_new_definitions", lambda: True)
    groups = [group for group in RouteGroup if group not in off]
    return build_v2_app(
        groups,
        release_id=lambda: None,
        search_deps=SearchDepsCell(),
        graph_deps=GraphDepsCell(),
        edit_checks=fake_graph_checks(),
        component_writes=writes,
    )


def _served(app: FastAPI) -> dict[str, dict[str, object]]:
    response = TestClient(app).get("/v2/openapi.json")
    assert response.status_code == 200
    return response.json()["paths"]


def _template(path: str) -> str:
    """`path` with each parameter's name dropped."""
    return re.sub(r"\{[^}]*\}", "{}", path)


def _offered(app: FastAPI) -> set[tuple[str, str]]:
    """The path template and method of each route `app` includes."""
    return {
        (_template(route.path), method.lower())
        for route in app.state.offered_routes
        for method in route.methods
    }


def _references(value: object) -> set[str]:
    """Each component schema that a reference in the JSON text of `value` names."""
    return set(re.findall(r'"#/components/schemas/([^"/]+)', json.dumps(value)))


def test_with_every_group_on_the_served_document_is_the_public_part_of_the_packaged_one(
    monkeypatch,
) -> None:
    from dfo_apis.contract import document
    from dfo_data_tools.platform.web.static_response import strong_etag

    app = _every_group(monkeypatch)
    response = TestClient(app).get("/v2/openapi.json")
    assert response.headers["etag"] == strong_etag(response.content)
    packaged = document()
    assert _offered(app) >= {
        (_template(path), method) for path, item in packaged["paths"].items() for method in item
    }
    served = response.json()
    assert served["paths"] == {
        path: item for path, item in packaged["paths"].items() if not path.startswith("/internal/")
    }
    assert {**served["components"], "schemas": {}} == {**packaged["components"], "schemas": {}}
    schemas = served["components"]["schemas"]
    assert schemas.items() <= packaged["components"]["schemas"].items()
    assert served["tags"] == [tag for tag in packaged["tags"] if tag["name"] != "internal"]
    rest = {"paths", "components", "tags"}
    assert {k: v for k, v in served.items() if k not in rest} == {
        k: v for k, v in packaged.items() if k not in rest
    }


def test_the_served_document_names_no_internal_route_and_no_unused_schema(monkeypatch) -> None:
    response = TestClient(_every_group(monkeypatch)).get("/v2/openapi.json")
    assert b"/internal/" not in response.content
    served = response.json()
    schemas = served["components"].pop("schemas")
    reached: set[str] = set()
    pending = _references(served)
    while pending:
        reached |= pending
        pending = _references([schemas[name] for name in pending]) - reached
    assert reached == schemas.keys()


def test_a_group_that_is_off_leaves_its_paths_out(monkeypatch) -> None:
    app, without = _every_group(monkeypatch), _every_group(monkeypatch, off=(RouteGroup.GRAPH,))
    every, paths = _served(app), _served(without)
    public = {"/v2/graph/node", "/v2/graph/node/detail", "/v2/graph/node/members"}
    assert public <= every.keys()
    assert every.keys() - paths.keys() == public
    assert all(paths[path] == every[path] for path in paths)
    internal = {
        "/internal/graph/nodes",
        "/internal/graph/names",
        "/internal/graph/codes",
        *{
            f"/internal/graph/schema{suffix}"
            for suffix in (
                "",
                "/terms",
                "/terms/un_system",
                "/usage",
                "/usage/base",
                "/usage/un_system",
                "/node",
                "/check",
                "/search",
            )
        },
    }
    left_out = {path for path, _ in _offered(app) - _offered(without)}
    assert left_out == public | internal


def test_component_writes_off_leave_the_write_methods_out_of_the_shared_path_items(
    monkeypatch,
) -> None:
    every = _served(_every_group(monkeypatch))
    paths = _served(_every_group(monkeypatch, writes=False))
    assert every["/v2/components"].keys() >= {"get", "post"}
    assert paths["/v2/components"].keys() == {"get"}
    assert every["/v2/components/{id}"].keys() >= {"get", "patch", "delete"}
    assert paths["/v2/components/{id}"].keys() == {"get"}
    assert "post" in every["/v2/components/{id}/fix"] and "/v2/components/{id}/fix" not in paths
    assert paths["/v2/components"]["get"] == every["/v2/components"]["get"]


@pytest.mark.parametrize(
    "path",
    [
        "/internal/presentation/catalogue",
        "/internal/presentation/components/cmp_x/drawing",
        "/internal/presentation/components/cmp_x/legacy",
        "/internal/presentation/datasets/spec_x/versions/cv_x/drawing",
        "/internal/graph/nodes?id=country/KEN",
        "/internal/graph/names?name=Kenya",
        "/internal/graph/codes?code_system=CRSPurposeCodeEnum&name=PHC",
    ],
    ids=["catalogue", "component-drawing", "legacy", "version-drawing", "nodes", "names", "codes"],
)
def test_a_first_party_operation_before_the_runtime_starts_answers_service_unavailable(
    monkeypatch, path
) -> None:
    client = TestClient(_every_group(monkeypatch), raise_server_exceptions=False)
    response = client.get(path, headers={"x-dfo-principal": "refresh"})
    assert (response.status_code, response.json()["code"]) == (503, "service_unavailable")


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/v2/search/resolve"),
        ("POST", f"/v2/datasets/spec_{'0' * 32}/versions"),
        ("POST", "/v2/components"),
        ("PATCH", "/v2/components/cmp_x"),
    ],
    ids=["route-4", "route-8", "route-16", "route-19"],
)
def test_a_foreign_origin_is_refused_before_the_content_type(monkeypatch, method, path) -> None:
    client = TestClient(_every_group(monkeypatch), raise_server_exceptions=False)
    response = client.request(
        method,
        path,
        content=b"{}",
        headers={"Origin": "https://elsewhere.example", "Content-Type": "text/plain"},
    )
    assert (response.status_code, response.json()["code"]) == (403, "forbidden")


def test_search_catalogue_serves_the_published_build(composed, monkeypatch, tmp_path):
    from tests.search_catalogue.support import publish_catalogue

    _checked_by_fake_graph(monkeypatch)
    principals = Principals(
        header="x-dfo-principal", secrets=(("refresh", Grant.refresh), ("pin", Grant.pin))
    )
    monkeypatch.setattr(v2_mount.OperationDeps, "first_party_reads", lambda self: principals)
    monkeypatch.setenv("DFO_V2_MOUNT_SEARCH", "true")
    monkeypatch.setenv("SEARCH_CATALOGUE_URI", tmp_path.as_uri())
    published = publish_catalogue(tmp_path.as_uri())
    path = "/internal/search/catalogue"
    with TestClient(composed()) as client:
        control = client.get("/api/search/catalogue")
        assert control.status_code == (200 if WITH_V1 else 404)
        unauthenticated = client.get(path, params={"place": "bad"})
        assert (unauthenticated.status_code, unauthenticated.json()["code"]) == (
            401,
            "unauthenticated",
        )
        forbidden = client.get(path, headers={"x-dfo-principal": "pin"}, params={"place": "bad"})
        assert (forbidden.status_code, forbidden.json()["code"]) == (403, "forbidden")
        assert client.get("/v2/search/catalogue").status_code == 404
        response = client.get(path, headers={"x-dfo-principal": "refresh"})
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-store"
        if WITH_V1:
            assert response.content == control.content
        body = response.json()
        assert body["catalogue_version"] == published.catalogue_version
        assert body["counts"] == published.counts.model_dump(mode="json")
        assert body["examples"] == [
            example.model_dump(mode="json", exclude={"id"}) for example in published.examples
        ]
        for place in ("country/KEN", "country/TUV"):
            params = {"place": place}
            scoped = client.get(path, params=params, headers={"x-dfo-principal": "refresh"})
            assert scoped.status_code == 200
            if WITH_V1:
                assert scoped.content == client.get("/api/search/catalogue", params=params).content
            body = scoped.json()
            fixture = published.places[place]
            assert body["catalogue_version"] == published.catalogue_version
            assert body["counts"] == fixture.counts.model_dump(mode="json")
            expected = (
                [
                    {
                        "text": "Population of Kenya",
                        "template": "Population of {place}",
                        "stat_var": "Count_Person",
                        "place": "country/KEN",
                    }
                ]
                if place == "country/KEN"
                else []
            )
            assert body["examples"] == expected
        for place in ("country/ZZZ", "geoId/06"):
            invalid = client.get(
                path, params={"place": place}, headers={"x-dfo-principal": "refresh"}
            )
            assert (invalid.status_code, invalid.json()["code"]) == (400, "request_invalid")
            assert invalid.json()["parameter"] == "place"


def test_search_catalogue_without_a_build_refuses(composed, monkeypatch):
    _checked_by_fake_graph(monkeypatch)
    principals = Principals(
        header="x-dfo-principal", secrets=(("refresh", Grant.refresh), ("pin", Grant.pin))
    )
    monkeypatch.setattr(v2_mount.OperationDeps, "first_party_reads", lambda self: principals)
    monkeypatch.setenv("DFO_V2_MOUNT_SEARCH", "true")
    monkeypatch.delenv("SEARCH_CATALOGUE_URI", raising=False)
    with TestClient(composed()) as client:
        response = client.get("/internal/search/catalogue", headers={"x-dfo-principal": "refresh"})
        assert (response.status_code, response.json()["code"]) == (503, "service_unavailable")


@pytest.mark.parametrize(
    "suffix",
    [
        "",
        "/terms",
        "/terms/un_system",
        "/usage",
        "/usage/base",
        "/usage/un_system",
        "/node?id=country/KEN",
        "/check",
        "/search",
    ],
)
def test_graph_explorer_requires_a_grant_before_validating_requests(monkeypatch, suffix):
    principals = Principals(header="x-dfo-principal", secrets=(("reader", Grant.refresh),))
    monkeypatch.setattr(v2_mount.OperationDeps, "principals", lambda self: principals)
    client = TestClient(_every_group(monkeypatch), raise_server_exceptions=False)
    response = client.request(
        "POST" if suffix == "/check" else "GET", "/internal/graph/schema" + suffix
    )
    assert (response.status_code, response.json()["code"]) == (401, "unauthenticated")
