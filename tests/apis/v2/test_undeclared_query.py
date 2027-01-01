"""A query parameter an operation does not declare is refused on every route the `/v2` app mounts."""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi import APIRouter, FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from dfo_apis.v2 import component_accounts, components, service
from dfo_apis.v2.checks import query_parameters
from dfo_apis.v2.mount import CITATION_PREFIX, RouteGroup, build_v2_app
from dfo_apis.v2.problems import include_routes
from dfo_data_tools.platform.web.json_body import CheckedBodyRoute
from tests.apis.v2.support import contract
from tests.apis.v2.test_mount import _every_group, composed  # noqa: F401  # a fixture

_TEMPLATE = re.compile(r"\{[^}]*\}")


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    """Every group, with each first-party caller admitted."""
    for module in (service, components, component_accounts):
        monkeypatch.setattr(module, "granted_route_class", lambda _check: CheckedBodyRoute)
    return _every_group(monkeypatch)


def _operations(app: FastAPI) -> Iterator[tuple[str, APIRoute]]:
    for route in app.state.offered_routes:
        assert isinstance(route, APIRoute), route
        for method in sorted(route.methods):
            yield method, route


def _documented() -> dict[tuple[str, str], dict[str, Any]]:
    return {
        (method.upper(), _TEMPLATE.sub("{}", path)): operation
        for path, item in contract()["paths"].items()
        for method, operation in item.items()
        if isinstance(operation, dict) and "responses" in operation
    }


def test_every_route_refuses_an_unknown_and_a_repeated_parameter(app: FastAPI) -> None:
    client = TestClient(app, raise_server_exceptions=False, follow_redirects=False)
    wrong = []
    for method, route in _operations(app):
        if route.path.startswith(CITATION_PREFIX):
            continue
        declared = query_parameters(route)
        cases = [("nonesuch=1", "nonesuch", list(declared) or ["no query parameter"])]
        cases += [(f"{name}x=1", f"{name}x", [f"did you mean {name}?"]) for name in declared]
        cases += [(f"{name}=1&{name}=1", name, []) for name, many in declared.items() if not many]
        for query, parameter, said in cases:
            answer = client.request(method, f"{_TEMPLATE.sub('1', route.path)}?{query}")
            problem = answer.json()
            found = (answer.status_code, problem.get("code"), problem.get("parameter"))
            if found != (400, "request_invalid", parameter) or not all(
                text in problem["detail"] for text in said
            ):
                wrong.append((method, route.path, query, problem))
    assert wrong == []


def test_each_operation_lists_the_parameters_its_route_declares(app: FastAPI) -> None:
    documented = _documented()
    shared = contract()["components"]["parameters"]
    drifted, unlisted = [], set()
    for method, route in _operations(app):
        operation = documented.get((method, _TEMPLATE.sub("{}", route.path)))
        if operation is None:
            unlisted.add(route.path)
            continue
        stated = [
            shared[each["$ref"].rpartition("/")[2]] if "$ref" in each else each
            for each in operation.get("parameters", ())
        ]
        listed = {
            each["name"]: each["schema"].get("type") == "array"
            for each in stated
            if each["in"] == "query"
        }
        if listed != query_parameters(route):
            drifted.append((method, route.path, listed, query_parameters(route)))
        if not route.path.startswith(CITATION_PREFIX) and (
            "request_invalid" not in operation["x-problem-codes"]
        ):
            drifted.append((method, route.path, "request_invalid"))
    assert drifted == []
    assert unlisted == app.state.private_paths


def test_a_refusal_names_the_unknown_parameters_and_bounds_them(app: FastAPI) -> None:
    client = TestClient(app, raise_server_exceptions=False)
    answer = client.get("/v2/graph/node/members?id=country/KEN&relaton=includes&zz=1").json()
    assert answer["parameter"] == "relaton"
    assert answer["detail"] == (
        "GET /v2/graph/node/members does not take 'relaton', 'zz'. For 'relaton', did you mean "
        "relation? It takes id, relation, as_of, projection, page_size and page_token."
    )
    many = "&".join(f"zz{n}=1" for n in range(4000))
    assert len(client.get(f"/v2/graph/node?{many}").json()["detail"]) < 400


def test_a_link_keeps_working_with_the_tracking_parameters_added_to_it(app: FastAPI) -> None:
    client = TestClient(app, raise_server_exceptions=False)
    tagged = client.get("/v2/openapi.json?utm_source=x&utm_source=y&fbclid=1")
    assert tagged.status_code == client.get("/v2/openapi.json").status_code != 400


@pytest.mark.parametrize("path", ["/v/1", "/v/1/data"])
def test_a_citation_link_ignores_the_parameters_of_the_site_that_carries_it(
    app: FastAPI, path: str
) -> None:
    client = TestClient(app, raise_server_exceptions=False, follow_redirects=False)
    tagged = client.get(f"{path}?utm_source=x&utm_source=y")
    assert (tagged.status_code, tagged.json()["code"]) == (
        (plain := client.get(path)).status_code,
        plain.json()["code"],
    )
    assert tagged.status_code != 400


@pytest.mark.conformance_exempt("the later route is test-built", paths=("/v2/later",))
def test_a_route_added_later_is_covered() -> None:
    app = build_v2_app([RouteGroup.SERVICE], release_id=lambda: None)
    router = APIRouter()
    router.add_api_route("/v2/later", lambda: "ok")
    include_routes(app, router)
    client = TestClient(app)
    assert client.get("/v2/later").status_code == 200
    assert client.get("/v2/later?x=1").status_code == 400


def test_a_head_a_conditional_read_a_preflight_and_a_path_outside_v2(composed, monkeypatch) -> None:  # noqa: F811
    monkeypatch.setenv("DFO_V2_MOUNT_SERVICE", "1")
    client = TestClient(composed())
    etag = client.get("/v2/openapi.json").headers["etag"]
    url = "/v2/openapi.json?nonesuch=1"
    refused = client.get(url, headers={"If-None-Match": etag, "Origin": "https://x.example"})
    assert (refused.status_code, refused.headers["access-control-allow-origin"]) == (400, "*")
    assert refused.headers["cache-control"] == "no-store"
    head = client.head(url)
    assert (head.status_code, head.content) == (400, b"")
    preflight = client.options(
        url, headers={"Origin": "https://x.example", "Access-Control-Request-Method": "GET"}
    )
    assert preflight.status_code == 200
    other = [client.get(f"/openapi.json{query}").status_code for query in ("", "?nonesuch=1")]
    assert other == [200, 200]
