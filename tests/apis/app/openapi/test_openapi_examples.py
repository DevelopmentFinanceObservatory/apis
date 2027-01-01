"""Each operation's examples, sent as one request, must reach its route and pass request validation.
Dependencies are overridden to `None`, so a valid request reaches a handler with no clients and
answers 5xx.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any
from urllib.parse import quote

import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from starlette.types import ASGIApp, Receive, Scope, Send

from dfo_apis.app import all_surfaces
from dfo_apis.datasets.admission.principals import Grant
from dfo_data_tools.platform.web.app import Surface, create_app
from tests.service_accounts import accepting_test_tokens, principal_environment, service_headers

_HTTP_METHODS = frozenset({"get", "put", "post", "delete", "patch"})

_GRAPH_ENV_VARS = (
    "GRAPH_DCP_BASE_URL",
    "GRAPH_DCP_TOKEN",
    "GRAPH_NODE_POOL_SIZE",
    "GRAPH_RESOLVE_TIMEOUT_SECONDS",
    "GRAPH_NODE_TIMEOUT_SECONDS",
)

# One account has every grant, so guarded routes admit the example requests.
_PRINCIPAL = "openapi-examples-principal"
_GRANTS = {_PRINCIPAL: [Grant.publish, Grant.pin, Grant.refresh, Grant.verify]}

_PAGE_CURSOR = "a cursor is the previous page's, so a fixed one is refused"
_FACET_FILTER = "filters the facets relation alone, and the example lists the members relation"

_NO_EXAMPLE_PARAMETERS: dict[tuple[str, str], str] = {
    ("datasets_list_versions", "cursor"): _PAGE_CURSOR,
    ("datasets_get_description_values", "cursor"): _PAGE_CURSOR,
    ("graph_list_members", "cursor"): _PAGE_CURSOR,
    ("graph_list_variables", "cursor"): _PAGE_CURSOR,
    ("presentation_read_share_history", "before"): _PAGE_CURSOR,
    ("graph_list_members", "source"): _FACET_FILTER,
    ("graph_list_members", "unit"): _FACET_FILTER,
    ("graph_list_members", "measurement_method"): _FACET_FILTER,
}


@pytest.fixture(scope="module")
def surfaces() -> Iterator[list[Surface]]:
    with pytest.MonkeyPatch.context() as env:
        for var in _GRAPH_ENV_VARS:
            env.delenv(var, raising=False)
        for name, value in principal_environment(_GRANTS).items():
            env.setenv(name, value)
        with accepting_test_tokens():
            yield all_surfaces()


def _routes(surfaces: list[Surface]) -> Iterator[APIRoute]:
    for surface in surfaces:
        for route in surface.router.routes:
            if isinstance(route, APIRoute):
                yield route


@pytest.fixture(scope="module")
def app(surfaces: list[Surface]) -> FastAPI:
    built = create_app(surfaces)
    for route in _routes(surfaces):
        for dependency in route.dependant.dependencies:
            if dependency.call is not None:
                built.dependency_overrides[dependency.call] = lambda: None
    return built


@pytest.fixture(scope="module")
def schema(app: FastAPI) -> dict[str, Any]:
    return app.openapi()


def _operations(schema: dict[str, Any]) -> Iterator[tuple[str, str, dict[str, Any]]]:
    for path, path_item in schema["paths"].items():
        for method, operation in path_item.items():
            if method in _HTTP_METHODS:
                yield path, method, operation


def _the_example(examples: dict[str, Any]) -> Any:
    (example,) = examples.values()
    return example["value"]


def _body_examples(operation: dict[str, Any]) -> dict[str, Any] | None:
    body = operation.get("requestBody")
    if body is None:
        return None
    return body["content"]["application/json"].get("examples", {})


def _example_parameters(operation: dict[str, Any]) -> Iterator[dict[str, Any]]:
    for parameter in operation.get("parameters", []):
        if parameter["in"] in ("path", "query"):
            yield parameter


def test_every_body_and_parameter_carries_one_example(schema: dict[str, Any]):
    missing: list[str] = []
    for path, method, operation in _operations(schema):
        operation_id = operation["operationId"]
        examples = _body_examples(operation)
        if examples is not None and len(examples) != 1:
            missing.append(f"{method.upper()} {path} body has {len(examples)} examples")
        for parameter in _example_parameters(operation):
            name = parameter["name"]
            exempt = (operation_id, name) in _NO_EXAMPLE_PARAMETERS
            count = len(parameter.get("examples", {}))
            if exempt and count:
                missing.append(f"{operation_id} {name} is exempt but carries an example")
            if not exempt and count != 1:
                missing.append(f"{method.upper()} {path} parameter {name} has {count} examples")
    assert not missing, "\n".join(missing)


def _query_text(value: object) -> str:
    return str(value).lower() if isinstance(value, bool) else str(value)


def _example_request(path: str, operation: dict[str, Any]) -> dict[str, Any]:
    url = path
    query: list[tuple[str, str]] = []
    for parameter in _example_parameters(operation):
        if not parameter.get("examples"):
            continue
        value = _the_example(parameter["examples"])
        if parameter["in"] == "path":
            url = url.replace("{" + parameter["name"] + "}", quote(str(value), safe="/"))
        else:
            items = value if isinstance(value, list) else [value]
            query.extend((parameter["name"], _query_text(item)) for item in items)
    request: dict[str, Any] = {
        "url": url,
        "params": query,
        "headers": service_headers(_PRINCIPAL),
    }
    examples = _body_examples(operation)
    if examples:
        request["json"] = _the_example(examples)
    return request


class _RouteRecorder:
    """FastAPI writes the dispatched route into the scope, which shows an unmatched or fallback
    route.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self.route: object = None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        self.route = None
        try:
            await self.app(scope, receive, send)
        finally:
            self.route = scope.get("route")


def _reached(route: object) -> set[tuple[str, str]]:
    if not isinstance(route, APIRoute):
        return set()
    return {(method.lower(), route.path_format) for method in route.methods or ()}


def test_every_example_passes_request_validation(app: FastAPI, schema: dict[str, Any]):
    recorder = _RouteRecorder(app)
    client = TestClient(recorder, raise_server_exceptions=False)
    misrouted: list[str] = []
    refused: list[str] = []
    sent = 0
    for path, method, operation in _operations(schema):
        request = _example_request(path, operation)
        if "json" not in request and not any(
            p.get("examples") for p in _example_parameters(operation)
        ):
            continue
        response = client.request(method.upper(), **request)
        sent += 1
        # A handler may answer 404 for a missing resource; another route answering means the ids
        # went astray.
        reached = _reached(recorder.route)
        if (method, path) not in reached:
            misrouted.append(
                f"{method.upper()} {path}: {request['url']} reached {sorted(reached) or 'no route'}"
                f" and answered {response.status_code}"
            )
            continue
        problem = (
            response.json()
            if response.headers.get("content-type", "").startswith("application/problem+json")
            else {}
        )
        code = problem.get("code")
        # A 401 or 403 answers before the body is parsed, so the example went unchecked.
        if response.status_code in (401, 403, 422) or code == "request_invalid":
            refused.append(
                f"{method.upper()} {path}: {response.status_code} {code} "
                f"{problem.get('pointer')} {problem.get('detail') or response.text[:300]}"
            )
    assert sent, "no operation carries an example"
    assert not misrouted, "\n".join(misrouted)
    assert not refused, "\n".join(refused)
