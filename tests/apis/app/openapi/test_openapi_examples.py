"""Checks the request examples in the composed OpenAPI document.

Every operation that takes a JSON body carries one named body example, and every path and query
parameter carries one named example, except the parameters `_NO_EXAMPLE_PARAMETERS` lists. Each
operation's examples, sent together as one request, reach that operation's route and pass request
validation: the response is neither a 422 nor a 400 `request_invalid`.

The app is built from every surface without entering its lifespan. Each route's dependency is
overridden to `None` and every principal grant is configured, so neither a dependency nor an
admission check answers before FastAPI parses the request. A request that passes validation then
reaches a handler with no live clients and answers 5xx. These tests check the request's shape:
path converters, query parsing and body models. Whether an example's ids hold data depends on the
environment, which each example's summary names.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any
from urllib.parse import quote

import pytest
from fastapi import FastAPI, params
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from starlette.types import ASGIApp, Receive, Scope, Send

from dfo_apis.app import all_surfaces
from dfo_data_tools.platform.web.app import Surface, create_app

_HTTP_METHODS = frozenset({"get", "put", "post", "delete", "patch"})

_GRAPH_ENV_VARS = (
    "GRAPH_DCP_BASE_URL",
    "GRAPH_DCP_TOKEN",
    "GRAPH_NODE_POOL_SIZE",
    "GRAPH_RESOLVE_TIMEOUT_SECONDS",
    "GRAPH_NODE_TIMEOUT_SECONDS",
)

# One principal holds every grant, so the publish, pin, refresh, share import and verify routes
# admit the example requests, which present it.
_PRINCIPAL = "openapi-examples-principal"
_PRINCIPAL_ENV_VARS = (
    "DATASETS_FIRST_PARTY_PRINCIPAL",
    "DATASETS_PIN_FIRST_PARTY_PRINCIPAL",
    "LIVE_REFRESH_PRINCIPAL",
    "PRESENTATION_SHARE_IMPORT_PRINCIPAL",
    "VERIFY_PRINCIPAL",
)

_PAGE_CURSOR = "a cursor is the previous page's, so a fixed one is refused"
_FACET_FILTER = "filters the facets relation alone, and the example lists the members relation"

# Parameters that carry no example, by operation id and parameter name, with the reason.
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
def surfaces() -> list[Surface]:
    with pytest.MonkeyPatch.context() as env:
        for var in _GRAPH_ENV_VARS:
            env.delenv(var, raising=False)
        for var in _PRINCIPAL_ENV_VARS:
            env.setenv(var, _PRINCIPAL)
        return all_surfaces()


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


def test_every_exemption_names_a_served_parameter(schema: dict[str, Any]):
    served = {
        (operation["operationId"], parameter["name"])
        for _, _, operation in _operations(schema)
        for parameter in _example_parameters(operation)
    }
    assert set(_NO_EXAMPLE_PARAMETERS) <= served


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
        "headers": {"x-dfo-principal": _PRINCIPAL},
    }
    examples = _body_examples(operation)
    if examples:
        request["json"] = _the_example(examples)
    return request


class _RouteRecorder:
    """Wrap an app and keep the route that answered the last request.

    FastAPI writes the route it dispatches to into the request scope, so a request that no route
    matches, or that a fallback route answers, records no route or another operation's route.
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
    """The operations, by method and path template, of the route a request reached.

    The route FastAPI records is the surface router's own, whose generated id lacks the surface
    prefix the composed document gives it, so the operation is named by method and path.
    """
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
        # A missing resource may answer 404 from its own handler; a request another route answers
        # sent the example's ids somewhere else.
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


def test_every_body_example_validates_against_its_route_body_field(surfaces: list[Surface]):
    """The publish route reads its dependencies before it parses its own body, so the request
    above answers before validation there. Each body example is also validated against its
    route's body field, as that route's handler and FastAPI validate it."""
    refused: list[str] = []
    checked = 0
    for route in _routes(surfaces):
        for field in route.dependant.body_params:
            info = field.field_info
            examples = info.openapi_examples if isinstance(info, params.Body) else None
            if not examples:
                continue
            _, errors = field.validate(_the_example(examples), {}, loc=("body",))
            checked += 1
            if errors:
                refused.append(f"{sorted(route.methods or ())} {route.path}: {errors[0]}")
    assert checked, "no route carries a body example"
    assert not refused, "\n".join(refused)


def _zero_ids(schema: dict[str, Any]) -> set[str]:
    """The all-zero ids the document's path and query parameter examples name, the ids of
    things no environment holds."""
    found: set[str] = set()
    for _, _, operation in _operations(schema):
        for parameter in _example_parameters(operation):
            if not parameter.get("examples"):
                continue
            value = _the_example(parameter["examples"])
            prefix, _, digits = str(value).partition("_")
            if prefix and digits and set(digits) == {"0"}:
                found.add(str(value))
    return found


def test_the_publish_example_writes_a_pair_the_recipe_put_names_and_no_404_example_does(
    schema: dict[str, Any],
):
    """A submitted publish example creates its pair, so the pair is its own: the 404 examples
    keep naming nothing, and the recipe PUT example names the frame the publish writes."""
    publish = schema["paths"]["/api/datasets/frames/publish"]["post"]
    body = _the_example(_body_examples(publish) or {})
    pair = (body["spec_id"], body["content_version"])
    put = schema["paths"]["/api/datasets/frames/{spec_id}/{content_version}/recipe"]["put"]
    put_path = {
        parameter["name"]: _the_example(parameter["examples"])
        for parameter in _example_parameters(put)
    }

    zero_ids = _zero_ids(schema)
    assert {"ops_" + "0" * 32, "ocv_" + "0" * 32} <= zero_ids
    assert not zero_ids & set(pair)
    assert (put_path["spec_id"], put_path["content_version"]) == pair
