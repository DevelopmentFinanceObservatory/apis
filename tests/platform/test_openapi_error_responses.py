"""Checks non-2xx OpenAPI responses for Search-only and Search-plus-Datasets app compositions."""

from __future__ import annotations

import json
import re
from typing import Any

import pytest
from dfo_spec_kit.registry import REGISTRY
from fastapi import FastAPI
from pydantic import BaseModel

import dfo_apis.app as dfo_apis_app
import dfo_platform.codes as dfo_platform_codes
from dfo_apis.app import create_app
from dfo_platform.app import _install_problem_details_openapi
from dfo_platform.problem import PROBLEM_JSON, ProblemDetails
from search.engine.app import search_surface
from tests.engine._fake_sdmx import FakeSdmxClient
from tests.fixtures import FakeGraph, FakeLLM

_HTTP_METHODS = frozenset({"get", "put", "post", "delete", "options", "head", "patch", "trace"})


def _fake_search_surface(**kwargs: object):
    # Same stub test_datasets_surface_gate.py uses: no live LLM/graph/SDMX
    # client, so building the app needs no GEMINI_API_KEY or network. Accepts
    # and drops whatever deployed_surfaces()/all_surfaces() pass through
    # (e.g. rate_cache) -- this stub only cares about the three it injects.
    return search_surface(
        graph=FakeGraph(),
        llm=FakeLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )


@pytest.fixture(autouse=True)
def _stub_search_surface(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dfo_apis_app, "search_surface", _fake_search_surface)


@pytest.fixture(params=["0", "1"], ids=["search-only", "search+datasets"])
def app(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    monkeypatch.setenv("DFO_DATASETS_SURFACE", request.param)
    return create_app()


def _operations(schema: dict[str, Any]):
    for path, path_item in schema["paths"].items():
        for method, operation in path_item.items():
            if method in _HTTP_METHODS:
                yield path, method, operation


def _takes_body_or_parameters(operation: dict[str, Any]) -> bool:
    return "requestBody" in operation or bool(operation.get("parameters"))


def test_no_stock_validation_error_schema_survives(app: FastAPI):
    schema = app.openapi()
    assert "HTTPValidationError" not in json.dumps(schema)


def test_every_422_response_carries_a_problem_body(app: FastAPI):
    schema = app.openapi()
    found_422 = False
    for path, method, operation in _operations(schema):
        response = operation["responses"].get("422")
        if response is None:
            continue
        found_422 = True
        assert response["content"] == {
            PROBLEM_JSON: {"schema": {"$ref": "#/components/schemas/ProblemDetails"}}
        }, f"{method.upper()} {path} declares a 422 other than a problem body"
    assert found_422, "no operation declares 422, so the check would pass vacuously"


def test_every_operation_declares_a_problem_details_default_response(app: FastAPI):
    schema = app.openapi()
    operations = list(_operations(schema))
    assert operations, "expected at least one operation in the schema"
    for path, method, operation in operations:
        default = operation["responses"].get("default")
        assert default is not None, f"{method.upper()} {path} has no default response"
        assert default["content"][PROBLEM_JSON]["schema"] == {
            "$ref": "#/components/schemas/ProblemDetails"
        }


def test_every_body_operation_lists_request_invalid_under_400(app: FastAPI):
    schema = app.openapi()
    body_operations = [
        (path, method, operation)
        for path, method, operation in _operations(schema)
        if "requestBody" in operation
    ]
    assert body_operations, "expected at least one body-taking operation"
    for path, method, operation in body_operations:
        response_400 = operation["responses"].get("400")
        assert response_400 is not None, f"{method.upper()} {path} takes a body but declares no 400"
        assert "`request_invalid`" in response_400["description"]
        assert response_400["content"][PROBLEM_JSON]["schema"] == {
            "$ref": "#/components/schemas/ProblemDetails"
        }


def test_operation_without_body_or_parameters_lists_no_request_invalid(app: FastAPI):
    schema = app.openapi()
    bare_operations = [
        (path, method, operation)
        for path, method, operation in _operations(schema)
        if not _takes_body_or_parameters(operation)
    ]
    assert bare_operations, "expected at least one operation with neither a body nor parameters"
    for path, method, operation in bare_operations:
        response_400 = operation["responses"].get("400", {})
        assert "`request_invalid`" not in response_400.get("description", ""), (
            f"{method.upper()} {path} has no body or parameters but lists request_invalid"
        )


def test_problem_details_component_schema_exists(app: FastAPI):
    schema = app.openapi()
    schemas = schema["components"]["schemas"]
    assert "ProblemDetails" in schemas
    assert "Alternative" in schemas
    assert "ProblemIssue" in schemas
    # Pydantic's own $defs indirection must be fully rewritten onto
    # components.schemas -- no leftover $defs pointer anywhere in the tree.
    assert "$defs" not in json.dumps(schemas["ProblemDetails"])


def test_problem_details_component_schema_round_trips_required_fields(app: FastAPI):
    schema = app.openapi()
    component = schema["components"]["schemas"]["ProblemDetails"]
    required_fields = {
        name for name, field in ProblemDetails.model_fields.items() if field.is_required()
    }
    assert set(component["required"]) == required_fields
    assert required_fields <= component["properties"].keys()


def test_component_name_collision_fails_closed():
    class Alternative(BaseModel):
        note: str

    collision_app = FastAPI()

    @collision_app.get("/collide", response_model=Alternative)
    def _collide() -> Alternative:
        return Alternative(note="x")

    _install_problem_details_openapi(collision_app)
    with pytest.raises(AssertionError, match="Alternative"):
        collision_app.openapi()


def test_openapi_schema_regenerates_when_a_route_is_added():
    minimal_app = FastAPI()
    _install_problem_details_openapi(minimal_app)

    first = minimal_app.openapi()
    assert "/probe" not in first["paths"]

    def _probe() -> dict[str, str]:
        return {"ok": "true"}

    minimal_app.add_api_route("/probe", _probe, methods=["GET"])

    second = minimal_app.openapi()
    assert "/probe" in second["paths"]
    default = second["paths"]["/probe"]["get"]["responses"]["default"]
    assert default["content"][PROBLEM_JSON]["schema"] == {
        "$ref": "#/components/schemas/ProblemDetails"
    }


class _ProbeBody(BaseModel):
    note: str


def _refusal_app(
    monkeypatch: pytest.MonkeyPatch,
    refusals: dict[int, dict[str, tuple[str, ...] | None]],
    *,
    catalogue: dict[str, tuple[str, str]] | None = None,
    responses: dict[int | str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """The POST operation of a one-route app whose registry endpoint binds `refusals` to the
    operation, named by its method and its path without the path's converter."""
    monkeypatch.setattr(
        dfo_platform_codes,
        "endpoint_refusals",
        lambda endpoint, *, operation: (
            refusals if (endpoint, operation) == ("probe.write", "POST /probe/{key}") else {}
        ),
    )
    probe_app = FastAPI()

    @probe_app.post("/probe/{key:path}", responses=responses or {})
    def _probe(key: str, body: _ProbeBody) -> dict[str, str]:
        return {"note": body.note}

    _install_problem_details_openapi(
        probe_app,
        registry_endpoints={("POST", "/probe/{key:path}"): "probe.write"},
        catalogue=catalogue or {},
    )
    return probe_app.openapi()["paths"]["/probe/{key}"]["post"]


def test_code_meaning_prefers_the_registry_definition_over_the_catalogue_detail(
    monkeypatch: pytest.MonkeyPatch,
):
    operation = _refusal_app(
        monkeypatch,
        {404: {"spec_not_found": None, "zz_unregistered": None}},
        catalogue={
            "spec_not_found": ("Not Found", "catalogue detail"),
            "zz_unregistered": ("Gone", "unregistered detail"),
        },
    )
    assert operation["responses"]["404"]["description"].splitlines() == [
        f"- `spec_not_found`: {REGISTRY['spec_not_found'].definition}",
        "- `zz_unregistered`: unregistered detail",
    ]


@pytest.mark.parametrize("code", ["not_found", "request_invalid"])
def test_codes_whose_registry_definition_misleads_on_a_route_use_their_own_meaning(
    monkeypatch: pytest.MonkeyPatch, code: str
):
    operation = _refusal_app(monkeypatch, {422: {code: None}})
    line = operation["responses"]["422"]["description"]
    assert line.startswith(f"- `{code}`: ")
    assert REGISTRY[code].definition not in line


def test_registry_door_limit_on_request_invalid_survives(monkeypatch: pytest.MonkeyPatch):
    operation = _refusal_app(monkeypatch, {400: {"request_invalid": ("raw_text",)}})
    assert operation["responses"]["400"]["description"].startswith(
        "- `request_invalid` (`raw_text` only): "
    )


@pytest.mark.parametrize(
    ("annotation", "listed"),
    [
        pytest.param("path_str", False, id="bare path string"),
        pytest.param("optional_query_str", False, id="optional query string"),
        pytest.param("required_query_str", True, id="required query string"),
        pytest.param("query_int", True, id="typed query"),
    ],
)
def test_request_invalid_is_listed_only_where_validation_can_refuse(annotation: str, listed: bool):
    probe_app = FastAPI()

    if annotation == "path_str":

        @probe_app.get("/probe/{key}")
        def _path(key: str) -> None: ...

    elif annotation == "optional_query_str":

        @probe_app.get("/probe")
        def _optional(key: str | None = None) -> None: ...

    elif annotation == "required_query_str":

        @probe_app.get("/probe")
        def _required(key: str) -> None: ...

    else:

        @probe_app.get("/probe")
        def _typed(key: int = 1) -> None: ...

    _install_problem_details_openapi(probe_app)
    (path_item,) = probe_app.openapi()["paths"].values()
    response_400 = path_item["get"]["responses"].get("400", {})
    assert ("`request_invalid`" in response_400.get("description", "")) is listed


def test_declared_lead_repeated_by_a_code_line_is_dropped(monkeypatch: pytest.MonkeyPatch):
    operation = _refusal_app(
        monkeypatch,
        {500: {"zz_failed": None}},
        catalogue={"zz_failed": ("Failed", "The run failed; the body says why.")},
        responses={500: {"description": "The run failed"}},
    )
    assert operation["responses"]["500"]["description"] == (
        "- `zz_failed`: The run failed; the body says why."
    )


def test_declared_response_keeps_its_content_and_gains_the_problem_body(
    monkeypatch: pytest.MonkeyPatch,
):
    operation = _refusal_app(
        monkeypatch,
        {409: {"zz_conflict": None}},
        responses={409: {"description": "Held", "content": {"text/plain": {}}}},
    )
    response = operation["responses"]["409"]
    assert response["description"].startswith("Held\n\n- `zz_conflict`")
    assert response["content"]["text/plain"] == {}
    assert response["content"][PROBLEM_JSON] == {
        "schema": {"$ref": "#/components/schemas/ProblemDetails"}
    }


def test_default_response_names_every_code_any_route_can_answer_with(app: FastAPI):
    any_route = dfo_platform_codes.endpoint_refusals(
        dfo_platform_codes.ANY_ENDPOINT, operation=None
    )
    assert any_route, "the registry binds no code to every route, so the check is vacuous"
    for path, method, operation in _operations(app.openapi()):
        default = operation["responses"]["default"]["description"]
        for status, by_code in any_route.items():
            for code in by_code:
                assert f"`{status}` with code `{code}`" in default, f"{method.upper()} {path}"


def test_generated_code_lines_leave_out_route_jargon(app: FastAPI):
    lines = [
        line
        for _, _, operation in _operations(app.openapi())
        for response in operation["responses"].values()
        for line in response.get("description", "").splitlines()
        if line.startswith("- `")
    ]
    assert lines, "no generated code lines, so the check is vacuous"
    jargon = [
        line
        for line in lines
        if re.search(r"\b(?:doors?|envelope)\b", re.sub(r"`[^`]*`", "", line))
    ]
    assert not jargon
