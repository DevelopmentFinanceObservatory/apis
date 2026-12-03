"""Requires reader-facing prose on the operations the website publishes from the OpenAPI document.

For each surface in `PROSE_ENFORCED`, every operation needs a summary and a description set on its
route, every parameter a description, and every field of every schema those operations reach a
description. `docs/api-prose.md` sets out how to write each.
"""

from __future__ import annotations

import inspect
import os
import re
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute
from starlette.routing import BaseRoute

from dfo_apis.app import all_surfaces
from dfo_platform.app import create_app

# The surfaces held to the prose rules, by key in `PUBLISHED_SURFACES`. Add a surface here once
# every operation, parameter and schema field it publishes carries its prose.
PROSE_ENFORCED: tuple[str, ...] = (
    "codes",
    "datasets",
    "graph",
    "presentation/components",
    "presentation/shares",
    "search",
)

# The path prefixes the website keeps when it publishes this document at its own
# `/openapi.json`: `SEARCH_API_SURFACES` in the website's `src/lib/proxy/surfaces.ts`, and
# `/codes/`, which it serves at the same address. Other paths never reach a reader.
PUBLISHED_SURFACES: dict[str, str] = {
    "codes": "/codes/",
    "search": "/api/search",
    "datasets": "/api/datasets",
    "graph": "/api/graph",
    "presentation/components": "/api/presentation/components",
    "presentation/shares": "/api/presentation/shares",
}

SUMMARY_MAX_CHARS = 60

_HTTP_METHODS = frozenset({"get", "put", "post", "delete", "options", "head", "patch", "trace"})
_SCHEMA_REF = "#/components/schemas/"
# Keywords whose values are instance data, never schemas, so their keys are not fields.
_LITERAL_KEYWORDS = frozenset({"enum", "const", "default", "examples", "example"})
# Starlette keeps converters on route paths, while OpenAPI strips `{id:dfo_spec_id}` to `{id}`.
_CONVERTER_SUFFIX_RE = re.compile(r"\{([^:}]+):[^}]+\}")
_GRAPH_ENV_VARS = (
    "GRAPH_DCP_BASE_URL",
    "GRAPH_DCP_TOKEN",
    "GRAPH_NODE_POOL_SIZE",
    "GRAPH_RESOLVE_TIMEOUT_SECONDS",
    "GRAPH_NODE_TIMEOUT_SECONDS",
)


@pytest.fixture(scope="module")
def app() -> FastAPI:
    for var in _GRAPH_ENV_VARS:
        os.environ.pop(var, None)
    return create_app(all_surfaces())


@pytest.fixture(scope="module")
def document(app: FastAPI) -> dict[str, Any]:
    return app.openapi()


def _in_surface(path: str, prefix: str) -> bool:
    if prefix.endswith("/"):
        return path.startswith(prefix)
    return path == prefix or path.startswith(f"{prefix}/")


def _operations(document: dict[str, Any], prefix: str) -> Iterator[tuple[str, str, dict[str, Any]]]:
    for path, item in document["paths"].items():
        if _in_surface(path, prefix):
            for method, operation in item.items():
                if method in _HTTP_METHODS:
                    yield path, method, operation


def _api_routes(routes: list[BaseRoute]) -> Iterator[APIRoute]:
    """Every `APIRoute` under `routes`, through the routers `include_router` added, which
    FastAPI keeps as wrappers holding the included router as `original_router`."""
    for route in routes:
        if isinstance(route, APIRoute):
            yield route
        elif (included := getattr(route, "original_router", None)) is not None:
            yield from _api_routes(included.routes)


def _routes(app: FastAPI) -> dict[tuple[str, str], APIRoute]:
    routes = {
        (_CONVERTER_SUFFIX_RE.sub(r"{\1}", route.path), method.lower()): route
        for route in _api_routes(app.routes)
        if route.include_in_schema
        for method in route.methods or ()
    }
    assert routes, "found no APIRoute under app.routes; FastAPI's router layout has changed"
    return routes


def _docstring_description(route: APIRoute) -> str:
    """The description FastAPI derives from the handler's docstring when the route sets none."""
    return inspect.cleandoc(route.endpoint.__doc__ or "").split("\f")[0].strip()


def _reached_schemas(node: object, schemas: dict[str, Any], found: set[str]) -> None:
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith(_SCHEMA_REF):
            name = ref.removeprefix(_SCHEMA_REF)
            if name not in found:
                found.add(name)
                _reached_schemas(schemas[name], schemas, found)
        for value in node.values():
            _reached_schemas(value, schemas, found)
    elif isinstance(node, list):
        for item in node:
            _reached_schemas(item, schemas, found)


def _fields_without_description(node: object, where: str) -> Iterator[str]:
    """Every property under `node` with no description, inline object schemas included."""
    if isinstance(node, list):
        for item in node:
            yield from _fields_without_description(item, where)
        return
    if not isinstance(node, dict):
        return
    for keyword, value in node.items():
        if keyword in _LITERAL_KEYWORDS:
            continue
        if keyword == "properties" and isinstance(value, dict):
            for name, field in value.items():
                if not (isinstance(field, dict) and str(field.get("description", "")).strip()):
                    yield f"{where}.{name}"
                yield from _fields_without_description(field, f"{where}.{name}")
        else:
            yield from _fields_without_description(value, where)


def test_enforced_surfaces_are_published():
    assert set(PROSE_ENFORCED) <= set(PUBLISHED_SURFACES)


@pytest.mark.parametrize("surface", PROSE_ENFORCED)
def test_operations_carry_summary_and_description(
    app: FastAPI, document: dict[str, Any], surface: str
):
    routes = _routes(app)
    operations = list(_operations(document, PUBLISHED_SURFACES[surface]))
    assert operations, f"{surface} publishes no operation, so the check would pass vacuously"

    faults: list[str] = []
    for path, method, operation in operations:
        name = f"{method.upper()} {path}"
        route = routes[(path, method)]
        summary = route.summary or ""
        if not summary.strip():
            faults.append(f"{name}: no summary= on the route")
        elif len(summary) > SUMMARY_MAX_CHARS or summary.endswith("."):
            faults.append(
                f"{name}: summary {summary!r} is over {SUMMARY_MAX_CHARS} characters "
                "or ends in a full stop"
            )
        description = (operation.get("description") or "").strip()
        if not description:
            faults.append(f"{name}: no description")
        elif description == _docstring_description(route):
            faults.append(f"{name}: description comes from the handler docstring, not description=")
        faults.extend(
            f"{name}: parameter {parameter['in']} {parameter['name']!r}"
            for parameter in operation.get("parameters", [])
            if not str(parameter.get("description", "")).strip()
        )
    assert not faults, "\n".join(faults)


@pytest.mark.parametrize("surface", PROSE_ENFORCED)
def test_published_schema_fields_carry_descriptions(document: dict[str, Any], surface: str):
    schemas = document["components"]["schemas"]
    reached: set[str] = set()
    for _path, _method, operation in _operations(document, PUBLISHED_SURFACES[surface]):
        _reached_schemas(operation, schemas, reached)
    assert reached, f"{surface} reaches no schema, so the check would pass vacuously"

    faults = sorted(
        field for name in reached for field in _fields_without_description(schemas[name], name)
    )
    assert not faults, "fields without a description:\n" + "\n".join(faults)
