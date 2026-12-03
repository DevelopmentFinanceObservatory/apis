"""Requires reader-facing prose on the operations the website publishes from the OpenAPI document.

For each surface in `PROSE_ENFORCED`, every operation needs a summary and a description set on its
route, every parameter a description, every field of every schema those operations reach a
description, and a response for each status the code registry binds codes to on its endpoint,
listing those codes. No description, summary or tag text names an internal: a Python module path, an
environment variable, an internal package, or a backticked identifier or call that the document
does not expose. `docs/api-prose.md` sets out how to write each.
"""

from __future__ import annotations

import inspect
import os
import re
import sys
from collections.abc import Iterator
from functools import cache
from typing import Any

import pytest
from dfo_spec_kit.registry import REGISTRY
from fastapi import FastAPI
from fastapi.routing import APIRoute
from starlette.routing import BaseRoute

from dfo_apis.app import all_surfaces
from dfo_platform.app import Surface, create_app
from dfo_platform.codes import PLATFORM_CODE_CATALOGUE, merge_catalogues
from dfo_platform.problem import PROBLEM_JSON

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
def surfaces() -> list[Surface]:
    for var in _GRAPH_ENV_VARS:
        os.environ.pop(var, None)
    return all_surfaces()


@pytest.fixture(scope="module")
def app(surfaces: list[Surface]) -> FastAPI:
    return create_app(surfaces)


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


@pytest.mark.parametrize("surface", PROSE_ENFORCED)
def test_responses_list_every_registry_bound_code(
    app: FastAPI, surfaces: list[Surface], document: dict[str, Any], surface: str
):
    """Every code the registry binds to an operation's endpoint is listed under its status."""
    endpoints = {
        key: endpoint for each in surfaces for key, endpoint in each.registry_endpoints.items()
    }
    endpoints[("GET", "/codes/{code}")] = "platform.codes"
    routes = _routes(app)
    checked = 0
    faults: list[str] = []
    for path, method, operation in _operations(document, PUBLISHED_SURFACES[surface]):
        endpoint = endpoints.get((method.upper(), routes[(path, method)].path))
        bound = {
            (mapping.http_status, entry.code)
            for entry in REGISTRY.entries
            if entry.lifecycle == "active"
            for mapping in entry.mappings
            if mapping.endpoint == endpoint
            and mapping.channel == "problem_details"
            and mapping.http_status is not None
        }
        for status, code in sorted(bound):
            checked += 1
            response = operation["responses"].get(str(status), {})
            if f"`{code}`" not in response.get("description", ""):
                faults.append(f"{method.upper()} {path}: {status} does not list `{code}`")
            elif PROBLEM_JSON not in response.get("content", {}):
                faults.append(f"{method.upper()} {path}: {status} carries no problem body")
    assert checked, f"{surface} binds no registry code, so the check would pass vacuously"
    assert not faults, "registry codes missing from responses:\n" + "\n".join(faults)


# Internal package and component names that mean nothing to an API reader.
_INTERNAL_NAMES_RE = re.compile(
    r"(?<![\w-])(?:dfo_spec_kit|dfo-spec-kit|spec-kit|dfo_platform|dfo_data_tools|"
    r"dfo-data-tools|assembler|presentation_store)(?![\w-])"
)
_MODULE_PATH_RE = re.compile(r"(?<![\w./-])[a-z][a-z0-9_]*(?:\.[a-z_][a-z0-9_]*)+(?![\w-])")
_ENV_VAR_RE = re.compile(r"(?<![\w-])[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+(?![\w-])")
_BACKTICKED_RE = re.compile(r"`([^`\n]+)`")
_CALL_RE = re.compile(r"^[A-Za-z_][\w.]*\(.*\)$")
_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# File extensions and domain endings that follow a dot in prose and name no module.
_NON_MODULE_SUFFIXES = frozenset(
    {
        "json",
        "csv",
        "xlsx",
        "parquet",
        "zip",
        "md",
        "txt",
        "html",
        "pdf",
        "com",
        "org",
        "io",
        "py",
        "cff",
    }
)
_PYTHON_LITERALS = frozenset({"None", "True", "False"})
_PRIVATE_NAME_RE = re.compile(r"(?<![\w`>*<}])_[A-Za-z][\w.]*(?<!_)(?!\w)")
_DOTTED_RE = re.compile(r"^[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+$")
_ABBREVIATIONS = frozenset({"e.g", "i.e"})
_DESCRIPTION_KEYWORDS = frozenset({"description", "summary"})


def _collect_strings(node: object, names: set[str]) -> None:
    """Add every string in a literal (an enum, default or example), including object keys."""
    if isinstance(node, str):
        names.add(node)
    elif isinstance(node, list):
        for item in node:
            _collect_strings(item, names)
    elif isinstance(node, dict):
        for key, item in node.items():
            names.add(str(key))
            _collect_strings(item, names)


def _walk_names(node: object, names: set[str]) -> None:
    """Collect every name the document exposes: fields, parameters, headers, enum values."""
    if isinstance(node, list):
        for item in node:
            _walk_names(item, names)
        return
    if not isinstance(node, dict):
        return
    for keyword, value in node.items():
        if keyword in {"properties", "headers", "schemas", "mapping"} and isinstance(value, dict):
            names.update(str(key) for key in value)
        if keyword == "name" and isinstance(value, str):
            names.add(value)
        if keyword in _LITERAL_KEYWORDS:
            _collect_strings(value, names)
        elif keyword == "properties" and isinstance(value, dict):
            for field in value.values():
                _walk_names(field, names)
        else:
            _walk_names(value, names)


def _exposed_names(document: dict[str, Any]) -> set[str]:
    """The names a reader sees in the document or in an error body, so descriptions may cite them."""
    names: set[str] = set()
    _walk_names(document, names)
    for path in document["paths"]:
        names.update(re.findall(r"[A-Za-z0-9_]+", path))
    registry = merge_catalogues(PLATFORM_CODE_CATALOGUE, *(s.codes for s in all_surfaces()))
    names.update(registry)
    for entry in REGISTRY.entries:
        for mapping in entry.mappings:
            names.update((mapping.endpoint, mapping.channel))
    return names


def _described(
    node: object, schemas: dict[str, Any], where: str, seen: set[str]
) -> Iterator[tuple[str, str]]:
    """Every description or summary string under `node`, with its location, through `$ref`s."""
    if isinstance(node, list):
        for index, item in enumerate(node):
            yield from _described(item, schemas, f"{where}[{index}]", seen)
        return
    if not isinstance(node, dict):
        return
    ref = node.get("$ref")
    if isinstance(ref, str) and ref.startswith(_SCHEMA_REF):
        name = ref.removeprefix(_SCHEMA_REF)
        if name not in seen:
            seen.add(name)
            yield from _described(schemas[name], schemas, f"schema {name}", seen)
    for keyword, value in node.items():
        if keyword in _LITERAL_KEYWORDS:
            continue
        if keyword in _DESCRIPTION_KEYWORDS and isinstance(value, str):
            yield where, value
        elif keyword == "properties" and isinstance(value, dict):
            for name, field in value.items():
                yield from _described(field, schemas, f"{where}.{name}", seen)
        else:
            yield from _described(value, schemas, f"{where}.{keyword}", seen)


def _names_exposed(dotted: str, exposed: set[str]) -> bool:
    """Whether a dotted token is an exposed value, or a path through exposed names."""
    return dotted in exposed or all(part in exposed for part in dotted.split("."))


def _is_dotted_literal(code: str, exposed: set[str]) -> bool:
    """Whether a backticked dotted token is a file name, an upper-case code or an exposed name."""
    return (
        code.split(".")[-1] in _NON_MODULE_SUFFIXES
        or code.isupper()
        or _names_exposed(code, exposed)
    )


def _is_python_in_backticks(code: str, exposed: set[str]) -> bool:
    """Whether backticked `code` is a call, a Python literal, a dotted path the document does
    not expose, or a Python-looking identifier it does not expose."""
    if _CALL_RE.match(code) or code in _PYTHON_LITERALS:
        return True
    if _DOTTED_RE.match(code):
        return not _is_dotted_literal(code, exposed)
    return bool(_IDENTIFIER_RE.match(code)) and code not in exposed and _looks_like_python(code)


def _internal_tokens(text: str, exposed: set[str]) -> Iterator[str]:
    """Tokens in `text` that name an internal: a module path, environment variable, internal
    package, or a backticked call or identifier the document does not expose."""
    for match in _INTERNAL_NAMES_RE.finditer(text):
        yield match.group()
    for match in _ENV_VAR_RE.finditer(text):
        if match.group() not in exposed:
            yield match.group()
    for match in _PRIVATE_NAME_RE.finditer(text):
        yield match.group()
    for match in _MODULE_PATH_RE.finditer(text):
        if match.group() in _ABBREVIATIONS or match.group().split(".")[-1] in _NON_MODULE_SUFFIXES:
            continue
        if not _names_exposed(match.group(), exposed):
            yield match.group()
    for match in _BACKTICKED_RE.finditer(text):
        code = match.group(1).strip()
        if _is_python_in_backticks(code, exposed):
            yield f"`{code}`"


def _looks_like_python(identifier: str) -> bool:
    """A private name, an environment-variable-shaped constant, or the name of a loaded class.
    The API's own wire values are snake_case codes, camelCase graph properties and graph class
    names such as `Source`, so those pass."""
    return (
        identifier.startswith("_")
        or (identifier.isupper() and "_" in identifier)
        or identifier in _class_names()
    )


@cache
def _class_names() -> frozenset[str]:
    """Names of the classes in every loaded module outside the standard library."""
    names: set[str] = set()
    for module in list(sys.modules.values()):
        if module is None or module.__name__.split(".")[0] in sys.stdlib_module_names:
            continue
        for value in list(vars(module).values()):
            if inspect.isclass(value) and value.__name__[:1].isupper():
                names.add(value.__name__)
    return frozenset(names)


@pytest.mark.parametrize("surface", PROSE_ENFORCED)
def test_published_prose_names_no_internals(document: dict[str, Any], surface: str):
    schemas = document["components"]["schemas"]
    exposed = _exposed_names(document)
    operations = list(_operations(document, PUBLISHED_SURFACES[surface]))
    seen: set[str] = set()
    strings: list[tuple[str, str]] = []
    tags: set[str] = set()
    for path, method, operation in operations:
        strings.extend(_described(operation, schemas, f"{method.upper()} {path}", seen))
        tags.update(operation.get("tags", []))
    strings.extend(
        (f"tag {tag['name']}", tag["description"])
        for tag in document.get("tags", [])
        if tag["name"] in tags and tag.get("description")
    )
    assert strings, f"{surface} carries no description, so the check would pass vacuously"

    faults = sorted(
        {
            f"{surface}: {where}: {token}"
            for where, text in strings
            for token in _internal_tokens(text, exposed)
        }
    )
    assert not faults, "descriptions that name an internal:\n" + "\n".join(faults)
