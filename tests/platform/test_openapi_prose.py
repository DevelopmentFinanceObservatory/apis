"""Requires reader-facing prose on the operations the website publishes from the OpenAPI document.

For each surface in `PROSE_ENFORCED`, every operation needs a summary and a description set on its
route, every parameter a description, every field of every schema those operations reach a
description, and a response for each status the code registry binds codes to on its endpoint,
listing those codes. No description, summary or tag text names an internal: a Python module,
class or function, an environment variable, an internal package, a repository file path, a
deployment host, bucket or service, or a route outside the published API. `docs/api-prose.md`
sets out how to write each.
"""

from __future__ import annotations

import ast
import inspect
import re
from collections.abc import Iterator
from functools import cache
from pathlib import Path
from typing import Any

import fastapi
import pydantic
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
def surfaces() -> Iterator[list[Surface]]:
    with pytest.MonkeyPatch.context() as env:
        for var in _GRAPH_ENV_VARS:
            env.delenv(var, raising=False)
        yield all_surfaces()


@pytest.fixture(scope="module")
def app(surfaces: list[Surface]) -> FastAPI:
    return create_app(surfaces)


@pytest.fixture(scope="module")
def document(app: FastAPI) -> dict[str, Any]:
    return app.openapi()


@pytest.fixture(scope="module")
def exposed(document: dict[str, Any], surfaces: list[Surface]) -> set[str]:
    return _exposed_names(document, surfaces)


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


_REPO_ROOT = Path(__file__).resolve().parents[2]
# The roots the repository's importable packages live under.
_SOURCE_ROOTS = (_REPO_ROOT / "src", *sorted((_REPO_ROOT / "packages").glob("*/src")))

# Distribution and component names that mean nothing to an API reader. Snake-case top-level
# packages join these through `_project_source`.
_INTERNAL_NAMES_RE = re.compile(
    r"(?<![\w-])(?:dfo-spec-kit|spec-kit|dfo-data-tools|dfo-analysis-engine|dfo-apis|"
    r"assembler)(?![\w-])"
)
_DOTTED_RE = re.compile(r"(?<![\w./@:-])[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+(?![\w-])")
_ENV_VAR_RE = re.compile(r"(?<![\w-])[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+(?![\w-])")
_SNAKE_RE = re.compile(r"(?<![\w./-])[a-z][a-z0-9]*(?:_[a-z0-9]+)+(?![\w-])")
_BACKTICKED_RE = re.compile(r"`([^`\n]+)`")
_CALL_RE = re.compile(r"^[A-Za-z_][\w.]*\(.*\)$")
_BARE_CALL_RE = re.compile(r"(?<![\w.`])([A-Za-z_][\w.]*)\(\)")
_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# A relative path with a source or document extension, or under a repository directory.
_FILE_PATH_RE = re.compile(
    r"(?<![\w./-])(?:(?:[\w.-]+/)+[\w.-]+\.(?:py|md|toml|ya?ml|sql|ts|tsx|js|mjs|sh|cfg|ini)"
    r"|(?:src|docs|tests|packages|deploy|scripts|infra|migrations|\.github)/[\w./-]*)(?![\w-])"
)
# A path outside the published `/api/`, `/codes` and `/openapi.json`. It names a route when its
# first segment is in `_INTERNAL_ROUTE_ROOTS` or starts a route the website does not publish;
# any other such path is a JSON pointer into a body, such as `/input/entries/0`.
_UNPUBLISHED_PATH_RE = re.compile(
    r"(?<![\w.:/}-])/(?!api/|codes\b|openapi\.json)([A-Za-z_][\w-]*)(?:\.\w+)*(?:/[\w{}-]+(?:\.\w+)*)*/?"
)
_INTERNAL_ROUTE_ROOTS = frozenset({"internal", "admin", "debug", "metrics", "healthz", "readyz"})
_HOST_RE = re.compile(
    r"(?<![\w-])(?:[\w-]+\.)*(?:run\.app|appspot\.com|cloudfunctions\.net|googleapis\.com)"
    r"(?![\w-])|\blocalhost\b|\b127\.0\.0\.1\b"
)
_BUCKET_RE = re.compile(r"\b(?:gs|s3|bq)://\S*")
_SERVICE_RE = re.compile(
    r"\b(?:Postgres(?:QL)?|BigQuery|Langfuse|Cloud (?:Run|SQL|Storage|Tasks|Scheduler|Build)|"
    r"Secret Manager|Pub/Sub|Redis|Firestore|Terraform|GCS|GCP)\b"
)
# Deployment resource names, such as Cloud Run services and jobs.
_RESOURCE_NAME_RE = re.compile(r"(?<![\w-])dfo-(?:dev|prod|staging|stg)(?:-[a-z0-9]+)+(?![\w-])")
# File extensions and domain endings that follow a dot in prose and name no module.
_NON_MODULE_SUFFIXES = frozenset(
    {"json", "csv", "xlsx", "parquet", "zip", "md", "txt", "html", "pdf", "com", "org", "io", "cff"}
)
_CREATE_TABLE_RE = re.compile(r"CREATE TABLE (?:IF NOT EXISTS )?(?:\w+\.)?(\w+)", re.IGNORECASE)
_PYTHON_LITERALS = frozenset({"None", "True", "False"})
_PRIVATE_NAME_RE = re.compile(r"(?<![\w`>*<}])_[A-Za-z][\w.]*(?<!_)(?!\w)")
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


def _exposed_names(document: dict[str, Any], surfaces: list[Surface]) -> set[str]:
    """The names a reader sees in the document or in an error body, so descriptions may cite them."""
    names: set[str] = set()
    _walk_names(document, names)
    for path in document["paths"]:
        if any(_in_surface(path, prefix) for prefix in PUBLISHED_SURFACES.values()):
            names.update(re.findall(r"[A-Za-z0-9_]+", path))
    registry = merge_catalogues(PLATFORM_CODE_CATALOGUE, *(s.codes for s in surfaces))
    names.update(registry)
    for entry in REGISTRY.entries:
        names.add(entry.code)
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


class _ProjectSource:
    """The names the repository's own Python source defines, read from the files so the result
    does not depend on which modules a test run has imported."""

    def __init__(self) -> None:
        self.modules: set[str] = set()
        self.functions: set[str] = set()
        self.classes: set[str] = set()
        for root in _SOURCE_ROOTS:
            for path in root.rglob("*.py"):
                parts = path.relative_to(root).with_suffix("").parts
                if parts[-1] == "__init__":
                    parts = parts[:-1]
                if parts:
                    self.modules.add(".".join(parts))
                for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                        self.functions.add(node.name)
                    elif isinstance(node, ast.ClassDef):
                        self.classes.add(node.name)
        self.module_leaves = {module.rsplit(".", 1)[-1] for module in self.modules}
        # Snake-case top-level packages and database tables, which prose names bare.
        self.storage_and_packages = {
            module for module in self.modules if "." not in module and "_" in module
        }
        for root in _SOURCE_ROOTS:
            for path in root.rglob("*.sql"):
                self.storage_and_packages.update(
                    table
                    for table in _CREATE_TABLE_RE.findall(path.read_text(encoding="utf-8"))
                    if "_" in table
                )
        # Classes of the frameworks a handler is written in, such as `BaseModel`.
        self.classes.update(
            name
            for module in (fastapi, pydantic)
            for name, value in vars(module).items()
            if inspect.isclass(value) and name[:1].isupper()
        )


@cache
def _project_source() -> _ProjectSource:
    return _ProjectSource()


def _is_internal_dotted(dotted: str, exposed: set[str]) -> bool:
    """Whether a dotted token names a module, or a class the document does not expose, rather
    than a path through exposed fields, a file name or an upper-case code."""
    if dotted in exposed or dotted in _ABBREVIATIONS or dotted.isupper():
        return False
    parts = dotted.split(".")
    if parts[-1] in _NON_MODULE_SUFFIXES:
        return False
    source = _project_source()
    if any(".".join(parts[:end]) in source.modules for end in range(2, len(parts) + 1)):
        return True
    if any(part in source.classes and part not in exposed for part in parts):
        return True
    if parts[0] in source.module_leaves and parts[0] not in exposed:
        return True
    return not all(part in exposed for part in parts)


def _is_python_in_backticks(code: str, exposed: set[str]) -> bool:
    """Whether backticked `code` is a call, a Python literal, an internal dotted path, or an
    identifier the document does not expose that names a project function or class, a private
    name or an environment-variable-shaped constant. The API's own wire values are snake_case
    codes, camelCase graph properties and graph class names such as `Source`, so those pass."""
    if _CALL_RE.match(code) or code in _PYTHON_LITERALS:
        return True
    if "." in code and _IDENTIFIER_RE.match(code.replace(".", "_")):
        return _is_internal_dotted(code, exposed)
    if not _IDENTIFIER_RE.match(code) or code in exposed:
        return False
    source = _project_source()
    return (
        code.startswith("_")
        or (code.isupper() and "_" in code)
        or code in source.classes
        or ("_" in code and code in source.functions)
    )


def _route_roots(document: dict[str, Any]) -> frozenset[str]:
    """The first segment of every route the document holds outside the published surfaces."""
    return _INTERNAL_ROUTE_ROOTS | {
        path.split("/")[1]
        for path in document["paths"]
        if not any(_in_surface(path, prefix) for prefix in PUBLISHED_SURFACES.values())
    }


def _internal_tokens(
    text: str, exposed: set[str], route_roots: frozenset[str] = _INTERNAL_ROUTE_ROOTS
) -> Iterator[str]:
    """Tokens in `text` that name an internal: a module, class or function, an environment
    variable, an internal package, a repository file path, a deployment host, bucket, service
    or resource, or a route outside the published API."""
    for pattern in (
        _INTERNAL_NAMES_RE,
        _PRIVATE_NAME_RE,
        _FILE_PATH_RE,
        _HOST_RE,
        _BUCKET_RE,
        _SERVICE_RE,
        _RESOURCE_NAME_RE,
    ):
        for match in pattern.finditer(text):
            yield match.group()
    for match in _UNPUBLISHED_PATH_RE.finditer(text):
        if match.group(1) in route_roots:
            yield match.group()
    for match in _BARE_CALL_RE.finditer(text):
        if match.group(1) not in exposed:
            yield match.group()
    for match in _ENV_VAR_RE.finditer(text):
        if match.group() not in exposed:
            yield match.group()
    internal_names = _project_source().storage_and_packages
    for match in _SNAKE_RE.finditer(text):
        if match.group() in internal_names and match.group() not in exposed:
            yield match.group()
    for match in _DOTTED_RE.finditer(text):
        if _is_internal_dotted(match.group(), exposed):
            yield match.group()
    for match in _BACKTICKED_RE.finditer(text):
        code = match.group(1).strip()
        if _is_python_in_backticks(code, exposed):
            yield f"`{code}`"


@pytest.mark.parametrize("surface", PROSE_ENFORCED)
def test_published_prose_names_no_internals(
    document: dict[str, Any], exposed: set[str], surface: str
):
    schemas = document["components"]["schemas"]
    route_roots = _route_roots(document)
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
            for token in _internal_tokens(text, exposed, route_roots)
        }
    )
    assert not faults, "descriptions that name an internal:\n" + "\n".join(faults)


@pytest.mark.parametrize(
    ("text", "internal"),
    [
        ("See src/search/engine/core.py.", True),
        ("See `src/search/engine/core.py`.", True),
        ("The rules are in docs/api-prose.md.", True),
        ("Read from dfo-dev-dc-datacommons-service-zms5lj4zhq-nn.a.run.app.", True),
        (
            "Fetched from https://dfo-dev-dc-datacommons-service-zms5lj4zhq-nn.a.run.app/v2/node.",
            True,
        ),
        ("Frames are kept in gs://dfo-prod-frames/snapshots.", True),
        ("The job calls /internal/refresh.", True),
        ("The job calls `/internal/refresh`.", True),
        ("The service health is at /healthz.", True),
        ("Built by the datasets_api package.", True),
        ("Built by the graph_api package.", True),
        ("Served by dfo_apis.", True),
        ("Kept in the description_record table.", True),
        ("Kept in Postgres.", True),
        ("Counted in BigQuery.", True),
        ("Traced in Langfuse.", True),
        ("Run by the Cloud Run job dfo-dev-datasets-maintenance.", True),
        ("Run by dfo-prod-datasets-maintenance.", True),
        ("Written by `describe_version`.", True),
        ("Written by describe_version().", True),
        ("Computed in `search.render.no_data`.", True),
        ("Computed in search.render.no_data.", True),
        ("Mirrors skills_index.SkillFrontMatter.", True),
        ("Set GRAPH_DCP_TOKEN.", True),
        ("Read through `SearchSettings`.", True),
        ("Each row carries `content_version`.", False),
        ("An unknown dataset answers `404` with code `not_found`.", False),
        ("Pass `limit` to shorten the page.", False),
        ("Call `GET /api/datasets/{id}/members` for the members.", False),
        ("See /codes/not_found for the code.", False),
        ("The refusal points at `/input/entries/0`.", False),
        ("The site serves the document at /openapi.json.", False),
        ("Download it from https://developmentfinance.org/descriptions/schema/v1/x.json.", False),
        ("Returns data/codes.csv, e.g. for a StatVar.", False),
    ],
)
def test_internal_names_are_told_from_public_ones(
    document: dict[str, Any], exposed: set[str], text: str, internal: bool
):
    found = list(_internal_tokens(text, exposed, _route_roots(document)))

    assert bool(found) is internal, found
