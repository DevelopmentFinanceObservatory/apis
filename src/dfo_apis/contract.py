"""The v2 contract as the package ships it.

`v2/openapi.json` is `contract/v2/openapi.yaml` rendered as JSON and read as a package resource,
because the runtime image installs only the wheel. Limits, codes and headers are read from it, so
the code and the published contract agree. This module imports nothing else of `dfo_apis`, so the
Datasets worker can read it.
"""

from __future__ import annotations

import functools
import importlib.resources
import json
import re
from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from jsonschema import Draft202012Validator
from jsonschema.protocols import Validator

type Action = Literal["retry", "fix", "stop"]


@dataclass(frozen=True, slots=True)
class CodeRule:
    status: int
    action: Action


@functools.cache
def openapi_bytes() -> bytes:
    return importlib.resources.files(__package__).joinpath("v2/openapi.json").read_bytes()


_METHODS = frozenset({"get", "put", "post", "delete", "options", "head", "patch", "trace"})
_PARAMETER = re.compile(r"\{[^}]*\}")
_INTERNAL = "/internal/"
_SCHEMAS = "#/components/schemas/"


def _template(path: str) -> str:
    """Parameter names are dropped, so `{id}` and `{job_id}` name one path."""
    return _PARAMETER.sub("{}", path)


def _schema_names(value: object) -> Iterator[str]:
    if isinstance(value, dict):
        for item in value.values():
            yield from _schema_names(item)
    elif isinstance(value, list):
        for item in value:
            yield from _schema_names(item)
    elif isinstance(value, str) and value.startswith(_SCHEMAS):
        yield value.removeprefix(_SCHEMAS).split("/")[0]


def _reachable_schemas(root: object, schemas: Mapping[str, Any]) -> set[str]:
    found: set[str] = set()
    pending = set(_schema_names(root))
    while pending:
        name = pending.pop()
        found.add(name)
        pending |= set(_schema_names(schemas[name])) - found
    return found


def served_openapi_bytes(operations: Collection[tuple[str, str]]) -> bytes:
    """The document cut to the public ones of `operations`, `(method, path)` pairs. `/internal/`
    paths are always dropped, and tags and schemas are cut to those the kept operations use.
    """
    served = {(method.lower(), _template(path)) for method, path in operations}
    cut = dict(document())
    paths: dict[str, Any] = {}
    for path, item in document()["paths"].items():
        if path.startswith(_INTERNAL):
            continue
        kept = {
            key: value
            for key, value in item.items()
            if key not in _METHODS or (key, _template(path)) in served
        }
        if kept.keys() & _METHODS:
            paths[path] = kept
    cut["paths"] = paths
    tags = {
        tag
        for item in paths.values()
        for method in item.keys() & _METHODS
        for tag in item[method].get("tags", ())
    }
    cut["tags"] = [tag for tag in document()["tags"] if tag["name"] in tags]
    components = document()["components"]
    schemas = components["schemas"]
    used = _reachable_schemas({**cut, "components": {**components, "schemas": {}}}, schemas)
    cut["components"] = {
        **components,
        "schemas": {name: schema for name, schema in schemas.items() if name in used},
    }
    return (json.dumps(cut, indent=1, ensure_ascii=False) + "\n").encode()


def request_headers(operations: Collection[tuple[str, str]]) -> frozenset[str]:
    served = {(method.lower(), _template(path)) for method, path in operations}
    shared = document()["components"]["parameters"]
    names = set()
    for path, item in document()["paths"].items():
        for method in _METHODS & item.keys():
            if (method, _template(path)) not in served:
                continue
            for parameter in item[method].get("parameters", ()):
                if ref := parameter.get("$ref"):
                    parameter = shared[ref.rpartition("/")[2]]
                if parameter["in"] == "header":
                    names.add(parameter["name"])
    return frozenset(names)


@functools.cache
def document() -> Mapping[str, Any]:
    return json.loads(openapi_bytes())


@functools.cache
def validator(name: str) -> Validator:
    return Draft202012Validator(
        {"$ref": f"#/components/schemas/{name}", "components": document()["components"]}
    )


@functools.cache
def code_rules() -> Mapping[str, CodeRule]:
    registry = document()["x-problem-registry"]
    return {
        code: CodeRule(status=entry["status"], action=entry["action"])
        for code, entry in registry.items()
    }


@functools.cache
def warning_codes() -> frozenset[str]:
    return frozenset(warning_params())


@functools.cache
def warning_params() -> Mapping[str, frozenset[str]]:
    return {
        code: frozenset([*entry.get("params", ()), *entry.get("optional-params", ())])
        for code, entry in document()["x-warning-codes"].items()
        if isinstance(entry, dict)
    }


def warning_severity(code: str) -> str:
    return document()["x-warning-codes"][code]["severity"]


def caveat_severity(kind: str) -> str:
    """`warn` for an undeclared kind, so that no caveat about the figures is set aside."""
    declared = document()["x-warning-codes"] | document()["x-caveat-kinds"]
    entry = declared.get(kind)
    return entry["severity"] if isinstance(entry, dict) else "warn"


def input_bounds() -> Mapping[str, int]:
    return {k: v for k, v in document()["x-input-bounds"].items() if isinstance(v, int)}


_DERIVE_NAME = re.compile(r"[A-Za-z0-9_.-]+")


def derive_name_fits(name: str) -> bool:
    return (
        len(name) <= input_bounds()["derive_name_characters"]
        and _DERIVE_NAME.fullmatch(name) is not None
    )


def minute_rates() -> Mapping[str, Mapping[str, int]]:
    """A class with no `minute` entry is left out."""
    return {
        tier: {
            name: entry["minute"]
            for name, entry in classes.items()
            if isinstance(entry, dict) and isinstance(entry.get("minute"), int)
        }
        for tier, classes in document()["x-limits"].items()
        if isinstance(classes, dict)
    }


def largest_build(tier: str) -> tuple[int, int]:
    largest = document()["x-limits"][tier]["largest_build"]
    return largest["rows"], largest["source_requests"]


def header_const(name: str) -> str:
    return document()["components"]["headers"][name]["schema"]["const"]
