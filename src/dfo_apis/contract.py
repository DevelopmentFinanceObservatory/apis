"""The v2 contract as the package ships it.

`v2/openapi.json` is `contract/v2/openapi.yaml` rendered as JSON
(`scripts/sync_v2_openapi.py`), read with `importlib.resources` because the runtime image
installs only the wheel. Route 2 serves it cut to the public operations the deployment
serves (`served_openapi_bytes`), and the problem statuses and actions, the
cache headers, the request bounds and the limits per tier are read from it, so the running
code and the published contract state the same numbers. This module imports no other of
`dfo_apis`, so the Datasets worker reads its limits here as the `/v2` routes do.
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
    """One problem code's status and action, from the contract's `x-problem-registry`."""

    status: int
    action: Action


@functools.cache
def openapi_bytes() -> bytes:
    """The packaged contract document, with the operations under `/internal/`."""
    return importlib.resources.files(__package__).joinpath("v2/openapi.json").read_bytes()


_METHODS = frozenset({"get", "put", "post", "delete", "options", "head", "patch", "trace"})
_PARAMETER = re.compile(r"\{[^}]*\}")
_INTERNAL = "/internal/"
"""The prefix of the operations only first-party services may call."""
_SCHEMAS = "#/components/schemas/"


def _template(path: str) -> str:
    """`path` with each parameter's name dropped, so `/v2/jobs/{id}` and `/v2/jobs/{job_id}`
    name one path."""
    return _PARAMETER.sub("{}", path)


def _schema_names(value: object) -> Iterator[str]:
    """The component schema each reference under `value` names or points into."""
    if isinstance(value, dict):
        for item in value.values():
            yield from _schema_names(item)
    elif isinstance(value, list):
        for item in value:
            yield from _schema_names(item)
    elif isinstance(value, str) and value.startswith(_SCHEMAS):
        yield value.removeprefix(_SCHEMAS).split("/")[0]


def _reachable_schemas(root: object, schemas: Mapping[str, Any]) -> set[str]:
    """The names of `schemas` that `root` references, directly or through another of them."""
    found: set[str] = set()
    pending = set(_schema_names(root))
    while pending:
        name = pending.pop()
        found.add(name)
        pending |= set(_schema_names(schemas[name])) - found
    return found


def served_openapi_bytes(operations: Collection[tuple[str, str]]) -> bytes:
    """The packaged document cut to the public ones of `operations`, `(method, path)` pairs a
    deployment serves, rendered as the packaged file is (`scripts/sync_v2_openapi.py`).

    A path under `/internal/` is dropped. Any other path item keeps the methods `operations`
    names and its other members, and one left with no method is dropped. The tags and the
    component schemas are those the kept operations use, directly or through another schema.
    Every other member stays whole."""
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
    """The header parameters the contract documents on `operations`, `(method, path)` pairs."""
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
    """The packaged contract document, parsed."""
    return json.loads(openapi_bytes())


@functools.cache
def validator(name: str) -> Validator:
    """The check of a value against the contract's schema `name`."""
    return Draft202012Validator(
        {"$ref": f"#/components/schemas/{name}", "components": document()["components"]}
    )


@functools.cache
def code_rules() -> Mapping[str, CodeRule]:
    """Every problem code the contract registers, with its one status and action."""
    registry = document()["x-problem-registry"]
    return {
        code: CodeRule(status=entry["status"], action=entry["action"])
        for code, entry in registry.items()
    }


@functools.cache
def warning_codes() -> frozenset[str]:
    """Every warning code the contract declares (`x-warning-codes`)."""
    return frozenset(warning_params())


@functools.cache
def warning_params() -> Mapping[str, frozenset[str]]:
    """The params the contract declares for each warning code (`x-warning-codes`): the `params`
    the code always has and the `optional-params` it has where the answer can state them."""
    return {
        code: frozenset([*entry.get("params", ()), *entry.get("optional-params", ())])
        for code, entry in document()["x-warning-codes"].items()
        if isinstance(entry, dict)
    }


def warning_severity(code: str) -> str:
    """The severity the contract declares for the warning `code` (`x-warning-codes`)."""
    return document()["x-warning-codes"][code]["severity"]


def caveat_severity(kind: str) -> str:
    """The severity the contract declares for a description's caveat of `kind`, under
    `x-caveat-kinds` or, for a warning code, `x-warning-codes`. `warn` for a kind it does not
    declare, so that no caveat about the figures is set aside."""
    declared = document()["x-warning-codes"] | document()["x-caveat-kinds"]
    entry = declared.get(kind)
    return entry["severity"] if isinstance(entry, dict) else "warn"


def input_bounds() -> Mapping[str, int]:
    """The contract's request bounds (`x-input-bounds`), such as `body_kib` and `json_depth`."""
    return {k: v for k, v in document()["x-input-bounds"].items() if isinstance(v, int)}


_DERIVE_NAME = re.compile(r"[A-Za-z0-9_.-]+")


def derive_name_fits(name: str) -> bool:
    """Whether `name` can be that of an input or a step of a new calculation: a short label, and no
    sentence."""
    return (
        len(name) <= input_bounds()["derive_name_characters"]
        and _DERIVE_NAME.fullmatch(name) is not None
    )


def minute_rates() -> Mapping[str, Mapping[str, int]]:
    """Each tier's per-minute rate of each class (`x-limits`), such as
    `minute_rates()["anonymous"]["build"]`. A class with no `minute` entry is left out."""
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
    """The rows and the source requests of the largest build a caller of `tier` may start
    (`x-limits`)."""
    largest = document()["x-limits"][tier]["largest_build"]
    return largest["rows"], largest["source_requests"]


def header_const(name: str) -> str:
    """The fixed value the contract gives the response header component `name`."""
    return document()["components"]["headers"][name]["schema"]["const"]
