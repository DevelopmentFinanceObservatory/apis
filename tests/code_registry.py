"""What the code registry maps, read the way the refusal sweeps compare a door against it."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from functools import cache

import pytest
from dfo_spec_kit.registry import load_registry
from starlette.routing import compile_path

from dfo_platform.app import Surface
from dfo_platform.doors import RouteKey, route_keys
from tests.spec_kit_bundle import spec_kit_dir

_REGISTRY_SCHEMA = "schemas/registry/code-registry.schema.json"


@cache
def _registered_mappings() -> frozenset[tuple[str, str, int, tuple[str, ...]]]:
    """Every active code's problem details as (endpoint, code, status, operations) rows. A
    mapping that names no operations, as on `platform.any`, has an empty tuple."""
    return frozenset(
        (mapping.endpoint, entry.code, mapping.http_status, mapping.operations or ())
        for entry in load_registry().entries
        if entry.lifecycle == "active"
        for mapping in entry.mappings
        if mapping.channel == "problem_details" and mapping.http_status is not None
    )


def _registered_pairs(operation: str | None) -> frozenset[tuple[str, str, int]]:
    """The (endpoint, code, status) triples, kept to mappings that list `operation` when one is
    given."""
    return frozenset(
        (endpoint, code, status)
        for endpoint, code, status, operations in _registered_mappings()
        if operation is None or operation in operations
    )


def problem_statuses(code: str, endpoint: str, *, operation: str | None = None) -> set[int]:
    """The statuses the registry gives active `code`'s problem details on `endpoint`, on the
    mappings that list `operation` (`"METHOD path"`) when one is given."""
    return {
        status
        for mapped, mapped_code, status in _registered_pairs(operation)
        if mapped == endpoint and mapped_code == code
    }


def registered_status_codes(
    endpoint: str, *, operation: str | None = None
) -> frozenset[tuple[str, int]]:
    """The active `problem_details` code-status pairs on `endpoint`, on the mappings that list
    `operation` (`"METHOD path"`) when one is given. Manifest warnings use a separate channel
    without HTTP statuses."""
    return frozenset(
        (code, status)
        for mapped, code, status in _registered_pairs(operation)
        if mapped == endpoint
    )


def registered_endpoints(prefix: str) -> set[str]:
    """Every registry endpoint whose name starts with `prefix` and maps a problem status."""
    return {endpoint for endpoint, _, _ in _registered_pairs(None) if endpoint.startswith(prefix)}


def unbound_routes(surface: Surface) -> frozenset[RouteKey]:
    """The surface's routes that name no registry endpoint, one key per method."""
    return route_keys(surface.router) - set(surface.registry_endpoints)


def operation_of(key: RouteKey) -> str:
    """The registry's spelling of a route: its method and its path as the OpenAPI document
    spells it, with path converters dropped (`"GET /api/graph/node/{dcid}"`)."""
    method, path = key
    return f"{method} {compile_path(path)[1]}"


def bound_operations(registry_endpoints: Iterable[tuple[RouteKey, str]]) -> dict[str, set[str]]:
    """The operations each registry endpoint is bound to, from `registry_endpoints` items."""
    found: dict[str, set[str]] = {}
    for key, endpoint in registry_endpoints:
        found.setdefault(endpoint, set()).add(operation_of(key))
    return found


@cache
def schema_operations() -> dict[str, frozenset[str]]:
    """Each endpoint's operations as the pinned spec-kit's code registry schema lists them, read
    from the checkout `DFO_SPEC_KIT_DIR` names. A missing checkout skips the caller, and fails it
    when `DFO_SPEC_KIT_REQUIRED` is set."""
    path = spec_kit_dir() / _REGISTRY_SCHEMA
    if not path.is_file():
        if os.environ.get("DFO_SPEC_KIT_REQUIRED"):
            raise RuntimeError(f"DFO_SPEC_KIT_REQUIRED is set but {path} does not exist")
        pytest.skip("code registry schema not found -- set DFO_SPEC_KIT_DIR")
    schema = json.loads(path.read_text(encoding="utf-8"))
    found: dict[str, frozenset[str]] = {}
    for rule in schema["$defs"]["mapping"]["allOf"]:
        endpoint = rule.get("if", {}).get("properties", {}).get("endpoint", {}).get("const")
        then = rule.get("then", {}).get("properties", {})
        enum = then.get("operations", {}).get("items", {}).get("enum")
        if endpoint is not None and enum is not None:
            found[endpoint] = frozenset(enum)
    return found
