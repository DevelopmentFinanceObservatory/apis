"""Checks each operation's documented refusals, code and status together, on the generated
OpenAPI document of every surface.

The per-endpoint sweeps (`test_registry_binding.py`, `tests/graph_api/test_refusal_registry.py`)
prove that a door's exemplars and its endpoint's registry mappings agree, so they leave open on
which of an endpoint's routes each code is documented. Here every operation must document
exactly the code-status pairs its endpoint maps, less those `_ONLY_ON` keeps to some of the
endpoint's routes, and the routes `_ONLY_ON` names are drawn from the handlers. A pair absent
from `_ONLY_ON` is expected on every route of its endpoint. So the table guards a mapping
narrowed or widened on a pair it lists: a write-only code added to a read route, or a run-only
code to the anchor, fails here even though every per-endpoint sweep passes. A new pair mapped on
every route of its endpoint passes; the rows of
`test_the_reviewed_routes_document_what_their_handlers_raise`, the share GET route's
`payload_too_large` among them as a negative control, guard the reviewed cases of that.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi import FastAPI

from dfo_analysis_engine.refusal import RefusalCode
from dfo_apis.app import all_surfaces
from dfo_platform.app import _CODES_PATH, _CODES_REGISTRY_ENDPOINT, Surface, create_app
from tests.code_registry import operation_of, registered_status_codes

_HTTP_METHODS = frozenset({"get", "put", "post", "delete", "patch"})
_GRAPH_ENV_VARS = (
    "GRAPH_DCP_BASE_URL",
    "GRAPH_DCP_TOKEN",
    "GRAPH_NODE_POOL_SIZE",
    "GRAPH_RESOLVE_TIMEOUT_SECONDS",
    "GRAPH_NODE_TIMEOUT_SECONDS",
)
# A code line in a response description, as `dfo_platform.app._code_line` writes it.
_CODE_LINE_RE = re.compile(r"^- `([a-z0-9_]+)`", re.MULTILINE)

# The platform documents `request_invalid` under 400 on every operation that validates input,
# whatever the registry maps (`test_openapi_error_responses.py` checks that rule), so it is left
# out of both sides here.
_VALIDATION = ("request_invalid", 400)

_ANALYSIS = "POST /api/datasets/analysis"
_ANCHOR = "POST /api/datasets/analysis/anchor"

# The engine refusals the anchor raises: `parsed_populations` (`op_spec_invalid`), `admit`
# (`mixed_time_grain`) and `latest_period` (`rolling_anchor_unresolved`,
# `rolling_grain_unsupported`) in `datasets_api.analysis.run_anchor`. Every other engine refusal
# comes from planning or running the steps, which the anchor never does.
_ANCHOR_ENGINE_CODES = frozenset(
    {
        "op_spec_invalid",
        "mixed_time_grain",
        "rolling_anchor_unresolved",
        "rolling_grain_unsupported",
    }
)
# Datasets codes of the analysis run alone: `several_members`, `recipe_not_found` and
# `rendering_not_recorded` come from `_plan_node` expanding a ref or derived root, which the
# anchor's Spec and dataset roots never are; `recipe_not_migrated` and `recipe_frozen` from
# replaying a stored recipe; and `verify_not_permitted` from the run's `verify` flag.
_RUN_ONLY_CODES = frozenset(
    {
        "several_members",
        "recipe_not_found",
        "rendering_not_recorded",
        "recipe_not_migrated",
        "recipe_frozen",
        "verify_not_permitted",
    }
)

_SHARES = "/api/presentation/shares"
_SHARE = f"{_SHARES}/{{share_id}}"
_SHARE_SLOT = f"{_SHARE}/slots/{{slot}}"
_SHARE_WRITES = frozenset({f"POST {_SHARES}", f"POST {_SHARE}/snapshot", f"PUT {_SHARE}"})
_SHARE_SLOT_READS = frozenset({f"GET {_SHARE_SLOT}", f"GET {_SHARE_SLOT}/data"})
_DERIVED_FILES = frozenset(
    {
        "GET /api/datasets/derived/{id}/{content_version}/file",
        "GET /api/datasets/derived/{id}/{content_version}/files/{digest}",
    }
)
_RECIPE_READS = frozenset(
    {
        "GET /api/datasets/frames/{spec_id}/{content_version}/recipe",
        "GET /api/datasets/recipes/replays/{replay_key}",
    }
)
_SNAPSHOT_VERSION_READS = frozenset(
    {
        "GET /api/datasets/derived/{id}/{content_version}",
        "GET /api/datasets/{id}/renderings/{content_version}",
        "GET /api/datasets/{id}/{content_version}",
    }
)
_SNAPSHOT_SPEC_READS = frozenset(
    {
        "GET /api/datasets/{id}/renderings/{content_version}",
        "GET /api/datasets/{id}/versions",
        "GET /api/datasets/{id}/{content_version}",
    }
)


_SCHEMA = "GET /api/graph/schema"
_SCHEMA_BUILDS = frozenset({_SCHEMA, f"{_SCHEMA}/terms", f"{_SCHEMA}/terms/un_system"})
_ORIGIN_ROUTES = frozenset(
    {f"{_SCHEMA}/terms/un_system", f"{_SCHEMA}/usage/base", f"{_SCHEMA}/usage/un_system"}
)
# `graph_api.doors.schema`: the document and terms builds read and list the graph, refusing a
# listing cut at its cap or a document DFO declares nothing in; the UN terms build lists the UN
# deployment; the usage build reads Provenance nodes; the origin usage builds read no graph; an
# origin the deployment does not serve answers `not_found`. The search door
# (`graph_api.doors.schema_search`) answers only `service_unavailable`, beside the
# `request_invalid` of request validation.
_GRAPH_SCHEMA_ONLY_ON: dict[tuple[str, str, int], frozenset[str]] = {
    ("graph.schema", "internal_error", 500): _SCHEMA_BUILDS,
    ("graph.schema", "upstream_error", 502): _SCHEMA_BUILDS | {f"{_SCHEMA}/usage"},
    ("graph.schema", "not_found", 404): _ORIGIN_ROUTES,
    ("graph.schema", "timeout", 504): _SCHEMA_BUILDS | {f"{_SCHEMA}/usage"} | _ORIGIN_ROUTES,
}


def _analysis_only_on() -> dict[tuple[str, str, int], frozenset[str]]:
    run_only = (
        frozenset(code.value for code in RefusalCode) - _ANCHOR_ENGINE_CODES
    ) | _RUN_ONLY_CODES
    statuses = {"recipe_not_found": 404, "recipe_not_migrated": 503, "verify_not_permitted": 403}
    return {
        ("datasets.analysis", code, statuses.get(code, 422)): frozenset({_ANALYSIS})
        for code in run_only
    }


# Code-status pairs an endpoint maps that only some of its routes raise, keyed by
# (endpoint, code, status), with the routes that raise them. Every other pair an endpoint maps is
# documented on each of its routes.
_ONLY_ON: dict[tuple[str, str, int], frozenset[str]] = {
    **_analysis_only_on(),
    # `_serve_spec_options_head` in `datasets_api.doors.definition` refuses an unknown id only
    # when no body came with it; a POST carries a definition and registers the id
    # (`test_concurrent_posts_of_one_unregistered_definition_register_it_once`).
    ("datasets.options", "spec_not_found", 404): frozenset({"GET /api/datasets/{id}/options"}),
    # Only a posted definition can name another id than the path's.
    ("datasets.options", "spec_id_mismatch", 422): frozenset({"POST /api/datasets/{id}/options"}),
    # A derived frame's file routes read a stored analysis frame: no registered Spec, no
    # rendering on request, and no rate conversion.
    **{
        ("datasets.files", code, status): frozenset(
            {
                "GET /api/datasets/{id}/{content_version}/file",
                "GET /api/datasets/{id}/{content_version}/files/{digest}",
            }
        )
        for code, status in (
            ("spec_not_found", 404),
            ("identity_quarantined", 500),
            ("capability_unavailable", 501),
            ("rollup_not_summable", 422),
        )
    },
    # A digest names one stored artifact; a format selection renders a missing file.
    ("datasets.files", "artifact_not_found", 404): frozenset(
        {
            "GET /api/datasets/{id}/{content_version}/files/{digest}",
            *(operation for operation in _DERIVED_FILES if operation.endswith("/files/{digest}")),
        }
    ),
    # A recipe write refuses a frame the store does not hold and a conflicting recipe; the reads
    # refuse a pair or key holding no recipe.
    ("datasets.recipe", "publish_conflict", 409): frozenset(
        {"PUT /api/datasets/frames/{spec_id}/{content_version}/recipe"}
    ),
    ("datasets.recipe", "snapshot_not_found", 404): frozenset(
        {"PUT /api/datasets/frames/{spec_id}/{content_version}/recipe"}
    ),
    ("datasets.recipe", "recipe_not_found", 404): _RECIPE_READS,
    # The versions page lists what a Spec holds and names no version of its own; a derived
    # frame has no registered Spec or identity row.
    ("datasets.snapshot", "artifact_expired", 410): _SNAPSHOT_VERSION_READS,
    ("datasets.snapshot", "snapshot_not_found", 404): _SNAPSHOT_VERSION_READS,
    ("datasets.snapshot", "snapshot_revoked", 410): _SNAPSHOT_VERSION_READS,
    ("datasets.snapshot", "identity_quarantined", 500): _SNAPSHOT_SPEC_READS,
    ("datasets.snapshot", "spec_not_found", 404): _SNAPSHOT_SPEC_READS,
    **_GRAPH_SCHEMA_ONLY_ON,
    # The share door (`presentation_api.doors.shares`) refuses a create's `payload` over its
    # limit (`SharePayloadTooLarge`), and its create, replace and snapshot conversion spend the
    # share or pin allowance.
    ("presentation.shares", "payload_too_large", 413): frozenset({f"POST {_SHARES}"}),
    ("presentation.shares", "allowance_exhausted", 429): _SHARE_WRITES,
    # A slot read draws its card on a frame, so it refuses as a render does.
    **{
        ("presentation.shares", code, status): _SHARE_SLOT_READS
        for code, status in (
            ("binding_invalid", 400),
            ("constraint_violation", 400),
            ("frame_expired", 410),
            ("frame_not_served", 404),
            ("release_mismatch", 503),
            ("resource_exhausted", 400),
            ("schema_invalid", 400),
            ("unsupported_schema_version", 422),
        )
    },
    # A write pins the frames its cards draw, and a write racing another refuses
    # `edit_conflict`; every route but the sample names a share that may not exist.
    ("presentation.shares", "frame_unavailable", 404): _SHARE_WRITES
    | _SHARE_SLOT_READS
    | {f"PUT {_SHARE}/import"},
    ("presentation.shares", "edit_conflict", 409): _SHARE_WRITES | _SHARE_SLOT_READS,
    ("presentation.shares", "not_found", 404): frozenset(
        {
            f"DELETE {_SHARE}",
            f"GET {_SHARE}",
            f"GET {_SHARE}/history",
            *_SHARE_SLOT_READS,
            *_SHARE_WRITES,
            f"PUT {_SHARE}/import",
        }
    ),
    # A replace of a snapshot refuses `share_not_replaceable`; only the import admits one
    # principal and stores a share under an id it names.
    ("presentation.shares", "share_not_replaceable", 409): frozenset({f"PUT {_SHARE}"}),
    ("presentation.shares", "share_id_taken", 409): frozenset({f"PUT {_SHARE}/import"}),
    ("presentation.shares", "share_import_not_permitted", 403): frozenset({f"PUT {_SHARE}/import"}),
    # The sample route alone checks the verify principal.
    ("presentation.shares", "verify_not_permitted", 403): frozenset(
        {"GET /api/presentation/share-sample"}
    ),
    # A replace, a snapshot conversion and a delete check the share's write token first.
    **{
        ("presentation.shares", code, 403): frozenset(
            {f"DELETE {_SHARE}", f"POST {_SHARE}/snapshot", f"PUT {_SHARE}"}
        )
        for code in ("write_token_invalid", "write_token_required")
    },
}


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
def endpoints(surfaces: list[Surface]) -> dict[str, str]:
    """The registry endpoint of each bound operation, keyed `"METHOD path"`, the platform's
    `GET /codes/{code}` among them."""
    bound = {
        operation_of(key): endpoint
        for surface in surfaces
        for key, endpoint in surface.registry_endpoints.items()
    }
    bound[operation_of(("GET", _CODES_PATH))] = _CODES_REGISTRY_ENDPOINT
    return bound


def _documented(operation: dict[str, Any]) -> frozenset[tuple[str, int]]:
    """The code-status pairs `operation`'s non-2xx responses list."""
    return frozenset(
        (code, int(status))
        for status, response in operation["responses"].items()
        if status.isdigit() and int(status) >= 400
        for code in _CODE_LINE_RE.findall(response.get("description", ""))
    )


def _operations(document: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    for path, item in document["paths"].items():
        for method, operation in item.items():
            if method in _HTTP_METHODS:
                yield f"{method.upper()} {path}", operation


def _expected(operation: str, endpoint: str | None) -> frozenset[tuple[str, int]]:
    """The pairs `operation` must document: its endpoint's, less those kept to other routes."""
    if endpoint is None:
        return frozenset()
    return frozenset(
        (code, status)
        for code, status in registered_status_codes(endpoint)
        if operation in _ONLY_ON.get((endpoint, code, status), frozenset({operation}))
    )


def test_every_operation_documents_the_refusals_its_handler_raises(app, endpoints):
    document = app.openapi()
    faults: list[str] = []
    checked = 0
    for operation, body in _operations(document):
        endpoint = endpoints.get(operation)
        documented = _documented(body) - {_VALIDATION}
        expected = _expected(operation, endpoint) - {_VALIDATION}
        checked += bool(expected)
        if documented - expected:
            faults.append(f"{operation}: documents {sorted(documented - expected)} it never raises")
        if expected - documented:
            faults.append(f"{operation}: omits {sorted(expected - documented)}")
    assert checked > 50, f"only {checked} operations document a refusal"
    assert not faults, "\n".join(faults)


def test_every_route_limit_names_routes_of_its_endpoint(endpoints):
    """A row of `_ONLY_ON` that names a route outside its endpoint, or a pair the endpoint does
    not map, would let the check above pass by naming nothing."""
    by_endpoint: dict[str, set[str]] = {}
    for operation, endpoint in endpoints.items():
        by_endpoint.setdefault(endpoint, set()).add(operation)
    faults = [
        f"{key}: {sorted(operations - by_endpoint.get(key[0], set()))}"
        for key, operations in _ONLY_ON.items()
        if not operations <= by_endpoint.get(key[0], set())
    ] + [
        f"{key}: not mapped on its endpoint"
        for key in _ONLY_ON
        if (key[1], key[2]) not in registered_status_codes(key[0])
    ]
    assert not faults, "\n".join(faults)


@pytest.mark.parametrize(
    ("operation", "code", "status", "documented"),
    [
        # A write-only code on the share read: the negative control.
        (f"GET {_SHARE}", "payload_too_large", 413, False),
        (f"POST {_SHARES}", "payload_too_large", 413, True),
        (_ANCHOR, "several_members", 422, False),
        (_ANCHOR, "recipe_not_found", 404, False),
        (_ANCHOR, "operation_uncovered", 422, False),
        (_ANCHOR, "rolling_anchor_unresolved", 422, True),
        ("POST /api/datasets/{id}/options", "spec_not_found", 404, False),
        ("GET /api/datasets/{id}/options", "spec_not_found", 404, True),
        # Request tests in tests/graph_api and tests/search_catalogue answer each of these.
        ("POST /api/graph/schema/check", "upstream_error", 502, True),
        ("POST /api/graph/schema/check", "service_unavailable", 503, True),
        ("POST /api/graph/schema/check", "timeout", 504, True),
        ("GET /api/graph/node/{dcid}", "timeout", 504, True),
        ("POST /api/graph/nodes", "timeout", 504, True),
        ("GET /api/graph/node/{dcid}/members", "timeout", 504, True),
        ("GET /api/graph/documentation/{dcid}", "timeout", 504, True),
        ("POST /api/graph/resolve", "timeout", 504, True),
        ("GET /api/search/catalogue", "service_unavailable", 503, True),
        ("GET /api/graph/schema", "service_unavailable", 503, True),
        ("GET /api/graph/schema/usage/base", "upstream_error", 502, False),
    ],
)
def test_the_reviewed_routes_document_what_their_handlers_raise(
    app, operation: str, code: str, status: int, documented: bool
):
    method, path = operation.split(" ", 1)
    body = app.openapi()["paths"][path][method.lower()]
    assert ((code, status) in _documented(body)) is documented
