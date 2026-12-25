"""The served-answer checker over a hand-built document, independent of the service."""

from __future__ import annotations

import json

import httpx
import pytest
from fastapi import FastAPI

from dfo_data_tools.platform.web import app as web_app
from tests.apis.v2 import conformance

DOCUMENT = {
    "openapi": "3.1.0",
    "x-common-problem-codes": {"codes": ["internal_error"]},
    "paths": {
        "/v2/things/{id}": {
            "get": {
                "operationId": "getThing",
                "x-problem-codes": ["not_found"],
                "responses": {
                    "200": {
                        "description": "A thing.",
                        "headers": {
                            "Cache-Control": {"schema": {"type": "string"}},
                            "ETag": {"required": True, "schema": {"type": "string"}},
                            "X-Count": {"$ref": "#/components/headers/Count"},
                            "x-dfo-commit": {"schema": {"type": "string"}},
                            "x-dfo-trace-id": {"schema": {"type": "string"}},
                        },
                        "content": {
                            "application/json": {"schema": {"$ref": "#/components/schemas/Thing"}},
                            "text/csv": {"schema": {"type": "string"}},
                        },
                    },
                    "304": {"description": "Not modified."},
                    "default": {"$ref": "#/components/responses/Problem"},
                },
            }
        },
        "/v2/things/latest": {
            "get": {"operationId": "getLatest", "responses": {"204": {"description": "None."}}}
        },
    },
    "components": {
        "headers": {"Count": {"schema": {"type": "integer", "minimum": 0}}},
        "responses": {
            "Problem": {
                "description": "A problem.",
                "content": {
                    "application/problem+json": {"schema": {"$ref": "#/components/schemas/Problem"}}
                },
            }
        },
        "schemas": {
            "Thing": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "at": {"type": "string", "format": "date-time"},
                },
                "required": ["id"],
                "additionalProperties": False,
            },
            "Problem": {
                "type": "object",
                "properties": {"code": {"type": "string"}, "status": {"type": "integer"}},
                "required": ["code", "status"],
            },
        },
    },
}
THING = {"ETag": '"1"', "content-type": "application/json"}
PROBLEM = {"content-type": "application/problem+json"}


def _kinds(
    status: int,
    headers: dict[str, str],
    body: object = None,
    *,
    path: str = "/v2/things/a1",
    raw: bytes | None = None,
    composed: bool = False,
) -> list[str]:
    content = raw if raw is not None else json.dumps(body).encode() if body is not None else b""
    response = httpx.Response(status, headers=headers, content=content)
    found = conformance.check("GET", path, response, document=DOCUMENT, composed=composed)
    return [v.kind for v in found]


def test_a_conforming_answer_has_no_violations():
    assert _kinds(200, {**THING, "X-Count": "3"}, {"id": "a1"}) == []
    assert _kinds(304, {}) == []
    assert _kinds(404, PROBLEM, {"code": "not_found", "status": 404}) == []
    assert _kinds(500, PROBLEM, {"code": "internal_error", "status": 500}) == []


def test_the_most_literal_template_wins():
    response = httpx.Response(204)
    assert conformance.check("GET", "/v2/things/latest", response, document=DOCUMENT) == []


@pytest.mark.parametrize(
    ("status", "headers", "body", "kind"),
    [
        pytest.param(202, THING, {"id": "a1"}, "undeclared_status", id="success-status"),
        pytest.param(200, THING, {"id": "a1", "extra": 1}, "body_schema", id="closed-schema"),
        pytest.param(
            200,
            {"content-type": "application/json"},
            {"id": "a1"},
            "missing_header",
            id="required-header",
        ),
        pytest.param(
            200,
            {**THING, "content-type": "text/plain"},
            {"id": "a1"},
            "content_type",
            id="content-type",
        ),
        pytest.param(
            200, {**THING, "X-Count": "-1"}, {"id": "a1"}, "header_value", id="header-value"
        ),
        pytest.param(
            200, {**THING, "Location": "/x"}, {"id": "a1"}, "undeclared_header", id="more-headers"
        ),
        pytest.param(
            500,
            {"content-type": "application/json"},
            {"code": "internal_error", "status": 500},
            "content_type",
            id="default-problem-media",
        ),
        pytest.param(
            409, PROBLEM, {"code": "edit_conflict", "status": 409}, "problem_code", id="code"
        ),
        pytest.param(
            404, PROBLEM, {"code": "not_found", "status": 500}, "problem_status", id="status"
        ),
        pytest.param(
            304,
            {"content-type": "application/json"},
            {"id": "a1"},
            "undeclared_content",
            id="body-without-content",
        ),
    ],
)
def test_a_breach_is_reported_by_kind(status, headers, body, kind):
    assert _kinds(status, headers, body) == [kind]


@pytest.mark.parametrize(
    ("cache_control", "missing"),
    [
        pytest.param("no-store", ["x-dfo-commit", "x-dfo-trace-id"], id="private"),
        pytest.param("public, max-age=60", ["x-dfo-commit"], id="shared-cacheable"),
    ],
)
def test_a_composed_app_answer_carries_its_outer_headers(cache_control, missing):
    headers = {**THING, "Cache-Control": cache_control}
    assert _kinds(200, headers, {"id": "a1"}) == []
    response = httpx.Response(200, headers=headers, content=b'{"id": "a1"}')
    found = conformance.check("GET", "/v2/things/a1", response, document=DOCUMENT, composed=True)
    assert [(v.kind, v.detail) for v in found] == [("missing_header", name) for name in missing]


@pytest.mark.parametrize(
    ("at", "valid"),
    [
        ("2026-12-16T12:00:00Z", True),
        ("2026-12-16T12:00:00.123456+01:00", True),
        ("2026-12-16T12:00:00", False),
        ("2026-12-16", False),
        ("2026-02-30T12:00:00Z", False),
    ],
    ids=["utc", "offset", "no-offset", "date", "no-such-day"],
)
def test_a_date_time_is_checked(at, valid):
    assert _kinds(200, THING, {"id": "a1", "at": at}) == ([] if valid else ["body_schema"])


def test_only_an_app_with_the_composed_outer_layer_is_composed():
    app = FastAPI()
    assert not conformance.is_composed(app)
    # `create_app` installs this layer on every app it composes.
    web_app._install_trace_id_outermost_middleware_stack(
        app, commit="c", caller=web_app._caller_settings_from_env()
    )
    assert conformance.is_composed(app)


def test_a_non_json_body_is_not_validated():
    headers = {**THING, "content-type": "text/csv; charset=utf-8"}
    assert _kinds(200, headers, raw=b"not,json\n") == []


def test_an_unread_body_is_not_validated():
    response = httpx.Response(200, headers=THING, stream=httpx.ByteStream(b'{"extra": 1}'))
    assert conformance.check("GET", "/v2/things/a1", response, document=DOCUMENT) == []


def test_an_undeclared_path_is_a_violation_unless_the_route_is_missing():
    assert _kinds(200, THING, {"id": "a1"}, path="/v2/other") == ["undeclared_path"]
    assert _kinds(404, {}, path="/v2/other") == []
    assert _kinds(200, {}, path="/elsewhere") == []
    assert conformance.in_scope("/internal/graph/other")
    assert not conformance.in_scope("/internal/graph")


def test_an_undeclared_method_is_a_violation():
    response = httpx.Response(200)
    found = conformance.check("POST", "/v2/things/a1", response, document=DOCUMENT)
    assert [v.kind for v in found] == ["undeclared_method"]
    preflight = conformance.check("OPTIONS", "/v2/things/a1", response, document=DOCUMENT)
    assert preflight == []


@pytest.mark.parametrize(
    ("environ", "expected"),
    [
        pytest.param({}, "enforce", id="unset"),
        pytest.param({"DFO_V2_CONFORMANCE_REPORT": "r.jsonl"}, "enforce", id="report-file-alone"),
        pytest.param({"DFO_V2_CONFORMANCE": "off"}, "off", id="off"),
        pytest.param({"DFO_V2_CONFORMANCE": "report"}, "report", id="report"),
    ],
)
def test_the_check_enforces_unless_a_mode_is_named(environ, expected):
    assert conformance.mode(environ) == expected


def test_an_unknown_mode_is_refused():
    with pytest.raises(ValueError, match="off, report or enforce"):
        conformance.mode({"DFO_V2_CONFORMANCE": "warn"})
