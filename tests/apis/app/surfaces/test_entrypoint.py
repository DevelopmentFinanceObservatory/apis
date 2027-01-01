from __future__ import annotations

import json
import re
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from dfo_apis.app import create_app, create_v2_app, deployed_surfaces
from dfo_apis.contract import document
from dfo_data_tools.platform.telemetry.trace import TRACE_ID_HEADER
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue

_REPO_ROOT = Path(__file__).resolve().parents[4]
_FACTORY_RE = re.compile(r"--factory\s+(\S+)")

_BUILTIN_DOC_PATHS = frozenset({"/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"})

_PLATFORM_ROUTE_PATHS = frozenset({"/codes/{code}"})


def _expected_route_paths() -> frozenset[str]:
    surface_paths = {
        route.path
        for surface in deployed_surfaces()
        for route in surface.router.routes
        if getattr(route, "path", None) is not None
    }
    return frozenset(surface_paths | _PLATFORM_ROUTE_PATHS)


def _factory_string(text: str) -> str:
    match = _FACTORY_RE.search(text)
    assert match is not None, "no --factory argument found"
    return match.group(1)


def _dockerfile_factory() -> str:
    return _factory_string((_REPO_ROOT / "Dockerfile").read_text())


def _justfile_dev_factory() -> str:
    match = re.search(r'^dev: \(_dev "([^"]+)"\)$', (_REPO_ROOT / "justfile").read_text(), re.M)
    assert match is not None, "the dev recipe names no app factory"
    return match.group(1)


def _route_paths(app: FastAPI) -> set[str]:
    return {path for path in app.openapi()["paths"] if path not in _BUILTIN_DOC_PATHS}


def test_dockerfile_and_justfile_dev_target_name_the_same_factory():
    assert _dockerfile_factory() == _justfile_dev_factory()


def test_factory_resolves_to_the_expected_route_set():
    module_path, _, attr = _dockerfile_factory().partition(":")
    assert module_path and attr, f"malformed --factory string: {_dockerfile_factory()!r}"

    import importlib

    module = importlib.import_module(module_path)
    factory = getattr(module, attr)
    app = factory()
    assert isinstance(app, FastAPI)
    assert _route_paths(app) == _expected_route_paths()


def test_deployed_app_honors_dfo_cors_origins_on_a_real_preflight(monkeypatch):
    """Through `create_v2_app`, which applies `parse_cors_origins()` app-wide, unlike Search's
    factory.
    """
    monkeypatch.setenv("DFO_CORS_ORIGINS", "https://app.example.com")
    monkeypatch.setenv("DFO_DATASETS_SURFACE", "true")
    app = create_v2_app()
    client = TestClient(app, raise_server_exceptions=False)
    schema = client.get("/v2/openapi.json")
    assert schema.status_code == 200, schema.text
    assert "post" in schema.json()["paths"]["/v2/search/resolve"]

    resp = client.options(
        "/v2/search/resolve",
        headers={
            "Origin": "https://app.example.com",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type, x-dfo-client",
        },
    )
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "https://app.example.com"


def test_component_write_cors_is_enabled_with_the_write_routes(monkeypatch, serve_catalogue):
    serve_catalogue(FakeCatalogue())
    monkeypatch.setenv("DFO_CORS_ORIGINS", "https://app.example.com")
    monkeypatch.setenv("DFO_DATASETS_SURFACE", "true")
    for enabled in ("false", "true"):
        monkeypatch.setenv("DFO_PRESENTATION_SURFACE", enabled)
        client = TestClient(create_app())
        origin = {"Origin": "https://app.example.com"}
        read = client.options(
            "/v2/components?owner=me",
            headers={
                **origin,
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "authorization",
            },
        )
        assert read.status_code == (200 if enabled == "true" else 400)
        allowed = read.headers["access-control-allow-headers"].lower().split(", ")
        assert ("authorization" in allowed) is (enabled == "true")
        for method, headers in (
            ("POST", "content-type, authorization, idempotency-key"),
            ("PATCH", "content-type, authorization, if-match"),
            ("DELETE", "authorization, if-match"),
        ):
            path = "/v2/components" if method == "POST" else "/v2/components/comp_" + "0" * 26
            response = client.options(
                path,
                headers={
                    **origin,
                    "Access-Control-Request-Method": method,
                    "Access-Control-Request-Headers": headers,
                },
            )
            assert response.status_code == (200 if enabled == "true" else 400)
        api_key = client.options(
            "/v2/components",
            headers={
                **origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "x-api-key",
            },
        )
        assert api_key.status_code == 400
        exposed = client.get("/codes/service_unavailable", headers=origin)
        names = {
            header.strip().lower()
            for header in exposed.headers["access-control-expose-headers"].split(",")
        }
        assert ({"etag", "location"} <= names) is (enabled == "true")
        assert {"x-ratelimit-limit", "retry-after"} <= names


def test_a_preflight_allows_every_header_the_contract_documents(monkeypatch, serve_catalogue):
    serve_catalogue(FakeCatalogue())
    listed = "https://app.example.com"
    monkeypatch.setenv("DFO_CORS_ORIGINS", listed)
    for name in ("DATASETS", "GRAPH", "PRESENTATION"):
        monkeypatch.setenv(f"DFO_{name}_SURFACE", "true")
    client = TestClient(create_app())
    parameters = document()["components"]["parameters"]
    asked = set()
    for path, item in json.loads(client.get("/v2/openapi.json").content)["paths"].items():
        for method, operation in item.items():
            if not path.startswith("/v2") or method not in {"get", "post", "patch", "delete"}:
                continue
            named = [
                parameters.get(p.get("$ref", "").split("/")[-1], p)
                for p in operation.get("parameters", [])
            ]
            headers = [p["name"] for p in named if p.get("in") == "header"]
            if any("writeToken" in scheme for scheme in operation.get("security", [])):
                headers.append("x-dfo-write-token")
            asked.update(headers)
            response = client.options(
                path,
                headers={
                    "Origin": "https://elsewhere.example" if method == "get" else listed,
                    "Access-Control-Request-Method": method.upper(),
                    "Access-Control-Request-Headers": ", ".join([*headers, "traceparent"]),
                },
            )
            assert response.status_code == 200, (method, path, headers, response.text)
    assert {"Prefer", "If-None-Match", "If-Match", "Idempotency-Key", "x-dfo-write-token"} <= asked


def test_deployed_app_preflight_carries_trace_id_header(monkeypatch):
    """`_trace_id_dispatch` wraps `CORSMiddleware`, so it stamps preflights that never reach
    further.
    """
    monkeypatch.setenv("DFO_CORS_ORIGINS", "https://app.example.com")
    monkeypatch.setenv("DFO_DATASETS_SURFACE", "true")
    app = create_v2_app()
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.options(
        "/v2/search/resolve",
        headers={
            "Origin": "https://app.example.com",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "https://app.example.com"
    assert TRACE_ID_HEADER in resp.headers


def test_deployed_app_rejected_preflight_carries_trace_id_header(monkeypatch):
    monkeypatch.setenv("DFO_CORS_ORIGINS", "https://app.example.com")
    monkeypatch.setenv("DFO_DATASETS_SURFACE", "true")
    app = create_v2_app()
    client = TestClient(app, raise_server_exceptions=False)

    disallowed_origin = client.options(
        "/v2/search/resolve",
        headers={
            "Origin": "https://evil.example.com",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert disallowed_origin.status_code == 400
    assert TRACE_ID_HEADER in disallowed_origin.headers

    disallowed_method = client.options(
        "/v2/search/resolve",
        headers={
            "Origin": "https://app.example.com",
            "Access-Control-Request-Method": "DELETE",
        },
    )
    assert disallowed_method.status_code == 400
    assert TRACE_ID_HEADER in disallowed_method.headers
