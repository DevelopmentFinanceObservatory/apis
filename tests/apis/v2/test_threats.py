"""What the whole service refuses a page of another site and a caller that names itself, on every
route it serves. `deploy/README.md` ("Security checks and their tests") lists each defence with
all of its tests. Those that need a database are in `test_threats_live.py`.

The routes are read from the app `create_app` builds, so a new one is held to the same rules."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import dfo_apis.app as service
import dfo_apis.v2.mount as mount
from dfo_apis.datasets.admission.principals import Principals
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.public_edge import _is_probe
from dfo_apis.v2.runtime import RuntimeCell
from tests.apis.app import test_public_edge as public_edge
from tests.apis.datasets.admission import test_principals as identities
from tests.apis.v2.test_api_keys import SITE_KEY
from tests.apis.v2.token_support import install_signer

composed = public_edge.composed
verify_accounts = public_edge.verify_accounts

_OWN = "https://site.example.com"
_FOREIGN = "https://elsewhere.example.com"
_READS = {"GET", "HEAD", "OPTIONS"}
_ANY_ORIGIN = ("POST", "/v2/datasets")
"""Stores a definition, which any caller may. It calls no model and builds nothing."""
# What an HTML form, or a script that asks no permission, can send across sites.
_FORM_TYPES = (
    None,
    "text/plain",
    "application/x-www-form-urlencoded",
    "multipart/form-data; boundary=b",
)

type Routes = list[tuple[str, str]]


def _filled(path: str) -> str:
    return re.sub(r"\{[^}]+\}", "x", path)


@pytest.fixture
def served(composed, monkeypatch) -> tuple[TestClient, Routes]:
    """The composed service with every surface and its public address on, not started, and the
    method and path of each operation it offers."""
    for surface in ("DATASETS", "GRAPH", "PRESENTATION"):
        monkeypatch.setenv(f"DFO_{surface}_SURFACE", "true")
    monkeypatch.setenv("DFO_CORS_ORIGINS", _OWN)
    monkeypatch.setenv("DATASETS_PRINCIPAL_ACCOUNTS", json.dumps({"pin": [identities._ACCOUNT]}))
    built: list[FastAPI] = []
    build = mount.build_v2_app

    def recorded(*args, **kwargs) -> FastAPI:
        built.append(build(*args, **kwargs))
        return built[-1]

    monkeypatch.setattr(mount, "build_v2_app", recorded)
    app = service.create_app()
    client = TestClient(app, raise_server_exceptions=False)
    offered = [*built[0].state.offered_routes, *app.routes]
    routes = {
        (method, _filled(route.path))
        for route in offered
        for method in getattr(route, "methods", None) or ()
    }
    return client, sorted(routes)


def _first_party(routes: Routes) -> Routes:
    """The operations for services alone. Cloud Run's probe has no credential to send."""
    found = [(m, path) for m, path in routes if path.startswith("/internal/")]
    found = [(m, path) for m, path in found if not _is_probe(path)]
    assert {path.split("/")[2] for _, path in found} >= {
        "accounts",
        "components",
        "datasets",
        "graph",
        "presentation",
        "search",
    }
    return found


def _public_writes(routes: Routes) -> Routes:
    writes = [(m, path) for m, path in routes if path.startswith("/v2") and m not in _READS]
    assert {("POST", "/v2/search/resolve"), ("POST", "/v2/datasets/x/versions")} <= {*writes}
    return writes


@pytest.mark.parametrize("origin", [_FOREIGN, "null"])
def test_a_page_of_another_site_can_start_no_work(served, origin) -> None:
    client, routes = served
    for method, path in _public_writes(routes):
        asked = client.options(
            path, headers={"origin": origin, "access-control-request-method": method}
        )
        assert "access-control-allow-origin" not in asked.headers, (method, path)
        if (method, path) == _ANY_ORIGIN:
            continue
        sent = {"origin": origin, "content-type": "application/json"}
        refused = client.request(method, path, content=b"{}", headers=sent)
        assert (refused.status_code, refused.json()["code"]) == (403, "forbidden"), (method, path)
    allowed = client.options(
        "/v2/search/resolve", headers={"origin": _OWN, "access-control-request-method": "POST"}
    )
    assert allowed.headers["access-control-allow-origin"] == _OWN


@pytest.mark.parametrize("sent", _FORM_TYPES)
def test_a_form_can_start_no_work(served, sent) -> None:
    client, _ = served
    for path in ("/v2/search/resolve", "/v2/datasets/x/versions", "/v2/datasets"):
        headers = {} if sent is None else {"content-type": sent}
        refused = client.post(path, content=b"{}", headers=headers)
        assert (refused.status_code, refused.json()["code"]) == (415, "unsupported_media_type")


@pytest.mark.parametrize(
    "credential", ["none", "relay-secret", "id-token", "visitor-token", "api-key"]
)
def test_no_first_party_route_answers_a_caller_without_a_service_account(
    served, tmp_path, monkeypatch, credential
) -> None:
    client, routes = served
    sent = {
        "none": {},
        "relay-secret": {
            "x-dfo-caller-principal": public_edge._RELAY,
            "x-dfo-caller": public_edge._NAMED,
        },
        "id-token": public_edge._ID_TOKEN,
        "visitor-token": install_signer(tmp_path, monkeypatch)(tier="first-party", sub="website"),
        "api-key": {"x-api-key": SITE_KEY},
    }[credential]
    internal = _first_party(routes)
    for method, path in internal:
        refused = client.request(method, path, headers=public_edge._OUTSIDE | sent)
        assert (refused.status_code, refused.json()["code"]) == (404, "not_found"), (method, path)


def test_every_first_party_route_refuses_an_account_without_its_grant(served, monkeypatch) -> None:
    """The account is verified and gets past the public address on its `pin` grant, which opens
    no route. A route that checks no grant of its own would answer it."""
    client, routes = served
    settings = DatasetsBuildSettings.from_env()
    runtime = SimpleNamespace(settings=settings, principals=Principals.resolve(settings=settings))
    monkeypatch.setattr(RuntimeCell, "is_set", True)
    monkeypatch.setattr(RuntimeCell, "get", lambda self: runtime)
    for method, path in _first_party(routes):
        refused = client.request(method, path, headers=public_edge._OUTSIDE | public_edge._SITE)
        assert (refused.status_code, refused.json()["code"]) == (403, "forbidden"), (method, path)
