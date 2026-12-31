"""What the whole service refuses a page of another site and a caller that names itself, on every
route it serves. `deploy/README.md` ("Security checks and their tests") lists each defence with
all of its tests. Those that need a database are in `test_threats_live.py`.

The routes are read from the app `create_app` builds, so a new one is held to the same rules."""

from __future__ import annotations

import re

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import dfo_apis.app as service
import dfo_apis.v2.mount as mount
from tests.apis.app import test_public_edge as public_edge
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
    built: list[FastAPI] = []
    build = mount.build_v2_app

    def recorded(*args, **kwargs) -> FastAPI:
        built.append(build(*args, **kwargs))
        return built[-1]

    monkeypatch.setattr(mount, "build_v2_app", recorded)
    client = TestClient(service.create_app(), raise_server_exceptions=False)
    routes = [
        (method, _filled(route.path))
        for route in built[0].state.offered_routes
        for method in route.methods
    ]
    return client, sorted(routes)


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
    internal = [(m, path) for m, path in routes if path.startswith("/internal/")]
    assert internal
    for method, path in internal:
        refused = client.request(method, path, headers=public_edge._OUTSIDE | sent)
        assert (refused.status_code, refused.json()["code"]) == (404, "not_found"), (method, path)
