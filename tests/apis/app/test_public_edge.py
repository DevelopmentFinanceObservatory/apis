"""The service with a public address (`DFO_PUBLIC_EDGE`): who it says called, and which paths
it answers without a service account."""

from __future__ import annotations

import json

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

import dfo_apis.app as service
from dfo_apis.datasets.admission.principals import ObserveServiceAccount, Principals
from dfo_apis.public_edge import RequireServiceAccount, install_client_address
from dfo_apis.v2.callers import address_caller, publishes, v2_caller
from dfo_data_tools.platform.runtime.config import CallerSettings
from dfo_data_tools.platform.wire.caller import address_key
from search.engine.app import search_surface
from tests.apis.datasets.admission import test_principals as identities
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.fixtures import FakeGraph, FakeLLM

verify_accounts = identities.verify_accounts
_KEY = "k" * 32
_RELAY = "relay-secret"
_SITE = {"x-dfo-service-token": identities._TOKEN}
_NAMED = "ip:" + "a" * 32
_CLIENT = address_key("203.0.113.7", hmac_key=_KEY, ipv6_prefix=56)


def _principal_settings():
    return identities._settings(
        principal_source="account", principal_accounts={"publish": [identities._ACCOUNT]}
    )


@pytest.fixture
def edge(verify_accounts) -> TestClient:
    caller = CallerSettings(caller_principal=_RELAY, caller_hmac_key=_KEY)  # type: ignore[arg-type]
    principals = Principals.resolve(settings=_principal_settings())
    app = FastAPI()

    @app.get("/readyz/who")
    @app.get("/api/who")
    def who(request: Request) -> dict[str, object]:
        found = v2_caller(request, principals=principals, caller=caller)
        return {
            "key": found.key,
            "address": address_caller(request, caller).key,
            "publishes": publishes(request, found, principals=principals),
        }

    app.add_middleware(RequireServiceAccount, principals=principals)
    app.add_middleware(ObserveServiceAccount, principals=principals)
    install_client_address(app)
    return TestClient(app)


@pytest.mark.parametrize(
    ("headers", "key"),
    [
        ({"cf-connecting-ip": "203.0.113.7"}, _CLIENT),
        ({"cf-connecting-ip": "203.0.113.7", "x-forwarded-for": "198.51.100.1"}, _CLIENT),
        ({"x-forwarded-for": "198.51.100.1"}, "unresolved"),
        ({"cf-connecting-ip": "not-an-address", "x-forwarded-for": "198.51.100.1"}, "unresolved"),
    ],
    ids=["cloudflare", "written-by-the-client", "not-through-cloudflare", "malformed"],
)
def test_a_client_is_named_by_the_address_cloudflare_saw(edge, headers, key) -> None:
    assert edge.get("/readyz/who", headers=headers).json()["address"] == key


@pytest.mark.parametrize("header", ["x-dfo-caller", "x-dfo-end-caller"])
def test_only_a_service_account_may_name_another_caller(edge, header) -> None:
    sent = {
        "cf-connecting-ip": "203.0.113.7",
        "x-dfo-caller-principal": _RELAY,
        "x-dfo-caller": _NAMED,
        header: _NAMED,
    }
    assert edge.get("/readyz/who", headers=sent).json()["key"] == _CLIENT
    relayed = edge.get("/readyz/who", headers={**sent, **_SITE}).json()
    assert (relayed["key"], relayed["publishes"]) == (_NAMED, False)
    assert edge.get("/readyz/who", headers=_SITE).json()["publishes"]


def test_a_first_party_path_needs_a_service_account(edge) -> None:
    refused = edge.get("/api/who")
    assert (refused.status_code, refused.json()["code"]) == (404, "not_found")
    unknown = edge.get("/api/who", headers={"x-dfo-service-token": "other.service.token"})
    assert (unknown.status_code, unknown.json()["code"]) == (401, "unauthenticated")
    assert edge.get("/api/who", headers=_SITE).status_code == 200


@pytest.fixture
def composed(monkeypatch: pytest.MonkeyPatch, verify_accounts) -> None:
    def search(**kwargs):
        return search_surface(graph=FakeGraph(), llm=FakeLLM(), sdmx=FakeSdmxClient(), **kwargs)

    monkeypatch.setattr(service, "search_surface", search)
    for name, value in {
        "DFO_PUBLIC_EDGE": "true",
        "DFO_V2_MOUNT_SERVICE": "true",
        "DFO_V2_MOUNT_GRAPH": "true",
        "DFO_GRAPH_SURFACE": "true",
        "DFO_CALLER_HMAC_KEY": _KEY,
        "DATASETS_PRINCIPAL_SOURCE": "account",
        "DATASETS_SERVICE_TOKEN_AUDIENCE": _principal_settings().service_token_audience,
        "DATASETS_PRINCIPAL_ACCOUNTS": json.dumps({"refresh": [identities._ACCOUNT]}),
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("DFO_TRUSTED_PROXY_HOPS", raising=False)


def test_the_service_answers_outsiders_on_v2_and_the_probes_alone(composed) -> None:
    client = TestClient(service.create_app())
    assert client.get("/v2").status_code == 200
    robots = client.get("/robots.txt")
    assert (robots.status_code, robots.text) == (200, "User-agent: *\nDisallow: /\n")
    assert client.get("/internal/refresh").status_code != 404
    outside = {"cf-connecting-ip": _CLIENT}
    assert client.get("/internal/refresh", headers=outside).status_code == 404
    for path in ("/openapi.json", "/codes/not_found", "/api/search", "/internal/graph/names"):
        refused = client.get(path)
        assert (refused.status_code, refused.headers["x-robots-tag"]) == (404, "noindex"), path
    assert client.get("/codes/not_found", headers=_SITE).status_code == 200


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("DATASETS_PRINCIPAL_SOURCE", "secret"),
        ("DATASETS_PRINCIPAL_ACCOUNTS", "{}"),
        ("DFO_CALLER_HMAC_KEY", ""),
        ("DFO_TRUSTED_PROXY_HOPS", "1"),
    ],
)
def test_the_service_does_not_start_open_without_a_check_it_needs(
    composed, monkeypatch, name, value
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(RuntimeError, match=name):
        service.create_app()
