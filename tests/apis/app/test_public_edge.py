"""The service with a public address (`DFO_PUBLIC_EDGE`): who it says called, and which paths
it answers without a service account."""

from __future__ import annotations

import base64
import json
import logging

import pytest
from fastapi import Request
from fastapi.responses import RedirectResponse
from fastapi.testclient import TestClient

import dfo_apis.app as service
from dfo_apis.datasets.admission.ledger import caller_class
from dfo_apis.datasets.admission.principals import Grant, Principals
from dfo_apis.datasets.runtime.config import PrincipalSettings
from dfo_apis.v2.callers import address_caller, publishes, v2_caller
from dfo_data_tools.platform.runtime.config import CallerSettings
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from dfo_data_tools.platform.wire.caller import address_key, current_delivery_identity
from search.engine.app import search_surface
from tests.apis.datasets.admission import test_principals as identities
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.fixtures import FakeGraph, FakeLLM

verify_accounts = identities.verify_accounts
_KEY = "k" * 32
_RELAY = "relay-secret"
_SITE = {"x-dfo-service-token": identities._TOKEN}
_UNKNOWN = {"x-dfo-service-token": "other.service.token"}
_OUTSIDE = {"cf-connecting-ip": "203.0.113.7"}
_NAMED = "ip:" + "a" * 32
_STUDIO = "conversation:" + "b" * 32
_CLIENT = address_key("203.0.113.7", hmac_key=_KEY, ipv6_prefix=56)
_PROBES = ("/readyz", "/readyz/v2/schema")
_CLAIMED = "someone@project.iam.gserviceaccount.com"
_CLAIMS = base64.urlsafe_b64encode(json.dumps({"email": _CLAIMED, "aud": "x"}).encode()).decode()
_ID_TOKEN = {"x-serverless-authorization": f"Bearer h.{_CLAIMS}.s"}
"""An ID token nothing has checked, as a stranger can write one."""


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
        "DFO_CALLER_PRINCIPAL": _RELAY,
        "DATASETS_PRINCIPAL_SOURCE": "account",
        "DATASETS_SERVICE_TOKEN_AUDIENCE": identities._AUDIENCE,
        "DATASETS_PRINCIPAL_ACCOUNTS": json.dumps({"refresh": [identities._ACCOUNT]}),
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("DFO_TRUSTED_PROXY_HOPS", raising=False)


def _serve(monkeypatch: pytest.MonkeyPatch, grant: str) -> TestClient:
    """The composed service, its one account granted `grant`, with routes that say who it takes
    each request to be from."""
    monkeypatch.setenv("DATASETS_PRINCIPAL_ACCOUNTS", json.dumps({grant: [identities._ACCOUNT]}))
    app = service.create_app()

    def who(request: Request) -> dict[str, object]:
        principals = Principals.resolve(settings=PrincipalSettings())
        caller = CallerSettings.from_env()
        found = v2_caller(request, principals=principals, caller=caller)
        delivered = current_delivery_identity()
        return {
            "key": found.key,
            "address": address_caller(request, caller).key,
            "publishes": publishes(request, found, principals=principals),
            "delivered": (delivered.caller_source, delivered.upstream),
            "class": caller_class(),
        }

    for path in ("/v/who/called/here", "/internal/who", *_PROBES):
        app.get(path)(who)
    return TestClient(app)


@pytest.fixture
def edge(composed, monkeypatch) -> TestClient:
    return _serve(monkeypatch, "publish")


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
    assert edge.get("/v/who/called/here", headers=headers).json()["address"] == key


@pytest.mark.parametrize("header", ["x-dfo-caller", "x-dfo-end-caller"])
def test_only_a_service_account_may_name_another_caller(edge, header) -> None:
    sent = {
        "cf-connecting-ip": "203.0.113.7",
        "x-dfo-caller-principal": _RELAY,
        "x-dfo-caller": _NAMED,
        header: _NAMED,
    }
    assert edge.get("/v/who/called/here", headers=sent).json()["key"] == _CLIENT
    relayed = edge.get("/v/who/called/here", headers={**sent, **_SITE}).json()
    assert (relayed["key"], relayed["publishes"]) == (_NAMED, False)
    assert edge.get("/v/who/called/here", headers=_SITE).json()["publishes"]


def test_a_first_party_path_needs_a_service_account(edge) -> None:
    refused = edge.get("/internal/who")
    assert (refused.status_code, refused.json()["code"]) == (404, "not_found")
    assert edge.get("/internal/who", headers=_SITE).status_code == 200


@pytest.mark.parametrize(
    "path",
    [
        pytest.param(
            "/v2",
            marks=pytest.mark.conformance_exempt(
                "the contract names no service token, which only this project's services send",
                paths=("/v2",),
            ),
        ),
        "/v/who/called/here",
        "/internal/who",
        "/readyz",
    ],
)
def test_a_service_account_without_a_grant_is_refused_on_every_path(edge, path) -> None:
    refused = edge.get(path, headers=_UNKNOWN)
    assert (refused.status_code, refused.json()["code"]) == (401, "unauthenticated")


# `share_import` opens nothing, so its account has no grant.
@pytest.mark.parametrize("grant", [grant for grant in Grant if grant is not Grant.share_import])
def test_any_grant_admits_an_account_and_records_makes_it_nobody_on_v2(
    composed, monkeypatch, grant
) -> None:
    edge = _serve(monkeypatch, grant)
    assert edge.get("/codes/not_found", headers=_SITE).status_code == 200
    named = edge.get("/v/who/called/here", headers=_SITE | _OUTSIDE).json()["key"]
    assert named == (_CLIENT if grant is Grant.records else f"account:{identities._ACCOUNT}")


def test_a_leaked_relay_secret_takes_no_name_or_class_in_the_platform(edge) -> None:
    sent = {
        **_OUTSIDE,
        **_ID_TOKEN,
        "x-dfo-caller-principal": _RELAY,
        "x-dfo-caller": _STUDIO,
    }
    forged = edge.get("/v/who/called/here", headers=sent).json()
    assert (forged["delivered"], forged["class"]) == (["address", None], "outside")
    relayed = edge.get("/v/who/called/here", headers=sent | _SITE).json()
    assert (relayed["delivered"], relayed["class"]) == (
        ["vouched", identities._ACCOUNT],
        "studio",
    )


@pytest.mark.parametrize(("sent", "account"), [({}, "absent"), (_SITE, identities._ACCOUNT)])
def test_the_request_log_names_only_a_verified_account(edge, caplog, sent, account) -> None:
    with caplog.at_level(logging.INFO, logger="dfo_platform.request"):
        edge.get("/v/who/called/here", headers=_OUTSIDE | _ID_TOKEN | sent)
    line = next(record for record in caplog.records if record.getMessage() == "request")
    fields = getattr(line, JSON_FIELDS_ATTR)
    assert fields["service_account"] == account
    assert fields["caller_token_present"] is True
    assert not {"caller_email", "caller_aud"} & fields.keys()


@pytest.mark.parametrize("path", _PROBES)
def test_a_probe_through_cloudflare_is_refused(edge, path) -> None:
    assert edge.get(path).status_code == 200
    refused = edge.get(path, headers=_OUTSIDE)
    assert (refused.status_code, refused.json()["code"]) == (404, "not_found")


def test_the_service_answers_outsiders_on_v2_and_the_probes_alone(composed) -> None:
    client = TestClient(service.create_app())
    assert client.get("/v2").status_code == 200
    assert client.get("/internal/refresh").status_code != 404
    outside = {"cf-connecting-ip": _CLIENT}
    assert client.get("/internal/refresh", headers=outside).status_code == 404
    for path in ("/openapi.json", "/codes/not_found", "/api/search", "/internal/graph/names"):
        assert client.get(path).status_code == 404, path
    assert client.get("/codes/not_found", headers=_SITE).status_code == 200


@pytest.mark.parametrize("sent", [{}, _OUTSIDE], ids=["direct", "cloudflare"])
def test_no_robots_file_keeps_crawlers_from_the_noindex_header(edge, sent) -> None:
    robots = edge.get("/robots.txt", headers=sent)
    assert (robots.status_code, robots.headers["x-robots-tag"]) == (404, "noindex")


@pytest.mark.parametrize(
    ("method", "path", "sent", "status"),
    [
        ("GET", "/v2", {}, 200),
        ("GET", "/v2/nowhere", {}, 404),
        ("GET", "/internal/who", {}, 404),
        ("GET", "/v/who/called/here", _UNKNOWN, 401),
        ("GET", "/v/moved/elsewhere", {}, 302),
        ("GET", "/v/fails/always", {}, 500),
        (
            "OPTIONS",
            "/v2",
            {"origin": "https://site.example.com", "access-control-request-method": "GET"},
            200,
        ),
    ],
    ids=["success", "error", "unknown-path", "refused", "redirect", "failure", "preflight"],
)
def test_every_response_stays_out_of_search_engines(
    composed, monkeypatch, method, path, sent, status
) -> None:
    monkeypatch.setenv("DFO_CORS_ORIGINS", "https://site.example.com")
    app = service.create_app()

    @app.get("/v/moved/elsewhere")
    def moved() -> RedirectResponse:
        return RedirectResponse("https://files.example.com/f", status_code=302)

    @app.get("/v/fails/always")
    def fails() -> None:
        raise RuntimeError("unhandled")

    client = TestClient(app, raise_server_exceptions=False, follow_redirects=False)
    answered = client.request(method, path, headers=_OUTSIDE | sent)
    assert (answered.status_code, answered.headers["x-robots-tag"]) == (status, "noindex")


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


@pytest.mark.parametrize("value", ["yes", "on", "ture"])
def test_the_service_does_not_start_on_a_setting_it_cannot_read(
    composed, monkeypatch, value
) -> None:
    monkeypatch.setenv("DFO_PUBLIC_EDGE", value)
    with pytest.raises(ValueError, match="DFO_PUBLIC_EDGE"):
        service.create_app()


@pytest.mark.parametrize("value", ["", "0", "False "])
def test_the_public_edge_is_off_when_its_setting_says_so(composed, monkeypatch, value) -> None:
    monkeypatch.setenv("DFO_PUBLIC_EDGE", value)
    client = TestClient(service.create_app())
    served = client.get("/codes/not_found")
    assert (served.status_code, "x-robots-tag" in served.headers) == (200, False)
