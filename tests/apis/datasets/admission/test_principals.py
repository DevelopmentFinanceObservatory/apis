"""`Principals` reads a request's service token into the grants of the account it proves, and
grants nothing to a token that is missing, repeated, malformed or of an unlisted account."""

from __future__ import annotations

import logging

import pytest
from fastapi import APIRouter, Request
from fastapi.testclient import TestClient

from dfo_apis.datasets.admission.oidc import LiveOidcVerifier, OidcUnavailable
from dfo_apis.datasets.admission.principals import (
    SERVICE_TOKEN_HEADER,
    Grant,
    ObserveServiceAccount,
    Principals,
)
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings, PrincipalSettings
from dfo_apis.v2.access import relayed
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from dfo_data_tools.platform.web.app import Surface, create_app
from dfo_data_tools.platform.wire.caller import (
    SERVICE_ACCOUNT_LOG_FIELDS,
    CallerSettings,
)
from tests.service_accounts import AUDIENCE, accepting_test_tokens, granting, service_token

_ACCOUNT = "test@project.iam.gserviceaccount.com"
_AUDIENCE = AUDIENCE
_TOKEN = service_token(_ACCOUNT)
_UNLISTED = service_token("different@project.iam.gserviceaccount.com")
_HUMAN = service_token("employee@project.example")


def _with_service_token(*tokens: str) -> Request:
    headers = [(SERVICE_TOKEN_HEADER.encode(), token.encode()) for token in tokens]
    return Request({"type": "http", "headers": headers})


def _settings(**changes) -> DatasetsBuildSettings:
    return DatasetsBuildSettings(
        **{
            "service_token_audience": _AUDIENCE,
            "principal_accounts": {"refresh": [_ACCOUNT], "pin": [_ACCOUNT]},
            **changes,
        }
    )


@pytest.fixture
def verify_accounts():
    with accepting_test_tokens() as checks:
        yield checks


def test_graph_and_datasets_read_the_same_grants(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATASETS_SERVICE_TOKEN_AUDIENCE", _AUDIENCE)
    monkeypatch.setenv("DATASETS_PRINCIPAL_ACCOUNTS", '{"refresh": ["' + _ACCOUNT + '"]}')

    grants = PrincipalSettings()
    assert grants.service_token_audience == _AUDIENCE
    assert grants.principal_accounts == {Grant.refresh: frozenset({_ACCOUNT})}
    assert (
        DatasetsBuildSettings().model_dump(include=set(PrincipalSettings.model_fields))
        == grants.model_dump()
    )


def test_a_caller_holds_the_grants_of_its_verified_account_alone(verify_accounts):
    request = _with_service_token(_TOKEN)
    principal = Principals.resolve(settings=_settings()).parse(request)
    assert principal.grants == {Grant.refresh, Grant.pin}
    assert principal.label == f"account:{_ACCOUNT}"
    assert _TOKEN not in repr(principal)
    # A second resolver reads the account the request has already proved.
    assert Principals.resolve(settings=_settings()).parse(request) == principal
    assert verify_accounts == [(_TOKEN, _AUDIENCE)]


@pytest.mark.parametrize(
    ("tokens", "service_account"),
    [
        ((_TOKEN,), _ACCOUNT),
        ((_UNLISTED,), "different@project.iam.gserviceaccount.com"),
        ((), "absent"),
        (("",), "invalid"),
        (("bad.token.value",), "invalid"),
        ((_TOKEN[:-1] + "x",), "invalid"),
        (("Bearer " + _TOKEN,), "invalid"),
        ((_TOKEN, _TOKEN), "invalid"),
        ((_HUMAN,), "invalid"),
        ((service_token(_ACCOUNT, audience="https://elsewhere.invalid"),), "invalid"),
    ],
    ids=[
        "listed",
        "unlisted",
        "missing",
        "empty",
        "rejected",
        "altered",
        "with-scheme",
        "repeated",
        "human",
        "another-audience",
    ],
)
def test_only_one_verified_token_of_a_listed_account_grants_anything(
    verify_accounts, tokens, service_account
):
    request = _with_service_token(*tokens)
    principal = Principals.resolve(settings=_settings()).parse(request)
    granted = {Grant.pin, Grant.refresh} if service_account == _ACCOUNT else set()
    assert principal.grants == granted
    assert principal.service_account == (service_account if "@" in service_account else None)
    assert getattr(request.state, SERVICE_ACCOUNT_LOG_FIELDS) == {
        "service_account": service_account,
        "principal_grants": sorted(granted),
    }


def test_an_empty_audience_grants_nothing_and_checks_no_token(verify_accounts):
    settings = _settings(service_token_audience="")
    request = _with_service_token(service_token(_ACCOUNT, audience=""))
    principal = Principals.resolve(settings=settings).parse(request)
    assert (principal.grants, principal.service_account) == (frozenset(), None)
    assert not hasattr(request.state, SERVICE_ACCOUNT_LOG_FIELDS)
    assert verify_accounts == []


def test_the_test_verifier_reaches_only_the_principals_it_is_given():
    """Without the stand-in, a test token is one Google never signed."""
    request = _with_service_token(_TOKEN)
    held = granting({"test": Grant.refresh})
    assert not Principals(accounts=held.accounts, audience=held.audience).parse(request).grants


def test_deployed_composition_distinguishes_certificate_outage_from_rejection(monkeypatch):
    from dfo_apis.app import create_app as deployed_app

    outage = False

    def verify(self, token: str, *, audience: str) -> str:
        if outage:
            raise OidcUnavailable()
        return _ACCOUNT

    monkeypatch.setattr(LiveOidcVerifier, "verified_email", verify)
    monkeypatch.setenv("DFO_DATASETS_SURFACE", "true")
    monkeypatch.setenv("DATASETS_SERVICE_TOKEN_AUDIENCE", _AUDIENCE)
    monkeypatch.setenv("DATASETS_PRINCIPAL_ACCOUNTS", f'{{"refresh":["{_ACCOUNT}"]}}')
    client = TestClient(deployed_app())
    headers = {SERVICE_TOKEN_HEADER: _TOKEN}
    assert client.get("/v2", headers=headers).status_code == 200

    outage = True
    response = client.get("/v2", headers=headers)
    assert (response.status_code, response.json()["code"]) == (503, "service_unavailable")
    assert response.headers["retry-after"] == "1"
    assert response.headers["cache-control"] == "no-store"
    assert response.json()["trace_id"]
    assert (response.json()["action"], response.json()["retry_after"]) == ("retry", 1)


def test_an_outage_is_logged_apart_from_a_rejection(monkeypatch):
    def unavailable(self, token: str, *, audience: str) -> str:
        raise OidcUnavailable()

    monkeypatch.setattr(LiveOidcVerifier, "verified_email", unavailable)
    request = _with_service_token(_TOKEN)
    with pytest.raises(OidcUnavailable):
        Principals.resolve(settings=_settings()).parse(request)
    assert getattr(request.state, SERVICE_ACCOUNT_LOG_FIELDS) == {
        "service_account": "unavailable",
        "principal_grants": [],
    }


def test_the_served_request_line_carries_verified_account_and_grants(verify_accounts, caplog):
    principals = Principals.resolve(settings=_settings())
    router = APIRouter()

    @router.get("/api/test/ok")
    def get_test() -> dict[str, bool]:
        return {"ok": True}

    app = create_app(
        [
            Surface(
                name="test",
                prefix="/api/test",
                router=router,
                capability_version="v-test",
                codes={},
            )
        ]
    )
    app.add_middleware(ObserveServiceAccount, principals=principals)
    with caplog.at_level(logging.INFO):
        response = TestClient(app).get("/api/test/ok", headers={SERVICE_TOKEN_HEADER: _TOKEN})
    assert response.status_code == 200
    record = next(record for record in caplog.records if record.getMessage() == "request")
    log = getattr(record, JSON_FIELDS_ATTR)
    assert log["service_account"] == _ACCOUNT
    assert log["principal_grants"] == ["pin", "refresh"]
    assert _TOKEN not in str(log)


def test_topics_account_only_grants_record_reads(verify_accounts) -> None:
    settings = _settings(principal_accounts={"records": [_ACCOUNT]})
    request = _with_service_token(_TOKEN)
    assert not Principals.resolve(settings=settings).parse(request).grants
    readers = Principals.resolve(settings=settings, record_reads=True)
    assert readers.parse(request).grants == {Grant.records}
    assert verify_accounts == [(_TOKEN, _AUDIENCE)]


def test_an_account_listed_only_for_share_import_is_not_a_first_party_caller(
    verify_accounts,
) -> None:
    settings = _settings(principal_accounts={"share_import": [_ACCOUNT]})
    request = _with_service_token(_TOKEN)
    principal = Principals.resolve(settings=settings).parse(request)
    assert not principal.grants
    assert not relayed(request, caller=CallerSettings(), grants=principal.grants)
    assert verify_accounts == [(_TOKEN, _AUDIENCE)]
