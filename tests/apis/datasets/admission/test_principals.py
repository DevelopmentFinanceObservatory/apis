"""`Principals` reads a request's principal header into grants, comparing the value with every
configured secret in constant time, and refuses a wrong, repeated, or missing header."""

from __future__ import annotations

import hmac
import logging

import pytest
from fastapi import APIRouter, Request
from fastapi.testclient import TestClient

import dfo_apis.datasets.admission.principals as principals_module
from dfo_apis.datasets.admission.live_refresh import LiveRefreshPrincipal
from dfo_apis.datasets.admission.oidc import LiveOidcVerifier, OidcRejected, OidcUnavailable
from dfo_apis.datasets.admission.principals import (
    SERVICE_TOKEN_HEADER,
    Grant,
    ObserveServiceAccount,
    Principals,
    PublishNotPermitted,
    RefreshNotPermitted,
)
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings, PrincipalSettings
from dfo_apis.v2.access import relayed
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from dfo_data_tools.platform.web.app import Surface, create_app
from dfo_data_tools.platform.wire.caller import (
    SERVICE_ACCOUNT_LOG_FIELDS,
    CallerSettings,
)

_HEADER = "x-dfo-principal"
_PRINCIPAL = "presentation-mcp"
_PRINCIPALS = Principals(
    header=_HEADER,
    secrets=(
        (_PRINCIPAL, Grant.publish),
        ("second-caller", Grant.publish),
        (_PRINCIPAL, Grant.refresh),
    ),
)
_LIVE_REFRESH = LiveRefreshPrincipal(header=_HEADER, principal=_PRINCIPAL)


def _request(*principals: str) -> Request:
    return Request(
        {
            "type": "http",
            "headers": [(_HEADER.encode(), principal.encode()) for principal in principals],
        }
    )


@pytest.mark.parametrize(
    ("check", "refusal"),
    [
        (_PRINCIPALS.require(Grant.publish), PublishNotPermitted),
        (_PRINCIPALS.require(Grant.refresh), RefreshNotPermitted),
        (_LIVE_REFRESH.admit, RefreshNotPermitted),
    ],
    ids=["publish", "refresh", "live-refresh-view"],
)
@pytest.mark.parametrize(
    "presented",
    [
        (_PRINCIPAL[:-1] + "x",),
        (_PRINCIPAL[:-1],),
        (_PRINCIPAL + "x",),
        ("",),
        (_PRINCIPAL, _PRINCIPAL),
        (),
    ],
    ids=["equal-length", "shorter", "longer", "empty", "repeated", "missing"],
)
def test_a_wrong_or_repeated_principal_is_refused(
    check, refusal: type[Exception], presented: tuple[str, ...]
) -> None:
    with pytest.raises(refusal):
        check(_request(*presented))


def test_a_secret_configured_under_two_names_holds_both_grants() -> None:
    principal = _PRINCIPALS.parse(_request(_PRINCIPAL))

    assert principal.grants == {Grant.publish, Grant.refresh}
    assert _PRINCIPALS.parse(_request("second-caller")).grants == {Grant.publish}


def test_an_empty_configured_principal_admits_nobody() -> None:
    unset = Principals(header=_HEADER, secrets=(("", Grant.publish),))

    with pytest.raises(PublishNotPermitted):
        unset.require(Grant.publish)(_request(""))
    with pytest.raises(RefreshNotPermitted):
        LiveRefreshPrincipal(header=_HEADER, principal="").admit(_request(""))


def test_parse_compares_every_configured_secret_in_constant_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compared: list[tuple[bytes, bytes]] = []
    compare_digest = hmac.compare_digest

    def recording(presented: bytes, configured: bytes) -> bool:
        compared.append((presented, configured))
        return compare_digest(presented, configured)

    monkeypatch.setattr(principals_module.hmac, "compare_digest", recording)

    _PRINCIPALS.require(Grant.publish)(_request(_PRINCIPAL))
    # A match does not end the loop: every configured secret is compared.
    assert sorted(compared) == sorted(
        (_PRINCIPAL.encode(), secret.encode()) for secret, _grant in _PRINCIPALS.secrets
    )


_ACCOUNT = "test@project.iam.gserviceaccount.com"
_AUDIENCE = "https://api.step6.test"
_TOKEN = "encoded.service.token"


def test_graph_and_datasets_read_the_same_grants(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATASETS_PRINCIPAL_HEADER", "x-test-principal")
    monkeypatch.setenv("DATASETS_PRINCIPAL_SOURCE", "account")
    monkeypatch.setenv("DATASETS_SERVICE_TOKEN_AUDIENCE", _AUDIENCE)
    monkeypatch.setenv("DATASETS_PRINCIPAL_ACCOUNTS", '{"refresh": ["' + _ACCOUNT + '"]}')
    monkeypatch.setenv("LIVE_REFRESH_PRINCIPAL", _PRINCIPAL)

    grants = PrincipalSettings()
    assert grants.principal_header == "x-test-principal"
    assert grants.principal_accounts == {Grant.refresh: frozenset({_ACCOUNT})}
    assert grants.live_refresh_principal == _PRINCIPAL
    assert (
        DatasetsBuildSettings().model_dump(include=set(PrincipalSettings.model_fields))
        == grants.model_dump()
    )


def _with_service_token(*tokens: str, secret: str | None = _PRINCIPAL) -> Request:
    headers = [(_HEADER.encode(), secret.encode())] if secret is not None else []
    headers.extend((SERVICE_TOKEN_HEADER.encode(), token.encode()) for token in tokens)
    return Request({"type": "http", "headers": headers})


def _settings(**changes) -> DatasetsBuildSettings:
    return DatasetsBuildSettings(
        **{
            "principal_source": "account",
            "service_token_audience": _AUDIENCE,
            "principal_accounts": {"refresh": [_ACCOUNT], "pin": [_ACCOUNT]},
            "first_party_principal": _PRINCIPAL,
            "live_refresh_principal": _PRINCIPAL,
            **changes,
        }
    )


@pytest.fixture
def verify_accounts(monkeypatch):
    checks = []

    def verified_email(self, token: str, *, audience: str) -> str:
        checks.append((token, audience))
        if token == _TOKEN and audience == _AUDIENCE:
            return _ACCOUNT
        if token == "other.service.token":
            return "different@project.iam.gserviceaccount.com"
        if token == "human.service.token":
            return "employee@project.example"
        raise OidcRejected(reason="invalid token")

    monkeypatch.setattr(LiveOidcVerifier, "verified_email", verified_email)
    return checks


def test_a_resolver_with_defaults_does_not_verify_or_add_shadow_fields(verify_accounts):
    request = _with_service_token(_TOKEN)
    principal = _PRINCIPALS.parse(request)
    assert principal.grants == {Grant.publish, Grant.refresh}
    assert not hasattr(request.state, SERVICE_ACCOUNT_LOG_FIELDS)
    assert verify_accounts == []


@pytest.mark.parametrize(
    ("tokens", "service_account"),
    [
        ((_TOKEN,), _ACCOUNT),
        ((), "absent"),
        (("bad.token.value",), "invalid"),
        ((_TOKEN, _TOKEN), "invalid"),
        (("human.service.token",), "invalid"),
    ],
)
def test_shadow_mode_observes_accounts_and_keeps_secret_grants(
    verify_accounts, tokens, service_account
):
    request = _with_service_token(*tokens)
    principals = Principals.resolve(settings=_settings(principal_source="secret"))
    principal = principals.require(Grant.publish)(request)
    assert principal.grants == {Grant.publish, Grant.refresh}
    assert principal.label.startswith("secret-sha256:")
    assert getattr(request.state, SERVICE_ACCOUNT_LOG_FIELDS) == {
        "service_account": service_account,
        "principal_grants": ["publish", "refresh"],
        "principal_account_grants": ["pin", "refresh"] if service_account == _ACCOUNT else [],
        "principal_source": "secret",
    }


def test_account_mode_uses_only_the_verified_account_specific_grants(verify_accounts):
    principals = Principals.resolve(settings=_settings())
    request = _with_service_token(_TOKEN)
    principal = principals.require(Grant.refresh)(request)
    assert principal.grants == {Grant.refresh, Grant.pin}
    assert principal.label == f"account:{_ACCOUNT}"
    assert _TOKEN not in repr(principal)
    with pytest.raises(PublishNotPermitted):
        principals.require(Grant.publish)(request)
    assert verify_accounts == [(_TOKEN, _AUDIENCE)]


@pytest.mark.parametrize(
    "tokens",
    [
        (),
        (_TOKEN, _TOKEN),
        ("other.service.token",),
        ("bad.token.value",),
        ("human.service.token",),
        ("Bearer " + _TOKEN,),
    ],
)
def test_account_mode_cannot_fall_back_to_a_valid_secret(verify_accounts, tokens):
    request = _with_service_token(*tokens)
    principals = Principals.resolve(settings=_settings())
    assert not principals.parse(request).grants
    with pytest.raises(RefreshNotPermitted):
        principals.require(Grant.refresh)(request)


def test_presentation_refresh_uses_the_same_credential_source(verify_accounts):
    refresh = LiveRefreshPrincipal.resolve(settings=_settings())
    principal = refresh.admit(_with_service_token(_TOKEN, secret=None))
    assert principal.grants == {Grant.pin, Grant.refresh}
    assert principal.label == f"account:{_ACCOUNT}"
    with pytest.raises(RefreshNotPermitted) as refused:
        refresh.admit(_with_service_token())
    assert "no principal header" not in str(refused.value)


@pytest.fixture
def deployed_principal_client(monkeypatch, source):
    from dfo_apis.app import create_app as deployed_app

    outage = False

    def verify(self, token: str, *, audience: str) -> str:
        if outage:
            raise OidcUnavailable()
        return _ACCOUNT

    monkeypatch.setattr(LiveOidcVerifier, "verified_email", verify)
    monkeypatch.setenv("DFO_V2_MOUNT_SERVICE", "true")
    monkeypatch.setenv("DFO_DATASETS_SURFACE", "true")
    monkeypatch.setenv("DATASETS_PRINCIPAL_SOURCE", source)
    monkeypatch.setenv("DATASETS_SERVICE_TOKEN_AUDIENCE", _AUDIENCE)
    monkeypatch.setenv("DATASETS_PRINCIPAL_ACCOUNTS", f'{{"refresh":["{_ACCOUNT}"]}}')
    monkeypatch.setenv("LIVE_REFRESH_PRINCIPAL", _PRINCIPAL)
    client = TestClient(deployed_app())
    headers = {SERVICE_TOKEN_HEADER: _TOKEN, _HEADER: _PRINCIPAL}

    def interrupt_verification() -> None:
        nonlocal outage
        outage = True

    return client, headers, interrupt_verification


@pytest.mark.parametrize("source", ["secret", "account"])
def test_deployed_composition_distinguishes_certificate_outage_from_rejection(
    deployed_principal_client, source
):
    client, headers, interrupt_verification = deployed_principal_client
    control = client.get("/v2", headers=headers)
    assert control.status_code == 200

    interrupt_verification()
    response = client.get("/v2", headers=headers)
    if source == "account":
        assert (response.status_code, response.json()["code"]) == (503, "service_unavailable")
        assert response.headers["retry-after"] == "1"
        assert response.headers["cache-control"] == "no-store"
        assert response.json()["trace_id"]
        assert (response.json()["action"], response.json()["retry_after"]) == ("retry", 1)
    else:
        assert response.status_code == control.status_code


def test_shadow_outage_keeps_secret_access_and_is_logged_separately(monkeypatch):
    def unavailable(self, token: str, *, audience: str) -> str:
        raise OidcUnavailable()

    monkeypatch.setattr(LiveOidcVerifier, "verified_email", unavailable)
    principals = Principals.resolve(settings=_settings(principal_source="secret"))
    request = _with_service_token(_TOKEN)
    assert principals.require(Grant.publish)(request).grants == {Grant.publish, Grant.refresh}
    state = getattr(request.state, SERVICE_ACCOUNT_LOG_FIELDS)
    assert state["service_account"] == "unavailable" and state["principal_account_grants"] == []


def test_the_served_request_line_carries_verified_account_and_grants(verify_accounts, caplog):
    principals = Principals.resolve(settings=_settings(principal_source="secret"))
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
        response = TestClient(app).get(
            "/api/test/ok", headers={SERVICE_TOKEN_HEADER: _TOKEN, _HEADER: _PRINCIPAL}
        )
    assert response.status_code == 200
    record = next(record for record in caplog.records if record.getMessage() == "request")
    log = getattr(record, JSON_FIELDS_ATTR)
    assert log["service_account"] == _ACCOUNT
    assert log["principal_grants"] == ["publish", "refresh"]
    assert _TOKEN not in str(log)
    assert _PRINCIPAL not in str(log)


def test_topics_account_only_grants_record_reads(verify_accounts) -> None:
    settings = _settings(principal_accounts={"records": [_ACCOUNT]})
    request = _with_service_token(_TOKEN, secret=None)
    assert not Principals.resolve(settings=settings).parse(request).grants
    readers = Principals.resolve(settings=settings, record_reads=True)
    assert readers.parse(request).grants == {Grant.records}
    assert verify_accounts == [(_TOKEN, _AUDIENCE)]


def test_an_account_listed_only_for_share_import_is_not_a_first_party_caller(
    verify_accounts,
) -> None:
    settings = _settings(principal_accounts={"share_import": [_ACCOUNT]})
    request = _with_service_token(_TOKEN, secret=None)
    principal = Principals.resolve(settings=settings).parse(request)
    assert not principal.grants
    assert not relayed(request, caller=CallerSettings(), grants=principal.grants)
    assert verify_accounts == [(_TOKEN, _AUDIENCE)]
