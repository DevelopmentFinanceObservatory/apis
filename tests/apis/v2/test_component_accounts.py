"""Only the verified website workload can transfer or withdraw an account."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from dfo_apis.datasets.admission.principals import Principals
from dfo_apis.datasets.serving.builds.component_retention import ReservationCancelled
from dfo_apis.datasets.serving.builds.keeping import KeepUnfinished
from dfo_apis.presentation.components.accounts import AccountDeletion, AccountMove
from dfo_apis.presentation.components.write import EditConflict, IntentAbandoned
from dfo_apis.presentation.store.v2_components import SubjectInactive
from dfo_apis.v2 import component_accounts as operations
from dfo_apis.v2.component_accounts import (
    DELETE_ACCOUNT,
    KEY_USAGE,
    MOVE_GUEST,
    RESET_KEY_USAGE,
)
from dfo_apis.v2.mount import RouteGroup, build_v2_app, mount_v2
from tests.apis.datasets.admission import test_principals as identities

verify_accounts = identities.verify_accounts
_SITE = {"x-dfo-service-token": identities._TOKEN}
_MOVE = {"guest": "guest_" + "a" * 26, "user": "account"}


def _client(*, grant="component_accounts", audience=identities._AUDIENCE, ledger=None):
    principals = Principals.resolve(
        settings=identities._settings(
            service_token_audience=audience, principal_accounts={grant: [identities._ACCOUNT]}
        )
    )
    runtime = SimpleNamespace(
        principals=principals,
        store=object(),
        build_services=SimpleNamespace(copies=object()),
        ledger=lambda: ledger,
    )
    inner = build_v2_app([RouteGroup.COMPONENTS], datasets=runtime, component_store=object())
    outer = FastAPI()
    mount_v2(outer, inner)
    private = {DELETE_ACCOUNT, KEY_USAGE, MOVE_GUEST, RESET_KEY_USAGE}
    assert not private.intersection(inner.openapi()["paths"])
    return TestClient(outer)


@pytest.mark.parametrize("path", [DELETE_ACCOUNT, KEY_USAGE, MOVE_GUEST, RESET_KEY_USAGE])
def test_account_grant_precedes_body_parsing(verify_accounts, path):
    for client, headers, refusal in (
        (_client(), {}, (401, "unauthenticated")),
        (_client(), {"x-dfo-service-token": "bad.token.value"}, (401, "unauthenticated")),
        (_client(audience=""), _SITE, (401, "unauthenticated")),
        (_client(grant="pin"), _SITE, (403, "forbidden")),
        (_client(), {"x-dfo-service-token": identities._UNLISTED}, (403, "forbidden")),
    ):
        refused = client.post(path, content=b"bad", headers=headers)
        assert (refused.status_code, refused.json()["code"]) == refusal, refused.text
        assert refused.headers["cache-control"] == "no-store"


def test_a_move_between_inactive_subjects_is_refused_for_good(monkeypatch, verify_accounts):
    monkeypatch.setattr(operations, "move_guest", Mock(side_effect=SubjectInactive()))
    refused = _client().post(MOVE_GUEST, headers=_SITE, json=_MOVE)
    problem = refused.json()
    assert (refused.status_code, problem["code"], problem["action"]) == (
        410,
        "subject_inactive",
        "stop",
    )


def test_rejects_mismatched_namespaces_and_cross_site_requests(verify_accounts):
    client = _client()
    for data in (
        {"user": "website"},
        {"user": _MOVE["guest"]},
        {"user": " "},
        {"user": "ok", "extra": True},
    ):
        assert client.post(DELETE_ACCOUNT, json=data, headers=_SITE).status_code == 400
    assert (
        client.post(MOVE_GUEST, json={**_MOVE, "guest": "ordinary"}, headers=_SITE).status_code
        == 400
    )
    assert (
        client.post(
            MOVE_GUEST, json=_MOVE, headers={**_SITE, "origin": "https://other.invalid"}
        ).status_code
        == 403
    )


def test_account_operations_answer_what_they_did(monkeypatch, verify_accounts):
    delete = Mock(return_value=AccountDeletion(withdrawn=501, cancelled=1))
    move = Mock(return_value=AccountMove(moved=1, cancelled=0))
    monkeypatch.setattr(operations, "delete_account", delete)
    monkeypatch.setattr(operations, "move_guest", move)
    client = _client()
    response = client.post(DELETE_ACCOUNT, headers=_SITE, json={"user": "account"})
    assert response.status_code == 200 and response.json()["withdrawn"] == 501
    assert response.headers["cache-control"] == "no-store"
    assert delete.call_args.kwargs["user"] == "account"
    moved = client.post(MOVE_GUEST, headers=_SITE, json=_MOVE)
    assert moved.status_code == 200 and moved.json()["moved"] == 1
    assert move.call_args.kwargs["guest"] == _MOVE["guest"]


@pytest.mark.parametrize(
    "interruption",
    [
        EditConflict("card"),
        IntentAbandoned(),
        KeepUnfinished("version"),
        ReservationCancelled("intent"),
    ],
)
def test_interrupted_guest_move_can_be_retried(monkeypatch, verify_accounts, interruption):
    move = Mock(side_effect=[interruption, AccountMove(moved=1, cancelled=0)])
    monkeypatch.setattr(operations, "move_guest", move)
    client = _client()
    response = client.post(MOVE_GUEST, headers=_SITE, json=_MOVE)
    assert response.status_code == 503
    problem = response.json()
    assert problem["code"] == "service_unavailable" and problem["action"] == "retry"
    assert response.headers["retry-after"] == str(problem["retry_after"])
    resumed = client.post(MOVE_GUEST, headers=_SITE, json=_MOVE)
    assert resumed.status_code == 200 and resumed.json() == {"moved": 1, "cancelled": 0}


class _Ledger:
    def __init__(self) -> None:
        self.reset: list[str] = []

    def calls_today(self, caller_keys):
        return {key: 7 for key in caller_keys if key in {"account", "key:k1"}}

    def reset_calls(self, caller_keys):
        self.reset += caller_keys


def test_the_website_reads_and_resets_the_calls_of_accounts_and_keys(verify_accounts):
    ledger = _Ledger()
    client = _client(ledger=ledger)
    asked = {"accounts": ["account", "idle"], "keys": ["k1", "k2"]}

    read = client.post(KEY_USAGE, json=asked, headers=_SITE)
    assert read.json() == {"accounts": {"account": 7, "idle": 0}, "keys": {"k1": 7, "k2": 0}}
    assert read.headers["cache-control"] == "no-store"
    assert client.post(RESET_KEY_USAGE, json=asked, headers=_SITE).status_code == 204
    assert ledger.reset == ["account", "idle", "key:k1", "key:k2"]


@pytest.mark.parametrize(
    "body",
    [[], {"accounts": ["website"]}, {"keys": [""]}, {"keys": ["k"] * 501}, {"users": []}],
)
def test_a_usage_request_that_names_no_account_or_too_many_is_refused(verify_accounts, body):
    refused = _client(ledger=_Ledger()).post(KEY_USAGE, json=body, headers=_SITE)
    assert (refused.status_code, refused.json()["code"]) == (400, "request_invalid")
