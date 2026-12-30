"""An API service on Cloud Run starts only when it has a first-party caller to admit."""

from __future__ import annotations

import os

import pytest

import dfo_apis.app as service
from dfo_apis.datasets.admission.oidc import LiveOidcVerifier
from dfo_apis.datasets.admission.principals import Grant
from tests.service_accounts import (
    principal_environment,
    serve_local_accounts,
    undoing_local_accounts,
)

_CONFIGURED = principal_environment({"site": Grant.refresh})


def _environment(monkeypatch: pytest.MonkeyPatch, settings: dict[str, str]) -> None:
    for name in _CONFIGURED:
        monkeypatch.delenv(name, raising=False)
    for name, value in settings.items():
        monkeypatch.setenv(name, value)


@pytest.mark.parametrize(
    ("changed", "named"),
    [
        ({"DATASETS_SERVICE_TOKEN_AUDIENCE": ""}, "DATASETS_SERVICE_TOKEN_AUDIENCE"),
        ({"DATASETS_PRINCIPAL_ACCOUNTS": "{}"}, "DATASETS_PRINCIPAL_ACCOUNTS"),
        ({"DATASETS_PRINCIPAL_ACCOUNTS": '{"refresh": []}'}, "DATASETS_PRINCIPAL_ACCOUNTS"),
        ({"DATASETS_PRINCIPAL_ACCOUNTS": '{"refresh": ["", " "]}'}, "DATASETS_PRINCIPAL_ACCOUNTS"),
        (principal_environment({"site": Grant.share_import}), "DATASETS_PRINCIPAL_ACCOUNTS"),
        (principal_environment({"nightly": Grant.records}), "DATASETS_PRINCIPAL_ACCOUNTS"),
    ],
    ids=[
        "no-audience",
        "no-accounts",
        "empty-grant",
        "blank-emails",
        "share-import-alone",
        "records-alone",
    ],
)
@pytest.mark.parametrize("datasets", ["true", "false"])
def test_a_cloud_run_service_without_a_caller_to_admit_does_not_start(
    monkeypatch, changed, named, datasets
) -> None:
    monkeypatch.setenv("DFO_DATASETS_SURFACE", datasets)
    _environment(monkeypatch, _CONFIGURED | changed)
    monkeypatch.setenv("K_SERVICE", "dfo-apis")
    with pytest.raises(RuntimeError, match=named):
        service.create_app()


@pytest.mark.parametrize(
    ("settings", "k_service", "worker"),
    [(_CONFIGURED, "dfo-apis", "false"), ({}, "", "false"), ({}, "dfo-apis-worker", "true")],
    ids=["configured", "elsewhere", "worker"],
)
def test_a_configured_service_a_local_app_and_the_worker_start(
    monkeypatch, settings, k_service, worker
) -> None:
    _environment(monkeypatch, settings)
    monkeypatch.setenv("K_SERVICE", k_service)
    monkeypatch.setenv("DFO_WORKER_SURFACE", worker)
    assert service.create_app()


def test_a_cloud_run_service_never_takes_test_tokens(monkeypatch) -> None:
    before = LiveOidcVerifier.verified_email
    monkeypatch.setenv("K_SERVICE", "dfo-apis")
    with undoing_local_accounts():
        with pytest.raises(RuntimeError, match="Cloud Run"):
            serve_local_accounts()
        assert LiveOidcVerifier.verified_email is before


def test_a_test_that_serves_local_accounts_leaves_nothing_behind(monkeypatch) -> None:
    _environment(monkeypatch, {})
    before = LiveOidcVerifier.verified_email, dict(os.environ)
    with undoing_local_accounts():
        serve_local_accounts()
        assert (LiveOidcVerifier.verified_email, dict(os.environ)) != before
    assert (LiveOidcVerifier.verified_email, dict(os.environ)) == before
