"""An API service on Cloud Run starts only when it has a first-party caller to admit."""

from __future__ import annotations

import pytest

import dfo_apis.app as service
from dfo_apis.datasets.admission.principals import Grant
from tests.service_accounts import principal_environment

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
        (principal_environment({"site": Grant.share_import}), "DATASETS_PRINCIPAL_ACCOUNTS"),
    ],
    ids=["no-audience", "no-accounts", "empty-grant", "share-import-alone"],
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
