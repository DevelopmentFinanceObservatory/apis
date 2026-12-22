"""`TaskClientSettings` and `WorkerSettings` reject missing and empty `DFO_*` values, and read
the optional background queue."""

from __future__ import annotations

from traceback import format_exception

import pytest

from dfo_apis.datasets.doors.worker.app import RetryQueueSettings, WorkerSettings
from dfo_apis.datasets.runtime.config import DatasetsConfigError
from dfo_apis.datasets.serving.operations.task_client import TaskClientSettings

_TASK_CLIENT_ENV = {
    "DFO_WORKER_URL": "https://worker.example.org",
    "DFO_WORKER_INVOKER_SERVICE_ACCOUNT": "worker@example.iam.gserviceaccount.com",
    "DFO_TASKS_QUEUE": "projects/p/locations/l/queues/q",
}

_WORKER_ENV = {
    "DFO_WORKER_URL": _TASK_CLIENT_ENV["DFO_WORKER_URL"],
    "DFO_WORKER_INVOKER_SERVICE_ACCOUNT": _TASK_CLIENT_ENV["DFO_WORKER_INVOKER_SERVICE_ACCOUNT"],
}


@pytest.mark.parametrize("empty_var", sorted(_TASK_CLIENT_ENV))
def test_task_client_settings_empty_var_fails_fast(
    empty_var: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var, value in _TASK_CLIENT_ENV.items():
        monkeypatch.setenv(var, value)
    monkeypatch.setenv(empty_var, "")

    with pytest.raises(DatasetsConfigError, match=empty_var):
        TaskClientSettings.from_env()


@pytest.mark.parametrize("empty_var", sorted(_WORKER_ENV))
def test_worker_settings_empty_var_fails_fast(
    empty_var: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var, value in _WORKER_ENV.items():
        monkeypatch.setenv(var, value)
    monkeypatch.setenv(empty_var, "")

    with pytest.raises(DatasetsConfigError, match=empty_var):
        WorkerSettings.from_env()


@pytest.mark.parametrize("settings", [TaskClientSettings, WorkerSettings])
def test_a_missing_setting_is_named_without_the_others_values(
    settings: type[TaskClientSettings] | type[WorkerSettings], monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = "DFO_WORKER_INVOKER_SERVICE_ACCOUNT"
    for var, value in _TASK_CLIENT_ENV.items():
        monkeypatch.setenv(var, value)
    monkeypatch.delenv(missing)

    with pytest.raises(DatasetsConfigError) as raised:
        settings.from_env()
    assert str(raised.value) == f"invalid env var {missing}: Field required"
    assert _TASK_CLIENT_ENV["DFO_TASKS_QUEUE"] not in "".join(format_exception(raised.value))


@pytest.mark.parametrize("settings", [TaskClientSettings, WorkerSettings, RetryQueueSettings])
@pytest.mark.parametrize("background_queue", ["projects/p/locations/l/queues/background", None])
def test_the_background_queue_is_optional(
    settings: type[TaskClientSettings | WorkerSettings | RetryQueueSettings],
    background_queue: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var, value in _TASK_CLIENT_ENV.items():
        monkeypatch.setenv(var, value)
    if background_queue is None:
        monkeypatch.delenv("DFO_TASKS_BACKGROUND_QUEUE", raising=False)
    else:
        monkeypatch.setenv("DFO_TASKS_BACKGROUND_QUEUE", background_queue)

    assert settings.from_env().tasks_background_queue == background_queue
