"""Rollback coverage for the version 1 Dataset and Presentation doors."""

from __future__ import annotations

import asyncio
import dataclasses

import pytest
from httpx import Response

from dfo_apis.datasets.doors.stored.snapshot import build_snapshot_door
from dfo_apis.datasets.execution import deps as deps_module
from dfo_apis.datasets.execution.deps import DepsCell, open_deps
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.operations.task_client import FakeTaskClient
from dfo_apis.stores.database.errors import PoolTimeoutError
from tests.apis.datasets._snapshot_doubles import (
    FakeSnapshotReader,
    FakeSpecReader,
    make_client_for_door,
)
from tests.apis.datasets.doors.test_deps_lifecycle import (
    _live_environment,  # noqa: F401 (fixture)
    _overrides,
    pool,  # noqa: F401 (fixture)
)


class _CountingStore:
    """A dataset store whose every transaction is counted and finds no connection free."""

    def __init__(self) -> None:
        self.transactions = 0

    def transaction(self, *, deadline: float | None = None) -> object:
        self.transactions += 1
        raise PoolTimeoutError("no connection free")


@pytest.mark.parametrize(
    ("setting", "transactions", "status"),
    [
        pytest.param(None, 0, 404, id="defaults"),
        pytest.param("DFO_V2_MOUNT_DATASETS", 1, 503, id="mount-datasets-on"),
    ],
)
def test_a_v1_version_door_miss_reads_v2_rows_only_with_a_v2_setting_on(
    monkeypatch: pytest.MonkeyPatch, setting: str | None, transactions: int, status: int
) -> None:
    for name in ("DFO_V2_KEEPING", "DFO_V2_MOUNT_DATASETS"):
        monkeypatch.delenv(name, raising=False)
    if setting is not None:
        monkeypatch.setenv(setting, "1")
    store = _CountingStore()
    monkeypatch.setattr(deps_module, "shared_pool", object)
    monkeypatch.setattr(deps_module, "close_shared_pool", lambda: None)
    monkeypatch.setattr(deps_module, "LiveDatasetStore", lambda *, connections: store)

    async def _get() -> Response:
        async with open_deps(
            settings=DatasetsBuildSettings.from_env(),
            overrides=_overrides(task_client=FakeTaskClient()),
            catalogue=None,
        ) as built:
            deps = dataclasses.replace(
                built, spec_reader=FakeSpecReader(), snapshot_reader=FakeSnapshotReader()
            )
            client = make_client_for_door(build_snapshot_door(deps=DepsCell(deps)))
            return await asyncio.to_thread(client.get, f"/api/datasets/spec_unknown/cv_{'e' * 32}")

    response = asyncio.run(_get())

    assert (response.status_code, store.transactions) == (status, transactions), response.text
