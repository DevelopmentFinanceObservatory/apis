"""`frame_record.resolve_frame` when the keyed `datasets.v2_version` read fails after a v1
miss with every v2 setting off."""

from __future__ import annotations

import logging

import pytest

from dfo_apis.datasets.serving.builds import frame_record
from dfo_apis.stores.database.errors import DatasetStoreConnectionError
from dfo_apis.stores.dataset_records.snapshot import SnapshotNotFound

_DATASET = "spec_" + "d" * 32
_VERSION = "cv_" + "e" * 32


class _FailingStore:
    """A dataset store whose every transaction raises `error`."""

    def __init__(self, error: Exception) -> None:
        self._error = error

    def transaction(self, *, deadline: float | None = None):
        raise self._error


def _missed():
    raise SnapshotNotFound(id=_DATASET, content_version=_VERSION)


def _resolve(error: Exception, *, strict: bool = False):
    return frame_record.resolve_frame(
        _missed,
        _FailingStore(error),  # ty: ignore[invalid-argument-type]
        version_id=_VERSION,
        dataset_ids=(_DATASET,),
        strict=strict,
    )


@pytest.fixture(autouse=True)
def _settings_off(monkeypatch: pytest.MonkeyPatch) -> None:
    for setting in ("DFO_V2_KEEPING", "DFO_V2_MOUNT_DATASETS"):
        monkeypatch.delenv(setting, raising=False)


def test_a_store_failure_leaves_the_v1_miss_and_logs_the_version(caplog):
    with (
        caplog.at_level(logging.WARNING, logger=frame_record.__name__),
        pytest.raises(SnapshotNotFound),
    ):
        _resolve(DatasetStoreConnectionError("connection lost"))

    assert [(r.levelno, r.args[0]) for r in caplog.records] == [(logging.WARNING, _VERSION)]


def test_a_programming_error_in_the_keyed_read_propagates(caplog):
    with pytest.raises(TypeError):
        _resolve(TypeError("bad argument"))

    assert caplog.records == []


def test_a_strict_read_refuses_a_store_failure_with_every_setting_off():
    with pytest.raises(frame_record.V2RecordUnreadable) as refused:
        _resolve(DatasetStoreConnectionError("connection lost"), strict=True)

    assert refused.value.version_id == _VERSION
