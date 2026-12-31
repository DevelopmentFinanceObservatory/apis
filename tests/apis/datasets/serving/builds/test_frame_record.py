"""`frame_record.resolve_frame` when the keyed `datasets.v2_version` read fails after a v1
miss."""

from __future__ import annotations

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


def _resolve(error: Exception):
    return frame_record.resolve_frame(
        _missed,
        _FailingStore(error),  # ty: ignore[invalid-argument-type]
        version_id=_VERSION,
        dataset_ids=(_DATASET,),
    )


def test_a_programming_error_in_the_keyed_read_propagates():
    with pytest.raises(TypeError):
        _resolve(TypeError("bad argument"))


def test_a_store_failure_after_a_v1_miss_names_the_version_it_could_not_read():
    with pytest.raises(frame_record.V2RecordUnreadable) as refused:
        _resolve(DatasetStoreConnectionError("connection lost"))

    assert refused.value.version_id == _VERSION
