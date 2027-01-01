"""Which store records a frame: the v1 version records or `datasets.v2_version`.

v1 is read first, and a v2 row counts only under the dataset ids the reader asked for. Nothing is
cached. A v2 read that fails after a v1 miss raises `V2RecordUnreadable`, since the version may
exist, so no ref is judged a v1 miss that it may not be.
"""

from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import dataclass

from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.errors import STORE_FAILURES, PoolTimeoutError
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.stores.dataset_records.snapshot import SnapshotNotFound
from dfo_data_tools.platform.wire.store_errors import safe_diagnostics

__all__ = [
    "V2Frame",
    "V2RecordUnreadable",
    "read_v2_frame",
    "resolve_frame",
    "unreadable",
]


@dataclass(frozen=True)
class V2Frame:
    version: v2_versions.Version
    withdrawal: v2_versions.Withdrawal | None


class V2RecordUnreadable(Exception):
    """The keyed v2 read after a v1 miss failed. `unavailable` says no connection was free in time."""

    def __init__(self, *, version_id: str, unavailable: bool, detail: str) -> None:
        super().__init__(f"reading v2 version {version_id!r} failed: {detail}")
        self.version_id = version_id
        self.unavailable = unavailable


def unreadable(exc: Exception, *, version_id: str) -> V2RecordUnreadable:
    return V2RecordUnreadable(
        version_id=version_id,
        unavailable=isinstance(exc, PoolTimeoutError),
        detail=safe_diagnostics(exc),
    )


def read_v2_frame(
    store: DatasetStore, *, version_id: str, dataset_ids: Collection[str]
) -> V2Frame | None:
    """The v2 row `version_id` with its withdrawal, `None` unless its dataset is in `dataset_ids`."""
    with store.transaction() as tx:
        version = v2_versions.get_version(tx, version_id)
        if version is None or version.dataset_id not in dataset_ids:
            return None
        return V2Frame(version=version, withdrawal=v2_versions.get_withdrawal(tx, version_id))


def resolve_frame[T](
    read_v1: Callable[[], T],
    store: DatasetStore | None,
    *,
    version_id: str,
    dataset_ids: Collection[str],
) -> T | V2Frame:
    """`read_v1()`, or the `V2Frame` found when it raises `SnapshotNotFound`. `dataset_ids` is read
    only after the miss, so a reader can fill it from the v1 read.

    Raises:
        V2RecordUnreadable: the keyed read failed in its store.
    """
    try:
        return read_v1()
    except SnapshotNotFound as exc:
        missing = exc
    if store is None:
        raise missing
    try:
        found = read_v2_frame(store, version_id=version_id, dataset_ids=dataset_ids)
    except STORE_FAILURES as exc:
        raise unreadable(exc, version_id=version_id) from None
    if found is None:
        raise missing
    return found
