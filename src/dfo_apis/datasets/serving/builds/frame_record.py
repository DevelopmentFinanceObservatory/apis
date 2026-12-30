"""Which store records a frame: the v1 version records or `datasets.v2_version`.

Every reader that serves a frame from either store asks `resolve_frame`: the v1 doors through
`stored_v2.v1_or_v2`, Presentation's frame loads, pins and releases (`presentation.frames`),
its retention (`presentation.reads.retention`), and the pin door (`doors.stored.pin`). The
rule: read the v1 records first, and a hit answers. On a v1 miss, read the `datasets.v2_version`
row by its primary key, with its withdrawal, in one transaction, and take it when its
`dataset_id` is one of the ids the reader asked under. Nothing is cached, so a version another
process publishes is found by the next read.

The keyed read can fail in its store (`STORE_FAILURES`) after the v1 read has settled that v1
has no such version. The version may exist, so the failure raises `V2RecordUnreadable`, which
each reader answers as its retryable store failure. An inventory that must account for every
reference (`dfo_apis.maintenance.references`, `dfo_apis.maintenance.cited_frames`) stops there
naming the ref, so no ref is judged a v1 miss it may not be. Any other exception from the keyed
read propagates.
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
    """A frame `datasets.v2_version` records: its version row and its withdrawal, `None` when it
    has none, read in one transaction."""

    version: v2_versions.Version
    withdrawal: v2_versions.Withdrawal | None


class V2RecordUnreadable(Exception):
    """The keyed `datasets.v2_version` read after a v1 miss failed.
    `unavailable` says the store had no connection free in time."""

    def __init__(self, *, version_id: str, unavailable: bool, detail: str) -> None:
        super().__init__(f"reading v2 version {version_id!r} failed: {detail}")
        self.version_id = version_id
        self.unavailable = unavailable


def unreadable(exc: Exception, *, version_id: str) -> V2RecordUnreadable:
    """The `V2RecordUnreadable` a keyed read of `version_id` that raised `exc`, one of
    `STORE_FAILURES`, answers."""
    return V2RecordUnreadable(
        version_id=version_id,
        unavailable=isinstance(exc, PoolTimeoutError),
        detail=safe_diagnostics(exc),
    )


def read_v2_frame(
    store: DatasetStore, *, version_id: str, dataset_ids: Collection[str]
) -> V2Frame | None:
    """The `datasets.v2_version` row `version_id`, with its withdrawal, when its `dataset_id` is
    one of `dataset_ids`, else `None`, read in one transaction. A store failure raises as the
    store raises it."""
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
    misses: tuple[type[Exception], ...] = (SnapshotNotFound,),
) -> T | V2Frame:
    """`read_v1()`, or the `V2Frame` `read_v2_frame` finds when `read_v1` raises one of `misses`.
    `dataset_ids` is read only after the miss, so a reader can fill it from the v1 read. With no
    `store`, or no such row, the v1 miss propagates.

    Raises:
        Whatever `read_v1` raises other than `misses`, and whatever the keyed read raises
            other than `STORE_FAILURES`.
        V2RecordUnreadable: The keyed read failed in its store.
    """
    try:
        return read_v1()
    except misses as exc:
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
