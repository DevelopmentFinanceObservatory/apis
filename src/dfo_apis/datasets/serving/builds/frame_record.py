"""Which store records a frame: the v1 version records or `datasets.v2_version`.

Every reader that serves a frame from either store asks `resolve_frame`: the v1 doors through
`stored_v2.v1_or_v2`, Presentation's frame loads, pins and releases (`presentation.frames`),
its retention (`presentation.reads.retention`), and the pin door (`doors.stored.pin`). The
rule: read the v1 records first, and a hit answers. On a v1 miss, read the `datasets.v2_version`
row by its primary key, with its withdrawal, in one transaction, and take it when its
`dataset_id` is one of the ids the reader asked under. Nothing is cached, so a version another
process publishes is found by the next read.

The keyed read can fail in its store (`STORE_FAILURES`) after the v1 read has settled that v1
has no such version. With `DFO_V2_KEEPING` or `DFO_V2_MOUNT_DATASETS` on
(`v2_serving_enabled`), either of which lets a reader be handed a v2 version, the failure
raises `V2RecordUnreadable`, which each reader answers as its retryable store failure, since
the version may exist. With both off, the v1 miss stands, as it did before any reader looked
in `datasets.v2_version`, and the failure is logged as a warning naming the version. Any other
exception from the keyed read propagates.

An inventory that must account for every reference asks in strict mode (`strict=True`): the
reference gate (`dfo_apis.maintenance.references`) and the cited-frames backfill's inventory
(`dfo_apis.maintenance.cited_frames`). There a failed keyed read raises `V2RecordUnreadable`
whatever the settings, so the run stops naming the ref and no ref is judged a v1 miss it may not
be.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection
from dataclasses import dataclass

import pg8000.exceptions
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from dfo_apis.datasets.serving.builds.keeping import keeping_enabled
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.errors import DatasetStoreError, PoolTimeoutError
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.stores.dataset_records.snapshot import SnapshotNotFound
from dfo_data_tools.platform.runtime.flags import lenient_bool
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline
from dfo_data_tools.platform.wire.store_errors import safe_diagnostics

__all__ = [
    "STORE_FAILURES",
    "V2Frame",
    "V2RecordUnreadable",
    "read_v2_frame",
    "resolve_frame",
    "unreadable",
    "v2_serving_enabled",
]


logger = logging.getLogger(__name__)

STORE_FAILURES: tuple[type[Exception], ...] = (
    DatasetStoreError,
    pg8000.exceptions.Error,
    OSError,
)
"""What a keyed read raises when its store cannot answer: a connection the pool cannot give
(`DatasetStoreError`), a query the database refuses (`pg8000.exceptions.Error`), or a socket
that fails (`OSError`)."""


@dataclass(frozen=True)
class V2Frame:
    """A frame `datasets.v2_version` records: its version row and its withdrawal, `None` when it
    has none, read in one transaction."""

    version: v2_versions.Version
    withdrawal: v2_versions.Withdrawal | None


class V2RecordUnreadable(Exception):
    """The keyed `datasets.v2_version` read after a v1 miss failed while a v2 setting is on.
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


class _MountSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DFO_")

    v2_mount_datasets: bool = False

    @field_validator("v2_mount_datasets", mode="before")
    @classmethod
    def _parse_flag(cls, value: object) -> object:
        return lenient_bool(truthy=frozenset({"1", "true"}), strip=True)(value)


def v2_serving_enabled() -> bool:
    """Whether `DFO_V2_KEEPING` or `DFO_V2_MOUNT_DATASETS` is on, read on each call. Only `1`
    and `true` turn either on."""
    return keeping_enabled() or _MountSettings().v2_mount_datasets


def read_v2_frame(
    store: DatasetStore, *, version_id: str, dataset_ids: Collection[str]
) -> V2Frame | None:
    """The `datasets.v2_version` row `version_id`, with its withdrawal, when its `dataset_id` is
    one of `dataset_ids`, else `None`, read in one transaction. A store failure raises as the
    store raises it."""
    with store.transaction(deadline=bounded_deadline(None)) as tx:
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
    strict: bool = False,
) -> T | V2Frame:
    """`read_v1()`, or the `V2Frame` `read_v2_frame` finds when `read_v1` raises one of `misses`.
    `dataset_ids` is read only after the miss, so a reader can fill it from the v1 read. With no
    `store`, or no such row, the v1 miss propagates. With `strict`, a failed keyed read raises
    `V2RecordUnreadable` whatever the settings.

    Raises:
        Whatever `read_v1` raises other than `misses`, and whatever the keyed read raises
            other than `STORE_FAILURES`.
        V2RecordUnreadable: The keyed read failed in its store while `v2_serving_enabled`, or
            in strict mode. Otherwise the v1 miss propagates instead, and the failure is
            logged.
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
        if not strict and not v2_serving_enabled():
            logger.warning(
                "keyed v2 read of %s failed after a v1 miss: %s",
                version_id,
                safe_diagnostics(exc),
            )
            raise missing from None
        raise unreadable(exc, version_id=version_id) from None
    if found is None:
        raise missing
    return found
