"""Test doubles for the Dataset artefact stores."""

from __future__ import annotations

import contextvars
import copy
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta

from dfo_apis.stores.artifacts.errors import ArtifactCopyMismatchError, ArtifactNotFoundError
from dfo_apis.stores.artifacts.inventory import (
    ArtifactLocation,
    InventoryBatch,
    InventoryEntry,
    LiveArtifactInventory,
)
from dfo_apis.stores.artifacts.store import (
    ArtifactSink,
    ArtifactStore,
    StoredArtifact,
    Tier,
)
from dfo_apis.stores.database.clock import utc_now
from dfo_apis.stores.dataset_records.snapshot import (
    working_tier_expired,
)
from tests.apis.datasets._artifact_doubles import FakeArtifactStore

# The batch a `deferred` view of `_InventoryRecordingArtifactStore` is writing for, if any.
_deferred_batch: contextvars.ContextVar[InventoryBatch | None] = contextvars.ContextVar(
    "deferred_batch", default=None
)


class _InventoryRecordingArtifactStore(FakeArtifactStore):
    """Records fake uploads and copies in the inventory tables that `LiveSnapshotReader` joins,
    as the GCS store records each destination it writes. A `deferred` view adds those rows to
    its batch, as `LiveArtifactStore.deferred` does, and shares this store's objects and
    counters. A write of bytes whose working location is past retention renews it, as
    `LiveArtifactStore` does: the location moves to `<digest>#r<n>` with a fresh `stored_at`.
    A `renewing` view judges retention that far ahead, as `LiveArtifactStore.renewing` does,
    and `renew` renews a location with no read, as `LiveArtifactStore.renew` does."""

    def __init__(self, *, inventory: LiveArtifactInventory) -> None:
        super().__init__()
        self._inventory = inventory
        self._ahead = timedelta(0)

    def renewing(self, *, within: timedelta) -> _InventoryRecordingArtifactStore:
        view = copy.copy(self)
        view._ahead = within
        return view

    def _record(self, stored: StoredArtifact) -> StoredArtifact:
        renewal = self._renewal(stored)
        if renewal is not None:
            stored = replace(stored, object_name=f"{stored.digest}#r{renewal}", deduplicated=False)
        entry = InventoryEntry(
            digest=stored.digest,
            tier=stored.tier,
            bucket=stored.bucket,
            object_name=stored.object_name,
            size_bytes=stored.size_bytes,
            uploaded=not stored.deduplicated,
            renewal=renewal,
        )
        batch = _deferred_batch.get()
        if batch is not None:
            batch.add(entry)
        else:
            self._inventory.write(entry)
        return stored

    def _renewal(self, stored: StoredArtifact) -> int | None:
        """The renewal number a deduplicated working write takes when its location is past
        retention, else `None`."""
        if not stored.deduplicated or stored.tier != Tier.working:
            return None
        location = self._inventory.get_location(stored.digest, tier=stored.tier)
        if location is None:
            return None
        stored_at = location.stored_at
        if isinstance(stored_at, str):  # the SQLite double holds text
            stored_at = datetime.fromisoformat(stored_at)
        if stored_at.tzinfo is None:  # SQLite's CURRENT_TIMESTAMP is UTC
            stored_at = stored_at.replace(tzinfo=UTC)
        if not working_tier_expired(stored_at, now=utc_now() + self._ahead):
            return None
        return location.renewal + 1

    def put(self, data: bytes, *, tier: Tier) -> StoredArtifact:
        return self._record(super().put(data, tier=tier))

    def renew(
        self, digest: str, *, size_bytes: int, within: timedelta = timedelta(0)
    ) -> StoredArtifact:
        """Renew the working location of `digest` with no read, as `LiveArtifactStore.renew`
        copies it server-side: `gets` records nothing, and the location moves to
        `<digest>#r<n>` when it ends retention within `within`. Bytes that are gone, or other
        than `size_bytes` long, refuse."""
        data = self._objects.get((digest, Tier.working.value))
        if data is None or self._inventory.get_location(digest, tier=Tier.working) is None:
            raise ArtifactNotFoundError(digest=digest, tier=Tier.working)
        if len(data) != size_bytes:
            raise ArtifactCopyMismatchError(digest=digest, tier=Tier.working, object_name=digest)
        view = self.renewing(within=self._ahead + within)
        return view._record(
            StoredArtifact(
                digest=digest,
                tier=Tier.working,
                bucket="fake-bucket",
                object_name=digest,
                size_bytes=size_bytes,
                deduplicated=True,
            )
        )

    def copy(
        self,
        digest: str,
        *,
        from_tier: Tier,
        to_tier: Tier,
        source: tuple[str, str] | None = None,
    ) -> StoredArtifact:
        return self._record(super().copy(digest, from_tier=from_tier, to_tier=to_tier))

    def location(self, digest: str, *, tier: Tier) -> ArtifactLocation | None:
        return self._inventory.get_location(digest, tier=tier)

    def deferred(self, batch: InventoryBatch) -> ArtifactStore:
        return _DeferredRecordingView(self, batch=batch)


class _DeferredRecordingView:
    """`store`'s `ArtifactStore` methods, with `put` and `open_put` run under `batch` so
    `_record` adds to it."""

    def __init__(self, store: _InventoryRecordingArtifactStore, *, batch: InventoryBatch) -> None:
        self._store = store
        self._batch = batch

    def put(self, data: bytes, *, tier: Tier) -> StoredArtifact:
        token = _deferred_batch.set(self._batch)
        try:
            return self._store.put(data, tier=tier)
        finally:
            _deferred_batch.reset(token)

    @contextmanager
    def open_put(self, *, tier: Tier) -> Iterator[ArtifactSink]:
        token = _deferred_batch.set(self._batch)
        try:
            with self._store.open_put(tier=tier) as sink:
                yield sink
        finally:
            _deferred_batch.reset(token)

    def get(self, *, artifact_digest: str, tier: Tier) -> bytes:
        return self._store.get(artifact_digest=artifact_digest, tier=tier)

    def signed_location_url(
        self,
        digest: str,
        *,
        tier: Tier,
        bucket: str,
        object_name: str,
        ttl: timedelta,
        response_type: str,
        response_disposition: str,
        method: str = "GET",
    ) -> str:
        return self._store.signed_location_url(
            digest,
            tier=tier,
            bucket=bucket,
            object_name=object_name,
            ttl=ttl,
            response_type=response_type,
            response_disposition=response_disposition,
        )

    def copy(
        self,
        digest: str,
        *,
        from_tier: Tier,
        to_tier: Tier,
        source: tuple[str, str] | None = None,
    ) -> StoredArtifact:
        return self._store.copy(digest, from_tier=from_tier, to_tier=to_tier, source=source)

    def list(self, *, tier: Tier) -> frozenset[str]:
        return self._store.list(tier=tier)

    def deferred(self, batch: InventoryBatch) -> ArtifactStore:
        return _DeferredRecordingView(self._store, batch=batch)
