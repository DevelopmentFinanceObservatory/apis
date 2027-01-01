"""The artefact inventory: one row per digest and one location per (digest, tier).

A fresh upload moves the location to its object and restarts the working tier's retention clock. A
deduplication keeps the location. Runtime identities cannot overwrite objects, so bytes past
retention upload again under `<digest>#r<renewal>`. Synchronous: async callers use
`asyncio.to_thread()`.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Protocol, cast

from dfo_apis.stores.artifacts.errors import ArtifactInventoryError, ArtifactRecordConflictError
from dfo_apis.stores.database.store import DatasetStore, Transaction

if TYPE_CHECKING:
    from dfo_apis.stores.artifacts.store import Tier

Clock = Callable[[], datetime]


def utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class ArtifactLocation:
    """`stored_at` starts the tier's retention clock. `renewal` is the highest renewal name taken, 0
    when none, and a fresh upload under the digest keeps it.
    """

    bucket: str
    object_name: str
    stored_at: datetime
    renewal: int


@dataclass(frozen=True)
class InventoryEntry:
    """The row one write owes. `renewal` set makes it a renewal."""

    digest: str
    tier: Tier
    bucket: str
    object_name: str
    size_bytes: int
    uploaded: bool
    stored_at: datetime | None = None
    renewal: int | None = None


class InventoryBatch:
    """Entries the caller applies with `write_entry` before the transaction that links the
    artefacts.

    `LiveArtifactStore.deferred` adds to it from any thread.
    """

    def __init__(self) -> None:
        self._entries: list[InventoryEntry] = []
        self._lock = threading.Lock()

    def add(self, entry: InventoryEntry) -> None:
        with self._lock:
            self._entries.append(entry)

    @property
    def entries(self) -> tuple[InventoryEntry, ...]:
        with self._lock:
            return tuple(self._entries)


def write_entry(tx: Transaction, entry: InventoryEntry, *, now: datetime) -> None:
    """Apply `entry` inside `tx`.

    Raises `ArtifactRecordConflictError` for a different bucket or size, and the transaction then
    rolls back. Store failures propagate as the driver raises them.
    """
    tx.execute(
        "INSERT INTO datasets.artifact_inventory (artifact_digest, size_bytes) "
        "VALUES (%s, %s) ON CONFLICT (artifact_digest) DO NOTHING",
        (entry.digest, entry.size_bytes),
    )
    stored_at = now if entry.stored_at is None else entry.stored_at
    if entry.renewal is not None:
        tx.execute(
            "INSERT INTO datasets.artifact_location "
            "(artifact_digest, tier, bucket, object_name, stored_at, renewal) "
            "VALUES (%s, %s, %s, %s, %s, %s) "
            "ON CONFLICT (artifact_digest, tier) DO UPDATE SET "
            "bucket = excluded.bucket, object_name = excluded.object_name, "
            "stored_at = excluded.stored_at, renewal = excluded.renewal "
            "WHERE datasets.artifact_location.renewal < excluded.renewal",
            (
                entry.digest,
                entry.tier.value,
                entry.bucket,
                entry.object_name,
                stored_at,
                entry.renewal,
            ),
        )
        return
    # Qualified columns name the stored row, not `excluded`.
    tx.execute(
        "INSERT INTO datasets.artifact_location "
        "(artifact_digest, tier, bucket, object_name, stored_at) "
        "VALUES (%s, %s, %s, %s, %s) "
        "ON CONFLICT (artifact_digest, tier) DO UPDATE SET "
        "object_name = CASE WHEN %s "
        "AND datasets.artifact_location.bucket = excluded.bucket "
        "THEN excluded.object_name ELSE datasets.artifact_location.object_name END, "
        "stored_at = CASE WHEN %s "
        "AND datasets.artifact_location.bucket = excluded.bucket "
        "THEN excluded.stored_at ELSE datasets.artifact_location.stored_at END",
        (
            entry.digest,
            entry.tier.value,
            entry.bucket,
            entry.object_name,
            stored_at,
            entry.uploaded,
            entry.uploaded,
        ),
    )
    stored_inventory = tx.fetch_one(
        "SELECT size_bytes FROM datasets.artifact_inventory WHERE artifact_digest = %s",
        (entry.digest,),
    )
    stored_location = tx.fetch_one(
        "SELECT bucket, object_name FROM datasets.artifact_location "
        "WHERE artifact_digest = %s AND tier = %s",
        (entry.digest, entry.tier.value),
    )
    if stored_inventory is None or stored_location is None:
        return
    conflicts = (
        stored_inventory["size_bytes"] != entry.size_bytes
        or stored_location["bucket"] != entry.bucket
    )
    if conflicts:
        raise ArtifactRecordConflictError(
            digest=entry.digest,
            tier=entry.tier,
            stored_bucket=cast(str, stored_location["bucket"]),
            stored_object_name=cast(str, stored_location["object_name"]),
            stored_size_bytes=cast(int, stored_inventory["size_bytes"]),
            incoming_bucket=entry.bucket,
            incoming_object_name=entry.object_name,
            incoming_size_bytes=entry.size_bytes,
        )


class ArtifactInventory(Protocol):
    def record(
        self,
        *,
        digest: str,
        tier: Tier,
        bucket: str,
        object_name: str,
        size_bytes: int,
        uploaded: bool,
        stored_at: datetime | None = None,
    ) -> None:
        """Record a digest and its tier location, idempotently.

        Raises `ArtifactInventoryError`, or `ArtifactRecordConflictError` for a different bucket or
        size.
        """
        ...

    def renew(
        self,
        *,
        digest: str,
        tier: Tier,
        bucket: str,
        object_name: str,
        size_bytes: int,
        renewal: int,
        stored_at: datetime | None = None,
    ) -> None:
        """Point the location at renewal object `object_name`, creating rows when absent.

        A location already at `renewal` or later stays, so a slower renewer never moves it back.
        Raises `ArtifactInventoryError`.
        """
        ...

    def get_location(self, digest: str, *, tier: Tier) -> ArtifactLocation | None:
        """The stored location, or None. The object may already be deleted by retention.

        Raises `ArtifactInventoryError`.
        """
        ...


class LiveArtifactInventory:
    def __init__(self, *, store: DatasetStore, now: Clock = utc_now) -> None:
        self._store = store
        self._now = now

    def record(
        self,
        *,
        digest: str,
        tier: Tier,
        bucket: str,
        object_name: str,
        size_bytes: int,
        uploaded: bool,
        stored_at: datetime | None = None,
    ) -> None:
        self.write(
            InventoryEntry(
                digest=digest,
                tier=tier,
                bucket=bucket,
                object_name=object_name,
                size_bytes=size_bytes,
                uploaded=uploaded,
                stored_at=stored_at,
            )
        )

    def renew(
        self,
        *,
        digest: str,
        tier: Tier,
        bucket: str,
        object_name: str,
        size_bytes: int,
        renewal: int,
        stored_at: datetime | None = None,
    ) -> None:
        self.write(
            InventoryEntry(
                digest=digest,
                tier=tier,
                bucket=bucket,
                object_name=object_name,
                size_bytes=size_bytes,
                uploaded=stored_at is None,
                stored_at=stored_at,
                renewal=renewal,
            )
        )

    def write(self, entry: InventoryEntry) -> None:
        """Raises `ArtifactRecordConflictError` or `ArtifactInventoryError`."""
        write_failed = False
        try:
            with self._store.transaction() as tx:
                write_entry(tx, entry, now=self._now())
        except ArtifactRecordConflictError:
            raise
        except Exception:
            write_failed = True
        if write_failed:
            raise ArtifactInventoryError(
                digest=entry.digest,
                tier=entry.tier,
                bucket=entry.bucket,
                object_name=entry.object_name,
            )

    def get_location(self, digest: str, *, tier: Tier) -> ArtifactLocation | None:
        lookup_failed = False
        row = None
        try:
            with self._store.transaction() as tx:
                row = tx.fetch_one(
                    "SELECT bucket, object_name, stored_at, renewal FROM datasets.artifact_location "
                    "WHERE artifact_digest = %s AND tier = %s",
                    (digest, tier.value),
                )
        except Exception:
            lookup_failed = True
        if lookup_failed:
            raise ArtifactInventoryError(digest=digest, tier=tier)
        if row is None:
            return None
        return ArtifactLocation(
            bucket=cast(str, row["bucket"]),
            object_name=cast(str, row["object_name"]),
            stored_at=cast(datetime, row["stored_at"]),
            renewal=cast(int, row["renewal"]),
        )
