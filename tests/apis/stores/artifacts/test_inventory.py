"""Pin inventory row uniqueness, idempotency, and write ordering over SQLite."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from google.api_core.exceptions import ServiceUnavailable

from dfo_apis.stores.artifacts.errors import (
    ArtifactCopyMismatchError,
    ArtifactInventoryError,
    ArtifactNotFoundError,
    ArtifactRecordConflictError,
    ArtifactWriteError,
)
from dfo_apis.stores.artifacts.inventory import (
    ArtifactLocation,
    InventoryBatch,
    InventoryEntry,
    LiveArtifactInventory,
    write_entry,
)
from dfo_apis.stores.artifacts.store import LiveArtifactStore, StoredArtifact, Tier
from dfo_apis.stores.dataset_records.snapshot import WORKING_TIER_RETENTION
from tests.apis.stores.artifacts.conftest import FakeArtifactInventoryDatasetStore, FakeGCSClient

_BUCKETS = {
    Tier.working: "dev-fin-observatory-datasets-working",
    Tier.pinned: "dev-fin-observatory-datasets-pinned",
}


@pytest.fixture
def dataset_store():
    store = FakeArtifactInventoryDatasetStore()
    try:
        yield store
    finally:
        store.close()


def test_record_writes_one_inventory_row_and_one_location_row(dataset_store):
    inventory = LiveArtifactInventory(store=dataset_store)

    inventory.record(
        digest="sha256:abc123",
        tier=Tier.working,
        bucket="dev-fin-observatory-datasets-working",
        object_name="sha256:abc123",
        size_bytes=42,
        uploaded=True,
    )

    with dataset_store.transaction() as tx:
        inventory_row = tx.fetch_one(
            "SELECT * FROM datasets.artifact_inventory WHERE artifact_digest = %s",
            ("sha256:abc123",),
        )
        location_row = tx.fetch_one(
            "SELECT * FROM datasets.artifact_location WHERE artifact_digest = %s AND tier = %s",
            ("sha256:abc123", "working"),
        )
    assert inventory_row["size_bytes"] == 42
    assert location_row["bucket"] == "dev-fin-observatory-datasets-working"
    assert location_row["object_name"] == "sha256:abc123"


def test_record_is_idempotent_on_repeat(dataset_store):
    inventory = LiveArtifactInventory(store=dataset_store)
    kwargs = {
        "digest": "sha256:repeat",
        "tier": Tier.working,
        "bucket": "dev-fin-observatory-datasets-working",
        "object_name": "sha256:repeat",
        "size_bytes": 7,
        "uploaded": True,
    }

    inventory.record(**kwargs)
    inventory.record(**kwargs)

    with dataset_store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT * FROM datasets.artifact_inventory WHERE artifact_digest = %s",
            ("sha256:repeat",),
        )
    assert len(rows) == 1


def test_one_location_row_per_tier_for_the_same_digest(dataset_store):
    inventory = LiveArtifactInventory(store=dataset_store)

    inventory.record(
        digest="sha256:shared",
        tier=Tier.working,
        bucket="dev-fin-observatory-datasets-working",
        object_name="sha256:shared",
        size_bytes=3,
        uploaded=True,
    )
    inventory.record(
        digest="sha256:shared",
        tier=Tier.pinned,
        bucket="dev-fin-observatory-datasets-pinned",
        object_name="sha256:shared",
        size_bytes=3,
        uploaded=True,
    )

    with dataset_store.transaction() as tx:
        locations = tx.fetch_all(
            "SELECT tier FROM datasets.artifact_location WHERE artifact_digest = %s ORDER BY tier",
            ("sha256:shared",),
        )
        inventory_rows = tx.fetch_all(
            "SELECT * FROM datasets.artifact_inventory WHERE artifact_digest = %s",
            ("sha256:shared",),
        )
    assert [row["tier"] for row in locations] == ["pinned", "working"]
    assert len(inventory_rows) == 1


def test_record_failure_is_wrapped_without_the_driver_message(dataset_store, monkeypatch):
    inventory = LiveArtifactInventory(store=dataset_store)

    def _boom(self, *args, **kwargs):
        raise RuntimeError("driver said something secret")

    monkeypatch.setattr(type(dataset_store), "transaction", _boom)

    with pytest.raises(ArtifactInventoryError) as excinfo:
        inventory.record(
            digest="sha256:fails",
            tier=Tier.working,
            bucket="dev-fin-observatory-datasets-working",
            object_name="sha256:fails",
            size_bytes=1,
            uploaded=True,
        )
    assert "driver said something secret" not in str(excinfo.value)
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__context__ is None


def test_store_put_never_calls_record_when_the_write_fails(dataset_store):
    # Inject a failed GCS write through the complete store path.
    client = FakeGCSClient()
    inventory = LiveArtifactInventory(store=dataset_store)
    store = LiveArtifactStore(buckets=_BUCKETS, inventory=inventory, client=client)

    bucket_name = _BUCKETS[Tier.working]
    client.bucket(bucket_name).raise_on_next_upload = ServiceUnavailable("simulated outage")

    with pytest.raises(ArtifactWriteError):
        store.put(b"never lands", tier=Tier.working)

    with dataset_store.transaction() as tx:
        rows = tx.fetch_all("SELECT * FROM datasets.artifact_inventory")
    assert rows == []


def test_get_location_returns_the_stored_bucket_and_object_name_once_recorded(dataset_store):
    inventory = LiveArtifactInventory(store=dataset_store, now=lambda: _FIRST_LANDING)
    inventory.record(
        digest="sha256:present",
        tier=Tier.working,
        bucket="dev-fin-observatory-datasets-working",
        object_name="sha256:present",
        size_bytes=5,
        uploaded=True,
    )

    location = inventory.get_location("sha256:present", tier=Tier.working)
    assert location == ArtifactLocation(
        bucket="dev-fin-observatory-datasets-working",
        object_name="sha256:present",
        stored_at=_FIRST_LANDING,
        renewal=0,
    )


@pytest.mark.parametrize(
    ("recorded_tier", "requested_tier"),
    [
        pytest.param(None, Tier.working, id="never-recorded"),
        pytest.param(Tier.working, Tier.pinned, id="recorded-in-another-tier"),
    ],
)
def test_get_location_is_none_when_digest_or_tier_is_unrecorded(
    dataset_store, recorded_tier, requested_tier
):
    inventory = LiveArtifactInventory(store=dataset_store)
    if recorded_tier is not None:
        inventory.record(
            digest="sha256:queried",
            tier=recorded_tier,
            bucket=_BUCKETS[recorded_tier],
            object_name="sha256:queried",
            size_bytes=5,
            uploaded=True,
        )

    assert inventory.get_location("sha256:queried", tier=requested_tier) is None


def test_get_location_failure_is_wrapped_without_the_driver_message(dataset_store, monkeypatch):
    inventory = LiveArtifactInventory(store=dataset_store)

    def _boom(self, *args, **kwargs):
        raise RuntimeError("driver said something secret")

    monkeypatch.setattr(type(dataset_store), "transaction", _boom)

    with pytest.raises(ArtifactInventoryError) as excinfo:
        inventory.get_location("sha256:fails", tier=Tier.working)
    assert "driver said something secret" not in str(excinfo.value)
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__context__ is None


def test_record_raises_on_a_conflicting_bucket_for_the_same_digest_and_tier(dataset_store):
    inventory = LiveArtifactInventory(store=dataset_store)
    inventory.record(
        digest="sha256:conflict",
        tier=Tier.working,
        bucket="dev-fin-observatory-datasets-working",
        object_name="sha256:conflict",
        size_bytes=9,
        uploaded=True,
    )

    with pytest.raises(ArtifactRecordConflictError) as excinfo:
        inventory.record(
            digest="sha256:conflict",
            tier=Tier.working,
            bucket="a-different-bucket",
            object_name="sha256:conflict",
            size_bytes=9,
            uploaded=True,
        )
    assert excinfo.value.digest == "sha256:conflict"
    assert excinfo.value.tier == Tier.working
    assert excinfo.value.stored_bucket == "dev-fin-observatory-datasets-working"
    assert excinfo.value.stored_object_name == "sha256:conflict"
    assert excinfo.value.stored_size_bytes == 9
    assert excinfo.value.incoming_bucket == "a-different-bucket"
    assert excinfo.value.incoming_object_name == "sha256:conflict"
    assert excinfo.value.incoming_size_bytes == 9

    # A conflict leaves the stored location unchanged.
    location = inventory.get_location("sha256:conflict", tier=Tier.working)
    assert location is not None
    assert (location.bucket, location.object_name) == (
        "dev-fin-observatory-datasets-working",
        "sha256:conflict",
    )


def test_record_raises_on_a_conflicting_size_for_the_same_digest(dataset_store):
    inventory = LiveArtifactInventory(store=dataset_store)
    inventory.record(
        digest="sha256:sizeconflict",
        tier=Tier.working,
        bucket="dev-fin-observatory-datasets-working",
        object_name="sha256:sizeconflict",
        size_bytes=9,
        uploaded=True,
    )

    with pytest.raises(ArtifactRecordConflictError) as excinfo:
        inventory.record(
            digest="sha256:sizeconflict",
            tier=Tier.pinned,
            bucket="dev-fin-observatory-datasets-pinned",
            object_name="sha256:sizeconflict",
            size_bytes=99,
            uploaded=True,
        )
    assert excinfo.value.stored_size_bytes == 9
    assert excinfo.value.incoming_size_bytes == 99


def test_store_put_raises_artifact_inventory_error_when_the_bytes_landed_but_recording_failed(
    dataset_store, monkeypatch
):
    client = FakeGCSClient()
    inventory = LiveArtifactInventory(store=dataset_store)
    store = LiveArtifactStore(buckets=_BUCKETS, inventory=inventory, client=client)

    def _boom(self, *args, **kwargs):
        # New bytes land with no location read, so the only transaction is the record.
        raise RuntimeError("driver said something secret")

    monkeypatch.setattr(type(dataset_store), "transaction", _boom)

    with pytest.raises(ArtifactInventoryError) as excinfo:
        store.put(b"lands but never gets a row", tier=Tier.working)
    assert "driver said something secret" not in str(excinfo.value)

    # Retry after inventory recovery records the landed bytes without re-uploading.
    monkeypatch.undo()
    bucket_name = _BUCKETS[Tier.working]
    upload_count_before_retry = len(client.buckets[bucket_name].upload_log)

    result = store.put(b"lands but never gets a row", tier=Tier.working)

    assert result.deduplicated is True
    assert len(client.buckets[bucket_name].upload_log) == upload_count_before_retry
    with dataset_store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT * FROM datasets.artifact_inventory WHERE artifact_digest = %s",
            (result.digest,),
        )
    assert row is not None


def test_store_put_records_inventory_only_after_the_write_succeeds(dataset_store):
    client = FakeGCSClient()
    inventory = LiveArtifactInventory(store=dataset_store)
    store = LiveArtifactStore(buckets=_BUCKETS, inventory=inventory, client=client)

    result = store.put(b"lands fine", tier=Tier.working)

    with dataset_store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT * FROM datasets.artifact_inventory WHERE artifact_digest = %s",
            (result.digest,),
        )
    assert row is not None
    assert row["size_bytes"] == len(b"lands fine")


# `stored_at` refreshes only after a new upload to the working tier.

_FIRST_LANDING = datetime(2026, 1, 1, tzinfo=UTC)
_LATER_LANDING = datetime(2026, 2, 1, tzinfo=UTC)
# Inside the working tier's 30-day retention from `_FIRST_LANDING`.
_INSIDE_RETENTION = datetime(2026, 1, 20, tzinfo=UTC)


def _stored_at(dataset_store, *, digest: str, tier: Tier) -> datetime:
    with dataset_store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT stored_at FROM datasets.artifact_location "
            "WHERE artifact_digest = %s AND tier = %s",
            (digest, tier.value),
        )
    assert row is not None
    # SQLite stores this `timestamptz` as text; decode it as Postgres does.
    stored_at = row["stored_at"]
    return stored_at if isinstance(stored_at, datetime) else datetime.fromisoformat(stored_at)


@pytest.mark.parametrize(
    ("digest", "uploaded", "expected_stored_at"),
    [
        pytest.param("sha256:refresh", True, _LATER_LANDING, id="uploaded_true_refreshes"),
        pytest.param("sha256:dedup", False, _FIRST_LANDING, id="uploaded_false_dedup_preserves"),
    ],
)
def test_repeat_record_updates_stored_at_only_for_uploaded_artifacts(
    dataset_store, digest: str, uploaded: bool, expected_stored_at: datetime
):
    LiveArtifactInventory(store=dataset_store, now=lambda: _FIRST_LANDING).record(
        digest=digest,
        tier=Tier.working,
        bucket="dev-fin-observatory-datasets-working",
        object_name=digest,
        size_bytes=5,
        uploaded=True,
    )

    LiveArtifactInventory(store=dataset_store, now=lambda: _LATER_LANDING).record(
        digest=digest,
        tier=Tier.working,
        bucket="dev-fin-observatory-datasets-working",
        object_name=digest,
        size_bytes=5,
        uploaded=uploaded,
    )

    assert _stored_at(dataset_store, digest=digest, tier=Tier.working) == expected_stored_at


def test_refreshing_the_working_tier_row_leaves_the_pinned_tier_rows_stored_at_alone(dataset_store):
    LiveArtifactInventory(store=dataset_store, now=lambda: _FIRST_LANDING).record(
        digest="sha256:bothtiers",
        tier=Tier.working,
        bucket="dev-fin-observatory-datasets-working",
        object_name="sha256:bothtiers",
        size_bytes=5,
        uploaded=True,
    )
    LiveArtifactInventory(store=dataset_store, now=lambda: _FIRST_LANDING).record(
        digest="sha256:bothtiers",
        tier=Tier.pinned,
        bucket="dev-fin-observatory-datasets-pinned",
        object_name="sha256:bothtiers",
        size_bytes=5,
        uploaded=True,
    )

    LiveArtifactInventory(store=dataset_store, now=lambda: _LATER_LANDING).record(
        digest="sha256:bothtiers",
        tier=Tier.working,
        bucket="dev-fin-observatory-datasets-working",
        object_name="sha256:bothtiers",
        size_bytes=5,
        uploaded=True,
    )

    assert _stored_at(dataset_store, digest="sha256:bothtiers", tier=Tier.working) == _LATER_LANDING
    assert _stored_at(dataset_store, digest="sha256:bothtiers", tier=Tier.pinned) == _FIRST_LANDING


def test_store_puts_own_dedup_hit_does_not_extend_the_working_tier_clock(dataset_store):
    # End-to-end through LiveArtifactStore: a repeat mint of identical bytes
    # dedups on put()'s own if-generation-match precondition, computing
    # uploaded=False -- the working tier's own retention clock must not move.
    client = FakeGCSClient()
    first_inventory = LiveArtifactInventory(store=dataset_store, now=lambda: _FIRST_LANDING)
    store_first = LiveArtifactStore(
        buckets=_BUCKETS, inventory=first_inventory, client=client, now=lambda: _FIRST_LANDING
    )
    first = store_first.put(b"repeat mint bytes", tier=Tier.working)
    assert first.deduplicated is False

    later_inventory = LiveArtifactInventory(store=dataset_store, now=lambda: _INSIDE_RETENTION)
    store_later = LiveArtifactStore(
        buckets=_BUCKETS, inventory=later_inventory, client=client, now=lambda: _INSIDE_RETENTION
    )
    second = store_later.put(b"repeat mint bytes", tier=Tier.working)

    assert second.deduplicated is True
    assert _stored_at(dataset_store, digest=first.digest, tier=Tier.working) == _FIRST_LANDING


def test_a_conflicting_bucket_never_moves_stored_at_even_with_uploaded_true(dataset_store):
    # The refused call below still carries uploaded=True -- proving the
    # conflict check wins over the refresh, not merely that a conflicting
    # call happens to also pass uploaded=False in the test above.
    LiveArtifactInventory(store=dataset_store, now=lambda: _FIRST_LANDING).record(
        digest="sha256:conflictclock",
        tier=Tier.working,
        bucket="dev-fin-observatory-datasets-working",
        object_name="sha256:conflictclock",
        size_bytes=9,
        uploaded=True,
    )

    with pytest.raises(ArtifactRecordConflictError):
        LiveArtifactInventory(store=dataset_store, now=lambda: _LATER_LANDING).record(
            digest="sha256:conflictclock",
            tier=Tier.working,
            bucket="a-different-bucket",
            object_name="sha256:conflictclock",
            size_bytes=9,
            uploaded=True,
        )

    assert (
        _stored_at(dataset_store, digest="sha256:conflictclock", tier=Tier.working)
        == _FIRST_LANDING
    )


# A working location past retention renews under `<digest>#r<n>`. Fake GCS stamps an upload with
# the wall clock, so these tests renew at the wall clock and mint a retention window earlier.

_RENEWING = b"renewal bytes"


def _renewal_stores(dataset_store, client: FakeGCSClient, inventory_type=LiveArtifactInventory):
    """A store minting a retention window ago, and one renewing now, sharing GCS and the row."""
    renewing_at = datetime.now(UTC)
    minted_at = renewing_at - WORKING_TIER_RETENTION - timedelta(days=1)
    minting = LiveArtifactStore(
        buckets=_BUCKETS,
        inventory=LiveArtifactInventory(store=dataset_store, now=lambda: minted_at),
        client=client,
        now=lambda: minted_at,
    )
    renewing_inventory = inventory_type(store=dataset_store, now=lambda: renewing_at)
    renewing = LiveArtifactStore(
        buckets=_BUCKETS, inventory=renewing_inventory, client=client, now=lambda: renewing_at
    )
    return minting, renewing, renewing_inventory, minted_at, renewing_at


def _location(dataset_store, digest: str) -> tuple[str, datetime, int]:
    with dataset_store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT object_name, stored_at, renewal FROM datasets.artifact_location "
            "WHERE artifact_digest = %s AND tier = 'working'",
            (digest,),
        )
    assert row is not None
    return row["object_name"], row["stored_at"], row["renewal"]


def test_renewals_whose_location_move_failed_are_adopted_once_the_inventory_recovers(
    dataset_store, monkeypatch
):
    client = FakeGCSClient()
    minting, renewing, inventory, _, _ = _renewal_stores(dataset_store, client)
    digest = minting.put(_RENEWING, tier=Tier.working).digest

    def _outage(**kwargs) -> None:
        raise ArtifactInventoryError(digest=kwargs["digest"], tier=kwargs["tier"])

    monkeypatch.setattr(inventory, "renew", _outage)
    for _ in range(3):
        with pytest.raises(ArtifactInventoryError):
            renewing.put(_RENEWING, tier=Tier.working)
    monkeypatch.undo()
    bucket = client.buckets[_BUCKETS[Tier.working]]
    uploads_before_recovery = list(bucket.upload_log)

    recovered = renewing.put(_RENEWING, tier=Tier.working)

    assert (recovered.object_name, recovered.deduplicated) == (f"{digest}#r1", True)
    assert bucket.upload_log == uploads_before_recovery
    assert _location(dataset_store, digest) == (
        f"{digest}#r1",
        bucket.time_created[f"{digest}#r1"],
        1,
    )


def test_deferred_renewals_whose_batch_was_never_written_are_adopted_at_their_creation_time(
    dataset_store,
):
    client = FakeGCSClient()
    minting, renewing, _, minted_at, renewing_at = _renewal_stores(dataset_store, client)
    digest = minting.put(_RENEWING, tier=Tier.working).digest
    for _ in range(3):
        renewing.deferred(InventoryBatch()).put(_RENEWING, tier=Tier.working)
    bucket = client.buckets[_BUCKETS[Tier.working]]
    uploads_before_recovery = list(bucket.upload_log)
    created_at = bucket.time_created[f"{digest}#r1"]
    batch = InventoryBatch()

    recovered = renewing.deferred(batch).put(_RENEWING, tier=Tier.working)

    assert (recovered.object_name, recovered.deduplicated) == (f"{digest}#r1", True)
    assert bucket.upload_log == uploads_before_recovery
    assert batch.entries == (
        InventoryEntry(
            digest=digest,
            tier=Tier.working,
            bucket=_BUCKETS[Tier.working],
            object_name=f"{digest}#r1",
            size_bytes=len(_RENEWING),
            uploaded=False,
            stored_at=created_at,
            renewal=1,
        ),
    )
    assert _location(dataset_store, digest) == (digest, minted_at, 0)

    # The caller's transaction may run later than the adoption; the clock starts at creation.
    with dataset_store.transaction() as tx:
        write_entry(tx, batch.entries[0], now=renewing_at + timedelta(hours=1))

    assert _location(dataset_store, digest) == (f"{digest}#r1", created_at, 1)


def _renewed(
    store: LiveArtifactStore, how: str, digest: str, *, within: timedelta = timedelta(0)
) -> StoredArtifact:
    """Renew `digest`'s bytes `how`: a `put` of them, through a renewing view when `within` is
    set, or a server-side `renew`."""
    if how == "renew":
        return store.renew(digest, size_bytes=len(_RENEWING), within=within)
    view = store.renewing(within=within) if within else store
    return view.put(_RENEWING, tier=Tier.working)


@pytest.mark.parametrize("how", ["put", "renew"])
def test_a_taken_renewal_name_past_retention_is_skipped_and_the_next_one_adopted(
    dataset_store, how: str
):
    """A renewal name another write took fails the write's generation precondition, and the
    name is skipped or adopted by its creation time, whether the bytes are put again or copied
    server-side."""
    client = FakeGCSClient()
    minting, renewing, _, minted_at, _ = _renewal_stores(dataset_store, client)
    digest = minting.put(_RENEWING, tier=Tier.working).digest
    bucket = client.buckets[_BUCKETS[Tier.working]]
    adopted_at = datetime.now(UTC) - timedelta(days=1)
    for name, created in ((f"{digest}#r1", minted_at), (f"{digest}#r2", adopted_at)):
        bucket.objects[name] = _RENEWING
        bucket.time_created[name] = created

    renewed = _renewed(renewing, how, digest)

    assert (renewed.object_name, renewed.deduplicated) == (f"{digest}#r2", True)
    assert f"{digest}#r3" not in bucket.objects
    assert _location(dataset_store, digest) == (f"{digest}#r2", adopted_at, 2)


class _ConcurrentRenewer(LiveArtifactInventory):
    """Runs another writer's `put` once, at the hook `interleave` names: right after this
    writer's location read, or right before its own location move."""

    other_put = None
    interleave = "after_read"

    def get_location(self, digest: str, *, tier: Tier) -> ArtifactLocation | None:
        location = super().get_location(digest, tier=tier)
        if self.interleave == "after_read":
            self._run_other()
        return location

    def renew(self, **kwargs) -> None:
        if self.interleave == "before_renew":
            self._run_other()
        super().renew(**kwargs)

    def _run_other(self) -> None:
        if self.other_put is not None:
            put, self.other_put = self.other_put, None
            self.other_result = put()


@pytest.mark.parametrize(
    "uploader_moves_first",
    [pytest.param(True, id="uploader_moves_first"), pytest.param(False, id="adopter_moves_first")],
)
def test_concurrent_renewers_converge_on_the_uploaded_renewal_name(
    dataset_store, uploader_moves_first: bool
):
    """One writer uploads `#r1`; the other finds it taken and adopts it. Whichever moves the
    location first, both return `#r1` and the location stays there."""
    client = FakeGCSClient()
    minting, plain, _, _, renewing_at = _renewal_stores(dataset_store, client)
    _, hooked, hooked_inventory, _, _ = _renewal_stores(dataset_store, client, _ConcurrentRenewer)
    digest = minting.put(_RENEWING, tier=Tier.working).digest
    # The hooked writer adopts after the plain one finishes, or uploads and then lets the plain
    # one adopt before its own location move.
    uploader, adopter = (plain, hooked) if uploader_moves_first else (hooked, plain)
    hooked_inventory.interleave = "after_read" if uploader_moves_first else "before_renew"
    hooked_inventory.other_put = lambda: plain.put(_RENEWING, tier=Tier.working)

    hooked_result = hooked.put(_RENEWING, tier=Tier.working)
    results = {hooked: hooked_result, plain: hooked_inventory.other_result}

    assert (results[uploader].object_name, results[uploader].deduplicated) == (
        f"{digest}#r1",
        False,
    )
    assert (results[adopter].object_name, results[adopter].deduplicated) == (f"{digest}#r1", True)
    bucket = client.buckets[_BUCKETS[Tier.working]]
    first_stored_at = renewing_at if uploader_moves_first else bucket.time_created[f"{digest}#r1"]
    assert _location(dataset_store, digest) == (f"{digest}#r1", first_stored_at, 1)


@pytest.mark.parametrize(
    ("age", "renews"),
    [(WORKING_TIER_RETENTION - timedelta(days=5), True), (timedelta(days=10), False)],
    ids=["inside_the_margin", "outside_the_margin"],
)
@pytest.mark.parametrize("how", ["put", "renew"])
def test_a_renewing_view_renews_bytes_whose_retention_ends_within_its_margin(
    dataset_store, age: timedelta, renews: bool, how: str
):
    """`renewing(within=...)` uploads bytes whose location ends retention within the margin
    again under the next renewal name, a new object whose creation time is now, and moves the
    location there with a fresh `stored_at`; the store itself and bytes further from the end of
    retention deduplicate. `renew(within=...)` judges retention the same way."""
    client = FakeGCSClient()
    now = datetime.now(UTC)
    minted_at = now - age
    minting = LiveArtifactStore(
        buckets=_BUCKETS,
        inventory=LiveArtifactInventory(store=dataset_store, now=lambda: minted_at),
        client=client,
        now=lambda: minted_at,
    )
    store = LiveArtifactStore(
        buckets=_BUCKETS,
        inventory=LiveArtifactInventory(store=dataset_store, now=lambda: now),
        client=client,
        now=lambda: now,
    )
    digest = minting.put(_RENEWING, tier=Tier.working).digest
    bucket = client.buckets[_BUCKETS[Tier.working]]

    plain = store.put(_RENEWING, tier=Tier.working)
    renewed = _renewed(store, how, digest, within=timedelta(days=7))

    assert (plain.object_name, plain.deduplicated) == (digest, True)
    if renews:
        assert (renewed.object_name, renewed.deduplicated) == (f"{digest}#r1", False)
        assert _location(dataset_store, digest) == (f"{digest}#r1", now, 1)
        assert bucket.time_created[f"{digest}#r1"] >= now
    else:
        assert (renewed.object_name, renewed.deduplicated) == (digest, True)
        assert _location(dataset_store, digest) == (digest, minted_at, 0)


@pytest.mark.parametrize("rounds", [1, 3])
def test_a_renewal_copies_the_object_server_side_with_its_metadata_and_never_reads_it(
    dataset_store, rounds: int
):
    """`renew` rewrites the location's object under the next renewal name, looping on the
    rewrite token, with the source's content type, cache control and checksums, moves the
    location there with a fresh `stored_at`, and downloads nothing."""
    client = FakeGCSClient()
    minting, renewing, _, _, renewing_at = _renewal_stores(dataset_store, client)
    digest = minting.put(_RENEWING, tier=Tier.working).digest
    bucket = client.buckets[_BUCKETS[Tier.working]]
    bucket.rewrite_rounds = rounds

    renewed = renewing.renew(digest, size_bytes=len(_RENEWING))

    renewal = f"{digest}#r1"
    assert (renewed.object_name, renewed.deduplicated) == (renewal, False)
    assert bucket.objects[renewal] == _RENEWING
    assert bucket.downloads == []
    # The source lands under a staging name over `rounds` token rounds, then the staged copy
    # finds the bare digest taken and lands under the renewal name.
    targets = [(source, target) for source, target, _token in bucket.rewrites]
    (staging,) = {target for _source, target in targets[:rounds]}
    assert staging.startswith("staging/")
    assert (
        targets
        == [(digest, staging)] * rounds + [(staging, digest)] + [(staging, renewal)] * rounds
    )
    source, copy = bucket.get_blob(digest), bucket.get_blob(renewal)
    assert source is not None and copy is not None
    assert (copy.content_type, copy.cache_control, copy.md5_hash, copy.crc32c) == (
        source.content_type,
        source.cache_control,
        source.md5_hash,
        source.crc32c,
    )
    assert copy.content_type == "application/octet-stream"
    assert _location(dataset_store, digest) == (renewal, renewing_at, 1)


def test_a_renewal_copy_that_fails_its_checksums_is_never_adopted_by_a_later_renewal(
    dataset_store,
):
    """A copy whose checksums differ from its source's stays under its staging name, so the
    next renewal lands the source's bytes under the renewal name and never adopts the bad
    copy, and the store lists no staged object."""
    client = FakeGCSClient()
    minting, renewing, _, _, renewing_at = _renewal_stores(dataset_store, client)
    digest = minting.put(_RENEWING, tier=Tier.working).digest
    bucket = client.buckets[_BUCKETS[Tier.working]]
    bucket.corrupt_next_rewrite = True

    with pytest.raises(ArtifactCopyMismatchError):
        renewing.renew(digest, size_bytes=len(_RENEWING))
    renewed = renewing.renew(digest, size_bytes=len(_RENEWING))

    renewal = f"{digest}#r1"
    assert (renewed.object_name, renewed.deduplicated) == (renewal, False)
    assert bucket.objects[renewal] == _RENEWING
    assert _location(dataset_store, digest) == (renewal, renewing_at, 1)
    assert renewing.list(tier=Tier.working) == frozenset({digest, renewal})


@pytest.mark.parametrize(
    ("fault", "refusal"),
    [
        ("copy_checksums", ArtifactCopyMismatchError),
        ("source_size", ArtifactCopyMismatchError),
        ("source_gone", ArtifactNotFoundError),
    ],
)
def test_a_renewal_whose_copy_or_source_disagrees_refuses_with_the_location_unmoved(
    dataset_store, fault: str, refusal: type[Exception]
):
    """A copy whose checksums differ from its source's, a source unlike its recorded size and a
    source the lifecycle rule deleted each refuse, and the location stays where it was."""
    client = FakeGCSClient()
    minting, renewing, _, minted_at, _ = _renewal_stores(dataset_store, client)
    digest = minting.put(_RENEWING, tier=Tier.working).digest
    bucket = client.buckets[_BUCKETS[Tier.working]]
    size_bytes = len(_RENEWING)
    if fault == "copy_checksums":
        bucket.corrupt_next_rewrite = True
    elif fault == "source_size":
        size_bytes += 1
    else:
        del bucket.objects[digest]

    with pytest.raises(refusal):
        renewing.renew(digest, size_bytes=size_bytes)

    assert bucket.downloads == []
    assert _location(dataset_store, digest) == (digest, minted_at, 0)
