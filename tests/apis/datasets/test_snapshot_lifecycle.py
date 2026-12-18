"""Tests snapshot-door startup, backpressure, and HTTP reads with a real `LiveSnapshotReader`
over the SQLite-backed version store.
"""

from __future__ import annotations

import contextvars
import copy
import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from dfo_apis.datasets.admission import class_executor
from dfo_apis.datasets.doors.stored.snapshot import build_snapshot_door
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.reads import persisted_responses
from dfo_apis.datasets.serving.reads import serve as serve_module
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from dfo_apis.datasets.wire.records.versions import ArtifactRecord, VersionRecord
from dfo_apis.maintenance.reconciliation import sweep_tier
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
    EVERY_FACTS_ROW,
    LiveSnapshotReader,
    working_tier_expired,
)
from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_apis.stores.specs.registry import LiveSpecRegistry
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from tests.apis.datasets._app_factories import make_client
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._deps_doubles import fake_deps_cell, settings_with
from tests.apis.datasets._executor_doubles import BrokenSubmitExecutor
from tests.apis.datasets._frame_doubles import (
    _BASE_URL,
    _body,
    _canonical_frame_row,
    _coverage_service,
    _graph,
    _sdmx_transport,
    _statistics_row,
    _version_artifact_rows,
)
from tests.apis.datasets._snapshot_doubles import (
    _NOW,
    BlockingFakeSpecReader,
    FakeSnapshotReader,
    FakeSpecReader,
    _store_and_locate,
    _version,
    make_client_for_door,
    version_body,
)
from tests.apis.datasets._version_facts import facts_from_body
from tests.apis.datasets.doors.stored.test_pin_door import FakeArtifactReferenceWriter
from tests.apis.datasets.support.fixtures import FakeDatasetStore

# --- Backpressure on the read executor ---


@pytest.mark.parametrize(
    "path",
    ["/api/datasets/spec_a/cv1", "/api/datasets/spec_a/cv1/definition"],
    ids=["snapshot", "definition"],
)
def test_backpressure_refuses_503_retryable_when_executor_is_already_at_capacity(
    path: str,
) -> None:
    store = FakeArtifactStore()
    location = _store_and_locate(store, b"backpressure-data")
    reader = FakeSnapshotReader(
        versions={("spec_a", "cv1"): _version()},
        locations={("spec_a", "cv1"): [location]},
    )
    blocking_spec_reader = BlockingFakeSpecReader(spec_ids=["spec_a"])
    door = build_snapshot_door(
        deps=fake_deps_cell(
            settings=settings_with(
                DatasetsBuildSettings.from_env(), update={"read_max_concurrency": 1}
            ),
            spec_reader=blocking_spec_reader,
            snapshot_reader=reader,
            artifact_store=store,
            now=lambda: _NOW,
        )
    )
    client = make_client_for_door(door)

    first_response: list = []
    # The client shares one portal loop and leaves the door lifespan inactive.
    with client:
        first_thread = threading.Thread(
            target=contextvars.copy_context().run,
            args=(lambda: first_response.append(client.get(path)),),
        )
        first_thread.start()
        # The first request holds the sole executor slot and backpressure permit.
        assert blocking_spec_reader.entered.wait(timeout=5.0), (
            "first request never reached the blocking spec reader"
        )

        resp = client.get(path)

        assert resp.status_code == 503
        assert resp.headers["retry-after"] == "1"
        body = resp.json()
        assert body["code"] == "service_unavailable"
        assert body["retryable"] is True

        blocking_spec_reader.release.set()
        first_thread.join(timeout=5.0)
        assert first_response and first_response[0].status_code == 200


def test_broken_thread_pool_surfaces_as_internal_error_not_backpressure(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(class_executor, "ContextCarryingExecutor", BrokenSubmitExecutor)
    store = FakeArtifactStore()
    location = _store_and_locate(store, b"broken-pool-data")
    reader = FakeSnapshotReader(
        versions={("spec_a", "cv1"): _version()},
        locations={("spec_a", "cv1"): [location]},
    )
    door = build_snapshot_door(
        deps=fake_deps_cell(
            settings=settings_with(
                DatasetsBuildSettings.from_env(), update={"read_max_concurrency": 1}
            ),
            spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
            snapshot_reader=reader,
            artifact_store=store,
            now=lambda: _NOW,
        )
    )
    client = make_client_for_door(door)

    with caplog.at_level(logging.ERROR):
        resp = client.get("/api/datasets/spec_a/cv1")

    assert resp.status_code == 500, resp.text
    body = resp.json()
    assert body["code"] == "internal_error"
    assert body["retryable"] is False
    assert "permanently broken" in caplog.text


# --- End-to-end: the real door, a real LiveSnapshotReader, real writer ---


# A version minted before `content_version` hashed the frame alone: a `cv1`-family token, a trace
# carrying the lineage that token hashed, and the `revision_unavailable` warning manifests carried.
_PRE_FRAME_HASH_TOKEN = "cv_ea9dc1d4c4be9cf2ad62a810aa2f4db7"
_PRE_FRAME_HASH_BODY = {
    **version_body(_PRE_FRAME_HASH_TOKEN),
    "trace": {
        "graph_revision": "unavailable:dfo-dcp-revision-endpoint-absent",
        "source_revisions": [],
        "facets": [],
        "mint_facets": [{"axis": "provenance", "ref": "OECD_DAC2A", "basis": "bound"}],
        "normalisations": [],
        "frame_grammar_version": "1.0.0",
    },
    "warnings": [{"code": "revision_unavailable", "severity": "info", "message": "m"}],
}


@pytest.mark.parametrize(
    ("content_version", "body"),
    [("cv1", version_body()), (_PRE_FRAME_HASH_TOKEN, _PRE_FRAME_HASH_BODY)],
    ids=["current", "minted-before-frame-hash"],
)
def test_snapshot_door_serves_a_manifest_written_by_the_real_writer(
    version_store, content_version, body
):
    """A version minted before tokens hashed the frame alone still resolves by its old token,
    with its stored trace and warnings."""
    artifact_store = FakeArtifactStore()
    stored = artifact_store.put(b"hello", tier=Tier.working)
    # Seed inventory tables because `FakeArtifactStore.put()` leaves them to the test.
    with version_store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.artifact_inventory (artifact_digest, size_bytes, created_at) "
            "VALUES (%s, %s, %s)",
            (stored.digest, stored.size_bytes, _NOW),
        )
        tx.execute(
            "INSERT INTO datasets.artifact_location "
            "(artifact_digest, tier, bucket, object_name, stored_at) "
            "VALUES (%s, %s, %s, %s, %s)",
            (stored.digest, "working", stored.bucket, stored.object_name, _NOW),
        )
    writer = LiveVersionRecordWriter(store=version_store, now=lambda: _NOW)
    writer.record_version(
        VersionRecord(
            subject_id="spec_a",
            subject_kind="spec",
            content_version=content_version,
            schema_version=1,
            facts=facts_from_body(body),
            artifacts=(
                ArtifactRecord(
                    artifact_digest=stored.digest,
                    rendering={"format": "csv"},
                    media_type="text/csv",
                ),
            ),
        )
    )

    door = build_snapshot_door(
        deps=fake_deps_cell(
            spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
            snapshot_reader=LiveSnapshotReader(store=version_store, facts_stamp=EVERY_FACTS_ROW),
            artifact_store=artifact_store,
            now=lambda: _NOW,
        )
    )
    client = make_client_for_door(door)

    resp = client.get(f"/api/datasets/spec_a/{content_version}")

    assert resp.status_code == 200, resp.text
    served = resp.json()
    assert served["content_version"] == content_version
    assert served["trace"] == body["trace"]
    assert served["warnings"] == body["warnings"]
    assert len(served["artifacts"]) == 1
    assert served["artifacts"][0]["artifact_digest"] == stored.digest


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


@pytest.mark.parametrize("fails", ["describe", "work_deadline"])
def test_a_describe_that_raises_leaves_the_stored_frame_and_statistics_inventoried(
    version_store, monkeypatch: pytest.MonkeyPatch, fails: str
):
    """The inventory rows a build's stores owe are written once its reservation ends and before
    the describe stage, whatever the work deadline says (`serve._record_inventory`), so a
    describe that raises, or a work deadline that passed once the build ended, leaves the
    canonical frame and statistics inventoried, linked under no version, and the reconciliation
    sweep reports neither object as orphaned."""
    dataset_store = FakeDatasetStore()
    artifact_store = _InventoryRecordingArtifactStore(
        inventory=LiveArtifactInventory(store=version_store)
    )
    client = make_client(
        registry=LiveSpecRegistry(store=dataset_store),
        spec_reader=LiveSpecReader(store=dataset_store),
        graph=_graph(),
        sdmx=SdmxClient(base_url=_BASE_URL, transport=_sdmx_transport()),
        artifact_store=artifact_store,
        version_writer=LiveVersionRecordWriter(store=version_store),
        snapshot_reader=LiveSnapshotReader(store=version_store, facts_stamp=EVERY_FACTS_ROW),
        reference_writer=FakeArtifactReferenceWriter(),
        coverage=_coverage_service(),
    )

    if fails == "describe":

        def raising_describe(*args, **kwargs):
            raise RuntimeError("the describe stage failed")

        monkeypatch.setattr(serve_module, "describe_version", raising_describe)
    else:
        built: list[bool] = []
        build = serve_module.build_version

        def timed_build(*args, **kwargs):
            result = build(*args, **kwargs)
            built.append(True)
            return result

        def passed_once_built(deps, step: str) -> None:
            # The run's work deadline passes as its build ends.
            if built:
                raise persisted_responses.WorkDeadlinePassed(
                    f"the work deadline passed before {step}"
                )

        monkeypatch.setattr(serve_module, "build_version", timed_build)
        monkeypatch.setattr(serve_module, "check_work_deadline", passed_once_built)

    resp = client.post("/api/datasets", json=_body(format="csv", bundle=False))

    assert resp.status_code == 500, resp.text
    stored = {digest for digest, tier in artifact_store._objects if tier == Tier.working.value}
    assert len(stored) == 2
    with version_store.transaction() as tx:
        located = tx.fetch_all(
            "SELECT artifact_digest FROM datasets.artifact_location WHERE tier = %s",
            (Tier.working.value,),
        )
        linked = tx.fetch_all("SELECT artifact_digest FROM datasets.version_artifact")
        versions = tx.fetch_all("SELECT content_version FROM datasets.version_record")
    assert {row["artifact_digest"] for row in located} == stored
    assert (linked, versions) == ([], [])
    report = sweep_tier(
        store=version_store, artifact_store=artifact_store, tier=Tier.working, now=utc_now()
    )
    assert (report.orphaned_objects, report.missing_objects) == (frozenset(), frozenset())


def test_a_mint_through_the_real_mint_door_serves_a_snapshot_listing_the_canonical_frame(
    version_store,
):
    """A mint and snapshot GET share real version storage. The mint records a canonical frame
    row, which the snapshot lists under `{"format": "frame"}` and its stable download link.
    """
    dataset_store = FakeDatasetStore()
    artifact_store = _InventoryRecordingArtifactStore(
        inventory=LiveArtifactInventory(store=version_store)
    )
    client = make_client(
        registry=LiveSpecRegistry(store=dataset_store),
        spec_reader=LiveSpecReader(store=dataset_store),
        graph=_graph(),
        sdmx=SdmxClient(base_url=_BASE_URL, transport=_sdmx_transport()),
        artifact_store=artifact_store,
        version_writer=LiveVersionRecordWriter(store=version_store),
        snapshot_reader=LiveSnapshotReader(store=version_store, facts_stamp=EVERY_FACTS_ROW),
        reference_writer=FakeArtifactReferenceWriter(),
        coverage=_coverage_service(),
    )

    mint_resp = client.post("/api/datasets", json=_body(format="csv", bundle=False))
    assert mint_resp.status_code == 200, mint_resp.text
    manifest = mint_resp.json()
    spec_id = manifest["definition"]["spec_id"]
    content_version = manifest["content_version"]

    rows = _version_artifact_rows(
        version_store, subject_id=spec_id, content_version=content_version
    )
    assert len(rows) == 3
    frame_row = _canonical_frame_row(rows)
    _statistics_row(rows)

    snapshot_resp = client.get(f"/api/datasets/{spec_id}/{content_version}")

    assert snapshot_resp.status_code == 200, snapshot_resp.text
    snapshot_body = snapshot_resp.json()
    # A plain snapshot GET (no narrowing) lists every currently servable
    # listable rendering: the requested csv, then the canonical frame and the
    # statistics artifact.
    assert [a["rendering"].get("format") for a in snapshot_body["artifacts"]] == [
        "csv",
        "frame",
        None,
    ]
    frame = snapshot_body["artifacts"][1]
    assert frame["artifact_digest"] == frame_row["artifact_digest"]
    assert frame["media_type"] == "application/vnd.apache.parquet"
    assert frame["url"] == (
        f"/api/datasets/{spec_id}/{content_version}/files/{frame_row['artifact_digest']}"
    )
