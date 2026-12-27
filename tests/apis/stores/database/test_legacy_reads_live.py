"""Legacy pin, manifest and head reads against the shared database."""

from __future__ import annotations

import functools
from datetime import UTC, datetime, timedelta
from typing import cast
from uuid import uuid4

import pytest

from dfo_apis.datasets.doors.computed.derived import DerivedManifest
from dfo_apis.datasets.doors.computed.derived_reads import (
    DerivedReads,
    manifest_body,
    read_derived_manifest,
)
from dfo_apis.datasets.doors.minting.heads import head_content_version
from dfo_apis.datasets.doors.stored.pin import pin_artifact
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings, PublicSiteSettings
from dfo_apis.datasets.serving.heads.kinds.spec_id import served_spec_id
from dfo_apis.datasets.versions.storage.head_store import (
    LiveHeadStore,
)
from dfo_apis.datasets.versions.storage.reference_store import (
    LiveArtifactReferenceWriter,
)
from dfo_apis.datasets.versions.storage.version_store import (
    LiveVersionRecordWriter,
)
from dfo_apis.datasets.wire.records.versions import (
    ArtifactRecord,
)
from dfo_apis.stores.artifacts.inventory import (
    LiveArtifactInventory,
)
from dfo_apis.stores.artifacts.store import (
    ArtifactStore,
    CopyBounds,
    StoredArtifact,
)
from dfo_apis.stores.dataset_records.snapshot import (
    EVERY_FACTS_ROW,
    ArtifactNotFound,
    LiveSnapshotReader,
)
from dfo_data_tools.indexes.code_index.model.shared import get_index
from tests.apis.datasets._app_factories import offline_allowances
from tests.apis.datasets._snapshot_doubles import FakeSpecReader
from tests.apis.stores.database.test_live import (
    _RELINK_RENDERING,
    _STORED_OCV,
    _linked_digests,
    _register_identity,
    _seed_linked_artifact,
    _stored_head,
    _stored_warning,
)
from tests.apis.stores.database.test_live import live_database as live_database
from tests.apis.stores.database.test_live import live_store as live_store
from tests.apis.stores.database.test_live import pytestmark as pytestmark
from tests.apis.stores.specs.conftest import minimal_identity, shape_for


def test_a_pin_refuses_when_a_rerender_replaces_its_link_during_the_copy(live_store):
    """The working copy is servable when the pin reads it and expired when a re-render links
    new bytes, which happens before the copy records the pinned location. The pin refuses,
    because snapshot reads cannot list a pin the version does not link."""
    pinned_at = datetime.now(UTC)
    suffix = uuid4().hex
    subject_id = f"spec:test-live-pin-relink-{suffix}"
    old = f"sha256:test-live-pin-relink-old-{suffix}"
    new = f"sha256:test-live-pin-relink-new-{suffix}"
    _seed_linked_artifact(
        live_store,
        subject_id=subject_id,
        digests=(old, new),
        location=("working", pinned_at - timedelta(days=29)),
    )
    inventory = LiveArtifactInventory(store=live_store)
    rerender = LiveVersionRecordWriter(store=live_store, now=lambda: pinned_at + timedelta(days=2))

    class _RerenderDuringCopy:
        copy_lands_within = CopyBounds().lands_within

        def copy(self, digest, *, from_tier, to_tier, source=None):
            rerender.record_artifact(
                subject_id=subject_id,
                content_version="cv1",
                artifact=ArtifactRecord(
                    artifact_digest=new, rendering=_RELINK_RENDERING, media_type="application/zip"
                ),
            )
            inventory.record(
                digest=digest,
                tier=to_tier,
                bucket="pinned-bucket",
                object_name=digest,
                size_bytes=7,
                uploaded=True,
            )
            return StoredArtifact(
                digest=digest,
                tier=to_tier,
                bucket="pinned-bucket",
                object_name=digest,
                size_bytes=7,
                deduplicated=False,
            )

    with pytest.raises(ArtifactNotFound):
        pin_artifact(
            id=subject_id,
            content_version="cv1",
            artifact_digest=old,
            principal="first-party",
            spec_reader=FakeSpecReader(spec_ids=[subject_id]),
            snapshot_reader=LiveSnapshotReader(store=live_store, facts_stamp=EVERY_FACTS_ROW),
            artifact_store=_RerenderDuringCopy(),
            reference_writer=LiveArtifactReferenceWriter(store=live_store),
            allowances=offline_allowances(),
            now=lambda: pinned_at,
        )

    assert _linked_digests(live_store, subject_id) == [new]
    with live_store.transaction() as tx:
        references = tx.fetch_all(
            "SELECT 1 FROM datasets.artifact_reference WHERE subject_id = %s", (subject_id,)
        )
    assert references == []


def test_derived_manifest_serves_the_replacement_warning(live_store):
    subject_id, recipes, _, other = _stored_warning(live_store)
    reads = DerivedReads(
        snapshot_reader=LiveSnapshotReader(store=live_store, facts_stamp=EVERY_FACTS_ROW),
        version_writer=LiveVersionRecordWriter(store=live_store),
        artifact_store=cast(ArtifactStore, None),
        recipe_reader=recipes,
        facts_stamp="stamp",
        now=lambda: datetime.now(UTC),
        frame1_max_bytes=DatasetsBuildSettings().frame1_decode_max_bytes,
    )
    manifest = DerivedManifest.model_validate(
        manifest_body(
            read_derived_manifest(
                spec_id=subject_id,
                content_version=_STORED_OCV,
                reads=reads,
                site=PublicSiteSettings(public_site_url="https://site.example"),
                serving_policy=other.overlapping_reporters,
            )
        )
    ).model_dump(mode="json")
    assert manifest["warnings"] == list(other.warnings)


def test_a_replaced_head_has_no_servable_version(live_store):
    replaced = _register_identity(live_store, minimal_identity(shape=shape_for("legacy_head")))
    _stored_head(live_store, replaced, "cv_replaced", imported_data="sha256:replaced-import")
    reads = LiveHeadStore(store=live_store).read_stored_heads(
        [replaced], served_id=functools.partial(served_spec_id, code_index=get_index())
    )
    replaced_head = reads[replaced].head
    assert replaced_head is not None
    assert (
        head_content_version(
            reads[replaced],
            now=replaced_head.confirmed_at,
            recheck_interval=timedelta(seconds=900),
            serve_stale_max_age=timedelta(days=14),
        )
        is None
    )
