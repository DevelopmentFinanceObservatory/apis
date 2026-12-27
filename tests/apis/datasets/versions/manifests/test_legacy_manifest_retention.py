"""Rollback coverage for the version 1 Dataset and Presentation doors."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timedelta

import pytest

from dfo_apis.datasets.admission.allowance import AllowanceKind, LiveAllowanceLedger
from dfo_apis.datasets.doors.stored.pin import pin_artifact
from dfo_apis.datasets.render.retention import version_retention
from dfo_apis.datasets.versions.manifests.manifest import version_document
from dfo_apis.datasets.versions.storage.head_store import LiveHeadStore
from dfo_apis.datasets.versions.storage.reference_store import PIN_REFERENCE_KIND
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.artifacts.store import StoredArtifact, Tier
from dfo_apis.stores.dataset_records.snapshot import (
    EVERY_FACTS_ROW,
    LiveSnapshotReader,
)
from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_apis.stores.specs.registry import LiveSpecRegistry
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from tests.apis.datasets._app_factories import make_client, offline_allowances
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._frame_doubles import (
    _BASE_URL,
    _body,
    _coverage_service,
    _graph,
    _sdmx_transport,
)
from tests.apis.datasets._inventory_doubles import _InventoryRecordingArtifactStore
from tests.apis.datasets._operation_fixture import _PARQUET_BUNDLE, _operation
from tests.apis.datasets._reference_doubles import FakeArtifactReferenceWriter
from tests.apis.datasets._snapshot_doubles import (
    _NOW,
    FakeSnapshotReader,
    FakeSpecReader,
    StoreBackedSnapshotReader,
    _store_and_locate,
    _version,
)
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.datasets.doors.stored.test_pin_door import _PRINCIPAL
from tests.apis.datasets.doors.test_meta_doors import (
    _SITE_SETTINGS,
    _FixedOperationStore,
    _stored_rendering,
)
from tests.apis.datasets.support.fixtures import FakeDatasetStore
from tests.apis.datasets.versions.manifests.test_manifest_retention import (
    _CUT_AND_SUMMED,
    _FRAME,
    _LEFT_OUT,
    _LONG_AGO,
    _PARQUET,
    _derived,
    _held_wire,
)


def test_the_mint_definition_and_snapshot_doors_report_the_frame_retention_and_store_none(
    version_store,
):
    """The mint rebuilds, the first GET hits the head, and a GET for another rendering rebuilds
    on the work executor. Each reports the canonical frame's 30 days, as does the snapshot.
    The stored body and the version document carry no retention."""
    artifact_store = _InventoryRecordingArtifactStore(
        inventory=LiveArtifactInventory(store=version_store)
    )
    reader = LiveSnapshotReader(store=version_store, facts_stamp=EVERY_FACTS_ROW)
    dataset_store = FakeDatasetStore()
    client = make_client(
        registry=LiveSpecRegistry(store=dataset_store),
        spec_reader=LiveSpecReader(store=dataset_store),
        graph=_graph(),
        sdmx=SdmxClient(base_url=_BASE_URL, transport=_sdmx_transport()),
        artifact_store=artifact_store,
        version_writer=LiveVersionRecordWriter(store=version_store),
        head_writer=LiveHeadStore(store=version_store),
        snapshot_reader=reader,
        reference_writer=FakeArtifactReferenceWriter(),
        coverage=_coverage_service(),
    )

    minted = client.post("/api/datasets", json=_body(format="csv", bundle=False))
    assert minted.status_code == 200, minted.text
    spec_id, content_version = (
        minted.json()["definition"]["spec_id"],
        minted.json()["content_version"],
    )
    head_hit = client.get(f"/api/datasets/{spec_id}?format=csv&bundle=false")
    rebuilt = client.get(f"/api/datasets/{spec_id}?format=parquet&bundle=false")
    snapshot = client.get(f"/api/datasets/{spec_id}/{content_version}")

    frame = next(
        location
        for location in reader.read_artifact_locations(spec_id, content_version)
        if location.rendering == _FRAME
    )
    assert head_hit.json()["trace"]["served_from"] == "head"
    for resp in (minted, head_hit, rebuilt, snapshot):
        assert resp.status_code == 200, resp.text
        assert resp.json()["content_version"] == content_version
        assert resp.json()["retention"] == _held_wire(frame.stored_at)
    with version_store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT immutable_body FROM datasets.version_record "
            "WHERE subject_id = %s AND content_version = %s",
            (spec_id, content_version),
        )
    assert row is not None
    assert "retention" not in str(row["immutable_body"])
    stored = reader.read_version(spec_id, content_version)
    assert stored is not None
    assert "retention" not in version_document(stored)


def test_a_done_operation_poll_reports_retention():
    """The version links no frame here, so its pinned rendering decides."""
    artifact_store = FakeArtifactStore()
    rendering = _stored_rendering(artifact_store, _PARQUET_BUNDLE, data=b"a,b\n1,2\n")
    client = make_client(
        registry=LiveSpecRegistry(store=FakeDatasetStore()),
        settings=_SITE_SETTINGS,
        spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
        snapshot_reader=FakeSnapshotReader(
            versions={("spec_a", "cv1"): _version()},
            locations={("spec_a", "cv1"): [rendering]},
        ),
        artifact_store=artifact_store,
        reference_writer=FakeArtifactReferenceWriter(),
        operation_store=_FixedOperationStore(
            {"op_1": _operation(state="done", subject_id="spec_a", content_version="cv1")}
        ),
    )

    resp = client.get("/api/datasets/operations/op_1")

    assert resp.status_code == 200, resp.text
    assert resp.json()["manifest"]["retention"] == {"pinned": True}


class _CopyRecordingArtifactStore(FakeArtifactStore):
    """Records each digest a copy promotes, in call order."""

    def __init__(self) -> None:
        super().__init__()
        self.copied: list[str] = []

    def copy(
        self,
        digest: str,
        *,
        from_tier: Tier,
        to_tier: Tier,
        source: tuple[str, str] | None = None,
    ) -> StoredArtifact:
        stored = super().copy(digest, from_tier=from_tier, to_tier=to_tier)
        self.copied.append(digest)
        return stored


def _derived_world(
    *,
    parquet_tier: Tier = Tier.working,
    own_tier: Tier = Tier.working,
    base_stored_at: datetime = _NOW,
    trace: dict | None = None,
    parquet_rendering: Mapping[str, object] | None = None,
):
    """`cv2` is a derived version of `cv1`, served by its own frame then its base frame unless
    `trace` and `parquet_rendering` say otherwise. Each links its own canonical frame, stored at
    different instants, the base one at `base_stored_at`, and `cv2` links a parquet rendering."""
    store = _CopyRecordingArtifactStore()
    base_frame = _store_and_locate(
        store, b"PAR1-base-frame", rendering=_FRAME, media_type=_PARQUET, stored_at=base_stored_at
    )
    own_frame = _store_and_locate(
        store,
        b"PAR1-own-frame",
        tier=own_tier,
        rendering=_FRAME,
        media_type=_PARQUET,
        stored_at=_NOW + timedelta(days=3),
    )
    parquet = _store_and_locate(
        store,
        b"PAR1-derived-rendering",
        tier=parquet_tier,
        rendering=parquet_rendering or {"format": "parquet", "bundle": False},
        media_type=_PARQUET,
    )
    reader = StoreBackedSnapshotReader(
        versions={("spec_a", "cv1"): _version(), ("spec_a", "cv2"): _derived(trace=trace)},
        locations={("spec_a", "cv1"): [base_frame], ("spec_a", "cv2"): [parquet, own_frame]},
        store=store,
    )
    return store, reader, base_frame, own_frame, parquet


def _pin(store, reader, writer, digest: str, *, allowances=None) -> datetime:
    return pin_artifact(
        id="spec_a",
        content_version="cv2",
        artifact_digest=digest,
        principal=_PRINCIPAL,
        spec_reader=FakeSpecReader(spec_ids=["spec_a"]),
        snapshot_reader=reader,
        artifact_store=store,
        reference_writer=writer,
        allowances=allowances if allowances is not None else offline_allowances(),
        now=lambda: _NOW,
    )


def _pin_key(frame, content_version: str) -> tuple[str, str, str, str, str]:
    return (_PRINCIPAL, frame.artifact_digest, "spec_a", content_version, PIN_REFERENCE_KIND)


@pytest.mark.parametrize(
    "base_stored_at",
    [
        pytest.param(_NOW, id="servable-base-frame"),
        pytest.param(_LONG_AGO, id="aged-base-frame-whose-bytes-are-gone"),
    ],
)
def test_pinning_a_derived_version_promotes_its_own_frame_and_stops(base_stored_at: datetime):
    """The own frame serves the version, so the base frame is neither copied nor referenced,
    and the version reports pinned whether or not the base bytes survive."""
    store, reader, base_frame, own_frame, parquet = _derived_world(base_stored_at=base_stored_at)
    if base_stored_at == _LONG_AGO:
        del store._objects[(base_frame.artifact_digest, Tier.working.value)]
    writer = FakeArtifactReferenceWriter()

    _pin(store, reader, writer, parquet.artifact_digest)

    assert store.copied == [parquet.artifact_digest, own_frame.artifact_digest]
    assert writer.records[_pin_key(own_frame, "cv2")] == _NOW
    assert _pin_key(base_frame, "cv1") not in writer.records
    after = version_retention(reader, subject_id="spec_a", content_version="cv2", now=_NOW)
    assert after.model_dump(mode="json", exclude_none=True) == {"pinned": True}


def test_a_pin_of_a_derived_version_whose_own_frame_is_pinned_copies_no_frame():
    """A pinned own frame already serves the version: the pin records a reference to it and
    leaves the base frame alone."""
    store, reader, base_frame, own_frame, parquet = _derived_world(own_tier=Tier.pinned)
    writer = FakeArtifactReferenceWriter()

    _pin(store, reader, writer, parquet.artifact_digest)

    assert store.copied == [parquet.artifact_digest]
    assert writer.records[_pin_key(own_frame, "cv2")] == _NOW
    assert _pin_key(base_frame, "cv1") not in writer.records


@pytest.mark.parametrize(
    ("trace", "parquet_rendering"),
    [
        pytest.param(None, None, id="own-frame-bytes-gone"),
        pytest.param(_LEFT_OUT, _CUT_AND_SUMMED, id="base-only-version"),
    ],
)
def test_a_pin_promotes_the_base_frame_when_the_own_frame_cannot_serve(trace, parquet_rendering):
    """An own frame whose bytes are gone is skipped, and a version its own frame cannot serve
    never promotes it. Either way the base frame is promoted and the version reports pinned."""
    store, reader, base_frame, own_frame, parquet = _derived_world(
        trace=trace, parquet_rendering=parquet_rendering
    )
    if trace is None:
        del store._objects[(own_frame.artifact_digest, Tier.working.value)]
    writer = FakeArtifactReferenceWriter()

    _pin(store, reader, writer, parquet.artifact_digest)

    assert store.copied == [parquet.artifact_digest, base_frame.artifact_digest]
    assert writer.records[_pin_key(base_frame, "cv1")] == _NOW
    assert _pin_key(own_frame, "cv2") not in writer.records
    after = version_retention(reader, subject_id="spec_a", content_version="cv2", now=_NOW)
    assert after.model_dump(mode="json", exclude_none=True) == {"pinned": True}


def test_a_pin_whose_serving_frames_bytes_are_gone_pins_the_named_file_alone():
    """Neither frame's bytes survive, so nothing is left to pin. The named parquet still pins
    and the version keeps the latest `held_until` of its frames."""
    store, reader, base_frame, own_frame, parquet = _derived_world(base_stored_at=_LONG_AGO)
    del store._objects[(own_frame.artifact_digest, Tier.working.value)]
    del store._objects[(base_frame.artifact_digest, Tier.working.value)]
    writer = FakeArtifactReferenceWriter()

    pinned_at = _pin(store, reader, writer, parquet.artifact_digest)

    assert pinned_at == _NOW
    assert store.copied == [parquet.artifact_digest]
    assert set(writer.records) == {_pin_key(parquet, "cv2")}
    after = version_retention(reader, subject_id="spec_a", content_version="cv2", now=_NOW)
    assert after.model_dump(mode="json") == _held_wire(own_frame.stored_at)


def test_the_frame_copy_spends_no_budget():
    """The named rendering is already pinned, so this call spends nothing, and the frame is
    copied though the day's budget is spent."""
    store, reader, _, own_frame, parquet = _derived_world(parquet_tier=Tier.pinned)
    spent = LiveAllowanceLedger(
        store=FakeVersionRecordDatasetStore(), limits={AllowanceKind.pin_budget: 0}
    )

    _pin(store, reader, FakeArtifactReferenceWriter(), parquet.artifact_digest, allowances=spent)

    assert store.copied == [own_frame.artifact_digest]
