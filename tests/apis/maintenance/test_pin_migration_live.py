"""`datasets-maintenance admin migrate-pins` (`dfo_apis.maintenance.pin_migration`): a v1 pin
becomes a kept v2 version, staged in the working bucket, stored with its pinned map row and
copied to the pinned bucket by a keep with a hold per holder, over a migrated
Postgres clone. The v1 pin is made from a v2 build's rows, so the frame and the record are
what a mint stores; buckets are directories."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from dfo_frame_grammar import mint_content_version
from google.api_core.exceptions import ServiceUnavailable

from dfo_apis.datasets.render.renditions import CANONICAL_FRAME_RENDERING
from dfo_apis.datasets.serving.builds import expiry, frame_record, keeping
from dfo_apis.datasets.serving.builds.keeping import KeepingDeps
from dfo_apis.datasets.serving.builds.takedown import take_down
from dfo_apis.datasets.serving.operations.jobs import LiveJobStore
from dfo_apis.datasets.serving.operations.task_client import FakeTaskClient
from dfo_apis.datasets.versions.storage.reference_store import LiveArtifactReferenceWriter
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from dfo_apis.datasets.wire.records.versions import ArtifactRecord, VersionRecord
from dfo_apis.maintenance import pin_migration, upkeep
from dfo_apis.maintenance.cited_gate import GateClass, cited_frames_gate
from dfo_apis.maintenance.conversation_export import ConversationExport
from dfo_apis.maintenance.pin_migration import Outcome, PinMigration, migrate_pins
from dfo_apis.maintenance.reconciliation import sweep_tier
from dfo_apis.maintenance.references import (
    FrameReferenceDisposition,
    ObjectCheck,
    stored_disposition,
)
from dfo_apis.presentation.frames.frame_store import LiveFrameStore
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import pinned_map
from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database.errors import DatasetStoreConnectionError
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.database.version_id import base_version_id
from dfo_apis.stores.dataset_records.snapshot import NO_FACTS, LiveSnapshotReader
from dfo_apis.stores.dataset_records.version_facts import manifest_facts_from_document
from dfo_data_tools.assembler.core.ports import FrameRef, FrameUnavailable
from dfo_data_tools.materialise.output.formats import CANONICAL_FRAME_MEDIA_TYPE
from dfo_data_tools.materialise.vocabulary.continued_series import ContinuedSeries
from tests.apis.datasets.serving.builds._support import (
    DirectoryCopies,
    DirectoryObjects,
    register_definition,
)
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    live_database,  # noqa: F401 (fixture)
)
from tests.apis.v2.support import schema_errors, stored_facts_errors
from tests.apis.v2.test_versions_live import _built, _Rig, _rig, _sql

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

_RUNTIME = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")
_OLD = "spec_" + "1" * 32
_COMPONENT = "cmp_a"
_PRINCIPAL = "secret-sha256:" + "a" * 16


@pytest.fixture
def store() -> Iterator[LiveDatasetStore]:
    pool = ConnectionPool(connect=connect_live_as(_RUNTIME) if _RUNTIME else connect_live, size=6)
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


def _record_v1(
    store: LiveDatasetStore,
    rig: _Rig,
    version: v2.Version,
    *,
    subject_id: str,
    content_version: str,
    pinned: bool = True,
    trace: Mapping[str, object] | None = None,
) -> str:
    """Record, as v1 does, a version `subject_id@content_version` whose frame is the canonical
    Parquet of the v2 `version`, located in the pinned tier, and return the frame's digest. The
    object is written to the pinned bucket when `pinned`. The record states `trace` in place of
    the build's when given."""
    assert version.manifest is not None
    data = (rig.files.objects.root / version.files["parquet"].object_name).read_bytes()
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    if pinned:
        rig.files.pinned.root.mkdir(parents=True, exist_ok=True)
        (rig.files.pinned.root / digest).write_bytes(data)
    _sql(
        "INSERT INTO datasets.artifact_inventory (artifact_digest, size_bytes) VALUES (%s, %s) "
        "ON CONFLICT DO NOTHING",
        digest,
        len(data),
    )
    _sql(
        "INSERT INTO datasets.artifact_location (artifact_digest, tier, bucket, object_name) "
        "VALUES (%s, 'pinned', 'pinned', %s) ON CONFLICT DO NOTHING",
        digest,
        digest,
    )
    facts = manifest_facts_from_document(
        version.manifest, subject_id=subject_id, content_version=content_version
    )
    LiveVersionRecordWriter(store=store).record_version(
        VersionRecord(
            subject_id=subject_id,
            subject_kind="spec",
            content_version=content_version,
            schema_version=1,
            facts=facts if trace is None else replace(facts, trace=trace),
            artifacts=(
                ArtifactRecord(
                    artifact_digest=digest,
                    rendering=CANONICAL_FRAME_RENDERING,
                    media_type=CANONICAL_FRAME_MEDIA_TYPE,
                ),
            ),
        )
    )
    return digest


def _named_with_lineage(rows_sha256: str, trace: object) -> tuple[str, dict[str, object]]:
    """The `cv_` rule `cv1` gives the rows with the hash `rows_sha256`, and `trace` with the
    lineage it hashes."""
    assert isinstance(trace, dict) and "conversion" not in trace
    lineage = {
        "graph_revision": "graph-rev-2024-01",
        "source_revisions": [{"source": "OECD_DAC_CRS", "revision": "rev-7"}],
    }
    facets = [{"axis": "provenance", "ref": "OECD_DAC2A", "basis": "bound"}]
    hashed = {
        "identity_version": "cv1",
        "frame_sha256": rows_sha256,
        "facets": facets,
        **lineage,
    }
    canonical = json.dumps(hashed, sort_keys=True, separators=(",", ":")).encode()
    name = f"cv_{hashlib.sha256(canonical).hexdigest()[:32]}"
    return name, {**trace, **lineage, "mint_facets": facets}


def _pin(
    store: LiveDatasetStore,
    rig: _Rig,
    *,
    target: str,
    principals: Sequence[tuple[str, str]] = (
        ("presentation_draft", f"presentation:{_COMPONENT}"),
        ("pin", _PRINCIPAL),
    ),
    pinned: bool = True,
    subject: str = _OLD,
    rule: str = "cv2",
) -> tuple[str, str]:
    """Pin, as v1 does, a version of `subject` holding the rows of the rig's first build, with
    `subject` mapped to `target`, named under `rule`. Return the old `cv_` and the `cv_` a v2 build of those rows
    under `target` mints."""
    response = rig.post()
    assert response.status_code in (200, 201), response.text
    with store.transaction() as tx:
        version = v2.get_version(tx, response.json()["id"])
    assert version is not None
    rows_sha256 = str(version.facts["rows_sha256"])
    old, trace = mint_content_version(frame_sha256=rows_sha256), None
    if rule == "cv1":
        assert version.manifest is not None
        old, trace = _named_with_lineage(rows_sha256, version.manifest["trace"])
    digest = _record_v1(
        store, rig, version, subject_id=subject, content_version=old, pinned=pinned, trace=trace
    )
    for kind, principal in principals:
        _sql(
            "INSERT INTO datasets.artifact_reference (principal, artifact_digest, subject_id, "
            "content_version, reference_kind, created_at) VALUES (%s, %s, %s, %s, %s, now())",
            principal,
            digest,
            subject,
            old,
            kind,
        )
    with store.transaction() as tx:
        assert v2.insert_id_mapping(
            tx, v2.IdMapping(old_id=subject, new_id=target, kind="spec_v1", support="single")
        )
    return old, base_version_id(dataset_id=target, rows_sha256=rows_sha256)


def _migrate(
    store: LiveDatasetStore,
    rig: _Rig,
    *,
    gone: Collection[str] = (),
    dry_run: bool = False,
    accept_blocked: Mapping[tuple[str, str], str] | None = None,
) -> PinMigration:
    return migrate_pins(
        store,
        snapshots=LiveSnapshotReader(store=store, facts_stamp=NO_FACTS),
        pinned=rig.files.pinned,
        working=rig.files.objects,
        working_writes=rig.files.objects,
        copies=DirectoryCopies(rig.files.objects, rig.files.pinned.root),
        missing_components=lambda ids: [i for i in ids if i in gone],
        dry_run=dry_run,
        accept_blocked=accept_blocked,
    )


def _counts(migration: PinMigration) -> dict[str, int]:
    return {outcome.value: n for outcome, n in migration.outcomes.items() if n}


def _state() -> list[list[tuple]]:
    """Every row the migration writes."""
    return [
        _sql("SELECT dataset_id, latest_version FROM datasets.v2_dataset ORDER BY 1"),
        _sql("SELECT id, kept_at, expires_at, files FROM datasets.v2_version ORDER BY 1"),
        _sql(
            "SELECT version_id, holder_kind, holder_id, released_at FROM datasets.hold "
            "ORDER BY 1, 2, 3"
        ),
        _sql("SELECT old_id, new_id, kind, support FROM datasets.id_map ORDER BY 1"),
        _sql(
            "SELECT old_dataset, old_version, dataset_id, new_version, support "
            "FROM datasets.pinned_version_map ORDER BY 1, 2"
        ),
        _sql("SELECT kind, fingerprint FROM datasets.operation ORDER BY 1, 2"),
    ]


def staged_name(store: LiveDatasetStore, rig: _Rig, old: str, kept: str) -> str:
    """The name a migration of the pinned `old` stages and keeps the CSV under as `kept`,
    from the rows of the rig's first build. Call it while that build is unexpired."""
    response = rig.post()
    assert response.status_code in (200, 201), response.text
    with store.transaction() as tx:
        built = v2.get_version(tx, response.json()["id"])
    assert built is not None
    data = (rig.files.objects.root / built.files["parquet"].object_name).read_bytes()
    stored = LiveSnapshotReader(store=store, facts_stamp=NO_FACTS).read_version(_OLD, old)
    assert stored is not None
    frame, _ = pin_migration.proven_rows(data, stored=stored, source="the rig's build")
    encoded = pin_migration.kept_files(frame)
    return pin_migration.recorded_kept_files(kept, encoded)["csv"].object_name


def kept_name(store: LiveDatasetStore, kept: str) -> str:
    """The object name of the CSV the row of `kept` records."""
    with store.transaction() as tx:
        version = v2.get_version(tx, kept)
    assert version is not None
    return version.files["csv"].object_name


def _other_dataset(rig: _Rig) -> str:
    return register_definition(rig.deps, window={"kind": "latest"})


@pytest.mark.parametrize("rule", ["cv1", "cv2"])
def test_a_pin_becomes_a_kept_version_with_its_holds_and_a_map_row(store, tmp_path: Path, rule):
    rig = _rig(store, tmp_path)
    target = _other_dataset(rig)
    old, kept = _pin(store, rig, target=target, rule=rule)

    migration = _migrate(store, rig)

    assert _counts(migration) == {"migrated": 1}
    assert migration.holds_placed == 2
    with store.transaction() as tx:
        version = v2.get_version(tx, kept)
        holds = v2.live_holds(tx, kept)
        mapping = pinned_map.get_pinned_mapping(tx, _OLD, old)
    assert version is not None
    assert version.dataset_id == target
    assert version.kept_at is not None and version.expires_at is None
    assert version.release is None
    assert {f: r.object_name for f, r in version.files.items()} == {
        "parquet": f"{kept}/kept/{version.files['parquet'].sha256[:16]}/canonical.parquet",
        "csv": f"{kept}/kept/{version.files['csv'].sha256[:16]}/data.csv",
    }
    for recorded in version.files.values():
        data = (rig.files.pinned.root / recorded.object_name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == recorded.sha256
    assert (
        _sql(
            "SELECT kind, state FROM datasets.operation WHERE fingerprint LIKE %s ORDER BY 1",
            kept + ":%",
        )
        == []
    )
    # The v1 pinned object and its location row stay with v1.
    digest = _sql(
        "SELECT artifact_digest FROM datasets.artifact_reference WHERE content_version = %s",
        old,
    )[0][0]
    assert (rig.files.pinned.root / digest).is_file()
    assert {(h.holder_kind, h.holder_id) for h in holds} == {
        ("component", _COMPONENT),
        ("pin", _PRINCIPAL),
    }
    assert mapping == pinned_map.PinnedMapping(_OLD, old, target, kept, "rows_equal")


def test_the_old_id_answers_308_on_route_10_to_the_kept_version(store, tmp_path: Path):
    rig = _rig(store, tmp_path)
    target = _other_dataset(rig)
    old, kept = _pin(store, rig, target=target)
    _migrate(store, rig)

    response = rig.client.get(f"/v2/datasets/{_OLD}/versions/{old}")

    assert response.status_code == 308, response.text
    location = f"/v2/datasets/{target}/versions/{kept}"
    assert response.headers["location"] == location
    served = rig.client.get(location)
    assert served.status_code == 200, served.text
    facts = served.json()
    assert not schema_errors("VersionFacts", facts), schema_errors("VersionFacts", facts)
    # The facts `pin_migration.pinned_facts` stores are in the stored form.
    [(stored,)] = _sql("SELECT facts FROM datasets.v2_version WHERE id = %s", kept)
    assert not stored_facts_errors(stored), stored_facts_errors(stored)
    # Its prices are worked out from the v1 record, and no reader works them out again.
    assert stored["build"]["amounts"] == {
        "prices": [None],
        "series": [{"name": "dcid:MalariaGrantDisbursements", "sources": ["OECD_DAC2A"]}],
        "amounts": [None],
        "in_dollars": [None],
        "in_constant_dollars": [None],
        "places": [None],
    }
    assert "release" not in facts
    # No codebook, so no bundle until `admin write-names` writes one.
    assert set(facts["files"]) == {"parquet", "frame", "csv", "xlsx"}
    assert facts["files"]["parquet"]["state"] == "pending"
    assert facts["series_total"] == len(facts["series"]) > 0


def test_a_pin_of_rows_a_build_published_keeps_the_built_version(store, tmp_path: Path):
    rig = _rig(store, tmp_path)
    old, kept = _pin(store, rig, target=rig.dataset)
    with store.transaction() as tx:
        built = v2.get_version(tx, kept)
    assert built is not None and built.kept_at is None

    assert _counts(_migrate(store, rig)) == {"migrated": 1}

    with store.transaction() as tx:
        version = v2.get_version(tx, kept)
        mapping = pinned_map.get_pinned_mapping(tx, _OLD, old)
        holds = v2.live_holds(tx, kept)
    assert version is not None and version.kept_at is not None
    assert version.files == built.files
    assert (rig.files.pinned.root / built.files["csv"].object_name).is_file()
    assert mapping is not None and mapping.new_version == kept
    # Every holder of the migrated pin holds the kept version.
    assert {(h.holder_kind, h.holder_id) for h in holds} == {
        ("component", _COMPONENT),
        ("pin", _PRINCIPAL),
    }


def test_a_rerun_and_a_dry_run_write_nothing(store, tmp_path: Path):
    rig = _rig(store, tmp_path)
    _pin(store, rig, target=_other_dataset(rig))
    before = _state()

    assert _counts(_migrate(store, rig, dry_run=True)) == {"migrated": 1}
    assert _state() == before

    _migrate(store, rig)
    migrated = _state()
    assert migrated != before

    rerun = _migrate(store, rig)
    assert _counts(rerun) == {"already_migrated": 1}
    assert rerun.holds_placed == 0
    assert _counts(_migrate(store, rig, dry_run=True)) == {"already_migrated": 1}
    assert _state() == migrated


@pytest.mark.parametrize(
    ("pinned", "gone", "outcome"),
    [(False, (), Outcome.OBJECTS_MISSING), (True, (_COMPONENT,), Outcome.HOLDER_GONE)],
    ids=["object-missing", "holder-gone"],
)
def test_a_pin_it_cannot_keep_is_counted_and_skipped_with_nothing_written(
    store, tmp_path: Path, pinned, gone, outcome
):
    rig = _rig(store, tmp_path)
    old, _ = _pin(
        store,
        rig,
        target=_other_dataset(rig),
        principals=(("presentation_draft", f"presentation:{_COMPONENT}"),),
        pinned=pinned,
    )
    before = _state()

    migration = _migrate(store, rig, gone=gone)

    assert _counts(migration) == {outcome.value: 1}
    assert [(s.content_version, s.outcome) for s in migration.skipped] == [(old, outcome)]
    assert _state() == before


def _with_copies(rig: _Rig) -> None:
    """Give the rig's builds and file jobs the copies to the pinned bucket a worker has."""
    services = replace(
        rig.runtime.build_services, copies=DirectoryCopies(rig.files.objects, rig.files.pinned.root)
    )
    object.__setattr__(rig.runtime, "build_services", services)


def test_a_migrated_version_serves_its_frame_and_csv_and_no_named_file(store, tmp_path: Path):
    rig = _rig(store, tmp_path)
    _with_copies(rig)
    target = _other_dataset(rig)
    _, kept = _pin(store, rig, target=target)
    _migrate(store, rig)
    path = f"/v2/datasets/{target}/versions/{kept}/data"
    for query in ("", "?format=csv", "?format=frame"):
        assert rig.client.get(path + query).status_code == 302
    # The migration reads no graph, so no file with the names is written yet.
    for query in ("?format=parquet", "?format=json", "?format=xlsx"):
        waiting = rig.client.get(path + query)
        assert (waiting.status_code, waiting.json()["cause"]) == (503, "file_pending"), query

    # The row records no codebook, so it makes no bundle.
    refused = rig.client.get(path + "?format=bundle")
    assert (refused.status_code, refused.json()["code"]) == (404, "not_found")
    with store.transaction() as tx:
        version = v2.get_version(tx, kept)
    assert version is not None and set(version.files) == {"parquet", "csv"}
    for recorded in version.files.values():
        assert recorded.object_name.startswith(f"{kept}/")
        assert (rig.files.pinned.root / recorded.object_name).is_file()


def _migrated_before_any_build(store: LiveDatasetStore, rig: _Rig) -> v2.Version:
    """Migrate a pin of the rows of the rig's dataset's first build, with that build's row
    gone, so the migrated row stands alone in the dataset, as before any build of it."""
    _, kept = _pin(store, rig, target=rig.dataset)
    _sql("UPDATE datasets.operation SET result_version = NULL WHERE result_version = %s", kept)
    _sql("UPDATE datasets.v2_dataset SET latest_version = NULL WHERE dataset_id = %s", rig.dataset)
    _sql("DELETE FROM datasets.version_source WHERE version_id = %s", kept)
    _sql("DELETE FROM datasets.operation WHERE fingerprint LIKE %s", kept + ":%")
    _sql("DELETE FROM datasets.v2_version WHERE id = %s", kept)
    _migrate(store, rig)
    with store.transaction() as tx:
        migrated = v2.get_version(tx, kept)
    assert migrated is not None and migrated.release is None
    return migrated


def test_a_build_of_the_same_rows_completes_the_migrated_version_and_leaves_its_files(
    store, tmp_path: Path
):
    rig = _rig(store, tmp_path)
    _with_copies(rig)
    migrated = _migrated_before_any_build(store, rig)
    kept = migrated.version_id

    built = _built(rig)

    assert built["id"] == kept
    assert built["release"]
    with store.transaction() as tx:
        version = v2.get_version(tx, kept)
        holds = v2.live_holds(tx, kept)
        sources = v2.version_sources(tx, kept)
        dataset = v2.get_dataset(tx, rig.dataset)
    assert version is not None
    assert version.release == built["release"]
    assert version.kept_at == migrated.kept_at and version.expires_at is None
    # The row has the build's facts beside the files the migration wrote, which its facts still
    # state, and no file job.
    assert version.files == migrated.files
    assert version.facts["files"] == migrated.facts["files"]
    assert version.facts["series"] != migrated.facts["series"]
    assert _sql("SELECT kind FROM datasets.operation WHERE fingerprint LIKE %s", kept + ":%") == []
    pinned = [path for path in (rig.files.pinned.root / kept).rglob("*") if path.is_file()]
    assert {str(path.relative_to(rig.files.pinned.root)) for path in pinned} == {
        recorded.object_name for recorded in migrated.files.values()
    }
    assert {(h.holder_kind, h.holder_id) for h in holds} == {
        ("component", _COMPONENT),
        ("pin", _PRINCIPAL),
    }
    assert sources
    assert dataset is not None and dataset.latest_version == kept
    served = rig.client.get(f"/v2/datasets/{rig.dataset}/versions/{kept}")
    assert served.status_code == 200, served.text
    assert served.json()["release"] == built["release"]


@pytest.mark.parametrize("released", [False, True], ids=["migrated", "completed"])
@pytest.mark.parametrize("latest", [False, True], ids=["rebuild", "latest"])
def test_a_build_replaces_the_files_of_a_migrated_version_that_lost_one(
    store, tmp_path: Path, latest, released
):
    """A build of either kind replaces them, whether or not a build completed the row before."""
    rig = _rig(store, tmp_path)
    _with_copies(rig)
    migrated = _migrated_before_any_build(store, rig)
    if released:
        assert rig.post().json()["id"] == migrated.version_id
        _sql("UPDATE datasets.v2_dataset SET stale_at = now()")
    (rig.files.pinned.root / migrated.files["parquet"].object_name).unlink()

    rebuilt = rig.post(body=json.dumps({} if latest else {"rebuild": migrated.version_id}))

    assert rebuilt.status_code in (200, 201), rebuilt.text
    assert rebuilt.json()["id"] == migrated.version_id
    with store.transaction() as tx:
        version = v2.get_version(tx, migrated.version_id)
    assert version is not None and version.release
    assert set(version.files) == {"parquet", "data", "csv", "codes"}
    for recorded in version.files.values():
        assert (rig.files.pinned.root / recorded.object_name).is_file()


def test_the_expiry_passes_leave_a_migrated_version_while_v1_references_its_frame(
    store, tmp_path: Path
):
    rig = _rig(store, tmp_path)
    _, kept = _pin(store, rig, target=_other_dataset(rig))
    _migrate(store, rig)
    _sql("UPDATE datasets.hold SET released_at = now() WHERE version_id = %s", kept)
    _sql("UPDATE datasets.v2_version SET expires_at = now() - interval '1 day' WHERE id = %s", kept)

    assert expiry.mark_expired(store) == 0
    _sql("UPDATE datasets.artifact_reference SET removed_at = now()")
    # The pin of a frame a live share slot shows has no end, and keeps no v2 version.
    _sql(
        "INSERT INTO datasets.artifact_reference (principal, artifact_digest, subject_id, "
        "content_version, reference_kind, created_at) SELECT DISTINCT 'maintenance:cited-frames', "
        "artifact_digest, subject_id, content_version, 'live_share', now() "
        "FROM datasets.artifact_reference"
    )
    assert expiry.mark_expired(store) == 1

    # A v1 reference placed between the passes keeps the version too.
    _sql("UPDATE datasets.artifact_reference SET removed_at = NULL")
    _sql(
        "UPDATE datasets.v2_version SET delete_marked_at = now() - interval '2 days' WHERE id = %s",
        kept,
    )
    deleted = expiry.delete_marked(store, rig.files.pinned)
    assert (deleted.versions, deleted.objects) == ([], [])
    with store.transaction() as tx:
        version = v2.get_version(tx, kept)
    assert version is not None and version.kept_at is not None


class _Listing:
    """An artefact store whose bucket listing holds `names`, for the reconciliation sweep."""

    def __init__(self, names: Collection[str]) -> None:
        self._names = frozenset(names)

    def list(self, *, tier: Tier) -> frozenset[str]:
        return self._names


def test_the_v1_pinned_object_is_unreferenced_once_its_v1_references_go(store, tmp_path: Path):
    rig = _rig(store, tmp_path)
    old, kept = _pin(store, rig, target=_other_dataset(rig))
    _migrate(store, rig)
    digest = _sql(
        "SELECT DISTINCT artifact_digest FROM datasets.artifact_reference "
        "WHERE content_version = %s",
        old,
    )[0][0]
    _sql("DELETE FROM datasets.artifact_reference")

    def unreferenced() -> frozenset[str]:
        return sweep_tier(
            store=store,
            artifact_store=_Listing({digest}),  # ty: ignore[invalid-argument-type]
            tier=Tier.pinned,
            now=datetime.now(UTC),
        ).unreferenced_pinned_digests

    # The kept version names its own objects under `{cv}/`, so the v1 object is v1's alone.
    assert unreferenced() == {digest}
    with store.transaction() as tx:
        version = v2.get_version(tx, kept)
    assert version is not None
    assert all(r.object_name.startswith(f"{kept}/") for r in version.files.values())


def test_a_takedown_of_a_migrated_version_revokes_its_old_pair(store, tmp_path: Path):
    rig = _rig(store, tmp_path)
    old, kept = _pin(store, rig, target=_other_dataset(rig))
    _migrate(store, rig)
    buckets = {Tier.working: rig.files.objects, Tier.pinned: rig.files.pinned}

    with store.transaction() as tx:
        version = v2.get_version(tx, kept)
    assert version is not None
    digest = _sql(
        "SELECT DISTINCT artifact_digest FROM datasets.artifact_reference "
        "WHERE content_version = %s",
        old,
    )[0][0]

    outcome = take_down(store, buckets, version_id=kept, reason="licence", withdrawn_by="test")

    assert outcome.withdrawn == [kept]
    assert outcome.revoked == [pinned_map.PinnedPair(_OLD, old, kept)]
    # The files were staged in the working bucket and copied to the pinned one.
    assert sorted(outcome.tombstoned) == sorted(
        f"{tier}:{r.object_name}" for r in version.files.values() for tier in ("pinned", "working")
    )
    assert rig.files.pinned.live_names(f"{kept}/") == []
    assert (rig.files.pinned.root / digest).is_file()
    assert _sql(
        "SELECT count(*) FROM datasets.artifact_location WHERE object_name = %s", digest
    ) == [(1,)]
    assert _sql("SELECT subject_id, content_version, reason FROM datasets.version_revocation") == [
        (_OLD, old, "licence")
    ]
    rerun = take_down(store, buckets, version_id=kept, reason="licence", withdrawn_by="test")
    assert (rerun.already, rerun.revoked) == ([kept], [])


@pytest.mark.parametrize("existing", ["same", "other_support", "other_version"])
def test_map_pair_over_a_withdrawn_version_revokes_a_pair_mapped_to_it(
    store, tmp_path: Path, existing: str
):
    """A map row of the pair naming the withdrawn version, whatever its `support` (an `id_map`
    row moved into the pinned map has `single`), is the pair's mapping: `map_pair` leaves it as
    it is and revokes the pair. A row naming another version is a conflict, and nothing is
    written."""
    rig = _rig(store, tmp_path)
    target = _other_dataset(rig)
    old, kept = _pin(store, rig, target=target)
    _sql(
        "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) "
        "VALUES (%s, 'test', 'licence')",
        kept,
    )
    support, named = {
        "same": ("rows_equal", kept),
        "other_support": ("single", kept),
        "other_version": ("rows_equal", "cv_" + "f" * 32),
    }[existing]
    _sql(
        "INSERT INTO datasets.pinned_version_map (old_dataset, old_version, dataset_id, "
        "new_version, support) VALUES (%s, %s, %s, %s, %s)",
        _OLD,
        old,
        target,
        named,
        support,
    )
    mapping = pinned_map.PinnedMapping(_OLD, old, target, kept, "rows_equal")

    raised = keeping.MappingConflict if existing == "other_version" else keeping.VersionWithdrawn
    with pytest.raises(raised):
        pin_migration.map_pair(store, mapping)

    revoked = _sql(
        "SELECT 1 FROM datasets.version_revocation WHERE subject_id = %s AND content_version = %s",
        _OLD,
        old,
    )
    assert bool(revoked) is (existing != "other_version")
    with store.transaction() as tx:
        stored = pinned_map.get_pinned_mapping(tx, _OLD, old)
    assert stored is not None and (stored.new_version, stored.support) == (named, support)


@pytest.mark.parametrize("withdrawn", ["version", "lineage"])
def test_a_takedown_after_the_keep_and_before_the_map_row_revokes_the_pair(
    store, tmp_path: Path, monkeypatch, withdrawn: str
):
    """The keep of a built version finishes, and then a takedown of the version, or of a
    version it is derived from, commits. The migration wrote the pinned map row before the
    keep (`map_pair`), so the takedown finds it and revokes the pair, and the pin is counted
    `withdrawn`."""
    rig = _rig(store, tmp_path)
    old, kept = _pin(store, rig, target=rig.dataset)
    buckets = {Tier.working: rig.files.objects, Tier.pinned: rig.files.pinned}
    keep = pin_migration.keeping.keep
    calls: list[str] = []
    root = "cv_" + "3" * 32

    def taken_down_after(*args, **kwargs):
        kept_built = keep(*args, **kwargs)
        calls.append(kwargs["holder"].kind)
        # The pin has two holders, so the second keep is the last.
        if len(calls) == 2 and withdrawn == "version":
            take_down(store, buckets, version_id=kept, reason="licence", withdrawn_by="test")
        if len(calls) == 2 and withdrawn == "lineage":
            _derived_from_withdrawn(store, buckets, kept, root=root)
        return kept_built

    monkeypatch.setattr(pin_migration.keeping, "keep", taken_down_after)

    migration = _migrate(store, rig)

    assert _counts(migration) == {"withdrawn": 1}
    assert migration.failed == 0
    with store.transaction() as tx:
        mapping = pinned_map.get_pinned_mapping(tx, _OLD, old)
    assert mapping is not None and mapping.new_version == kept
    assert _sql("SELECT subject_id, content_version, reason FROM datasets.version_revocation") == [
        (_OLD, old, "licence")
    ]


@pytest.mark.parametrize("withdrawn", ["version", "lineage"])
def test_a_pin_of_a_withdrawn_version_revokes_its_old_pair(store, tmp_path: Path, withdrawn: str):
    """The version a pin maps to is withdrawn before the migration reads it, itself or as a
    version derived from one a takedown named. The takedown of a base version revokes the pair
    itself, since the id map binds its dataset and it has the rows. Equal rows of a derived one
    prove nothing, so the migration writes the map row and the v1 revocation of the pair. Either
    way v1 serves no pair built from withdrawn data, and nothing is kept."""
    rig = _rig(store, tmp_path)
    old, kept = _pin(store, rig, target=rig.dataset)
    root = "cv_" + "3" * 32
    buckets = {Tier.working: rig.files.objects, Tier.pinned: rig.files.pinned}
    if withdrawn == "version":
        take_down(store, buckets, version_id=kept, reason="licence", withdrawn_by="test")
    else:
        _derived_from_withdrawn(store, buckets, kept, root=root)

    dry = _migrate(store, rig, dry_run=True)
    dry_revocations = _sql("SELECT count(*) FROM datasets.version_revocation")
    migration = _migrate(store, rig)

    revoked = withdrawn == "version"
    assert _counts(dry) == _counts(migration) == ({"revoked": 1} if revoked else {"withdrawn": 1})
    assert dry_revocations == [(1 if revoked else 0,)]
    assert migration.failed == 0
    with store.transaction() as tx:
        mapping = pinned_map.get_pinned_mapping(tx, _OLD, old)
        assert v2.live_holds(tx, kept) == []
    assert (None if mapping is None else mapping.new_version) == (None if revoked else kept)
    assert _sql("SELECT subject_id, content_version, reason FROM datasets.version_revocation") == [
        (_OLD, old, "licence")
    ]


@pytest.mark.parametrize("version", ["built", "new"])
def test_a_pair_revoked_after_the_plan_is_left_unmapped(
    store, tmp_path: Path, monkeypatch, version: str
):
    """A v1 takedown revokes the pair once the run has read it as standing. The write asks again
    under the retention lock, so neither a version that a build made nor a new one takes the
    pair."""
    rig = _rig(store, tmp_path)
    old, _ = _pin(store, rig, target=rig.dataset if version == "built" else _other_dataset(rig))
    owner, name = (pin_migration, "map_pair") if version == "built" else (keeping, "store_in_place")
    write = getattr(owner, name)

    def revoked_before(*args, **kwargs):
        _sql(
            "INSERT INTO datasets.version_revocation (subject_id, content_version, reason, "
            "revoked_at) VALUES (%s, %s, 'licence', now())",
            _OLD,
            old,
        )
        return write(*args, **kwargs)

    monkeypatch.setattr(owner, name, revoked_before)
    before = _state()

    assert _counts(_migrate(store, rig)) == {"revoked": 1}

    assert _state() == before


def _derived_from_withdrawn(
    store: LiveDatasetStore, buckets: dict, version_id: str, *, root: str
) -> None:
    """Make `version_id` derived from `root`, a withdrawn version whose row is gone, and rerun
    the takedown of `root`, which withdraws `version_id` with it."""
    _sql(
        "UPDATE datasets.v2_version SET inputs = %s::jsonb WHERE id = %s",
        f'{{"x": "{root}"}}',
        version_id,
    )
    _sql(
        "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) "
        "VALUES (%s, 'test', 'licence')",
        root,
    )
    take_down(store, buckets, version_id=root, reason="licence", withdrawn_by="test")


def test_a_takedown_between_registration_and_placement_answers_withdrawn(
    store, tmp_path: Path, monkeypatch
):
    """A built version past its expiry is kept in place. The takedown lands after the kept
    names are registered and before they are written: its tombstones take the names, the
    create-only write meets one, and the pin is `withdrawn` with no hold written."""
    rig = _rig(store, tmp_path)
    _, kept = _pin(store, rig, target=rig.dataset)
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day' WHERE id = %s",
        kept,
    )
    buckets = {Tier.working: rig.files.objects, Tier.pinned: rig.files.pinned}
    place = pin_migration.place_kept_files

    def taken_down_first(*args, **kwargs):
        take_down(store, buckets, version_id=kept, reason="licence", withdrawn_by="test")
        return place(*args, **kwargs)

    monkeypatch.setattr(pin_migration, "place_kept_files", taken_down_first)

    migration = _migrate(store, rig)

    assert _counts(migration) == {"withdrawn": 1}
    assert migration.failed == 0
    assert rig.files.pinned.live_names(f"{kept}/") == []
    with store.transaction() as tx:
        version = v2.get_version(tx, kept)
        assert v2.live_holds(tx, kept) == []
    assert version is not None and version.kept_at is None


def test_recover_names_a_revoked_pair_whose_kept_version_is_not_withdrawn(
    store, tmp_path: Path, monkeypatch
):
    rig = _rig(store, tmp_path)
    old, kept = _pin(store, rig, target=_other_dataset(rig))
    _migrate(store, rig)
    lines: list[dict[str, object]] = []
    monkeypatch.setattr(
        upkeep, "emit", lambda event, **fields: lines.append(fields | {"event": event})
    )

    class _Artifacts:
        def named_objects(self, tier: Tier) -> DirectoryObjects:
            return rig.files.pinned if tier is Tier.pinned else rig.files.objects

        def named_copies(self, *, source: Tier, target: Tier) -> DirectoryCopies:
            return DirectoryCopies(rig.files.objects, rig.files.pinned.root)

    monkeypatch.setattr(upkeep, "LiveArtifactStore", _Artifacts)

    def recover() -> tuple[int, list[dict[str, object]]]:
        lines.clear()
        failures = upkeep.run_recover(
            store=store,
            artifact_store=_Artifacts(),  # ty: ignore[invalid-argument-type]
            task_client=FakeTaskClient(),
            job_store=LiveJobStore(store=store),
        )
        return failures, [line for line in lines if line["event"] != "datasets_recovered"]

    assert recover() == (0, [])
    _sql(
        "INSERT INTO datasets.version_revocation (subject_id, content_version, reason, "
        "revoked_at) VALUES (%s, %s, 'licence', now())",
        _OLD,
        old,
    )

    failures, reported = recover()

    assert failures == 1
    assert [(line["event"], line["versions"], line["pairs"]) for line in reported] == [
        ("datasets_revoked_pins_unwithdrawn", [kept], [f"{_OLD}@{old}"])
    ]
    take_down(
        store,
        {Tier.working: rig.files.objects, Tier.pinned: rig.files.pinned},
        version_id=kept,
        reason="licence",
        withdrawn_by="test",
    )
    assert recover() == (0, [])


def test_a_pin_that_raises_is_counted_as_an_error_and_the_run_goes_on(
    store, tmp_path: Path, monkeypatch
):
    rig = _rig(store, tmp_path)
    old, kept = _pin(store, rig, target=_other_dataset(rig))
    broken = pin_migration.Pin(
        subject_id="spec_" + "2" * 32,
        content_version=old,
        references=(("pin", _PRINCIPAL),),
    )
    found = pin_migration.live_pins
    monkeypatch.setattr(pin_migration, "live_pins", lambda s: [broken, *found(s)])
    snapshots = LiveSnapshotReader(store=store, facts_stamp=NO_FACTS)
    read_version = snapshots.read_version

    def raising(subject_id: str, content_version: str):
        if subject_id == broken.subject_id:
            raise RuntimeError("the record read failed")
        return read_version(subject_id, content_version)

    monkeypatch.setattr(snapshots, "read_version", raising)

    migration = migrate_pins(
        store,
        snapshots=snapshots,
        pinned=rig.files.pinned,
        working=rig.files.objects,
        working_writes=rig.files.objects,
        copies=DirectoryCopies(rig.files.objects, rig.files.pinned.root),
        missing_components=lambda ids: [],
    )

    assert _counts(migration) == {"error": 1, "migrated": 1}
    assert migration.failed == 1
    assert [(s.subject_id, s.outcome) for s in migration.skipped] == [
        (broken.subject_id, Outcome.ERROR)
    ]
    with store.transaction() as tx:
        assert v2.get_version(tx, kept) is not None


def _frames(store: LiveDatasetStore, rig: _Rig) -> LiveFrameStore:
    return LiveFrameStore(
        snapshots=LiveSnapshotReader(store=store, facts_stamp=NO_FACTS),
        artifacts=None,  # ty: ignore[invalid-argument-type]
        graph=None,
        reference_writer=LiveArtifactReferenceWriter(store=store),
        allowances=None,
        keeping=KeepingDeps(
            store=store,
            copies=DirectoryCopies(rig.files.objects, rig.files.pinned.root),
            objects={Tier.working: rig.files.objects, Tier.pinned: rig.files.pinned},
        ),
    )


def test_an_unpin_through_the_old_id_ends_the_hold_on_the_kept_version(store, tmp_path: Path):
    rig = _rig(store, tmp_path)
    old, kept = _pin(store, rig, target=_other_dataset(rig))
    _migrate(store, rig)

    _frames(store, rig).release_pin(
        frame_ref=FrameRef(spec_id=_OLD, content_version=old), component_id=_COMPONENT
    )

    with store.transaction() as tx:
        holds = v2.live_holds(tx, kept)
    assert [(h.holder_kind, h.holder_id) for h in holds] == [("pin", _PRINCIPAL)]
    assert _sql(
        "SELECT reference_kind FROM datasets.artifact_reference "
        "WHERE content_version = %s AND removed_at IS NULL",
        old,
    ) == [("pin",)]


def test_an_unpin_through_a_revoked_old_id_still_ends_the_hold_on_the_kept_version(
    store, tmp_path: Path
):
    rig = _rig(store, tmp_path)
    old, kept = _pin(store, rig, target=_other_dataset(rig))
    _migrate(store, rig)
    _sql(
        "INSERT INTO datasets.version_revocation (subject_id, content_version, reason, "
        "revoked_at) VALUES (%s, %s, 'licence', now())",
        _OLD,
        old,
    )

    with pytest.raises(FrameUnavailable) as refused:
        _frames(store, rig).release_pin(
            frame_ref=FrameRef(spec_id=_OLD, content_version=old), component_id=_COMPONENT
        )

    with store.transaction() as tx:
        holds = v2.live_holds(tx, kept)
    assert refused.value.reason == "revoked"
    assert [(h.holder_kind, h.holder_id) for h in holds] == [("pin", _PRINCIPAL)]


def test_the_reference_gate_judges_a_pair_both_stores_record_by_its_v1_record(
    store, tmp_path: Path, monkeypatch
):
    """A withdrawn v2 version is `artifact_missing` while `datasets.v2_version` alone records
    it. Once v1 records the same pair, the gate judges the v1 record, as the card load does."""
    monkeypatch.setenv("DATASETS_ARTIFACT_BUCKET_WORKING", "working")
    monkeypatch.setenv("DATASETS_ARTIFACT_BUCKET_PINNED", "pinned")
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    with store.transaction() as tx:
        version = v2.get_version(tx, cv)
        assert v2.insert_withdrawal(tx, version_id=cv, withdrawn_by="test", reason="withdrawn")
    assert version is not None

    def judged() -> FrameReferenceDisposition | ObjectCheck:
        return stored_disposition(
            store, spec_id=rig.dataset, content_version=cv, now=datetime.now(UTC)
        )

    v2_alone = judged()
    digest = _record_v1(store, rig, version, subject_id=rig.dataset, content_version=cv)

    assert v2_alone == FrameReferenceDisposition.ARTIFACT_MISSING
    assert judged() == ObjectCheck(
        bucket="pinned",
        object_name=digest,
        held=FrameReferenceDisposition.SERVED,
        gone=FrameReferenceDisposition.ARTIFACT_EXPIRED,
    )


_OLD_B = "spec_" + "3" * 32


def _two_subjects(store: LiveDatasetStore, rig: _Rig) -> tuple[str, str, str, str]:
    """Pin the same rows under `_OLD`, mapped to a dataset of its own, and `_OLD_B`, mapped to
    the rig's dataset, by the same holders. Return the shared old `cv_`, `_OLD`'s dataset and
    the two kept `cv_`s."""
    target = _other_dataset(rig)
    old, kept_a = _pin(store, rig, target=target)
    old_b, kept_b = _pin(store, rig, target=rig.dataset, subject=_OLD_B)
    assert old_b == old and kept_a != kept_b
    return old, target, kept_a, kept_b


def test_two_datasets_with_the_same_rows_keep_a_version_each_and_redirect_to_their_own(
    store, tmp_path: Path
):
    rig = _rig(store, tmp_path)
    old, target, kept_a, kept_b = _two_subjects(store, rig)

    migration = _migrate(store, rig)

    assert _counts(migration) == {"migrated": 2}
    assert migration.failed == 0
    assert _sql(
        "SELECT old_dataset, dataset_id, new_version FROM datasets.pinned_version_map "
        "WHERE old_version = %s ORDER BY 1",
        old,
    ) == sorted([(_OLD, target, kept_a), (_OLD_B, rig.dataset, kept_b)])
    holders = {("component", _COMPONENT), ("pin", _PRINCIPAL)}
    with store.transaction() as tx:
        for kept in (kept_a, kept_b):
            version = v2.get_version(tx, kept)
            assert version is not None and version.kept_at is not None
            assert {(h.holder_kind, h.holder_id) for h in v2.live_holds(tx, kept)} == holders
    for subject, dataset, kept in ((_OLD, target, kept_a), (_OLD_B, rig.dataset, kept_b)):
        response = rig.client.get(f"/v2/datasets/{subject}/versions/{old}")
        assert response.status_code == 308, response.text
        assert response.headers["location"] == f"/v2/datasets/{dataset}/versions/{kept}"


def test_an_unpin_and_a_takedown_of_one_subject_leave_the_other(store, tmp_path: Path):
    rig = _rig(store, tmp_path)
    old, _, kept_a, kept_b = _two_subjects(store, rig)
    _migrate(store, rig)

    _frames(store, rig).release_pin(
        frame_ref=FrameRef(spec_id=_OLD_B, content_version=old), component_id=_COMPONENT
    )
    outcome = take_down(
        store,
        {Tier.working: rig.files.objects, Tier.pinned: rig.files.pinned},
        version_id=kept_a,
        reason="licence",
        withdrawn_by="test",
    )

    with store.transaction() as tx:
        held = {
            kept: {(h.holder_kind, h.holder_id) for h in v2.live_holds(tx, kept)}
            for kept in (kept_a, kept_b)
        }
    assert held[kept_b] == {("pin", _PRINCIPAL)}
    assert ("component", _COMPONENT) in held[kept_a]
    assert outcome.revoked == [pinned_map.PinnedPair(_OLD, old, kept_a)]
    assert _sql("SELECT subject_id, content_version FROM datasets.version_revocation") == [
        (_OLD, old)
    ]


def test_a_map_row_naming_another_version_is_a_failure(store, tmp_path: Path):
    rig = _rig(store, tmp_path)
    old, _, kept_a, kept_b = _two_subjects(store, rig)
    with store.transaction() as tx:
        assert pinned_map.insert_pinned_mapping(
            tx, pinned_map.PinnedMapping(_OLD_B, old, rig.dataset, kept_a, "rows_equal")
        )

    migration = _migrate(store, rig)

    assert _counts(migration) == {"migrated": 1, "mapping_conflict": 1}
    assert migration.failed == 1
    assert [(s.subject_id, s.outcome) for s in migration.skipped] == [
        (_OLD_B, Outcome.MAPPING_CONFLICT)
    ]
    with store.transaction() as tx:
        assert v2.live_holds(tx, kept_b) == []


@pytest.mark.parametrize("lost", [False, True], ids=["expired", "objects-gone"])
def test_a_built_version_past_its_expiry_or_missing_its_objects_takes_the_proven_files(
    store, tmp_path: Path, lost
):
    """The expired-row and lost-objects variants of
    `test_a_pin_of_rows_a_build_published_keeps_the_built_version`: the pinned rows replace
    the build, the holds and the map row follow, and the dry run judges it the same."""
    rig = _rig(store, tmp_path)
    old, kept = _pin(store, rig, target=rig.dataset)
    with store.transaction() as tx:
        built = v2.get_version(tx, kept)
    assert built is not None
    if lost:
        (rig.files.objects.root / built.files["parquet"].object_name).unlink()
    else:
        _sql(
            "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day' WHERE id = %s",
            kept,
        )

    assert _counts(_migrate(store, rig, dry_run=True)) == {"migrated": 1}
    migration = _migrate(store, rig)

    assert _counts(migration) == {"migrated": 1}
    assert migration.holds_placed == 2
    with store.transaction() as tx:
        version = v2.get_version(tx, kept)
        holds = v2.live_holds(tx, kept)
        mapping = pinned_map.get_pinned_mapping(tx, _OLD, old)
        sources = v2.version_sources(tx, kept)
    assert version is not None
    assert version.kept_at is not None and version.expires_at is None
    assert version.release is None and sources == []
    assert {f: r.object_name for f, r in version.files.items()} == {
        "parquet": f"{kept}/kept/{version.files['parquet'].sha256[:16]}/canonical.parquet",
        "csv": f"{kept}/kept/{version.files['csv'].sha256[:16]}/data.csv",
    }
    for recorded in version.files.values():
        data = (rig.files.pinned.root / recorded.object_name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == recorded.sha256
    assert {(h.holder_kind, h.holder_id) for h in holds} == {
        ("component", _COMPONENT),
        ("pin", _PRINCIPAL),
    }
    assert mapping == pinned_map.PinnedMapping(_OLD, old, rig.dataset, kept, "rows_equal")
    assert (
        _sql(
            "SELECT kind, state FROM datasets.operation WHERE fingerprint LIKE %s "
            "AND state IN ('pending', 'running') ORDER BY 1",
            kept + ":%",
        )
        == []
    )
    assert _counts(_migrate(store, rig)) == {"already_migrated": 1}


def test_an_expired_row_with_other_bytes_at_the_destination_is_a_failed_keep(store, tmp_path: Path):
    rig = _rig(store, tmp_path)
    old, kept = _pin(store, rig, target=rig.dataset)
    taken = rig.files.pinned.root / staged_name(store, rig, old, kept)
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day' WHERE id = %s",
        kept,
    )
    taken.parent.mkdir(parents=True)
    taken.write_bytes(b"other bytes")
    before = _state()

    migration = _migrate(store, rig)

    assert _counts(migration) == {"keep_failed": 1}
    assert migration.failed == 1
    # The staged build replaced the expired row with its map row, then the keep's copy met the
    # other bytes and ended its `hold` rows. The row stays unkept and expires as an import
    # does, and the other bytes stay until an operator deletes them; each rerun until then
    # fails the same way.
    after = _state()
    assert after[0] + after[3] == before[0] + before[3]
    assert [row[3] for row in after[4]] == [kept]
    assert all(row[3] is not None for row in after[2] if row[0] == kept)
    assert _sql(
        "SELECT kept_at IS NULL, delete_marked_at IS NULL, expires_at > now() "
        "FROM datasets.v2_version WHERE id = %s",
        kept,
    ) == [(True, True, True)]
    assert taken.read_bytes() == b"other bytes"


def _gate_class(store: LiveDatasetStore, rig: _Rig, old: str) -> GateClass:
    """The cited gate's class of the pin of (`_OLD`, `old`)."""
    gate = cited_frames_gate(
        store,
        snapshots=LiveSnapshotReader(store=store, facts_stamp=NO_FACTS),
        pinned=rig.files.pinned,
        working=rig.files.objects,
        ai_frames=DirectoryObjects(rig.files.objects.root.parent / "no-ai"),
        missing_components=lambda ids: [],
        references=(),
        export=ConversationExport(
            object_name="exports/conversation-frames/v1/20261215T090000Z.jsonl",
            generated_at=datetime(2026, 12, 15, tzinfo=UTC),
            pairs=(),
        ),
    )
    (judged,) = [j for j in gate.judged if (j.spec_id, j.content_version) == (_OLD, old)]
    return judged.gate_class


@pytest.mark.parametrize("failure", ["unregistered", "other_bytes", "transient"])
def test_a_failed_staged_keep_leaves_no_map_row_to_a_missing_row_and_a_rerun_keeps_it(
    store, tmp_path: Path, monkeypatch, failure
):
    """The map row is written with the version row (`keeping.store_in_place`), so a keep that
    fails leaves no map row naming a `cv_` with no row, which the gate would class
    `mapping_conflict` for good. A store refused for an unregistered dataset, and a staging
    that failed, leave the pair as it was. A copy that met other bytes in the pinned bucket
    ends the keep's `hold` rows and leaves the stored row unkept, which the gate classes
    `imported`. Each rerun then keeps the pin."""
    rig = _rig(store, tmp_path)
    old, kept = _pin(store, rig, target=_other_dataset(rig))
    before = _gate_class(store, rig, old)
    taken = rig.files.pinned.root / staged_name(store, rig, old, kept)
    if failure == "unregistered":
        monkeypatch.setattr(keeping.v2_versions, "registered_identity_version", lambda tx, d: None)
    elif failure == "other_bytes":
        taken.parent.mkdir(parents=True)
        taken.write_bytes(b"other bytes")
    else:

        def unavailable(*args, **kwargs):
            raise ServiceUnavailable("working write failed")

        monkeypatch.setattr(pin_migration, "place_kept_files", unavailable)

    failed = _migrate(store, rig)

    assert _counts(failed) == {"error" if failure == "transient" else "keep_failed": 1}
    assert (
        _sql(
            "SELECT m.new_version FROM datasets.pinned_version_map m WHERE NOT EXISTS "
            "(SELECT 1 FROM datasets.v2_version v WHERE v.id = m.new_version)"
        )
        == []
    )
    gate_class = _gate_class(store, rig, old)
    assert gate_class is (GateClass.IMPORTED if failure == "other_bytes" else before)

    monkeypatch.undo()
    if failure == "other_bytes":
        # The keep's `hold` rows ended. The stray object stays until an operator removes it.
        assert not _sql(
            "SELECT 1 FROM datasets.hold WHERE version_id = %s AND released_at IS NULL", kept
        )
        taken.unlink()
    rerun = _migrate(store, rig)

    assert _counts(rerun) == {"migrated": 1}
    assert _gate_class(store, rig, old) is GateClass.KEPT


@pytest.mark.parametrize("failure", [None, "mapping_conflict"], ids=["kept", "mapping_conflict"])
def test_a_rerun_over_a_kept_row_whose_holds_ended_keeps_it_with_no_byte_moved(
    store, tmp_path: Path, monkeypatch, failure
):
    """A rerun over a kept, unexpired version whose `hold` rows ended keeps it again through
    `keeping.keep`, which places the `hold` rows and clears its `expires_at`, with nothing
    staged or copied. A map row that fails places no `hold`, and the row's expiry runs on, so
    the row never stays kept with no `hold` and no `expires_at`."""
    rig = _rig(store, tmp_path)
    _, kept = _pin(store, rig, target=_other_dataset(rig))
    assert _counts(_migrate(store, rig)) == {"migrated": 1}
    _sql("UPDATE datasets.hold SET released_at = now() WHERE version_id = %s", kept)
    _sql(
        "UPDATE datasets.v2_version SET released_at = now(), expires_at = now() + "
        "interval '1 day' WHERE id = %s",
        kept,
    )
    staged = sorted(rig.files.objects.names(f"{kept}/"))
    if failure == "mapping_conflict":

        def conflict(store, mapping):
            raise keeping.MappingConflict(mapping)

        monkeypatch.setattr(pin_migration, "map_pair", conflict)

    rerun = _migrate(store, rig)

    held = _sql("SELECT 1 FROM datasets.hold WHERE version_id = %s AND released_at IS NULL", kept)
    row = _sql(
        "SELECT kept_at IS NOT NULL, expires_at IS NULL, expires_at > now() "
        "FROM datasets.v2_version WHERE id = %s",
        kept,
    )
    assert sorted(rig.files.objects.names(f"{kept}/")) == staged
    if failure is None:
        assert (_counts(rerun), rerun.holds_placed, len(held)) == ({"migrated": 1}, 2, 2)
        assert row == [(True, True, None)]
    else:
        assert (_counts(rerun), held) == ({"mapping_conflict": 1}, [])
        assert row == [(True, False, True)]


def test_a_rerun_over_an_expired_kept_row_with_reencoded_bytes_keeps_it_under_new_names(
    store, tmp_path: Path, monkeypatch
):
    """A kept version past its expiry, whose `hold` rows ended, is staged again by a rerun
    whose encoder writes other bytes, as a writer upgrade does. The staged names carry the
    content hash, so the new files go under new names beside the old pinned copies, and the
    version is kept again with a new `build_token`."""
    rig = _rig(store, tmp_path)
    _, kept = _pin(store, rig, target=_other_dataset(rig))
    assert _counts(_migrate(store, rig)) == {"migrated": 1}
    with store.transaction() as tx:
        before = v2.get_version(tx, kept)
    assert before is not None
    _sql("UPDATE datasets.hold SET released_at = now() WHERE version_id = %s", kept)
    _sql(
        "UPDATE datasets.v2_version SET released_at = now(), expires_at = now() - "
        "interval '1 day' WHERE id = %s",
        kept,
    )
    encode = pin_migration.kept_files

    def reencoded(frame):
        # Nothing in the run reads the rows back from the kept files.
        return {file_format: data + b"\n" for file_format, data in encode(frame).items()}

    monkeypatch.setattr(pin_migration, "kept_files", reencoded)

    rerun = _migrate(store, rig)

    with store.transaction() as tx:
        after = v2.get_version(tx, kept)
    assert _counts(rerun) == {"migrated": 1}
    assert after is not None and after.kept_at is not None and after.expires_at is None
    for file_format in ("parquet", "csv"):
        assert after.files[file_format].object_name != before.files[file_format].object_name
    assert after.build_token != before.build_token
    for recorded in (*after.files.values(), before.files["parquet"], before.files["csv"]):
        data = (rig.files.pinned.root / recorded.object_name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == recorded.sha256


def test_a_keep_left_unfinished_after_its_pin_went_is_finished_by_recover(
    store, tmp_path: Path, monkeypatch
):
    """A copy that fails after the version is stored leaves the keep's `hold` row on an unkept
    row whose files are staged working objects. When the pin's references go before any
    rerun, the `recover` task still finishes the keep from those objects: no rerun of the
    command owns it."""
    rig = _rig(store, tmp_path)
    _, kept = _pin(store, rig, target=_other_dataset(rig))
    copy = DirectoryCopies.copy

    def unavailable(*args, **kwargs):
        raise ServiceUnavailable("pinned copy failed")

    monkeypatch.setattr(DirectoryCopies, "copy", unavailable)
    assert _counts(_migrate(store, rig)) == {"keep_failed": 1}
    live = "SELECT 1 FROM datasets.hold WHERE version_id = %s AND released_at IS NULL"
    assert len(_sql(live, kept)) == 1
    monkeypatch.setattr(DirectoryCopies, "copy", copy)
    _sql("UPDATE datasets.artifact_reference SET removed_at = now()")

    recovered = keeping.recover_keeps(
        store, DirectoryCopies(rig.files.objects, rig.files.pinned.root), older_than=timedelta(0)
    )

    assert recovered == keeping.RecoveredKeeps(finished=1, expired=0, failed=0)
    assert len(_sql(live, kept)) == 1
    with store.transaction() as tx:
        version = v2.get_version(tx, kept)
    assert version is not None and version.kept_at is not None
    for recorded in version.files.values():
        assert (rig.files.pinned.root / recorded.object_name).is_file()


@pytest.mark.parametrize("case", ["kept_expired", "unkept_expired_held", "withdrawn"])
def test_store_in_place_over_an_existing_row_of_the_cv(store, tmp_path: Path, case: str):
    """`keeping.store_in_place` over each row it can meet under its locks. A kept row past its
    expiry with no `hold` takes the staged build, unkept and marked, with a fresh `expires_at`
    and its file jobs. An unkept row past its expiry with a live `hold` is a pending keep, so
    the store is refused and writes nothing. A withdrawn `cv_` gets the map row and the v1
    revocation of the pair before the store answers withdrawn."""
    rig = _rig(store, tmp_path)
    old, kept = _pin(store, rig, target=rig.dataset)
    holder = keeping.Holder(kind="component", id="cmp_earlier")
    with store.transaction() as tx:
        built = v2.get_version(tx, kept)
    assert built is not None
    if case == "kept_expired":
        copies = DirectoryCopies(rig.files.objects, rig.files.pinned.root)
        keeping.keep(store, copies, version_id=kept, holder=holder)
        keeping.release(store, version_id=kept, holder=holder)
    elif case == "unkept_expired_held":
        with store.transaction() as tx:
            v2.insert_hold(tx, version_id=kept, holder_kind=holder.kind, holder_id=holder.id)
    else:
        buckets = {Tier.working: rig.files.objects, Tier.pinned: rig.files.pinned}
        take_down(store, buckets, version_id=kept, reason="licence", withdrawn_by="test")
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day' WHERE id = %s",
        kept,
    )
    mapping = pinned_map.PinnedMapping(_OLD, old, rig.dataset, kept, "rows_equal")
    staged = replace(built, release=None)

    if case == "kept_expired":
        stored = keeping.store_in_place(store, version=staged, mapping=mapping)
        assert (stored.written, stored.mapped) == (True, True)
    else:
        refused = (
            keeping.VersionExpired if case == "unkept_expired_held" else keeping.VersionWithdrawn
        )
        with pytest.raises(refused):
            keeping.store_in_place(store, version=staged, mapping=mapping)

    with store.transaction() as tx:
        row = v2.get_version(tx, kept)
        mapped = pinned_map.get_pinned_mapping(tx, _OLD, old)
    revoked = _sql("SELECT subject_id, content_version FROM datasets.version_revocation")
    assert row is not None
    if case == "kept_expired":
        assert (row.kept_at, row.release) == (None, None)
        assert row.delete_marked_at is not None
        assert row.expires_at is not None and row.expires_at > datetime.now(UTC)
        assert (mapped, revoked) == (mapping, [])
        assert ("xlsx",) in _sql(
            "SELECT kind FROM datasets.operation WHERE fingerprint LIKE %s AND state = 'pending'",
            kept + ":%",
        )
    elif case == "unkept_expired_held":
        assert (row.release, mapped, revoked) == (built.release, None, [])
    else:
        assert (mapped, revoked) == (mapping, [(_OLD, old)])


@pytest.mark.parametrize("block", ["stands", "lifted"])
@pytest.mark.parametrize("row", ["none", "expired", "lost"])
def test_a_pin_of_a_dataset_with_a_block_is_left_until_it_is_accepted_by_name(
    store, tmp_path: Path, monkeypatch, row, block
):
    """A takedown of another version blocked the dataset the pin maps to. The migration would
    write a version of it from the pinned frame, so it leaves the pin and names the dataset, a
    dry run included, before it stages an object and again under the retention lock. A lift does
    not admit the frame. The operator's acceptance of this pin does, and one of another does not."""
    rig = _rig(store, tmp_path)
    dataset = _other_dataset(rig) if row == "none" else rig.dataset
    old, kept = _pin(store, rig, target=dataset)
    if row == "expired":
        _sql(
            "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day' WHERE id = %s",
            kept,
        )
    if row == "lost":
        ((name,),) = _sql(
            "SELECT files -> 'csv' ->> 'object' FROM datasets.v2_version WHERE id = %s", kept
        )
        (rig.files.objects.root / name).unlink()
    first, second = "cv_" + "8" * 32, "cv_" + "9" * 32
    for withdrawn in (first, second):
        _sql(
            "INSERT INTO datasets.dataset_block (dataset_id, version_id, reason_code, set_by) "
            "VALUES (%s, %s, 'version_withdrawn', 'ops')",
            dataset,
            withdrawn,
        )
    if block == "lifted":
        _sql(
            "UPDATE datasets.dataset_block SET lifted_at = now(), lifted_by = 'ops', "
            "lift_reason = 'corrected' WHERE version_id = %s",
            first,
        )
    lines: list[dict[str, object]] = []
    monkeypatch.setattr(
        pin_migration, "emit", lambda event, **fields: lines.append(fields | {"event": event})
    )
    before = _state()
    blocked_by = [
        {"dataset": dataset, "version": second, "block": "stands"},
        {"dataset": dataset, "version": first, "block": block},
    ]
    other = {(_OLD, "cv_" + "7" * 32): "another pin"}

    runs = [_migrate(store, rig, dry_run=True), _migrate(store, rig, accept_blocked=other)]
    if row != "lost":
        with monkeypatch.context() as late:
            # The block commits after the first check, and `store_in_place` reads it.
            answers = [lambda tx, dataset_id, **_: None, keeping.import_refusal]
            late.setattr(
                keeping, "import_refusal", lambda *given, **named: answers.pop(0)(*given, **named)
            )
            runs.append(_migrate(store, rig))
        assert answers == []

    assert [(line["event"], line["subject_id"], line["content_version"]) for line in lines] == [
        ("datasets_blocked_import_accept_unmatched", *pair) for pair in other
    ]
    for run in runs:
        assert _counts(run) == {"dataset_blocked": 1}
        lines.clear()
        assert pin_migration.report_migration(run, dry_run=False, accepted=()) == 1
        assert (
            lines[0].items()
            >= {
                "event": "datasets_pin_unmigrated",
                "subject_id": _OLD,
                "content_version": old,
                "outcome": "dataset_blocked",
                "dataset": dataset,
                "blocked_by": blocked_by,
            }.items()
        )
    assert _state() == before
    accepted = {(_OLD, old): "no withdrawn value"}
    for dry in (True, False):
        lines.clear()
        run = _migrate(store, rig, dry_run=dry, accept_blocked=accepted)
        assert _counts(run) == {"migrated": 1}
        (line,) = lines
        assert (line["event"], line["reason"], line["dry_run"], line["blocked_by"]) == (
            "datasets_blocked_import_accepted",
            "no withdrawn value",
            dry,
            blocked_by,
        )


def test_an_accepted_pin_is_refused_by_a_takedown_the_run_did_not_list(
    store, tmp_path: Path, monkeypatch
):
    """Another version is taken down after the run lists the blocks and before it stores the
    frame. The operator did not compare the frame with that version, so nothing is stored."""
    rig = _rig(store, tmp_path)
    dataset = _other_dataset(rig)
    old, kept = _pin(store, rig, target=dataset)

    def block(version_id: str) -> None:
        _sql(
            "INSERT INTO datasets.dataset_block (dataset_id, version_id, reason_code, set_by) "
            "VALUES (%s, %s, 'version_withdrawn', 'ops')",
            dataset,
            version_id,
        )

    first, late = "cv_" + "8" * 32, "cv_" + "9" * 32
    block(first)
    read = keeping.import_refusal

    def then_another_takedown(tx, dataset_id, **named):
        monkeypatch.setattr(keeping, "import_refusal", read)
        refusal = read(tx, dataset_id, **named)
        block(late)
        return refusal

    monkeypatch.setattr(keeping, "import_refusal", then_another_takedown)
    (left,) = _migrate(store, rig, accept_blocked={(_OLD, old): "no withdrawn value"}).skipped

    assert left.outcome.value == "dataset_blocked"
    assert left.blocked is not None
    assert {(each["dataset"], each["version"]) for each in left.blocked["blocked_by"]} == {
        (dataset, first),
        (dataset, late),
    }
    assert _sql("SELECT count(*) FROM datasets.v2_version WHERE id = %s", kept) == [(0,)]


def test_a_dry_run_names_a_blocked_pin_whose_built_version_lost_only_its_codebook(
    store, tmp_path: Path
):
    """The keep copies every file a read needs, the codebook included, so a built version without
    it is stored again from the frame, and a dry run refuses it as the run does."""
    rig = _rig(store, tmp_path)
    _, kept = _pin(store, rig, target=rig.dataset)
    _sql(
        "UPDATE datasets.v2_version SET files = files || jsonb_build_object('codes', "
        "jsonb_set(files -> 'csv', '{object}', to_jsonb('gone/codes.csv'::text))) WHERE id = %s",
        kept,
    )
    _sql(
        "INSERT INTO datasets.dataset_block (dataset_id, version_id, reason_code, set_by) "
        "VALUES (%s, %s, 'version_withdrawn', 'ops')",
        rig.dataset,
        "cv_" + "8" * 32,
    )

    assert [_counts(_migrate(store, rig, dry_run=dry)) for dry in (True, False)] == [
        {"dataset_blocked": 1}
    ] * 2


def test_the_kept_series_fold_continuations_by_the_rule_the_stored_facts_use(
    store, tmp_path: Path, monkeypatch
):
    continuing = (ContinuedSeries(method="Estimated", continues="Reported", provenance=None),)
    monkeypatch.setattr(pin_migration, "continued_series_of_trace", lambda _trace: continuing)
    seen: list[object] = []
    entries = pin_migration.series_entries

    def recorded(*args, **kwargs):
        seen.append(kwargs.get("continuing"))
        return entries(*args, **kwargs)

    monkeypatch.setattr(pin_migration, "series_entries", recorded)
    rig = _rig(store, tmp_path)
    _pin(store, rig, target=_other_dataset(rig))

    assert _counts(_migrate(store, rig)) == {"migrated": 1}
    assert seen == [continuing]


def test_the_reference_gate_refuses_a_failed_keyed_read_with_every_setting_off(
    store, tmp_path: Path, monkeypatch
):
    for setting in ("DFO_V2_KEEPING", "DFO_V2_MOUNT_DATASETS"):
        monkeypatch.delenv(setting, raising=False)
    rig = _rig(store, tmp_path)

    def failing(*_args, **_kwargs):
        raise DatasetStoreConnectionError("connection lost")

    monkeypatch.setattr(frame_record, "read_v2_frame", failing)

    with pytest.raises(frame_record.V2RecordUnreadable) as refused:
        stored_disposition(
            store, spec_id=rig.dataset, content_version="cv_" + "6" * 32, now=datetime.now(UTC)
        )

    assert refused.value.version_id == "cv_" + "6" * 32
