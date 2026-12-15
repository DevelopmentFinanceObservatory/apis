"""`datasets-maintenance admin migrate-pins` (`dfo_apis.maintenance.pin_migration`): a v1 pin
becomes a v2 version kept in place, with a hold and a `pinned_cv` map row, over a migrated
Postgres clone. The v1 pin is made from a v2 build's rows, so the frame and the record are
what a mint stores; buckets are directories."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Collection, Iterator, Sequence
from pathlib import Path

import pytest
from dfo_frame_grammar import mint_content_version

from dfo_apis.datasets.render.renditions import CANONICAL_FRAME_RENDERING
from dfo_apis.datasets.serving.builds.version_id import base_version_id
from dfo_apis.datasets.serving.operations.jobs import LiveJobStore
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from dfo_apis.datasets.wire.records.versions import ArtifactRecord, VersionRecord
from dfo_apis.maintenance.pin_migration import Outcome, PinMigration, migrate_pins
from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.dataset_records.snapshot import (
    NO_FACTS,
    LiveSnapshotReader,
    manifest_facts_from_document,
)
from dfo_data_tools.materialise.output.formats import CANONICAL_FRAME_MEDIA_TYPE
from tests.apis.datasets.serving.builds._support import DirectoryCopies, register_definition
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    live_database,  # noqa: F401 (fixture)
)
from tests.apis.v2.support import schema_errors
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
) -> tuple[str, str]:
    """Pin, as v1 does, a version of `_OLD` holding the rows of the rig's first build, with
    `_OLD` mapped to `target`. Return the old `cv_` and the `cv_` a v2 build of those rows
    under `target` mints."""
    built = _built(rig)
    with store.transaction() as tx:
        version = v2.get_version(tx, built["id"])
    assert version is not None and version.manifest is not None
    rows_sha256 = str(version.facts["rows_sha256"])
    old = mint_content_version(frame_sha256=rows_sha256)
    data = (rig.files.objects.root / version.files["parquet"].object_name).read_bytes()
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    if pinned:
        rig.files.pinned.root.mkdir(parents=True, exist_ok=True)
        (rig.files.pinned.root / digest).write_bytes(data)
    _sql(
        "INSERT INTO datasets.artifact_inventory (artifact_digest, size_bytes) VALUES (%s, %s)",
        digest,
        len(data),
    )
    _sql(
        "INSERT INTO datasets.artifact_location (artifact_digest, tier, bucket, object_name) "
        "VALUES (%s, 'pinned', 'pinned', %s)",
        digest,
        digest,
    )
    LiveVersionRecordWriter(store=store).record_version(
        VersionRecord(
            subject_id=_OLD,
            subject_kind="spec",
            content_version=old,
            schema_version=1,
            facts=manifest_facts_from_document(
                version.manifest, subject_id=_OLD, content_version=old
            ),
            artifacts=(
                ArtifactRecord(
                    artifact_digest=digest,
                    rendering=CANONICAL_FRAME_RENDERING,
                    media_type=CANONICAL_FRAME_MEDIA_TYPE,
                ),
            ),
        )
    )
    for kind, principal in principals:
        _sql(
            "INSERT INTO datasets.artifact_reference (principal, artifact_digest, subject_id, "
            "content_version, reference_kind, created_at) VALUES (%s, %s, %s, %s, %s, now())",
            principal,
            digest,
            _OLD,
            old,
            kind,
        )
    with store.transaction() as tx:
        assert v2.insert_id_mapping(
            tx, v2.IdMapping(old_id=_OLD, new_id=target, kind="spec_v1", support="single")
        )
    return old, base_version_id(dataset_id=target, rows_sha256=rows_sha256)


def _migrate(
    store: LiveDatasetStore, rig: _Rig, *, gone: Collection[str] = (), dry_run: bool = False
) -> PinMigration:
    return migrate_pins(
        store,
        snapshots=LiveSnapshotReader(store=store, facts_stamp=NO_FACTS),
        pinned=rig.files.pinned,
        copies=DirectoryCopies(rig.files.objects, rig.files.pinned.root),
        missing_components=lambda ids: [i for i in ids if i in gone],
        dry_run=dry_run,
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
        _sql("SELECT kind, fingerprint FROM datasets.operation ORDER BY 1, 2"),
    ]


def _other_dataset(rig: _Rig) -> str:
    return register_definition(rig.deps, window={"kind": "latest"})


def test_a_pin_becomes_a_kept_version_with_its_holds_and_a_map_row(store, tmp_path: Path):
    rig = _rig(store, tmp_path)
    target = _other_dataset(rig)
    old, kept = _pin(store, rig, target=target)

    migration = _migrate(store, rig)

    assert _counts(migration) == {"migrated": 1}
    assert migration.holds_placed == 2
    with store.transaction() as tx:
        version = v2.get_version(tx, kept)
        holds = v2.live_holds(tx, kept)
        mapping = v2.get_id_mapping(tx, old)
    assert version is not None
    assert version.dataset_id == target
    assert version.kept_at is not None and version.expires_at is None
    digest = _sql(
        "SELECT artifact_digest FROM datasets.artifact_reference WHERE content_version = %s",
        old,
    )[0][0]
    assert version.files["parquet"].object_name == digest
    assert set(version.files) == {"parquet"}
    assert {(h.holder_kind, h.holder_id) for h in holds} == {
        ("component", _COMPONENT),
        ("pin", _PRINCIPAL),
    }
    assert mapping == v2.IdMapping(old_id=old, new_id=kept, kind="pinned_cv", support="rows_equal")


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
    assert not schema_errors("StoredVersionFacts", facts), schema_errors(
        "StoredVersionFacts", facts
    )
    assert "release" not in facts
    assert set(facts["files"]) == {"parquet"}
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
        mapping = v2.get_id_mapping(tx, old)
    assert version is not None and version.kept_at is not None
    assert version.files == built.files
    assert (rig.files.pinned.root / built.files["csv"].object_name).is_file()
    assert mapping is not None and mapping.new_id == kept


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


def test_recover_inserts_no_file_job_for_a_migrated_version(store, tmp_path: Path):
    rig = _rig(store, tmp_path)
    _, kept = _pin(store, rig, target=_other_dataset(rig))
    _migrate(store, rig)

    inserted = LiveJobStore(store=store).insert_missing_file_jobs(limit=100)

    assert inserted == []
    assert _sql(
        "SELECT count(*) FROM datasets.operation WHERE fingerprint LIKE %s", kept + ":%"
    ) == [(0,)]
