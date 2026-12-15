"""`datasets-maintenance admin backfill-cited-frames` (`dfo_apis.maintenance.cited_frames`): a
cited frame whose pinned copy apis lost becomes a kept v2 version from `ai`'s copy, over a
migrated Postgres clone. The pin is made as `test_pin_migration_live` makes it; `ai`'s copy is
the same rows in `ai`'s Parquet layout, with a trace envelope in its key-value metadata.
Buckets are directories."""

from __future__ import annotations

import hashlib
import io
import os
from collections.abc import Collection, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from dfo_frame_grammar import frame_sha256

from dfo_apis.datasets.serving.builds import frame_record, keeping
from dfo_apis.datasets.serving.builds.keeping import Holder
from dfo_apis.datasets.serving.builds.takedown import take_down
from dfo_apis.maintenance import cited_frames
from dfo_apis.maintenance.cited_frames import (
    CitedFrameBackfill,
    InventoryUnreadable,
    Outcome,
    backfill_cited_frames,
)
from dfo_apis.maintenance.cited_gate import GateClass
from dfo_apis.maintenance.conversation_export import ConversationExport, ExportedPair, Role
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import pinned_map
from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database.errors import DatasetStoreConnectionError
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.dataset_records.snapshot import NO_FACTS, LiveSnapshotReader
from dfo_data_tools.materialise.output.formats import read_canonical_frame
from tests.apis.datasets.serving.builds._support import (
    DirectoryCopies,
    DirectoryObjects,
    grant_for,
)
from tests.apis.maintenance.test_pin_migration_live import (
    _COMPONENT,
    _OLD,
    _OLD_B,
    _PRINCIPAL,
    _migrate,
    _other_dataset,
    _pin,
    _state,
)
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    live_database,  # noqa: F401 (fixture)
)
from tests.apis.v2.test_versions_live import _Rig, _rig, _sql

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

_RUNTIME = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")


@pytest.fixture
def store() -> Iterator[LiveDatasetStore]:
    pool = ConnectionPool(connect=connect_live_as(_RUNTIME) if _RUNTIME else connect_live, size=6)
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


def _ai_copy(rig: _Rig, old: str, *, drop_rows: int = 0) -> DirectoryObjects:
    """`ai`'s frame bucket holding the pinned rows under `frames/v5/{_OLD}/{old}.parquet` as
    `ai` writes a frame, less the last `drop_rows` rows."""
    (built,) = rig.files.objects.root.rglob("*.parquet")
    table = read_canonical_frame(built.read_bytes()).table
    table = table.slice(0, table.num_rows - drop_rows)
    sink = io.BytesIO()
    pq.write_table(table.replace_schema_metadata({"envelope": b'{"trace": {}}'}), sink)
    bucket = DirectoryObjects(rig.files.objects.root.parent / "ai")
    with bucket.create(
        f"frames/v5/{_OLD}/{old}.parquet",
        grant=grant_for(bucket, f"frames/v5/{_OLD}/{old}.parquet"),
        content_type="",
    ) as object_sink:
        object_sink.write(sink.getvalue())
    return bucket


def _backfill(
    store,
    rig: _Rig,
    ai: DirectoryObjects,
    *,
    gone: Collection[str] = (),
    inventory: Collection[tuple[str, str]] = (),
    export: ConversationExport | None = None,
    dry_run: bool = False,
) -> CitedFrameBackfill:
    return backfill_cited_frames(
        store,
        snapshots=LiveSnapshotReader(store=store, facts_stamp=NO_FACTS),
        pinned=rig.files.pinned,
        pinned_writes=rig.files.pinned,
        ai_frames=ai,
        copies=DirectoryCopies(rig.files.objects, rig.files.pinned.root),
        missing_components=lambda ids: [i for i in ids if i in gone],
        inventory=inventory,
        working=rig.files.objects,
        working_writes=rig.files.objects,
        export=export,
        dry_run=dry_run,
    )


def _export(*pairs: tuple[str, str, frozenset[Role]]) -> ConversationExport:
    """A verified conversation export of `pairs`, each with its roles."""
    return ConversationExport(
        object_name="exports/conversation-frames/v1/20261215T090000Z.jsonl",
        generated_at=datetime.now(UTC),
        pairs=tuple(ExportedPair(spec, version, roles) for spec, version, roles in pairs),
    )


_SERVED = frozenset({Role.SERVED, Role.MEMBER})


def _counts(backfill: CitedFrameBackfill) -> dict[str, int]:
    return {outcome.value: n for outcome, n in backfill.outcomes.items() if n}


def _files(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_a_cited_frame_apis_lost_becomes_a_kept_version_from_ais_copy(store, tmp_path: Path):
    rig = _rig(store, tmp_path)
    target = _other_dataset(rig)
    old, kept = _pin(store, rig, target=target, pinned=False)
    ai = _ai_copy(rig, old)
    ai_before = _files(ai.root)

    backfill = _backfill(store, rig, ai)

    assert _counts(backfill) == {"backfilled": 1}
    assert backfill.holds_placed == 2
    with store.transaction() as tx:
        version = v2.get_version(tx, kept)
        holds = v2.live_holds(tx, kept)
        mapping = pinned_map.get_pinned_mapping(tx, _OLD, old)
    assert version is not None and version.dataset_id == target
    assert version.kept_at is not None and version.expires_at is None
    assert {f: r.object_name for f, r in version.files.items()} == {
        "parquet": f"{kept}/kept/canonical.parquet",
        "csv": f"{kept}/kept/data.csv",
    }
    for recorded in version.files.values():
        data = (rig.files.pinned.root / recorded.object_name).read_bytes()
        assert (recorded.bytes, recorded.sha256) == (len(data), hashlib.sha256(data).hexdigest())
    data = (rig.files.pinned.root / version.files["parquet"].object_name).read_bytes()
    assert frame_sha256(read_canonical_frame(data)) == version.facts["rows_sha256"]
    # A kept row with no release makes an xlsx and no bundle until a build completes it.
    assert _sql(
        "SELECT kind FROM datasets.operation WHERE fingerprint LIKE %s ORDER BY 1", kept + ":%"
    ) == [("xlsx",)]
    assert {(h.holder_kind, h.holder_id) for h in holds} == {
        ("component", _COMPONENT),
        ("pin", _PRINCIPAL),
    }
    assert mapping == pinned_map.PinnedMapping(_OLD, old, target, kept, "rows_equal")
    assert _files(ai.root) == ai_before

    redirect = rig.client.get(f"/v2/datasets/{_OLD}/versions/{old}")
    assert redirect.status_code == 308, redirect.text
    location = f"/v2/datasets/{target}/versions/{kept}"
    assert redirect.headers["location"] == location
    rows = rig.client.get(f"{location}/data?format=json&page_size=2")
    assert rows.status_code == 200, rows.text


def test_a_rerun_and_a_dry_run_write_nothing(store, tmp_path: Path):
    rig = _rig(store, tmp_path)
    old, _ = _pin(store, rig, target=_other_dataset(rig), pinned=False)
    ai = _ai_copy(rig, old)
    before = (_state(), _files(rig.files.pinned.root))

    assert _counts(_backfill(store, rig, ai, dry_run=True)) == {"backfilled": 1}
    assert (_state(), _files(rig.files.pinned.root)) == before

    _backfill(store, rig, ai)
    kept = (_state(), _files(rig.files.pinned.root))
    assert kept != before

    rerun = _backfill(store, rig, ai)
    assert _counts(rerun) == {"already_kept": 1}
    assert rerun.holds_placed == 0
    assert _counts(_backfill(store, rig, ai, dry_run=True)) == {"already_kept": 1}
    assert (_state(), _files(rig.files.pinned.root)) == kept


def test_a_pin_migrate_pins_kept_is_already_kept_with_no_ai_object_read(store, tmp_path: Path):
    rig = _rig(store, tmp_path)
    _pin(store, rig, target=_other_dataset(rig))
    _migrate(store, rig)
    migrated = _state()

    backfill = _backfill(store, rig, DirectoryObjects(tmp_path / "empty-ai"))

    assert _counts(backfill) == {"already_kept": 1}
    assert _state() == migrated


@pytest.mark.parametrize(
    ("pinned", "ai_rows", "outcome"),
    [
        (False, None, Outcome.OBJECTS_MISSING),
        (False, 1, Outcome.ROWS_UNPROVEN),
        (True, 0, Outcome.PINNED_IN_APIS),
    ],
    ids=["ai-object-missing", "rows-unproven", "pinned-in-apis"],
)
def test_a_frame_it_cannot_or_need_not_keep_is_counted_and_skipped_with_nothing_written(
    store, tmp_path: Path, pinned, ai_rows, outcome
):
    rig = _rig(store, tmp_path)
    old, _ = _pin(store, rig, target=_other_dataset(rig), pinned=pinned)
    ai = (
        DirectoryObjects(tmp_path / "empty-ai")
        if ai_rows is None
        else _ai_copy(rig, old, drop_rows=ai_rows)
    )
    before = (_state(), _files(rig.files.pinned.root))

    backfill = _backfill(store, rig, ai)

    assert _counts(backfill) == {outcome.value: 1}
    assert [(s.content_version, s.outcome) for s in backfill.skipped] == [(old, outcome)]
    assert (_state(), _files(rig.files.pinned.root)) == before


def test_a_run_stopped_after_its_write_is_finished_by_the_next(store, tmp_path: Path):
    rig = _rig(store, tmp_path)
    old, kept = _pin(store, rig, target=_other_dataset(rig), pinned=False)
    ai = _ai_copy(rig, old)
    _backfill(store, rig, ai)
    with store.transaction() as tx:
        version = v2.get_version(tx, kept)
    assert version is not None
    placed = _files(rig.files.pinned.root)
    # The rows go, the object stays: the state a run killed between its write and its keep
    # leaves.
    _sql("DELETE FROM datasets.pinned_version_map WHERE old_version = %s", old)
    _sql("DELETE FROM datasets.hold WHERE version_id = %s", kept)
    _sql("DELETE FROM datasets.v2_version WHERE id = %s", kept)

    assert _counts(_backfill(store, rig, ai)) == {"backfilled": 1}

    with store.transaction() as tx:
        again = v2.get_version(tx, kept)
    assert again is not None and again.files == version.files
    assert _files(rig.files.pinned.root) == placed


def test_a_frame_whose_backfill_raises_is_counted_as_an_error_and_the_run_goes_on(
    store, tmp_path: Path, monkeypatch
):
    rig = _rig(store, tmp_path)
    old, kept = _pin(store, rig, target=_other_dataset(rig), pinned=False)
    ai = _ai_copy(rig, old)
    broken = cited_frames.Pin(
        subject_id="spec_" + "2" * 32, content_version=old, references=(("pin", _PRINCIPAL),)
    )
    found = cited_frames.live_pins
    monkeypatch.setattr(cited_frames, "live_pins", lambda s: [broken, *found(s)])
    real = cited_frames.pin_basis

    def raising(store, pin, **kwargs):
        if pin.subject_id == broken.subject_id:
            raise RuntimeError("the record read failed")
        return real(store, pin, **kwargs)

    monkeypatch.setattr(cited_frames, "pin_basis", raising)

    backfill = _backfill(store, rig, ai)

    assert _counts(backfill) == {"error": 1, "backfilled": 1}
    assert backfill.failed == 1
    assert [(s.subject_id, s.outcome) for s in backfill.skipped] == [
        (broken.subject_id, Outcome.ERROR)
    ]
    with store.transaction() as tx:
        assert v2.get_version(tx, kept) is not None


def test_a_second_dataset_with_the_same_rows_is_unresolved_until_its_own_version_is_kept(
    store, tmp_path: Path
):
    """`_OLD`'s pin is kept, and `_OLD_B` pins the same rows under another dataset with the same
    holders: its pair is not kept by `_OLD`'s version, so it stays unresolved."""
    rig = _rig(store, tmp_path)
    old, _ = _pin(store, rig, target=_other_dataset(rig))
    _migrate(store, rig)
    _pin(store, rig, target=rig.dataset, subject=_OLD_B)

    backfill = _backfill(store, rig, DirectoryObjects(tmp_path / "empty-ai"))

    assert _counts(backfill) == {"already_kept": 1, "pinned_in_apis": 1}
    assert backfill.unresolved == 1
    assert [(s.subject_id, s.content_version, s.outcome) for s in backfill.skipped] == [
        (_OLD_B, old, Outcome.PINNED_IN_APIS)
    ]

    _migrate(store, rig)
    assert _counts(_backfill(store, rig, DirectoryObjects(tmp_path / "empty-ai"))) == {
        "already_kept": 2
    }


def test_the_inventory_fails_on_a_referenced_pair_no_pin_reaches(store, tmp_path: Path):
    rig = _rig(store, tmp_path)
    old, _ = _pin(store, rig, target=_other_dataset(rig))
    _migrate(store, rig)
    ((built,),) = _sql("SELECT id FROM datasets.v2_version WHERE dataset_id = %s", rig.dataset)
    unpinned = ("spec_" + "4" * 32, "cv_" + "4" * 32)
    inventory = [
        (_OLD, old),
        (rig.dataset, built),
        ("ops_" + "5" * 32, "ocv_" + "5" * 32),
        unpinned,
    ]

    backfill = _backfill(store, rig, DirectoryObjects(tmp_path / "empty-ai"), inventory=inventory)

    assert _counts(backfill) == {
        "already_kept": 1,
        "v2_version": 1,
        "derived_frame": 1,
        "unreached": 1,
    }
    assert backfill.unresolved == 1
    assert [(s.subject_id, s.content_version, s.outcome) for s in backfill.skipped] == [
        (*unpinned, Outcome.UNREACHED)
    ]


@pytest.mark.parametrize("skip", [Outcome.HOLDER_GONE, Outcome.DATASET_UNMAPPED])
def test_a_referenced_pair_whose_pin_was_skipped_is_judged_by_the_inventory(
    store, tmp_path: Path, skip
):
    rig = _rig(store, tmp_path)
    old, _ = _pin(
        store,
        rig,
        target=_other_dataset(rig),
        principals=(("presentation_draft", f"presentation:{_COMPONENT}"),),
    )
    if skip is Outcome.DATASET_UNMAPPED:
        _sql("DELETE FROM datasets.id_map WHERE old_id = %s", _OLD)

    backfill = _backfill(
        store,
        rig,
        DirectoryObjects(tmp_path / "empty-ai"),
        gone=[_COMPONENT] if skip is Outcome.HOLDER_GONE else [],
        inventory=[(_OLD, old)],
    )

    assert _counts(backfill) == {skip.value: 1, "unreached": 1}
    assert backfill.unresolved == 1
    assert [(s.content_version, s.outcome) for s in backfill.skipped] == [
        (old, skip),
        (old, Outcome.UNREACHED),
    ]


def test_an_inventory_pair_whose_keyed_read_fails_stops_the_run_naming_it(
    store, tmp_path: Path, monkeypatch
):
    for setting in ("DFO_V2_KEEPING", "DFO_V2_MOUNT_DATASETS"):
        monkeypatch.delenv(setting, raising=False)
    rig = _rig(store, tmp_path)
    pair = ("spec_" + "4" * 32, "cv_" + "4" * 32)

    def failing(*_args, **_kwargs):
        raise DatasetStoreConnectionError("connection lost")

    monkeypatch.setattr(frame_record, "read_v2_frame", failing)

    with pytest.raises(InventoryUnreadable) as refused:
        _backfill(store, rig, DirectoryObjects(tmp_path / "empty-ai"), inventory=[pair])

    assert (refused.value.spec_id, refused.value.content_version) == pair


def _gate_classes(store, rig: _Rig, export: ConversationExport) -> dict[str, int]:
    from tests.apis.maintenance.test_cited_gate_live import _gate

    gate = _gate(store, rig, export=export)
    return {gate_class.value: n for gate_class, n in gate.classes.items() if n}


def test_a_conversation_only_pair_is_imported_then_a_component_write_keeps_it(
    store, tmp_path: Path
):
    """A v1 version no pin holds, cited by a conversation alone, is stored unkept in the working
    bucket with its map row; `/v2` redirects the old pair to it, and a component's keep copies
    it to the pinned bucket."""
    rig = _rig(store, tmp_path)
    target = _other_dataset(rig)
    old, imported = _pin(store, rig, target=target, principals=(), pinned=False)
    ai = _ai_copy(rig, old)
    export = _export((_OLD, old, _SERVED))

    backfill = _backfill(store, rig, ai, export=export)

    assert _counts(backfill) == {"imported": 1}
    assert backfill.unresolved == 0
    with store.transaction() as tx:
        version = v2.get_version(tx, imported)
        now = v2.database_now(tx)
        assert v2.live_holds(tx, imported) == []
        mapping = pinned_map.get_pinned_mapping(tx, _OLD, old)
    assert version is not None and version.dataset_id == target
    assert version.kept_at is None
    assert version.expires_at is not None
    assert timedelta(days=29) < version.expires_at - now <= timedelta(days=30)
    assert mapping == pinned_map.PinnedMapping(_OLD, old, target, imported, "rows_equal")
    for recorded in version.files.values():
        assert recorded.object_name.startswith(f"{imported}/kept/")
        data = (rig.files.objects.root / recorded.object_name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == recorded.sha256
        assert not (rig.files.pinned.root / recorded.object_name).exists()
    assert _sql(
        "SELECT tier, object_name FROM datasets.version_write WHERE version_id = %s ORDER BY 2",
        imported,
    ) == sorted(("working", r.object_name) for r in version.files.values())
    redirect = rig.client.get(f"/v2/datasets/{_OLD}/versions/{old}")
    assert redirect.status_code == 308, redirect.text
    rows = rig.client.get(f"{redirect.headers['location']}/data?format=json&page_size=2")
    assert rows.status_code == 200, rows.text
    assert _gate_classes(store, rig, export) == {"imported": 1}
    assert _counts(_backfill(store, rig, ai, export=export)) == {"imported": 1}

    kept = keeping.keep(
        store,
        DirectoryCopies(rig.files.objects, rig.files.pinned.root),
        version_id=imported,
        holder=Holder(kind="component", id=_COMPONENT),
    )

    assert kept.placed
    with store.transaction() as tx:
        version = v2.get_version(tx, imported)
    assert version is not None and version.kept_at is not None and version.expires_at is None
    for recorded in version.files.values():
        assert (rig.files.pinned.root / recorded.object_name).is_file()
    assert _gate_classes(store, rig, export) == {"kept": 1}
    assert _counts(_backfill(store, rig, ai, export=export)) == {"already_kept": 1}


@pytest.mark.parametrize(
    ("case", "outcome"),
    [
        ("aged_out", Outcome.AGED_OUT),
        ("requested_only", Outcome.REQUESTED_ONLY),
        ("never_served", Outcome.NEVER_SERVED),
    ],
)
def test_a_conversation_pair_the_api_cannot_serve_is_excluded_and_counted(
    store, tmp_path: Path, case, outcome
):
    rig = _rig(store, tmp_path)
    old, _ = _pin(store, rig, target=_other_dataset(rig), principals=(), pinned=False)
    ai = _ai_copy(rig, old)
    roles = _SERVED
    pair = (_OLD, old)
    if case == "aged_out":
        _sql(
            "UPDATE datasets.artifact_location SET tier = 'working', bucket = 'working', "
            "stored_at = now() - interval '31 days'"
        )
    elif case == "requested_only":
        roles = frozenset({Role.REQUESTED})
    else:
        pair = (_OLD, "cv_" + "6" * 32)
    export = _export((*pair, roles))
    before = (_state(), _files(rig.files.objects.root))

    backfill = _backfill(store, rig, ai, export=export)

    assert _counts(backfill) == {outcome.value: 1}
    assert backfill.unresolved == 0
    assert [(s.content_version, s.outcome) for s in backfill.skipped] == [(pair[1], outcome)]
    assert (_state(), _files(rig.files.objects.root)) == before
    assert _gate_classes(store, rig, export) == {GateClass(outcome.value).value: 1}


def _imported(store, rig: _Rig, tmp_path: Path) -> tuple[DirectoryObjects, ConversationExport, str]:
    """A conversation-only pair the backfill imported: `ai`'s copy, the export, and the
    imported `cv_`."""
    target = _other_dataset(rig)
    old, imported = _pin(store, rig, target=target, principals=(), pinned=False)
    ai = _ai_copy(rig, old)
    export = _export((_OLD, old, _SERVED))
    assert _counts(_backfill(store, rig, ai, export=export)) == {"imported": 1}
    return ai, export, imported


def _version(store, version_id: str) -> tuple[v2.Version, datetime]:
    with store.transaction() as tx:
        version = v2.get_version(tx, version_id)
        now = v2.database_now(tx)
    assert version is not None
    return version, now


@pytest.mark.parametrize("referenced", [False, True], ids=["exported", "referenced"])
@pytest.mark.parametrize("objects", ["kept-by-the-bucket", "deleted-by-the-lifecycle"])
def test_an_imported_version_past_its_expiry_is_imported_again_by_a_rerun(
    store, tmp_path: Path, objects, referenced
):
    """The row expired, its names were registered 30 days ago, and the bucket still has the
    objects or its lifecycle deleted them. The rerun writes the objects afresh, the row takes a
    fresh `expires_at`, and the gate passes it as `imported`, whether or not a live reference
    names the pair as well."""
    rig = _rig(store, tmp_path)
    ai, export, imported = _imported(store, rig, tmp_path)
    version, _ = _version(store, imported)
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 hour' WHERE id = %s",
        imported,
    )
    _sql(
        "UPDATE datasets.version_write SET registered_at = now() - interval '30 days' "
        "WHERE version_id = %s",
        imported,
    )
    for recorded in version.files.values():
        path = rig.files.objects.root / recorded.object_name
        if objects == "deleted-by-the-lifecycle":
            path.unlink()
        else:
            path.write_bytes(b"stale")
    assert _gate_classes(store, rig, export) == {"expired": 1}
    inventory = [export.pairs[0].pair] if referenced else []

    assert _counts(_backfill(store, rig, ai, export=export, inventory=inventory)) == {"imported": 1}

    again, now = _version(store, imported)
    assert again.files == version.files and again.kept_at is None
    assert again.expires_at is not None
    assert timedelta(days=29) < again.expires_at - now <= timedelta(days=30)
    for recorded in again.files.values():
        data = (rig.files.objects.root / recorded.object_name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == recorded.sha256
    assert _gate_classes(store, rig, export) == {"imported": 1}


def test_an_expired_import_a_keep_is_copying_is_left_alone(store, tmp_path: Path):
    """A keep placed its `hold` row before the import expired and is copying the working
    objects: the rerun deletes and writes nothing and reports the keep in flight."""
    rig = _rig(store, tmp_path)
    ai, export, imported = _imported(store, rig, tmp_path)
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 hour' WHERE id = %s",
        imported,
    )
    _sql(
        "UPDATE datasets.version_write SET registered_at = now() - interval '30 days' "
        "WHERE version_id = %s",
        imported,
    )
    with store.transaction() as tx:
        v2.insert_hold(tx, version_id=imported, holder_kind="component", holder_id=_COMPONENT)
    before = (_state(), _files(rig.files.objects.root))

    backfill = _backfill(store, rig, ai, export=export)

    assert _counts(backfill) == {"keep_in_flight": 1}
    assert backfill.unresolved == 1
    assert (_state(), _files(rig.files.objects.root)) == before


def test_a_rerun_that_finds_days_old_objects_caps_the_expiry_at_their_lifecycle(
    store, tmp_path: Path, monkeypatch
):
    """A run placed the objects and failed before the rows; ten days on, the rerun's create
    meets them, keeps them, and the row expires a run's deadline before the bucket's lifecycle
    deletes them."""
    rig = _rig(store, tmp_path)
    target = _other_dataset(rig)
    old, imported = _pin(store, rig, target=target, principals=(), pinned=False)
    ai = _ai_copy(rig, old)
    export = _export((_OLD, old, _SERVED))
    real = keeping.store_in_place

    def unregistered(store, *, version, mapping):
        raise keeping.DatasetUnregistered(version.dataset_id)

    monkeypatch.setattr(keeping, "store_in_place", unregistered)
    assert _counts(_backfill(store, rig, ai, export=export)) == {"keep_failed": 1}
    monkeypatch.setattr(keeping, "store_in_place", real)
    placed = _files(rig.files.objects.root)
    _sql(
        "UPDATE datasets.version_write SET registered_at = now() - interval '10 days' "
        "WHERE version_id = %s",
        imported,
    )

    assert _counts(_backfill(store, rig, ai, export=export)) == {"imported": 1}

    version, now = _version(store, imported)
    assert _files(rig.files.objects.root) == placed
    (registered,) = {
        row[0]
        for row in _sql(
            "SELECT registered_at FROM datasets.version_write WHERE version_id = %s", imported
        )
    }
    assert version.expires_at == registered + keeping.IMPORTED_OBJECT_LIFETIME
    assert timedelta(days=19) < version.expires_at - now < timedelta(days=20)


@pytest.mark.parametrize("referenced", [False, True], ids=["exported", "referenced"])
def test_a_kept_version_with_no_live_hold_past_its_expiry_fails_the_backfill_as_the_gate(
    store, tmp_path: Path, referenced
):
    """A component kept the imported version, then released it, and its expiry passed: the
    gate fails the pair as `kept_expired`, and so does the backfill, writing nothing."""
    rig = _rig(store, tmp_path)
    ai, export, imported = _imported(store, rig, tmp_path)
    keeping.keep(
        store,
        DirectoryCopies(rig.files.objects, rig.files.pinned.root),
        version_id=imported,
        holder=Holder(kind="component", id=_COMPONENT),
    )
    _sql("UPDATE datasets.hold SET released_at = now() WHERE version_id = %s", imported)
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 hour' WHERE id = %s",
        imported,
    )
    before = (_state(), _files(rig.files.objects.root))
    inventory = [export.pairs[0].pair] if referenced else []

    backfill = _backfill(store, rig, ai, export=export, inventory=inventory)

    assert _counts(backfill) == {"kept_expired": 1}
    assert backfill.unresolved == 1
    assert [s.outcome for s in backfill.skipped] == [Outcome.KEPT_EXPIRED]
    assert (_state(), _files(rig.files.objects.root)) == before
    assert _gate_classes(store, rig, export) == {"kept_expired": 1}


@pytest.mark.parametrize("gone", ["deleted", "tombstoned"])
def test_an_imported_version_whose_working_object_is_gone_fails_the_gate(
    store, tmp_path: Path, gone
):
    rig = _rig(store, tmp_path)
    _, export, imported = _imported(store, rig, tmp_path)
    version, _ = _version(store, imported)
    name = version.files["csv"].object_name
    if gone == "deleted":
        (rig.files.objects.root / name).unlink()
    else:
        assert rig.files.objects.tombstone(name)

    assert _gate_classes(store, rig, export) == {"objects_missing": 1}


def test_a_rerun_places_again_the_working_object_an_unexpired_import_lost(store, tmp_path: Path):
    """The row is unexpired but one of its working objects has gone: the rerun writes it back
    with the recorded bytes, keeps the row's `expires_at`, and the gate passes the pair."""
    rig = _rig(store, tmp_path)
    ai, export, imported = _imported(store, rig, tmp_path)
    version, _ = _version(store, imported)
    lost = rig.files.objects.root / version.files["csv"].object_name
    lost.unlink()
    assert _gate_classes(store, rig, export) == {"objects_missing": 1}

    assert _counts(_backfill(store, rig, ai, export=export)) == {"imported": 1}

    again, _ = _version(store, imported)
    assert hashlib.sha256(lost.read_bytes()).hexdigest() == version.files["csv"].sha256
    assert (again.files, again.expires_at) == (version.files, version.expires_at)
    assert _gate_classes(store, rig, export) == {"imported": 1}


def test_a_takedown_between_registration_and_import_answers_withdrawn(
    store, tmp_path: Path, monkeypatch
):
    """The imported row expired, so the rerun places its files again. The takedown lands after
    the names are registered and before they are written: the create meets a tombstone and the
    pair is `withdrawn`."""
    rig = _rig(store, tmp_path)
    ai, export, imported = _imported(store, rig, tmp_path)
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 hour' WHERE id = %s",
        imported,
    )
    buckets = {Tier.working: rig.files.objects, Tier.pinned: rig.files.pinned}
    place = cited_frames.place_kept_files

    def taken_down_first(*args, **kwargs):
        take_down(store, buckets, version_id=imported, reason="licence", withdrawn_by="test")
        return place(*args, **kwargs)

    monkeypatch.setattr(cited_frames, "place_kept_files", taken_down_first)

    backfill = _backfill(store, rig, ai, export=export)

    assert _counts(backfill) == {"withdrawn": 1}
    assert backfill.unresolved == 1
    assert rig.files.objects.live_names(f"{imported}/") == []


@pytest.mark.parametrize("case", ["requested", "served", "aged_out"])
def test_a_pair_a_live_reference_names_is_imported_whatever_the_export_says(
    store, tmp_path: Path, case
):
    """A live share slot names the pair, and the export lists it too. No pin keeps it, so the
    run imports it, and the export's exclusions do not reach it: a pair only a card's write
    requested, or whose v1 locations aged out, is imported from `ai`'s copy."""
    rig = _rig(store, tmp_path)
    old, imported = _pin(store, rig, target=_other_dataset(rig), principals=(), pinned=False)
    ai = _ai_copy(rig, old)
    roles = frozenset({Role.REQUESTED}) if case == "requested" else _SERVED
    if case == "aged_out":
        _sql(
            "UPDATE datasets.artifact_location SET tier = 'working', bucket = 'working', "
            "stored_at = now() - interval '31 days'"
        )
    export = _export((_OLD, old, roles))

    backfill = _backfill(store, rig, ai, inventory=[(_OLD, old)], export=export)

    assert _counts(backfill) == {"imported": 1}
    assert backfill.unresolved == 0
    with store.transaction() as tx:
        mapping = pinned_map.get_pinned_mapping(tx, _OLD, old)
    assert mapping is not None and mapping.new_version == imported
    assert _gate_classes(store, rig, export) == {"imported": 1}


def test_a_referenced_pair_with_no_v1_record_stays_unreached(store, tmp_path: Path):
    rig = _rig(store, tmp_path)
    old, _ = _pin(store, rig, target=_other_dataset(rig), principals=(), pinned=False)
    pair = (_OLD, "cv_" + "6" * 32)
    before = _state()

    backfill = _backfill(
        store, rig, _ai_copy(rig, old), inventory=[pair], export=_export((*pair, _SERVED))
    )

    assert _counts(backfill) == {"unreached": 1}
    assert backfill.unresolved == 1
    assert _state() == before
