"""`datasets-maintenance admin backfill-cited-frames` (`dfo_apis.maintenance.cited_frames`) over
a migrated Postgres clone: each cited pair is classed as the gate classes it, takes the action
its class calls for, and ends in the class `admin cited-frames-gate` gives it. The pin is made as
`test_pin_migration_live` makes it; `ai`'s copy is the same rows in `ai`'s Parquet layout, with a
trace envelope in its key-value metadata. Buckets are directories."""

from __future__ import annotations

import hashlib
import io
import json
import os
from collections.abc import Callable, Collection, Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pyarrow.parquet as pq
import pytest
from dfo_frame_grammar import frame_sha256

from dfo_apis.datasets.serving.builds import keeping
from dfo_apis.datasets.serving.builds.keeping import Holder
from dfo_apis.datasets.serving.builds.share_holds import slot_holder
from dfo_apis.datasets.serving.builds.takedown import take_down
from dfo_apis.datasets.serving.operations.jobs import Job
from dfo_apis.maintenance import cited_frames, cited_gate
from dfo_apis.maintenance.cited_frames import Action, CitedFrameBackfill, backfill_cited_frames
from dfo_apis.maintenance.cited_gate import CitingReference
from dfo_apis.maintenance.conversation_export import ConversationExport, ExportedPair, Role
from dfo_apis.presentation.config import PresentationSettings
from dfo_apis.presentation.reads import live as presentation_live
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import pinned_map
from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database.errors import DatasetStoreConnectionError
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.dataset_records.snapshot import NO_FACTS, LiveSnapshotReader
from dfo_data_tools.materialise.output.formats import read_canonical_frame
from dfo_data_tools.platform.telemetry.job_output import key_digest
from tests.apis.datasets.serving.builds._support import (
    DirectoryCopies,
    DirectoryObjects,
    assert_expiry_within_working_objects,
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
    _record_v1,
    _state,
    kept_name,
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
    # A migration's staged copy under `{cv}/kept/{sha}/` has the same rows; the build's is read.
    (built,) = [
        path
        for path in rig.files.objects.root.rglob("canonical.parquet")
        if "kept" not in path.parts
    ]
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
    inventory: Collection[CitingReference | tuple[str, str]] = (),
    export: ConversationExport | None = None,
    dry_run: bool = False,
    dispatch: Callable[[Job], object] | None = None,
    settle: Callable[[Holder], Job | None] | None = None,
    pin_shown: Callable[[tuple[str, str], str], object] | None = None,
    accepts: Mapping[tuple[str, str], str] | None = None,
    accept_blocked: Mapping[tuple[str, str], str] | None = None,
) -> CitedFrameBackfill:
    return backfill_cited_frames(
        store,
        snapshots=LiveSnapshotReader(store=store, facts_stamp=NO_FACTS),
        pinned=rig.files.pinned,
        ai_frames=ai,
        copies=DirectoryCopies(rig.files.objects, rig.files.pinned.root),
        missing_components=lambda ids: [i for i in ids if i in gone],
        inventory=inventory,
        working=rig.files.objects,
        working_writes=rig.files.objects,
        export=export,
        dry_run=dry_run,
        dispatch=dispatch,
        settle=settle,
        pin_shown=pin_shown,
        accepts=accepts,
        accept_blocked=accept_blocked,
    )


def _export(*pairs: tuple[str, str, frozenset[Role]]) -> ConversationExport:
    """A verified conversation export of `pairs`, each with its roles."""
    return ConversationExport(
        object_name="exports/conversation-frames/v1/20261215T090000Z.jsonl",
        generated_at=datetime.now(UTC),
        pairs=tuple(ExportedPair(spec, version, roles) for spec, version, roles in pairs),
    )


_SERVED = frozenset({Role.SERVED, Role.MEMBER})


def _done(backfill: CitedFrameBackfill) -> list[tuple[str, str]]:
    """Each pair's action and final class, in inventory order."""
    return [(pair.action.value, pair.judged.gate_class.value) for pair in backfill.pairs]


def _files(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("rule", ["cv1", "cv2"])
def test_a_cited_frame_apis_lost_becomes_a_kept_version_from_ais_copy(store, tmp_path: Path, rule):
    rig = _rig(store, tmp_path)
    target = _other_dataset(rig)
    old, kept = _pin(store, rig, target=target, pinned=False, rule=rule)
    ai = _ai_copy(rig, old)
    ai_before = _files(ai.root)

    backfill = _backfill(store, rig, ai)

    assert _done(backfill) == [("backfilled", "kept")]
    assert backfill.holds_placed == 2
    with store.transaction() as tx:
        version = v2.get_version(tx, kept)
        holds = v2.live_holds(tx, kept)
        mapping = pinned_map.get_pinned_mapping(tx, _OLD, old)
    assert version is not None and version.dataset_id == target
    assert version.kept_at is not None and version.expires_at is None
    assert {f: r.object_name for f, r in version.files.items()} == {
        "parquet": f"{kept}/kept/{version.files['parquet'].sha256[:16]}/canonical.parquet",
        "csv": f"{kept}/kept/{version.files['csv'].sha256[:16]}/data.csv",
    }
    for recorded in version.files.values():
        data = (rig.files.pinned.root / recorded.object_name).read_bytes()
        assert (recorded.bytes, recorded.sha256) == (len(data), hashlib.sha256(data).hexdigest())
    data = (rig.files.pinned.root / version.files["parquet"].object_name).read_bytes()
    assert frame_sha256(read_canonical_frame(data)) == version.facts["rows_sha256"]
    # A kept row has no named Parquet and no codebook, so it has no file job.
    assert (
        _sql(
            "SELECT kind FROM datasets.operation WHERE fingerprint LIKE %s ORDER BY 1", kept + ":%"
        )
        == []
    )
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
    assert rig.client.get(f"{location}/data?format=frame").status_code == 302
    rows = rig.client.get(f"{location}/data?format=json&page_size=2")
    assert (rows.status_code, rows.json()["cause"]) == (503, "file_pending")


def test_a_rerun_and_a_dry_run_write_nothing(store, tmp_path: Path):
    """A dry run writes nothing and settles no slot, though a live share slot cites the
    pair."""
    rig = _rig(store, tmp_path)
    old, _ = _pin(store, rig, target=_other_dataset(rig), pinned=False)
    ai = _ai_copy(rig, old)
    before = (_state(), _files(rig.files.pinned.root))
    settled: list[Holder] = []

    dry = _backfill(
        store,
        rig,
        ai,
        dry_run=True,
        inventory=[CitingReference((_OLD, old), slot_holder("ShareAaa", 1))],
        settle=settled.append,
    )

    assert _done(dry) == [("backfilled", "unresolved")]
    assert settled == []
    assert (_state(), _files(rig.files.pinned.root)) == before

    _backfill(store, rig, ai)
    kept = (_state(), _files(rig.files.pinned.root))
    assert kept != before

    rerun = _backfill(store, rig, ai)
    assert _done(rerun) == [("none", "kept")]
    assert rerun.holds_placed == 0
    assert _done(_backfill(store, rig, ai, dry_run=True)) == [("none", "kept")]
    assert (_state(), _files(rig.files.pinned.root)) == kept


_IN_WORKING = (
    "UPDATE datasets.artifact_location SET tier = 'working', bucket = 'working', stored_at = "
)


def _shown_calculation(store, rig: _Rig) -> tuple[str, str]:
    """A v1 calculation on the rig's first build, with its frame in the working bucket alone."""
    analysis, root = (
        ("ops_" + "5" * 32, "ocv_" + "5" * 32),
        _pin(store, rig, target=_other_dataset(rig), principals=()),
    )
    with store.transaction() as tx:
        built = v2.get_version(tx, rig.post().json()["id"])
    assert built is not None
    _record_v1(store, rig, built, subject_id=analysis[0], content_version=analysis[1])
    _sql(
        "INSERT INTO datasets.frame_recipe (subject_id, content_version, normal_form_hash, "
        "replay_key, recipe, recorded_at) VALUES (%s, %s, 'form', 'replay', %s, now())",
        *analysis,
        json.dumps({"roots": [{"dataset": {"spec_id": _OLD, "content_version": root[0]}}]}),
    )
    _sql(f"{_IN_WORKING} now()")
    return analysis


def _shown_unmapped(store, rig: _Rig) -> tuple[str, str]:
    old, _ = _pin(store, rig, target=_other_dataset(rig), principals=())
    _sql("UPDATE datasets.id_map SET old_id = %s WHERE old_id = %s", _OLD_B, _OLD)
    _sql(f"{_IN_WORKING} now()")
    return _OLD, old


@pytest.mark.parametrize(
    ("record", "after"),
    [(_shown_calculation, "derived_frame"), (_shown_unmapped, "dataset_unmapped")],
    ids=["calculation", "unmapped"],
)
def test_a_frame_only_a_live_share_shows_is_pinned_for_its_card(
    store, tmp_path: Path, record, after
):
    rig = _rig(store, tmp_path)
    shown = record(store, rig)
    tried: list[str] = []
    broken = {"cmp_b"}

    def pin(pair, component_id):
        assert pair == shown
        tried.append(component_id)
        _sql("UPDATE datasets.artifact_location SET tier = 'pinned', bucket = 'pinned'")
        if component_id in broken:
            raise RuntimeError("the reference write failed")
        _sql(
            "INSERT INTO datasets.artifact_reference (principal, artifact_digest, subject_id, "
            "content_version, reference_kind, created_at) SELECT %s, artifact_digest, subject_id, "
            "content_version, 'presentation_draft', now() FROM datasets.version_artifact "
            "WHERE (subject_id, content_version) = (%s, %s) ON CONFLICT DO NOTHING",
            f"presentation:{component_id}",
            *shown,
        )

    def run(**options):
        references = [CitingReference(shown, shown_by=c) for c in ("cmp_b", "cmp_a")]
        return _done(_backfill(store, rig, _empty_ai(tmp_path), inventory=references, **options))

    assert run() == [("none", "live_unpinned")]
    assert run(pin_shown=pin, dry_run=True) == [("pinned", "live_unpinned")]
    assert tried == []
    # A frame pinned for one of its cards alone is not done.
    assert run(pin_shown=pin) == [("error", "live_unpinned")]
    broken.clear()
    tried.clear()
    assert run(pin_shown=pin) == [("pinned", after)]
    assert run(pin_shown=pin) == [("none", after)]
    assert "cmp_b" in tried


@pytest.mark.parametrize(
    "change",
    [
        f"{_IN_WORKING} now() - interval '31 days'",
        "DELETE FROM datasets.id_map",
    ],
    ids=["expired", "id-map-not-loaded"],
)
def test_a_shown_frame_is_not_pinned_once_expired_or_before_the_id_map_is_loaded(
    store, tmp_path: Path, change
):
    rig = _rig(store, tmp_path)
    shown = _shown_unmapped(store, rig)
    _sql(change)

    backfill = _backfill(
        store,
        rig,
        _empty_ai(tmp_path),
        inventory=[CitingReference(shown, shown_by="cmp_a")],
        pin_shown=lambda *_: pytest.fail("pinned"),
    )

    assert _done(backfill) == [("none", "dataset_unmapped")]


def test_the_command_opens_presentations_frame_store_at_its_first_pin_and_closes_it(monkeypatch):
    calls: list[object] = []
    live = SimpleNamespace(
        unmetered_frame_store=SimpleNamespace(
            pin=lambda *, frame_ref, component_id, with_roots: calls.append(
                (frame_ref.spec_id, component_id, with_roots)
            )
        ),
        graph=SimpleNamespace(close=lambda: calls.append("closed")),
    )
    monkeypatch.setattr(PresentationSettings, "from_env", lambda: None)
    monkeypatch.setattr(
        presentation_live, "build_live_frame_store", lambda **_: calls.append("built") or live
    )
    monkeypatch.setattr(cited_frames, "close_shared_pool", lambda: calls.append("returned"))

    with cited_frames.shown_pins():
        pass
    assert calls == []
    with cited_frames.shown_pins() as pin:
        pin(("ops_a", "ocv_a"), "cmp_a")
        pin(("ops_b", "ocv_b"), "cmp_b")
    assert calls == [
        "built",
        ("ops_a", "cmp_a", False),
        ("ops_b", "cmp_b", False),
        "closed",
        "returned",
    ]


def test_a_pin_migrate_pins_kept_is_already_kept_with_no_ai_object_read(store, tmp_path: Path):
    rig = _rig(store, tmp_path)
    _pin(store, rig, target=_other_dataset(rig))
    _migrate(store, rig)
    migrated = _state()

    backfill = _backfill(store, rig, DirectoryObjects(tmp_path / "empty-ai"))

    assert _done(backfill) == [("none", "kept")]
    assert _state() == migrated


@pytest.mark.parametrize(
    ("pinned", "ai_rows", "done"),
    [
        (False, None, ("objects_missing", "unresolved")),
        (False, 1, ("rows_unproven", "unresolved")),
        (True, 0, ("none", "pinned_in_apis")),
    ],
    ids=["ai-object-missing", "rows-unproven", "pinned-in-apis"],
)
def test_a_frame_it_cannot_keep_or_leaves_to_migrate_pins_fails_with_nothing_written(
    store, tmp_path: Path, pinned, ai_rows, done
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

    assert _done(backfill) == [done]
    assert backfill.failed == 1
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

    assert _done(_backfill(store, rig, ai)) == [("backfilled", "kept")]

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

    assert [
        (p.judged.spec_id, p.action.value, p.judged.gate_class.value) for p in backfill.pairs
    ] == [
        (broken.subject_id, "error", "unresolved"),
        (_OLD, "backfilled", "kept"),
    ]
    assert backfill.failed == 1
    with store.transaction() as tx:
        assert v2.get_version(tx, kept) is not None


def test_a_second_dataset_with_the_same_rows_fails_until_its_own_version_is_kept(
    store, tmp_path: Path
):
    """`_OLD`'s pin is kept, and `_OLD_B` pins the same rows under another dataset with the same
    holders: its pair is not kept by `_OLD`'s version, so it fails as `pinned_in_apis`."""
    rig = _rig(store, tmp_path)
    old, _ = _pin(store, rig, target=_other_dataset(rig))
    _migrate(store, rig)
    _pin(store, rig, target=rig.dataset, subject=_OLD_B)

    backfill = _backfill(store, rig, DirectoryObjects(tmp_path / "empty-ai"))

    assert [(p.judged.spec_id, p.judged.content_version) for p in backfill.pairs] == [
        (_OLD, old),
        (_OLD_B, old),
    ]
    assert _done(backfill) == [("none", "kept"), ("none", "pinned_in_apis")]
    assert backfill.failed == 1

    _migrate(store, rig)
    assert _done(_backfill(store, rig, DirectoryObjects(tmp_path / "empty-ai"))) == [
        ("none", "kept"),
        ("none", "kept"),
    ]


def test_a_referenced_pair_with_no_record_fails_beside_the_pairs_that_pass(store, tmp_path: Path):
    """The card that pinned `_OLD` draws it, so its own `component` hold keeps the pair for
    it. The bare reference to the build names no holder of its own, so the build is kept for
    `CITED_FRAMES_HOLDER`."""
    rig = _rig(store, tmp_path)
    old, _ = _pin(store, rig, target=_other_dataset(rig))
    _migrate(store, rig)
    ((built,),) = _sql("SELECT id FROM datasets.v2_version WHERE dataset_id = %s", rig.dataset)
    unpinned = ("spec_" + "4" * 32, "cv_" + "4" * 32)
    inventory = [
        CitingReference((_OLD, old), Holder(kind="component", id=_COMPONENT)),
        (rig.dataset, built),
        ("ops_" + "5" * 32, "ocv_" + "5" * 32),
        unpinned,
    ]

    backfill = _backfill(store, rig, DirectoryObjects(tmp_path / "empty-ai"), inventory=inventory)

    assert _done(backfill) == [
        ("none", "kept"),
        ("kept", "kept"),
        ("none", "derived_frame"),
        ("no_manifest_facts", "unresolved"),
    ]
    assert backfill.failed == 1
    assert (backfill.pairs[-1].judged.spec_id, backfill.pairs[-1].judged.content_version) == (
        unpinned
    )
    with store.transaction() as tx:
        holds = v2.live_holds(tx, built)
    assert {(h.holder_kind, h.holder_id) for h in holds} == {("pin", "cited-frames")}


@pytest.mark.parametrize(
    ("skip", "done", "failed"),
    [
        ("holder_gone", ("imported", "kept"), 0),
        ("dataset_unmapped", ("none", "dataset_unmapped"), 1),
    ],
)
def test_a_referenced_pair_whose_pin_holds_it_for_no_one_is_judged_as_a_reference(
    store, tmp_path: Path, skip, done, failed
):
    """The pin's component is gone, or its dataset unmapped, while a live reference names the
    pair: the pair with a holder gone is imported from apis' pinned copy and kept, and the
    unmapped one fails, since no v2 dataset can keep the pair its live reference cites."""
    rig = _rig(store, tmp_path)
    old, _ = _pin(
        store,
        rig,
        target=_other_dataset(rig),
        principals=(("presentation_draft", f"presentation:{_COMPONENT}"),),
    )
    if skip == "dataset_unmapped":
        _sql("DELETE FROM datasets.id_map WHERE old_id = %s", _OLD)

    backfill = _backfill(
        store,
        rig,
        DirectoryObjects(tmp_path / "empty-ai"),
        gone=[_COMPONENT] if skip == "holder_gone" else [],
        inventory=[(_OLD, old)],
    )

    assert _done(backfill) == [done]
    assert backfill.failed == failed


@pytest.mark.parametrize("citer", ["orphan-pin", "requested-only"])
def test_a_mapped_pair_no_live_citer_names_is_excluded_and_gets_no_hold(
    store, tmp_path: Path, citer
):
    """The pair's map row names a servable version, and its only citer keeps it for no one: a
    pin whose component is gone, or a card's write the export lists as `requested`. The gate
    excludes it before reading the version, and the backfill writes nothing."""
    rig = _rig(store, tmp_path)
    if citer == "orphan-pin":
        old, _ = _pin(
            store,
            rig,
            target=_other_dataset(rig),
            principals=(("presentation_draft", f"presentation:{_COMPONENT}"),),
        )
        _migrate(store, rig)
        export, gone, excluded = None, [_COMPONENT], "holder_gone"
    else:
        _, served, _ = _imported(store, rig, tmp_path)
        old = served.pairs[0].content_version
        export, gone, excluded = (
            _export((_OLD, old, frozenset({Role.REQUESTED}))),
            [],
            "requested_only",
        )
    before = (_state(), _files(rig.files.pinned.root))

    backfill = _backfill(
        store, rig, DirectoryObjects(tmp_path / "empty-ai"), gone=gone, export=export
    )

    assert _done(backfill) == [("none", excluded)]
    assert backfill.failed == 0 and backfill.holds_placed == 0
    assert (_state(), _files(rig.files.pinned.root)) == before


@pytest.mark.parametrize("slot_holds", [True, False], ids=["slot-holds", "slot-does-not-hold"])
def test_a_share_slot_reference_is_held_through_its_slots_settle(store, tmp_path: Path, slot_holds):
    """The pin's component is gone, and a live share slot draws the pair. When the slot's own
    hold keeps the version, the pair passes with nothing written. When it does not, the
    backfill writes no `hold` row of the slot itself and settles the slot, which under the
    slot's lock keeps the version it serves then, and never keeps it for `cited-frames`. A
    backfill given no settle refuses the pair as an error."""
    rig = _rig(store, tmp_path)
    old, kept = _pin(
        store,
        rig,
        target=_other_dataset(rig),
        principals=(("presentation_draft", f"presentation:{_COMPONENT}"),),
    )
    _migrate(store, rig)
    slot = slot_holder("ShareAaa", 1)
    copies = DirectoryCopies(rig.files.objects, rig.files.pinned.root)
    if slot_holds:
        keeping.keep(store, copies, version_id=kept, holder=slot)
    before = _state()
    settled: list[Holder] = []

    def settle(holder: Holder) -> None:
        settled.append(holder)
        with store.transaction() as tx:
            written = {(h.holder_kind, h.holder_id) for h in v2.live_holds(tx, kept)}
        assert (slot.kind, slot.id) not in written, "the backfill wrote the slot's hold itself"
        keeping.keep(store, copies, version_id=kept, holder=holder)

    if not slot_holds:
        unsettled = _backfill(
            store,
            rig,
            DirectoryObjects(tmp_path / "empty-ai"),
            gone=[_COMPONENT],
            inventory=[CitingReference((_OLD, old), slot)],
        )
        assert [p.action for p in unsettled.pairs] == [Action.ERROR]
    backfill = _backfill(
        store,
        rig,
        DirectoryObjects(tmp_path / "empty-ai"),
        gone=[_COMPONENT],
        inventory=[CitingReference((_OLD, old), slot)],
        settle=settle,
    )

    with store.transaction() as tx:
        holds = {(h.holder_kind, h.holder_id) for h in v2.live_holds(tx, kept)}
    if slot_holds:
        assert _done(backfill) == [("none", "kept")]
        assert _state() == before
        assert settled == []
    else:
        assert _done(backfill) == [("kept", "kept")]
        assert settled == [slot]
        (done,) = backfill.pairs
        assert done.action_detail == (
            f"{kept} is kept for share digest {key_digest('share', 'ShareAaa')} slot 1"
        )
        assert backfill.holds_placed == 1
        assert (slot.kind, slot.id) in holds
        assert ("pin", "cited-frames") not in holds


@pytest.mark.parametrize("kind", ["xlsx", "bundle"])
def test_an_unkept_version_whose_prepared_file_has_gone_is_kept_and_passes(
    store, tmp_path: Path, kind
):
    """A live reference draws a v2 build whose recorded xlsx or bundle lost its working object.
    A read of the frame needs only the Parquet, the CSV and the codebook, so the keep copies
    those, drops the lost file from the version's `files` and writes its file job again, which
    the run dispatches once the keep has committed, and the gate passes the pair."""
    rig = _rig(store, tmp_path)
    response = rig.post()
    assert response.status_code in (200, 201), response.text
    built = response.json()["id"]
    _sql(
        "UPDATE datasets.v2_version SET files = files || jsonb_build_object(%s::text, "
        "jsonb_build_object('object', %s::text, 'bytes', 1, 'sha256', %s::text)) WHERE id = %s",
        kind,
        f"{built}/x.1/lost.{kind}",
        "0" * 64,
        built,
    )
    _sql("DELETE FROM datasets.operation WHERE kind IN ('xlsx', 'bundle')")
    pair = (rig.dataset, built)
    dispatched: list[tuple[str, str, list[tuple]]] = []

    def dispatch(job: Job) -> None:
        # A separate connection sees the job and the version's files only after the commit.
        committed = _sql(
            "SELECT o.state, v.files ? o.kind FROM datasets.operation o "
            "JOIN datasets.v2_version v ON v.id = %s WHERE o.id = %s",
            built,
            job.id,
        )
        dispatched.append((job.kind, job.state, committed))

    backfill = _backfill(
        store,
        rig,
        DirectoryObjects(tmp_path / "empty-ai"),
        inventory=[pair],
        dispatch=dispatch,
    )

    assert _done(backfill) == [("kept", "kept")]
    assert dispatched == [(kind, "pending", [("pending", False)])]
    with store.transaction() as tx:
        version = v2.get_version(tx, built)
    assert version is not None and version.kept_at is not None
    assert kind not in version.files
    assert _sql("SELECT kind, state FROM datasets.operation WHERE kind IN ('xlsx', 'bundle')") == [
        (kind, "pending")
    ]
    assert _gate_classes(store, rig, _export(), references=[pair]) == {"kept": 1}


@pytest.mark.parametrize("lost", ["csv", "xlsx"])
@pytest.mark.parametrize("slot_cites", [True, False], ids=["pin-and-slot", "pin-alone"])
def test_a_kept_version_that_lost_an_object_is_left_and_failed_by_name(
    store, tmp_path: Path, slot_cites, lost
):
    """A pin with live holders, and a live share slot when `slot_cites`, cite a kept version
    every one of their holders holds. The pinned bucket lost one of its recorded objects, its
    CSV or a prepared xlsx: the backfill restores no kept version, so it writes nothing, and the
    pair ends `objects_missing` with the gate naming the object, while `ai`'s copy and the v1
    frame are both there."""
    rig = _rig(store, tmp_path)
    old, kept = _pin(store, rig, target=_other_dataset(rig))
    _migrate(store, rig)
    slot = slot_holder("ShareAaa", 1)
    if slot_cites:
        keeping.keep(
            store,
            DirectoryCopies(rig.files.objects, rig.files.pinned.root),
            version_id=kept,
            holder=slot,
        )
    if lost == "csv":
        name = kept_name(store, kept)
        (rig.files.pinned.root / name).unlink()
    else:
        name = f"{kept}/x.1/data.xlsx"
        _sql(
            "UPDATE datasets.v2_version SET files = files || jsonb_build_object('xlsx', "
            "jsonb_build_object('object', %s::text, 'bytes', 1, 'sha256', %s::text)) "
            "WHERE id = %s",
            name,
            "0" * 64,
            kept,
        )
    ai = _ai_copy(rig, old)
    citers = [CitingReference((_OLD, old), slot)] if slot_cites else []
    before = (_state(), _files(rig.files.pinned.root))

    backfill = _backfill(store, rig, ai, inventory=citers)

    assert _done(backfill) == [("none", "objects_missing")]
    assert backfill.failed == 1 and backfill.holds_placed == 0
    assert (_state(), _files(rig.files.pinned.root)) == before
    (failing,) = backfill.pairs
    assert name in failing.judged.detail
    assert "does not restore" in failing.action_detail


@pytest.mark.parametrize(
    ("ai_copy", "rule"), [("absent", "cv2"), ("unproven", "cv2"), ("unproven", "cv1")]
)
def test_a_kept_version_past_its_expiry_no_held_pin_cites_is_kept_from_apis_pinned_frame(
    store, tmp_path: Path, ai_copy, rule
):
    """A conversation cites a kept version whose last hold ended and whose expiry passed, and
    `ai`'s bucket has no copy, or one whose rows do not mint the old `cv_`. `migrate-pins` never
    keeps a pair no pin with a live holder cites, so the backfill keeps it in place from the v1
    record's canonical frame in apis' pinned bucket, and the gate passes it. A rerun writes
    nothing."""
    rig = _rig(store, tmp_path)
    old, imported = _pin(
        store, rig, target=_other_dataset(rig), principals=(), pinned=True, rule=rule
    )
    empty_ai = DirectoryObjects(tmp_path / "empty-ai")
    ai = empty_ai if ai_copy == "absent" else _ai_copy(rig, old, drop_rows=1)
    export = _export((_OLD, old, _SERVED))
    action, _, _ = cited_frames._import(
        store,
        (_OLD, old),
        snapshots=LiveSnapshotReader(store=store, facts_stamp=NO_FACTS),
        pinned=rig.files.pinned,
        working=rig.files.objects,
        working_writes=rig.files.objects,
        ai_frames=empty_ai,
        dry_run=False,
    )
    assert action is cited_frames.Action.IMPORTED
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
    assert _gate_classes(store, rig, export) == {"kept_expired": 1}

    backfill = _backfill(store, rig, ai, export=export)

    assert _done(backfill) == [("backfilled", "kept")]
    (done,) = backfill.pairs
    assert done.action_detail.startswith(f"kept from gs://{rig.files.pinned.bucket}/")
    with store.transaction() as tx:
        holds = v2.live_holds(tx, imported)
    assert {(h.holder_kind, h.holder_id) for h in holds} == {("pin", "cited-frames")}
    assert _gate_classes(store, rig, export) == {"kept": 1}
    assert _done(_backfill(store, rig, ai, export=export)) == [("none", "kept")]


def test_a_pair_whose_judgement_raises_is_an_error_and_the_run_goes_on(
    store, tmp_path: Path, monkeypatch
):
    rig = _rig(store, tmp_path)
    pair = ("spec_" + "4" * 32, "cv_" + "4" * 32)
    derived = ("ops_" + "5" * 32, "ocv_" + "5" * 32)
    judge = cited_gate._judge

    def failing(store, spec_id, old_id, *args, **kwargs):
        if (spec_id, old_id) == pair:
            raise DatasetStoreConnectionError("connection lost")
        return judge(store, spec_id, old_id, *args, **kwargs)

    monkeypatch.setattr(cited_gate, "_judge", failing)

    backfill = _backfill(
        store, rig, DirectoryObjects(tmp_path / "empty-ai"), inventory=[pair, derived]
    )

    assert _done(backfill) == [("none", "error"), ("none", "derived_frame")]
    assert backfill.failed == 1


def _gate_classes(
    store,
    rig: _Rig,
    export: ConversationExport,
    references: Collection[CitingReference | tuple[str, str]] = (),
) -> dict[str, int]:
    from tests.apis.maintenance.test_cited_gate_live import _gate

    gate = _gate(store, rig, export=export, references=references)
    return {gate_class.value: n for gate_class, n in gate.classes.items() if n}


@pytest.mark.parametrize("rule", ["cv1", "cv2"])
def test_a_conversation_only_pair_is_imported_then_kept_and_passes(store, tmp_path: Path, rule):
    """A v1 version no pin holds, cited by a conversation alone, is imported to the working
    bucket with its map row, then kept for `cited-frames`: its objects are in the pinned bucket,
    it has no expiry, `/v2` redirects the old pair to it, and the gate passes it."""
    rig = _rig(store, tmp_path)
    target = _other_dataset(rig)
    old, kept = _pin(store, rig, target=target, principals=(), pinned=False, rule=rule)
    ai = _ai_copy(rig, old)
    export = _export((_OLD, old, _SERVED))
    assert _gate_classes(store, rig, export) == {"unresolved": 1}
    before = _state()
    (planned,) = _backfill(store, rig, ai, export=export, dry_run=True).pairs
    assert (planned.action.value, planned.judged.gate_class.value) == ("imported", "unresolved")
    assert planned.action_detail.endswith(f"; then {kept} is kept for pin:cited-frames")
    assert _state() == before

    backfill = _backfill(store, rig, ai, export=export)

    assert _done(backfill) == [("imported", "kept")]
    assert backfill.failed == 0 and backfill.holds_placed == 1
    with store.transaction() as tx:
        version = v2.get_version(tx, kept)
        holds = v2.live_holds(tx, kept)
        mapping = pinned_map.get_pinned_mapping(tx, _OLD, old)
    assert version is not None and version.dataset_id == target
    assert version.kept_at is not None and version.expires_at is None
    assert {(h.holder_kind, h.holder_id) for h in holds} == {("pin", "cited-frames")}
    assert mapping == pinned_map.PinnedMapping(_OLD, old, target, kept, "rows_equal")
    for recorded in version.files.values():
        assert recorded.object_name.startswith(f"{kept}/kept/")
        data = (rig.files.pinned.root / recorded.object_name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == recorded.sha256
    redirect = rig.client.get(f"/v2/datasets/{_OLD}/versions/{old}")
    assert redirect.status_code == 308, redirect.text
    frame = rig.client.get(f"{redirect.headers['location']}/data?format=frame")
    assert frame.status_code == 302, frame.text
    assert _gate_classes(store, rig, export) == {"kept": 1}
    assert _done(_backfill(store, rig, ai, export=export)) == [("none", "kept")]


def test_a_takedown_ends_a_cited_frames_keep(store, tmp_path: Path):
    """The `cited-frames` hold keeps the version from every expiry pass, not from takedown:
    the version reads `410`, its pinned objects are gone, and the gate excludes the pair as
    `revoked`."""
    rig = _rig(store, tmp_path)
    old, kept = _pin(store, rig, target=_other_dataset(rig), principals=(), pinned=False)
    ai = _ai_copy(rig, old)
    export = _export((_OLD, old, _SERVED))
    assert _done(_backfill(store, rig, ai, export=export)) == [("imported", "kept")]
    version, _ = _version(store, kept)
    buckets = {Tier.working: rig.files.objects, Tier.pinned: rig.files.pinned}

    take_down(store, buckets, version_id=kept, reason="licence", withdrawn_by="test")

    gone = rig.client.get(f"/v2/datasets/{version.dataset_id}/versions/{kept}")
    assert gone.status_code == 410, gone.text
    assert rig.files.pinned.live_names(f"{kept}/") == []
    assert _gate_classes(store, rig, export) == {"revoked": 1}
    assert _done(_backfill(store, rig, ai, export=export)) == [("none", "revoked")]


def test_a_held_pin_on_an_unkept_import_is_kept_from_the_import_with_no_ai_copy(
    store, tmp_path: Path
):
    """An earlier run imported the pair for a conversation, then a pin with live holders came to
    cite it and `ai`'s copy went. The gate fails the unkept import; the backfill keeps it from
    its working objects for the pin's holders and, for the conversation, `cited-frames`, and the
    gate then passes it."""
    rig = _rig(store, tmp_path)
    _, export, imported = _imported(store, rig, tmp_path)
    old = export.pairs[0].content_version
    ((digest,),) = _sql("SELECT artifact_digest FROM datasets.artifact_inventory LIMIT 1")
    for kind, principal in (
        ("presentation_draft", f"presentation:{_COMPONENT}"),
        ("pin", _PRINCIPAL),
    ):
        _sql(
            "INSERT INTO datasets.artifact_reference (principal, artifact_digest, subject_id, "
            "content_version, reference_kind, created_at) VALUES (%s, %s, %s, %s, %s, now())",
            principal,
            digest,
            _OLD,
            old,
            kind,
        )
    empty_ai = DirectoryObjects(tmp_path / "empty-ai")
    from tests.apis.maintenance.test_cited_gate_live import _classes, _gate

    gate = _gate(store, rig, export=export, ai=empty_ai)
    assert _classes(gate) == {"imported": 1}
    assert gate.failed == 1

    backfill = _backfill(store, rig, empty_ai, export=export)

    assert _done(backfill) == [("kept", "kept")]
    with store.transaction() as tx:
        version = v2.get_version(tx, imported)
        holds = v2.live_holds(tx, imported)
    assert version is not None and version.kept_at is not None and version.expires_at is None
    assert {(h.holder_kind, h.holder_id) for h in holds} == {
        ("component", _COMPONENT),
        ("pin", _PRINCIPAL),
        ("pin", "cited-frames"),
    }
    for recorded in version.files.values():
        assert (rig.files.pinned.root / recorded.object_name).is_file()
    assert _classes(_gate(store, rig, export=export, ai=empty_ai)) == {"kept": 1}


@pytest.mark.parametrize("case", ["aged_out", "requested_only", "never_served"])
def test_a_conversation_pair_the_api_cannot_serve_is_excluded_with_nothing_written(
    store, tmp_path: Path, case
):
    rig = _rig(store, tmp_path)
    old, _ = _pin(store, rig, target=_other_dataset(rig), principals=(), pinned=False)
    ai = DirectoryObjects(tmp_path / "empty-ai") if case == "aged_out" else _ai_copy(rig, old)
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

    assert _done(backfill) == [("none", case)]
    assert backfill.failed == 0
    assert (_state(), _files(rig.files.objects.root)) == before
    assert _gate_classes(store, rig, export) == {case: 1}


def test_a_conversation_pair_whose_v1_copy_aged_out_is_kept_from_ais_copy(store, tmp_path: Path):
    """No v1 location is servable, while `ai`'s frame bucket has the frame: the pair is
    not `aged_out`, and the backfill keeps it from `ai`'s copy."""
    rig = _rig(store, tmp_path)
    old, _ = _pin(store, rig, target=_other_dataset(rig), principals=(), pinned=False)
    ai = _ai_copy(rig, old)
    _sql(
        "UPDATE datasets.artifact_location SET tier = 'working', bucket = 'working', "
        "stored_at = now() - interval '31 days'"
    )
    export = _export((_OLD, old, _SERVED))
    assert _gate_classes(store, rig, export) == {"unresolved": 1}

    assert _done(_backfill(store, rig, ai, export=export)) == [("imported", "kept")]
    assert _gate_classes(store, rig, export) == {"kept": 1}


def _imported(store, rig: _Rig, tmp_path: Path) -> tuple[DirectoryObjects, ConversationExport, str]:
    """A conversation-only pair an earlier run imported and did not keep: `ai`'s copy, the
    export, and the imported `cv_`."""
    target = _other_dataset(rig)
    old, imported = _pin(store, rig, target=target, principals=(), pinned=False)
    ai = _ai_copy(rig, old)
    export = _export((_OLD, old, _SERVED))
    action, _, _ = cited_frames._import(
        store,
        (_OLD, old),
        snapshots=LiveSnapshotReader(store=store, facts_stamp=NO_FACTS),
        pinned=rig.files.pinned,
        working=rig.files.objects,
        working_writes=rig.files.objects,
        ai_frames=ai,
        dry_run=False,
    )
    assert action is cited_frames.Action.IMPORTED
    assert _gate_classes(store, rig, export) == {"imported": 1}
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
    """The row expired, its names were registered 31 days ago, and the bucket keeps the
    objects or its lifecycle deleted them. The rerun writes the objects afresh and keeps the
    version, and the gate passes it as `kept`, whether or not a live reference names the pair as
    well."""
    rig = _rig(store, tmp_path)
    ai, export, imported = _imported(store, rig, tmp_path)
    version, _ = _version(store, imported)
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 hour' WHERE id = %s",
        imported,
    )
    _sql(
        "UPDATE datasets.version_write SET registered_at = now() - interval '31 days' "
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

    assert _done(_backfill(store, rig, ai, export=export, inventory=inventory)) == [
        ("imported", "kept")
    ]

    again, _ = _version(store, imported)
    assert again.files == version.files
    assert again.kept_at is not None and again.expires_at is None
    for recorded in again.files.values():
        for root in (rig.files.objects.root, rig.files.pinned.root):
            data = (root / recorded.object_name).read_bytes()
            assert hashlib.sha256(data).hexdigest() == recorded.sha256
    assert _gate_classes(store, rig, export) == {"kept": 1}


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
        "UPDATE datasets.version_write SET registered_at = now() - interval '31 days' "
        "WHERE version_id = %s",
        imported,
    )
    with store.transaction() as tx:
        v2.insert_hold(tx, version_id=imported, holder_kind="component", holder_id=_COMPONENT)
    before = (_state(), _files(rig.files.objects.root))

    backfill = _backfill(store, rig, ai, export=export)

    assert _done(backfill) == [("keep_in_flight", "expired")]
    assert backfill.failed == 1
    assert (_state(), _files(rig.files.objects.root)) == before


def test_a_rerun_that_finds_days_old_objects_caps_the_expiry_at_their_lifecycle(
    store, tmp_path: Path, monkeypatch
):
    """A run placed the objects and failed before the rows; ten days on, the rerun's create
    meets them, keeps them, and the row expires a run's deadline before the bucket's lifecycle
    deletes them. The keep that follows the import fails, so the pair stays `imported`."""
    rig = _rig(store, tmp_path)
    target = _other_dataset(rig)
    old, imported = _pin(store, rig, target=target, principals=(), pinned=False)
    ai = _ai_copy(rig, old)
    export = _export((_OLD, old, _SERVED))
    real = keeping.store_in_place

    def unregistered(store, *, version, **_):
        raise keeping.DatasetUnregistered(version.dataset_id)

    monkeypatch.setattr(keeping, "store_in_place", unregistered)
    assert _done(_backfill(store, rig, ai, export=export)) == [("keep_failed", "unresolved")]
    monkeypatch.setattr(keeping, "store_in_place", real)
    placed = _files(rig.files.objects.root)
    _sql(
        "UPDATE datasets.version_write SET registered_at = now() - interval '10 days' "
        "WHERE version_id = %s",
        imported,
    )

    def unfinished(store, copies, *, version_id, holder, **kwargs):
        raise keeping.KeepUnfinished(version_id)

    monkeypatch.setattr(keeping, "keep", unfinished)
    assert _done(_backfill(store, rig, ai, export=export)) == [("keep_failed", "imported")]

    version, now = _version(store, imported)
    assert _files(rig.files.objects.root) == placed
    (registered,) = {
        row[0]
        for row in _sql(
            "SELECT registered_at FROM datasets.version_write WHERE version_id = %s", imported
        )
    }
    assert version.expires_at == registered + keeping.IMPORTED_OBJECT_LIFETIME
    assert timedelta(days=20) < version.expires_at - now < timedelta(days=21)


@pytest.mark.parametrize("referenced", [False, True], ids=["exported", "referenced"])
def test_a_kept_version_with_no_live_hold_past_its_expiry_is_kept_again_from_ais_copy(
    store, tmp_path: Path, referenced
):
    """A component kept the imported version, then released it, and its expiry passed: the
    gate fails the pair as `kept_expired`, and the backfill keeps it in place from `ai`'s copy
    for `cited-frames`."""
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
    assert _gate_classes(store, rig, export) == {"kept_expired": 1}
    inventory = [export.pairs[0].pair] if referenced else []

    backfill = _backfill(store, rig, ai, export=export, inventory=inventory)

    assert _done(backfill) == [("backfilled", "kept")]
    assert backfill.failed == 0
    with store.transaction() as tx:
        holds = v2.live_holds(tx, imported)
    assert {(h.holder_kind, h.holder_id) for h in holds} == {("pin", "cited-frames")}
    assert _gate_classes(store, rig, export) == {"kept": 1}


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


@pytest.mark.parametrize("reencoded", [False, True])
def test_a_rerun_places_again_the_working_object_an_unexpired_import_lost(
    store, tmp_path: Path, monkeypatch, reencoded
):
    """The row is unexpired but one of its working objects has gone: the import writes it back
    and keeps the row's expiry, which the names' first registration already bounds. Written
    with the recorded bytes, the files keep their names. Written with other bytes, as an
    encoder upgrade does, they go under new names, which the row then records. The backfill
    then keeps the version, and the gate passes the pair."""
    rig = _rig(store, tmp_path)
    ai, export, imported = _imported(store, rig, tmp_path)
    version, _ = _version(store, imported)
    lost = rig.files.objects.root / version.files["csv"].object_name
    lost.unlink()
    assert _gate_classes(store, rig, export) == {"objects_missing": 1}
    if reencoded:
        encode = cited_frames.kept_files

        def other_bytes(frame):
            # Nothing in the run reads the rows back from the kept files.
            return {file_format: data + b"\n" for file_format, data in encode(frame).items()}

        monkeypatch.setattr(cited_frames, "kept_files", other_bytes)

    action, _, _ = cited_frames._import(
        store,
        (_OLD, export.pairs[0].content_version),
        snapshots=LiveSnapshotReader(store=store, facts_stamp=NO_FACTS),
        pinned=rig.files.pinned,
        working=rig.files.objects,
        working_writes=rig.files.objects,
        ai_frames=ai,
        dry_run=False,
    )

    assert action is cited_frames.Action.PLACED_AGAIN
    again, _ = _version(store, imported)
    if reencoded:
        assert again.files["csv"].object_name != version.files["csv"].object_name
        assert again.build_token != version.build_token
    else:
        assert again.files == version.files
    for recorded in again.files.values():
        data = (rig.files.objects.root / recorded.object_name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == recorded.sha256
    assert again.kept_at is None and again.expires_at == version.expires_at
    assert_expiry_within_working_objects(store, imported)
    assert _done(_backfill(store, rig, ai, export=export)) == [("kept", "kept")]
    assert _gate_classes(store, rig, export) == {"kept": 1}


def test_a_takedown_between_registration_and_import_answers_withdrawn(
    store, tmp_path: Path, monkeypatch
):
    """The imported row expired, so the rerun places its files again. The takedown lands after
    the names are registered and before they are written: the create meets a tombstone, the
    import is refused as `withdrawn`, and the pair, whose v1 record the takedown revoked, ends
    excluded as `revoked`, as the gate classes it."""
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

    assert _done(backfill) == [("withdrawn", "revoked")]
    assert backfill.failed == 0
    assert rig.files.objects.live_names(f"{imported}/") == []
    assert _gate_classes(store, rig, export) == {"revoked": 1}


def test_a_pair_revoked_during_its_import_is_left_unmapped(store, tmp_path: Path, monkeypatch):
    """A v1 takedown of the pair alone lands after its files are placed and before the version is
    stored, so the import stores neither the version nor the map row."""
    rig = _rig(store, tmp_path)
    old, imported = _pin(store, rig, target=_other_dataset(rig), principals=(), pinned=False)
    place = cited_frames.place_kept_files

    def revoked_first(*args, **kwargs):
        _sql(
            "INSERT INTO datasets.version_revocation (subject_id, content_version, reason, "
            "revoked_at) VALUES (%s, %s, 'licence', now())",
            _OLD,
            old,
        )
        return place(*args, **kwargs)

    monkeypatch.setattr(cited_frames, "place_kept_files", revoked_first)

    run = _backfill(store, rig, _ai_copy(rig, old), export=_export((_OLD, old, _SERVED)))

    assert _done(run) == [("revoked", "revoked")]
    assert _sql("SELECT 1 FROM datasets.v2_version WHERE id = %s", imported) == []
    assert _sql("SELECT 1 FROM datasets.pinned_version_map") == []


@pytest.mark.parametrize("withdrawn", ["before_the_run", "at_registration", "at_staging"])
def test_an_import_of_a_withdrawn_cv_maps_the_pair_and_revokes_its_v1_record(
    store, tmp_path: Path, monkeypatch, withdrawn
):
    """A conversation pair whose rows mint a `cv_` withdrawn before the run, at the names'
    registration, or at the staging write is refused as `withdrawn`, and the pair gets its map
    row and its v1 revocation, so v1 refuses it and the gate excludes it as `revoked`."""
    rig = _rig(store, tmp_path)
    target = _other_dataset(rig)
    old, imported = _pin(store, rig, target=target, principals=(), pinned=False)
    ai = _ai_copy(rig, old)
    export = _export((_OLD, old, _SERVED))

    def withdraw() -> None:
        _sql(
            "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) "
            "VALUES (%s, 'test', 'licence')",
            imported,
        )

    if withdrawn == "before_the_run":
        withdraw()
    elif withdrawn == "at_registration":
        register = cited_frames.register_working

        def withdrawn_first(*args, **kwargs):
            withdraw()
            return register(*args, **kwargs)

        monkeypatch.setattr(cited_frames, "register_working", withdrawn_first)
    else:
        place = cited_frames.place_kept_files

        def tombstoned_first(reads, writes, files, encoded, grant):
            # A takedown's withdrawal, then its tombstones under the registered names.
            withdraw()
            for recorded in files.values():
                rig.files.objects.tombstone(recorded.object_name)
            return place(reads, writes, files, encoded, grant)

        monkeypatch.setattr(cited_frames, "place_kept_files", tombstoned_first)

    backfill = _backfill(store, rig, ai, export=export)

    assert _done(backfill) == [("withdrawn", "revoked")]
    with store.transaction() as tx:
        mapping = pinned_map.get_pinned_mapping(tx, _OLD, old)
        row = v2.get_version(tx, imported)
    assert mapping == pinned_map.PinnedMapping(_OLD, old, target, imported, "rows_equal")
    assert row is None
    state = LiveSnapshotReader(store=store, facts_stamp=NO_FACTS).read_version_state(_OLD, old)
    assert state is None or state.revocation is not None


@pytest.mark.parametrize("block", ["stands", "lifted"])
def test_a_frame_of_a_dataset_with_a_block_is_imported_only_once_accepted_by_name(
    store, tmp_path: Path, monkeypatch, block
):
    """A takedown of another version blocked the dataset, so a pair whose rows would make a new
    version of it is refused by name with nothing staged, after a lift too, and is imported once
    the operator accepts that pair."""
    rig = _rig(store, tmp_path)
    target = _other_dataset(rig)
    old, imported = _pin(store, rig, target=target, principals=(), pinned=False)
    ai = _ai_copy(rig, old)
    export = _export((_OLD, old, _SERVED))
    _sql(
        "INSERT INTO datasets.dataset_block (dataset_id, version_id, reason_code, set_by) "
        "VALUES (%s, %s, 'version_withdrawn', 'ops')",
        target,
        "cv_" + "8" * 32,
    )
    if block == "lifted":
        _sql(
            "UPDATE datasets.dataset_block SET lifted_at = now(), lifted_by = 'ops', "
            "lift_reason = 'corrected'"
        )
    staged = _files(rig.files.objects.root)
    lines: list[dict[str, object]] = []
    monkeypatch.setattr(
        cited_frames, "emit", lambda event, **fields: lines.append(fields | {"event": event})
    )

    for dry in (True, False):
        run = _backfill(store, rig, ai, export=export, dry_run=dry)
        lines.clear()
        assert (
            cited_frames.report_backfill(
                run, dry_run=dry, ai_bucket="ai", conversation_export="e.jsonl"
            )
            == 1
        )
        assert (
            lines[0].items()
            >= {
                "event": "datasets_cited_frame_skipped",
                "subject_id": _OLD,
                "content_version": old,
                "action": "dataset_blocked",
                "dataset": target,
                "blocked_by": [{"dataset": target, "version": "cv_" + "8" * 32, "block": block}],
            }.items()
        )

    assert _files(rig.files.objects.root) == staged
    assert _sql("SELECT count(*) FROM datasets.v2_version WHERE id = %s", imported) == [(0,)]
    (pair,) = _backfill(
        store, rig, ai, export=export, accept_blocked={(_OLD, old): "no withdrawn value"}
    ).pairs
    assert pair.judged.gate_class.value == "kept"


@pytest.mark.parametrize("command", ["migrate-pins", "backfill-cited-frames"])
def test_a_takedown_of_the_kept_version_revokes_its_pair_though_it_blocks_the_dataset(
    store, tmp_path: Path, monkeypatch, command
):
    """The takedown of the version a pair would be kept as commits between the run's first read
    and its write. The run sees the block, and still maps the pair and revokes it, so v1 stops
    serving the withdrawn rows."""
    rig = _rig(store, tmp_path)
    target = _other_dataset(rig)
    pins = {} if command == "migrate-pins" else {"principals": (), "pinned": False}
    old, kept = _pin(store, rig, target=target, **pins)
    refusal = keeping.import_refusal

    def after_the_takedown(tx, dataset_id, **named):
        monkeypatch.setattr(keeping, "import_refusal", refusal)
        _sql(
            "INSERT INTO datasets.withdrawal (version_id, reason, withdrawn_by) "
            "VALUES (%s, 'licence', 'ops')",
            kept,
        )
        _sql(
            "INSERT INTO datasets.dataset_block (dataset_id, version_id, reason_code, set_by) "
            "VALUES (%s, %s, 'version_withdrawn', 'ops')",
            dataset_id,
            kept,
        )
        return refusal(tx, dataset_id, **named)

    monkeypatch.setattr(keeping, "import_refusal", after_the_takedown)

    if command == "migrate-pins":
        (left,) = _migrate(store, rig).skipped
        assert left.outcome.value == "withdrawn"
    else:
        run = _backfill(store, rig, _ai_copy(rig, old), export=_export((_OLD, old, _SERVED)))
        assert [pair.action.value for pair in run.pairs] == ["withdrawn"]

    with store.transaction() as tx:
        mapping = pinned_map.get_pinned_mapping(tx, _OLD, old)
    assert mapping is not None and mapping.new_version == kept
    assert _sql("SELECT subject_id, content_version FROM datasets.version_revocation") == [
        (_OLD, old)
    ]


@pytest.mark.parametrize("case", ["requested", "served", "aged_out"])
def test_a_pair_a_live_reference_names_is_imported_whatever_the_export_says(
    store, tmp_path: Path, case
):
    """A live share slot names the pair, and the export lists it too. No pin keeps it, so the
    run imports it and keeps it, and the export's exclusions do not reach it: a pair only a
    card's write requested, or whose v1 locations aged out, is kept from `ai`'s copy."""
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

    assert _done(backfill) == [("imported", "kept")]
    assert backfill.failed == 0
    with store.transaction() as tx:
        mapping = pinned_map.get_pinned_mapping(tx, _OLD, old)
    assert mapping is not None and mapping.new_version == imported
    assert _gate_classes(store, rig, export, references=[(_OLD, old)]) == {"kept": 1}


def test_a_referenced_pair_with_no_v1_record_stays_unresolved(store, tmp_path: Path):
    rig = _rig(store, tmp_path)
    old, _ = _pin(store, rig, target=_other_dataset(rig), principals=(), pinned=False)
    pair = (_OLD, "cv_" + "6" * 32)
    before = _state()

    backfill = _backfill(
        store, rig, _ai_copy(rig, old), inventory=[pair], export=_export((*pair, _SERVED))
    )

    assert _done(backfill) == [("no_manifest_facts", "unresolved")]
    assert backfill.failed == 1
    assert _state() == before


def test_a_referenced_pair_the_next_export_drops_stays_kept(store, tmp_path: Path):
    """Run 1 keeps a pair a live reference and the export both name. Run 2's export omits
    it, and the reference alone finds it kept, as the gate does."""
    rig = _rig(store, tmp_path)
    old, imported = _pin(store, rig, target=_other_dataset(rig), principals=(), pinned=False)
    ai = _ai_copy(rig, old)
    inventory = [(_OLD, old)]
    first = _backfill(store, rig, ai, inventory=inventory, export=_export((_OLD, old, _SERVED)))
    assert _done(first) == [("imported", "kept")]

    second = _backfill(store, rig, ai, inventory=inventory, export=_export())

    assert _done(second) == [("none", "kept")]
    assert second.failed == 0
    from tests.apis.maintenance.test_cited_gate_live import _gate

    gate = _gate(store, rig, references=inventory, export=_export())
    assert [(j.content_version, j.gate_class.value) for j in gate.judged] == [(old, "kept")]
    with store.transaction() as tx:
        mapping = pinned_map.get_pinned_mapping(tx, _OLD, old)
    assert mapping is not None and mapping.new_version == imported


@dataclass(frozen=True)
class _Inputs:
    """What a scenario hands the backfill and the gate alike."""

    ai: DirectoryObjects
    inventory: tuple[CitingReference | tuple[str, str], ...] = ()
    export: ConversationExport | None = None
    gone: tuple[str, ...] = ()


def _empty_ai(tmp_path: Path) -> DirectoryObjects:
    return DirectoryObjects(tmp_path / "empty-ai")


def _lost_pin(store, rig: _Rig, tmp_path: Path) -> _Inputs:
    old, _ = _pin(store, rig, target=_other_dataset(rig), pinned=False)
    return _Inputs(ai=_ai_copy(rig, old))


def _migrated_pin(store, rig: _Rig, tmp_path: Path) -> _Inputs:
    _pin(store, rig, target=_other_dataset(rig))
    _migrate(store, rig)
    return _Inputs(ai=_empty_ai(tmp_path))


def _ai_object_missing(store, rig: _Rig, tmp_path: Path) -> _Inputs:
    _pin(store, rig, target=_other_dataset(rig), pinned=False)
    return _Inputs(ai=_empty_ai(tmp_path))


def _rows_unproven(store, rig: _Rig, tmp_path: Path) -> _Inputs:
    old, _ = _pin(store, rig, target=_other_dataset(rig), pinned=False)
    return _Inputs(ai=_ai_copy(rig, old, drop_rows=1))


def _pinned_in_apis(store, rig: _Rig, tmp_path: Path) -> _Inputs:
    old, _ = _pin(store, rig, target=_other_dataset(rig))
    return _Inputs(ai=_ai_copy(rig, old))


def _second_dataset(store, rig: _Rig, tmp_path: Path) -> _Inputs:
    _pin(store, rig, target=_other_dataset(rig))
    _migrate(store, rig)
    _pin(store, rig, target=rig.dataset, subject=_OLD_B)
    return _Inputs(ai=_empty_ai(tmp_path))


def _kept_object_gone(store, rig: _Rig, tmp_path: Path) -> _Inputs:
    _, kept = _pin(store, rig, target=_other_dataset(rig))
    _migrate(store, rig)
    (rig.files.pinned.root / kept_name(store, kept)).unlink()
    return _Inputs(ai=_empty_ai(tmp_path))


def _kept_pin_expired(store, rig: _Rig, tmp_path: Path) -> _Inputs:
    old, kept = _pin(store, rig, target=_other_dataset(rig))
    _migrate(store, rig)
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 hour' WHERE id = %s", kept
    )
    _sql("UPDATE datasets.hold SET released_at = now() WHERE version_id = %s", kept)
    return _Inputs(ai=_ai_copy(rig, old))


def _inventory_mix(store, rig: _Rig, tmp_path: Path) -> _Inputs:
    old, _ = _pin(store, rig, target=_other_dataset(rig))
    _migrate(store, rig)
    ((built,),) = _sql("SELECT id FROM datasets.v2_version WHERE dataset_id = %s", rig.dataset)
    return _Inputs(
        ai=_empty_ai(tmp_path),
        inventory=(
            (_OLD, old),
            (rig.dataset, built),
            ("ops_" + "5" * 32, "ocv_" + "5" * 32),
            ("spec_" + "4" * 32, "cv_" + "4" * 32),
        ),
    )


def _orphan_pin_referenced(store, rig: _Rig, tmp_path: Path) -> _Inputs:
    old, _ = _pin(
        store,
        rig,
        target=_other_dataset(rig),
        principals=(("presentation_draft", f"presentation:{_COMPONENT}"),),
    )
    return _Inputs(ai=_empty_ai(tmp_path), inventory=((_OLD, old),), gone=(_COMPONENT,))


def _orphan_pin_alone(store, rig: _Rig, tmp_path: Path) -> _Inputs:
    _pin(
        store,
        rig,
        target=_other_dataset(rig),
        principals=(("presentation_draft", f"presentation:{_COMPONENT}"),),
    )
    return _Inputs(ai=_empty_ai(tmp_path), gone=(_COMPONENT,))


def _orphan_pin_exported_aged_out(store, rig: _Rig, tmp_path: Path) -> _Inputs:
    old, _ = _pin(
        store,
        rig,
        target=_other_dataset(rig),
        principals=(("presentation_draft", f"presentation:{_COMPONENT}"),),
        pinned=False,
    )
    _sql(
        "UPDATE datasets.artifact_location SET tier = 'working', bucket = 'working', "
        "stored_at = now() - interval '31 days'"
    )
    return _Inputs(ai=_empty_ai(tmp_path), export=_export((_OLD, old, _SERVED)), gone=(_COMPONENT,))


def _unmapped_referenced(store, rig: _Rig, tmp_path: Path) -> _Inputs:
    old, _ = _pin(store, rig, target=_other_dataset(rig))
    _sql("DELETE FROM datasets.id_map WHERE old_id = %s", _OLD)
    return _Inputs(ai=_empty_ai(tmp_path), inventory=((_OLD, old),))


def _card_aged_out(*, mapped: bool = True):
    """A card head and the export name a pair no pin holds and whose frames are gone."""

    def scenario(store, rig: _Rig, tmp_path: Path) -> _Inputs:
        old, _ = _pin(store, rig, target=_other_dataset(rig), principals=(), pinned=False)
        _sql(
            "UPDATE datasets.artifact_location SET tier = 'working', bucket = 'working', "
            "stored_at = now() - interval '31 days'"
        )
        if not mapped:
            _sql("DELETE FROM datasets.id_map WHERE old_id = %s", _OLD)
        return _Inputs(
            ai=_empty_ai(tmp_path),
            inventory=(CitingReference((_OLD, old), Holder(kind="component", id=_COMPONENT)),),
            export=_export((_OLD, old, _SERVED)),
        )

    return scenario


def _exported(roles: frozenset[Role] = _SERVED, *, referenced: bool = False, aged: bool = False):
    def scenario(store, rig: _Rig, tmp_path: Path) -> _Inputs:
        old, _ = _pin(store, rig, target=_other_dataset(rig), principals=(), pinned=False)
        if aged:
            _sql(
                "UPDATE datasets.artifact_location SET tier = 'working', bucket = 'working', "
                "stored_at = now() - interval '31 days'"
            )
        return _Inputs(
            ai=_ai_copy(rig, old),
            inventory=((_OLD, old),) if referenced else (),
            export=_export((_OLD, old, roles)),
        )

    return scenario


def _never_served(store, rig: _Rig, tmp_path: Path) -> _Inputs:
    old, _ = _pin(store, rig, target=_other_dataset(rig), principals=(), pinned=False)
    return _Inputs(ai=_ai_copy(rig, old), export=_export((_OLD, "cv_" + "6" * 32, _SERVED)))


def _referenced_no_record(store, rig: _Rig, tmp_path: Path) -> _Inputs:
    old, _ = _pin(store, rig, target=_other_dataset(rig), principals=(), pinned=False)
    pair = (_OLD, "cv_" + "6" * 32)
    return _Inputs(ai=_ai_copy(rig, old), inventory=(pair,), export=_export((*pair, _SERVED)))


def _reference_alone(store, rig: _Rig, tmp_path: Path) -> _Inputs:
    old, _ = _pin(store, rig, target=_other_dataset(rig), principals=(), pinned=False)
    return _Inputs(ai=_empty_ai(tmp_path), inventory=((_OLD, old),))


def _after_import(change: Callable[[LiveDatasetStore, _Rig, str], None], *, referenced=False):
    """A scenario over a pair the backfill imported, then `change` applied to its version."""

    def scenario(store, rig: _Rig, tmp_path: Path) -> _Inputs:
        ai, export, imported = _imported(store, rig, tmp_path)
        change(store, rig, imported)
        inventory = (export.pairs[0].pair,) if referenced else ()
        return _Inputs(ai=ai, inventory=inventory, export=export)

    return scenario


def _expire(store, rig: _Rig, imported: str) -> None:
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 hour' WHERE id = %s",
        imported,
    )
    _sql(
        "UPDATE datasets.version_write SET registered_at = now() - interval '31 days' "
        "WHERE version_id = %s",
        imported,
    )


def _expire_while_kept(store, rig: _Rig, imported: str) -> None:
    _expire(store, rig, imported)
    with store.transaction() as tx:
        v2.insert_hold(tx, version_id=imported, holder_kind="component", holder_id=_COMPONENT)


def _keep_then_release(store, rig: _Rig, imported: str) -> None:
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


def _lose_csv(store, rig: _Rig, imported: str) -> None:
    version, _ = _version(store, imported)
    (rig.files.objects.root / version.files["csv"].object_name).unlink()


def _tombstone_csv(store, rig: _Rig, imported: str) -> None:
    version, _ = _version(store, imported)
    assert rig.files.objects.tombstone(version.files["csv"].object_name)


def _unchanged(store, rig: _Rig, imported: str) -> None:
    pass


def _imported_then_unexported(store, rig: _Rig, tmp_path: Path) -> _Inputs:
    old, _ = _pin(store, rig, target=_other_dataset(rig), principals=(), pinned=False)
    ai = _ai_copy(rig, old)
    inventory = ((_OLD, old),)
    _backfill(store, rig, ai, inventory=inventory, export=_export((_OLD, old, _SERVED)))
    return _Inputs(ai=ai, inventory=inventory, export=_export())


_SCENARIOS: dict[str, Callable[[LiveDatasetStore, _Rig, Path], _Inputs]] = {
    "lost-pin": _lost_pin,
    "migrated-pin": _migrated_pin,
    "ai-object-missing": _ai_object_missing,
    "rows-unproven": _rows_unproven,
    "pinned-in-apis": _pinned_in_apis,
    "second-dataset": _second_dataset,
    "kept-object-gone": _kept_object_gone,
    "kept-pin-expired": _kept_pin_expired,
    "inventory-mix": _inventory_mix,
    "orphan-pin-referenced": _orphan_pin_referenced,
    "orphan-pin-alone": _orphan_pin_alone,
    "orphan-pin-exported-aged-out": _orphan_pin_exported_aged_out,
    "unmapped-referenced": _unmapped_referenced,
    "conversation-only": _exported(),
    "requested-only": _exported(frozenset({Role.REQUESTED})),
    "aged-out": _exported(aged=True),
    "card-aged-out": _card_aged_out(),
    "card-aged-out-unmapped": _card_aged_out(mapped=False),
    "never-served": _never_served,
    "referenced-requested": _exported(frozenset({Role.REQUESTED}), referenced=True),
    "referenced-aged-out": _exported(referenced=True, aged=True),
    "referenced-no-record": _referenced_no_record,
    "reference-alone": _reference_alone,
    "import-expired": _after_import(_expire),
    "import-expired-referenced": _after_import(_expire, referenced=True),
    "import-expired-keep-in-flight": _after_import(_expire_while_kept),
    "import-kept-then-expired": _after_import(_keep_then_release),
    "import-lost-object": _after_import(_lose_csv),
    "import-tombstoned-object": _after_import(_tombstone_csv),
    "import-unchanged": _after_import(_unchanged),
    "imported-then-unexported": _imported_then_unexported,
}


@pytest.mark.parametrize("scenario", list(_SCENARIOS))
def test_the_backfill_ends_each_pair_in_the_class_the_gate_gives_it(
    store, tmp_path: Path, scenario
):
    from tests.apis.maintenance.test_cited_gate_live import _gate

    rig = _rig(store, tmp_path)
    inputs = _SCENARIOS[scenario](store, rig, tmp_path)

    backfill = _backfill(
        store,
        rig,
        inputs.ai,
        gone=inputs.gone,
        inventory=inputs.inventory,
        export=inputs.export,
    )
    gate = _gate(
        store,
        rig,
        export=inputs.export or _export(),
        references=inputs.inventory,
        gone=inputs.gone,
        ai=inputs.ai,
    )

    assert [pair.judged for pair in backfill.pairs] == gate.judged


def test_a_pair_only_a_dead_pin_and_the_export_name_is_excluded_as_the_export_alone_would_be(
    store, tmp_path: Path
):
    """A pin whose holders are gone cites nothing, so the export's exclusions apply to its pair."""
    from tests.apis.maintenance.test_cited_gate_live import _classes, _gate

    rig = _rig(store, tmp_path)
    inputs = _orphan_pin_exported_aged_out(store, rig, tmp_path)

    backfill = _backfill(store, rig, inputs.ai, gone=inputs.gone, export=inputs.export)
    gate = _gate(store, rig, export=inputs.export, gone=inputs.gone, ai=inputs.ai)

    assert _classes(gate) == {"aged_out": 1}
    assert backfill.failed == 0 and gate.failed == 0
