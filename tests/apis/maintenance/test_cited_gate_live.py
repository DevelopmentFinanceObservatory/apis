"""`datasets-maintenance admin cited-frames-gate` (`dfo_apis.maintenance.cited_gate`) over a
migrated Postgres clone: each pair a pin, a live reference or the conversation export cites
passes, is excluded by rule, or fails the gate. Pins are made as `test_pin_migration_live` makes
them. Buckets are directories."""

from __future__ import annotations

import os
from collections.abc import Collection, Iterator, Mapping
from datetime import UTC, datetime
from pathlib import Path

import pytest

from dfo_apis.datasets.serving.builds.keeping import Holder
from dfo_apis.datasets.serving.builds.share_holds import slot_holder
from dfo_apis.maintenance.cited_gate import (
    CitedGate,
    CitingReference,
    GateClass,
    Sources,
    cited_frames_gate,
    classify,
)
from dfo_apis.maintenance.conversation_export import ConversationExport, Role
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.dataset_records.snapshot import NO_FACTS, LiveSnapshotReader
from dfo_data_tools.platform.telemetry.job_output import key_digest
from tests.apis.datasets.serving.builds._support import DirectoryObjects
from tests.apis.maintenance._holder_guide import holder_queries
from tests.apis.maintenance.test_pin_migration_live import (
    _COMPONENT,
    _OLD,
    _PRINCIPAL,
    _migrate,
    _other_dataset,
    _pin,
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
_NO_EXPORT = ConversationExport(
    object_name="exports/conversation-frames/v1/20261215T090000Z.jsonl",
    generated_at=datetime(2026, 12, 15, tzinfo=UTC),
    pairs=(),
)


@pytest.fixture
def store() -> Iterator[LiveDatasetStore]:
    pool = ConnectionPool(connect=connect_live_as(_RUNTIME) if _RUNTIME else connect_live, size=6)
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


def _gate(
    store: LiveDatasetStore,
    rig: _Rig,
    *,
    export: ConversationExport = _NO_EXPORT,
    references: Collection[CitingReference | tuple[str, str]] = (),
    gone: Collection[str] = (),
    ai: DirectoryObjects | None = None,
    accepts: Mapping[tuple[str, str], str] | None = None,
) -> CitedGate:
    """The gate over the rig's buckets and `ai`'s frame bucket `ai`, by default the directory
    `test_cited_frames_live._ai_copy` writes `ai`'s copy to, with the operator's `accepts`."""
    return cited_frames_gate(
        store,
        snapshots=LiveSnapshotReader(store=store, facts_stamp=NO_FACTS),
        pinned=rig.files.pinned,
        working=rig.files.objects,
        ai_frames=DirectoryObjects(rig.files.objects.root.parent / "ai") if ai is None else ai,
        missing_components=lambda ids: [i for i in ids if i in gone],
        references=references,
        export=export,
        accepts=accepts or {},
    )


def _classes(gate: CitedGate) -> dict[str, int]:
    return {gate_class.value: n for gate_class, n in gate.classes.items() if n}


def test_a_kept_pin_whose_object_has_gone_fails_the_gate_naming_the_object(store, tmp_path: Path):
    rig = _rig(store, tmp_path)
    old, kept = _pin(store, rig, target=_other_dataset(rig))
    _migrate(store, rig)
    assert _classes(_gate(store, rig)) == {"kept": 1}
    name = kept_name(store, kept)
    csv = rig.files.pinned.root / name
    csv.unlink()

    gate = _gate(store, rig)

    assert _classes(gate) == {"objects_missing": 1}
    assert gate.failed == 1
    ((failing),) = gate.failing
    assert (failing.content_version, failing.gate_class) == (old, GateClass.OBJECTS_MISSING)
    assert name in failing.detail


@pytest.mark.parametrize("withdrawn", ["own", "input", "unstored"])
def test_a_kept_pair_whose_version_or_an_input_is_withdrawn_fails_the_gate(
    store, tmp_path: Path, withdrawn
):
    """A withdrawal of the kept version, or one it inherits from its input, makes its reads
    answer `410` while the v1 record is not revoked: the pair fails as `withdrawn`. So does a
    map row naming a withdrawn version that has no row."""
    rig = _rig(store, tmp_path)
    target = _other_dataset(rig)
    old, kept = _pin(store, rig, target=target)
    if withdrawn == "unstored":
        _sql(
            "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) "
            "VALUES (%s, 'test', 'licence')",
            kept,
        )
        _sql(
            "INSERT INTO datasets.pinned_version_map (old_dataset, old_version, dataset_id, "
            "new_version, support) VALUES (%s, %s, %s, %s, 'rows_equal')",
            _OLD,
            old,
            target,
            kept,
        )
        gate = _gate(store, rig)
        assert [(j.content_version, j.gate_class) for j in gate.failing] == [
            (old, GateClass.WITHDRAWN)
        ]
        return
    _migrate(store, rig)
    taken = kept
    if withdrawn == "input":
        response = rig.post()
        assert response.status_code in (200, 201), response.text
        taken = response.json()["id"]
        _sql(
            "UPDATE datasets.v2_version SET inputs = jsonb_build_object('aid', %s::text) "
            "WHERE id = %s",
            taken,
            kept,
        )
    assert _classes(_gate(store, rig)) == {"kept": 1}
    _sql(
        "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason, withdrawn_at) "
        "VALUES (%s, 'test', 'licence', now())",
        taken,
    )
    if withdrawn == "input":
        # The row the takedown of the input writes for the version derived from it.
        _sql(
            "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) "
            "VALUES (%s, %s, 'licence')",
            kept,
            f"lineage:{taken}",
        )

    gate = _gate(store, rig)

    assert [(j.content_version, j.gate_class) for j in gate.failing] == [(old, GateClass.WITHDRAWN)]


def test_a_kept_version_with_no_live_hold_fails_the_gate(store, tmp_path: Path):
    """Its holds ended and its expiry passed, so the expiry passes mark it and delete its
    objects. A live hold passes it. With its expiry ahead and no live hold, it is kept for
    no citer and fails as `kept_unheld`."""
    rig = _rig(store, tmp_path)
    old, kept = _pin(store, rig, target=_other_dataset(rig))
    _migrate(store, rig)
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 hour' WHERE id = %s",
        kept,
    )
    assert _classes(_gate(store, rig)) == {"kept": 1}
    _sql("UPDATE datasets.hold SET released_at = now() WHERE version_id = %s", kept)

    gate = _gate(store, rig)

    assert _classes(gate) == {"kept_expired": 1}
    assert [(j.content_version, j.gate_class) for j in gate.failing] == [
        (old, GateClass.KEPT_EXPIRED)
    ]
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() + interval '1 day' WHERE id = %s",
        kept,
    )
    unheld = _gate(
        store, rig, references=[CitingReference((_OLD, old), slot_holder("ShareAaa", 2))]
    )
    assert _classes(unheld) == {"kept_unheld": 1}
    (failing,) = unheld.failing
    assert f"share digest {key_digest('share', 'ShareAaa')} slot 2" in failing.detail
    assert f"component digest {key_digest('component', _COMPONENT)}" in failing.detail
    assert "ShareAaa" not in failing.detail and _COMPONENT not in failing.detail
    pin = holder_queries(digest=key_digest("pin", _PRINCIPAL))["datasets.artifact_reference"]
    assert _sql(pin) == [(_PRINCIPAL,)]


@pytest.mark.parametrize(
    ("pinned", "principals", "aged", "rule", "gate_class"),
    [
        (True, None, False, "cv2", GateClass.PINNED_IN_APIS),
        (True, None, False, "cv1", GateClass.PINNED_IN_APIS),
        (False, None, False, "cv2", GateClass.UNRESOLVED),
        (False, (), False, "cv2", GateClass.UNRESOLVED),
        (False, None, True, "cv2", GateClass.UNRESOLVED),
        (False, (), True, "cv2", GateClass.UNRESOLVED),
    ],
    ids=[
        "pin-left-for-migrate-pins",
        "pin-named-with-its-lineage-left-for-migrate-pins",
        "pin-lost-in-apis",
        "reference-alone",
        "pin-aged-out",
        "reference-aged-out",
    ],
)
def test_an_inventory_pair_the_backfill_never_saw_fails_the_gate(
    store, tmp_path: Path, pinned, principals, aged, rule, gate_class
):
    """A pin or a live share slot, here one that names no holder of its own, promises its pair
    whatever its v1 locations: with none servable and no map row, the pair fails, where a card
    head or the export alone would leave it `aged_out`."""
    rig = _rig(store, tmp_path)
    kwargs = {} if principals is None else {"principals": principals}
    old, _ = _pin(store, rig, target=_other_dataset(rig), pinned=pinned, rule=rule, **kwargs)
    if aged:
        _sql(
            "UPDATE datasets.artifact_location SET tier = 'working', bucket = 'working', "
            "stored_at = now() - interval '31 days'"
        )

    gate = _gate(store, rig, references=[(_OLD, old)])

    assert _classes(gate) == {gate_class.value: 1}
    assert [(j.content_version, j.gate_class) for j in gate.failing] == [(old, gate_class)]


_CARD = Holder(kind="component", id=_COMPONENT)
_AGED = (
    "UPDATE datasets.artifact_location SET tier = 'working', bucket = 'working', "
    "stored_at = now() - interval '31 days'"
)
_CSV_ONLY = """UPDATE datasets.version_artifact SET rendering = '{"format": "csv"}'"""
_FRAME1_ONLY = """UPDATE datasets.version_artifact SET rendering = '{"format": "frame1"}'"""
_UNMAPPED = "DELETE FROM datasets.id_map"


@pytest.mark.parametrize(
    ("holders", "pinned_by", "changes", "gate_class"),
    [
        ((_CARD,), (), (_AGED,), GateClass.AGED_OUT),
        ((_CARD,), (), (_AGED, _UNMAPPED), GateClass.AGED_OUT),
        ((_CARD,), (), (_CSV_ONLY,), GateClass.AGED_OUT),
        ((_CARD,), (), (_FRAME1_ONLY,), GateClass.UNRESOLVED),
        ((_CARD,), (), (), GateClass.UNRESOLVED),
        ((_CARD,), (), (_UNMAPPED,), GateClass.DATASET_UNMAPPED),
        ((_CARD,), (("pin", _PRINCIPAL),), (_AGED,), GateClass.UNRESOLVED),
        ((_CARD, slot_holder("ShareAaa", 2)), (), (_AGED,), GateClass.UNRESOLVED),
        ((slot_holder("ShareAaa", 2),), (), (_AGED, _UNMAPPED), GateClass.DATASET_UNMAPPED),
    ],
    ids=[
        "card",
        "card-unmapped",
        "card-with-a-pinned-csv",
        "card-with-a-pinned-frame1",
        "card-with-a-pinned-frame",
        "card-unmapped-with-a-pinned-frame",
        "card-and-pin",
        "card-and-slot",
        "slot-unmapped",
    ],
)
def test_a_pair_is_aged_out_once_nothing_promises_it_and_no_frame_of_it_exists(
    store, tmp_path: Path, holders, pinned_by, changes, gate_class
):
    rig = _rig(store, tmp_path)
    old, _ = _pin(store, rig, target=_other_dataset(rig), principals=pinned_by, pinned=False)
    for change in changes:
        _sql(change)

    gate = _gate(store, rig, references=[CitingReference((_OLD, old), own) for own in holders])

    assert _classes(gate) == {gate_class.value: 1}
    assert len(gate.failing) == (gate_class is not GateClass.AGED_OUT)


def test_an_aged_out_card_whose_frame_ai_keeps_is_not_excluded(store, tmp_path: Path):
    from tests.apis.maintenance.test_cited_frames_live import _ai_copy

    rig = _rig(store, tmp_path)
    old, _ = _pin(store, rig, target=_other_dataset(rig), principals=(), pinned=False)
    ai = _ai_copy(rig, old)
    _sql(_AGED)

    gate = _gate(store, rig, references=[CitingReference((_OLD, old), _CARD)], ai=ai)

    assert _classes(gate) == {"unresolved": 1}


def test_a_derived_frame_is_excluded_and_an_unkept_v2_version_fails(store, tmp_path: Path):
    """A live reference to a v2 version the backfill has not kept fails as `v2_version`, which
    the backfill can keep: its 30-day expiry would end the citation."""
    rig = _rig(store, tmp_path)
    response = rig.post()
    assert response.status_code in (200, 201), response.text
    built = response.json()["id"]

    gate = _gate(
        store, rig, references=[(rig.dataset, built), ("ops_" + "5" * 32, "ocv_" + "5" * 32)]
    )

    assert _classes(gate) == {"v2_version": 1, "derived_frame": 1}
    assert [(j.content_version, j.gate_class) for j in gate.failing] == [
        (built, GateClass.V2_VERSION)
    ]


@pytest.mark.parametrize("stored_key", ["csv", "data"])
def test_a_native_v2_version_whose_csv_or_named_parquet_has_gone_fails_the_gate(
    store, tmp_path: Path, stored_key
):
    """A read of the lost file fails: the live reference to the version fails the gate, as a
    mapped pair's would."""
    rig = _rig(store, tmp_path)
    response = rig.post()
    assert response.status_code in (200, 201), response.text
    built = response.json()["id"]
    ((name,),) = _sql(
        "SELECT files -> %s ->> 'object' FROM datasets.v2_version WHERE id = %s", stored_key, built
    )
    (rig.files.objects.root / name).unlink()

    gate = _gate(store, rig, references=[(rig.dataset, built)])

    assert [(j.content_version, j.gate_class) for j in gate.failing] == [
        (built, GateClass.OBJECTS_MISSING)
    ]


def _expired_native(rig: _Rig, *, kept: bool) -> str:
    """A native v2 version of the rig's dataset past its expiry, kept with no hold when
    `kept`, which route 10 answers `410` for."""
    response = rig.post()
    assert response.status_code in (200, 201), response.text
    built = response.json()["id"]
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 hour', "
        "kept_at = CASE WHEN %s THEN now() END WHERE id = %s",
        kept,
        built,
    )
    gone = rig.client.get(f"/v2/datasets/{rig.dataset}/versions/{built}")
    assert gone.status_code == 410, gone.text
    return built


@pytest.mark.parametrize("kept", [False, True], ids=["unkept", "kept-with-no-hold"])
def test_a_native_v2_version_past_its_expiry_fails_unless_accepted_by_name(
    store, tmp_path: Path, kept
):
    """Route 10 answers `410` for a version of its own dataset past its expiry, and no
    backfill restores it, since it has no v1 record: a live reference to it fails the gate as
    `v2_expired`. The operator's accept entry for the pair passes it by name, with its
    reason, and the backfill leaves it, failing it unless the same entry accepts it."""
    from tests.apis.maintenance.test_cited_frames_live import _backfill, _done

    rig = _rig(store, tmp_path)
    built = _expired_native(rig, kept=kept)

    gate = _gate(store, rig, references=[(rig.dataset, built)])

    assert _classes(gate) == {"v2_expired": 1}
    assert [(j.content_version, j.gate_class) for j in gate.failing] == [
        (built, GateClass.V2_EXPIRED)
    ]
    assert (gate.accepted, gate.unmatched_accepts) == ([], [])
    accepted = _gate(
        store,
        rig,
        references=[(rig.dataset, built)],
        accepts={(rig.dataset, built): "route 8 builds it again"},
    )
    assert (accepted.failing, accepted.unmatched_accepts) == ([], [])
    assert [
        (a.judged.content_version, a.judged.gate_class, a.reason) for a in accepted.accepted
    ] == [(built, GateClass.V2_EXPIRED, "route 8 builds it again")]
    backfill = _backfill(
        store, rig, DirectoryObjects(tmp_path / "empty-ai"), inventory=[(rig.dataset, built)]
    )
    assert _done(backfill) == [("none", "v2_expired")]
    assert (backfill.failed, backfill.accepted) == (1, [])
    accepted_backfill = _backfill(
        store,
        rig,
        DirectoryObjects(tmp_path / "empty-ai"),
        inventory=[(rig.dataset, built)],
        accepts={(rig.dataset, built): "route 8 builds it again"},
    )
    assert (accepted_backfill.failed, accepted_backfill.unmatched_accepts) == (0, [])
    assert [a.reason for a in accepted_backfill.accepted] == ["route 8 builds it again"]
    assert _sql("SELECT count(*) FROM datasets.hold WHERE version_id = %s", built) == [(0,)]


@pytest.mark.parametrize("named", ["absent-pair", "unkept-v2-version"])
def test_an_accept_entry_that_matches_no_v2_expired_pair_is_an_error(store, tmp_path: Path, named):
    """An accept entry passes only a `v2_expired` pair. One naming a pair the inventory lacks,
    or a pair in another class, is a stale list: the gate names it, and the pair it names
    keeps its class."""
    rig = _rig(store, tmp_path)
    response = rig.post()
    assert response.status_code in (200, 201), response.text
    built = response.json()["id"]
    pair = (rig.dataset, "cv_" + "7" * 32) if named == "absent-pair" else (rig.dataset, built)

    gate = _gate(
        store, rig, references=[(rig.dataset, built)], accepts={pair: "accepted last week"}
    )

    assert gate.accepted == []
    assert gate.unmatched_accepts == [(pair, "accepted last week")]
    assert [(j.content_version, j.gate_class) for j in gate.failing] == [
        (built, GateClass.V2_VERSION)
    ]


@pytest.mark.parametrize("kind", ["xlsx", "bundle"])
def test_a_kept_version_whose_prepared_file_has_gone_fails_the_gate_naming_it(
    store, tmp_path: Path, kind
):
    """A kept version needs every object its `files` record in the pinned bucket, so a
    recorded xlsx or bundle missing from it fails the pair as `objects_missing`, by name."""
    rig = _rig(store, tmp_path)
    old, kept = _pin(store, rig, target=_other_dataset(rig))
    _migrate(store, rig)
    name = f"{kept}/x.1/lost.{kind}"
    _sql(
        "UPDATE datasets.v2_version SET files = files || jsonb_build_object(%s::text, "
        "jsonb_build_object('object', %s::text, 'bytes', 1, 'sha256', %s::text)) WHERE id = %s",
        kind,
        name,
        "0" * 64,
        kept,
    )

    gate = _gate(store, rig)

    ((failing),) = gate.failing
    assert (failing.content_version, failing.gate_class) == (old, GateClass.OBJECTS_MISSING)
    assert name in failing.detail


@pytest.mark.parametrize("citer", ["orphan-pin", "requested-only"])
def test_a_pair_no_live_citer_names_is_excluded_before_any_version_row_is_read(
    store, tmp_path: Path, citer
):
    """The exclusion reads the v1 record's revocation and no version row, so the pair is
    classed over a store that refuses every transaction."""

    class NoVersionReads:
        def transaction(self, *, deadline: float | None = None):
            raise AssertionError("a version row was read")

    rig = _rig(store, tmp_path)
    named = (
        Sources(orphan_pin=True)
        if citer == "orphan-pin"
        else Sources(roles=frozenset({Role.REQUESTED}))
    )

    judged = classify(
        NoVersionReads(),
        (_OLD, "cv_" + "6" * 32),
        named,
        snapshots=LiveSnapshotReader(store=store, facts_stamp=NO_FACTS),
        pinned=rig.files.pinned,
        working=rig.files.objects,
        ai_frames=DirectoryObjects(tmp_path / "empty-ai"),
    )

    assert judged.gate_class is (
        GateClass.HOLDER_GONE if citer == "orphan-pin" else GateClass.REQUESTED_ONLY
    )
