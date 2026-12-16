"""`datasets-maintenance admin cited-frames-gate` (`dfo_apis.maintenance.cited_gate`) over a
migrated Postgres clone: each pair a pin, a live reference or the conversation export cites
passes, is excluded by rule, or fails the gate. Pins are made as `test_pin_migration_live` makes
them. Buckets are directories."""

from __future__ import annotations

import os
from collections.abc import Collection, Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest

from dfo_apis.maintenance.cited_gate import CitedGate, GateClass, cited_frames_gate
from dfo_apis.maintenance.conversation_export import ConversationExport
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.dataset_records.snapshot import NO_FACTS, LiveSnapshotReader
from tests.apis.maintenance.test_pin_migration_live import (
    _OLD,
    _migrate,
    _other_dataset,
    _pin,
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
    references: Collection[tuple[str, str]] = (),
    gone: Collection[str] = (),
) -> CitedGate:
    return cited_frames_gate(
        store,
        snapshots=LiveSnapshotReader(store=store, facts_stamp=NO_FACTS),
        pinned=rig.files.pinned,
        working=rig.files.objects,
        missing_components=lambda ids: [i for i in ids if i in gone],
        references=references,
        export=export,
    )


def _classes(gate: CitedGate) -> dict[str, int]:
    return {gate_class.value: n for gate_class, n in gate.classes.items() if n}


def test_a_kept_pin_whose_object_has_gone_fails_the_gate_naming_the_object(store, tmp_path: Path):
    rig = _rig(store, tmp_path)
    old, kept = _pin(store, rig, target=_other_dataset(rig))
    _migrate(store, rig)
    assert _classes(_gate(store, rig)) == {"kept": 1}
    csv = rig.files.pinned.root / f"{kept}/kept/data.csv"
    csv.unlink()

    gate = _gate(store, rig)

    assert _classes(gate) == {"objects_missing": 1}
    assert gate.failed == 1
    ((failing),) = gate.failing
    assert (failing.content_version, failing.gate_class) == (old, GateClass.OBJECTS_MISSING)
    assert f"{kept}/kept/data.csv" in failing.detail


def test_a_kept_version_with_no_live_hold_past_its_expiry_fails_the_gate(store, tmp_path: Path):
    """Its holds ended and its expiry passed, so the expiry passes mark it and delete its
    objects. A live hold, or an expiry still ahead, passes it."""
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
    assert _classes(_gate(store, rig)) == {"kept": 1}


@pytest.mark.parametrize(
    ("pinned", "principals", "aged", "gate_class"),
    [
        (True, None, False, GateClass.PINNED_IN_APIS),
        (False, None, False, GateClass.UNRESOLVED),
        (False, (), False, GateClass.UNRESOLVED),
        (False, None, True, GateClass.UNRESOLVED),
        (False, (), True, GateClass.UNRESOLVED),
    ],
    ids=[
        "pin-left-for-migrate-pins",
        "pin-lost-in-apis",
        "reference-alone",
        "pin-aged-out",
        "reference-aged-out",
    ],
)
def test_an_inventory_pair_the_backfill_never_saw_fails_the_gate(
    store, tmp_path: Path, pinned, principals, aged, gate_class
):
    """A pin or a live reference cites its pair whatever its v1 locations: with none servable
    and no map row, the pair fails, where the export alone would exclude it as `aged_out`."""
    rig = _rig(store, tmp_path)
    kwargs = {} if principals is None else {"principals": principals}
    old, _ = _pin(store, rig, target=_other_dataset(rig), pinned=pinned, **kwargs)
    if aged:
        _sql(
            "UPDATE datasets.artifact_location SET tier = 'working', bucket = 'working', "
            "stored_at = now() - interval '31 days'"
        )

    gate = _gate(store, rig, references=[(_OLD, old)])

    assert _classes(gate) == {gate_class.value: 1}
    assert [(j.content_version, j.gate_class) for j in gate.failing] == [(old, gate_class)]


def test_derived_frames_and_v2_versions_pass_or_are_excluded_without_reads(store, tmp_path: Path):
    rig = _rig(store, tmp_path)
    response = rig.post()
    assert response.status_code in (200, 201), response.text
    built = response.json()["id"]

    gate = _gate(
        store, rig, references=[(rig.dataset, built), ("ops_" + "5" * 32, "ocv_" + "5" * 32)]
    )

    assert _classes(gate) == {"v2_version": 1, "derived_frame": 1}
    assert gate.failed == 0
