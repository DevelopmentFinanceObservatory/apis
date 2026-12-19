"""`admin cited-frames-gate` over a migrated Postgres clone refuses a missing baseline: a live
pin of a dataset with no `spec_v1` row in an empty id map, and an inventory with no pair, fail
the gate. A live pin of one unmapped dataset beside mapped ones fails it too, and accepting
`dataset_unmapped` clears the pair but refuses a run that kept no pair (`nothing_proven`). Pins are made as `test_pin_migration_live` makes them."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from dfo_apis.maintenance.cited_gate import cited_frames_gate
from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.dataset_records.snapshot import NO_FACTS, LiveSnapshotReader
from tests.apis.maintenance.test_cited_frames_live import _ai_copy
from tests.apis.maintenance.test_cited_gate_live import (  # noqa: F401 (pytestmark)
    _NO_EXPORT,
    _classes,
    _gate,
    pytestmark,
)
from tests.apis.maintenance.test_pin_migration_live import _OLD, _other_dataset, _pin
from tests.apis.stores.database.live_database import (
    connect_live,
    connect_live_as,
    live_database,  # noqa: F401 (fixture)
)
from tests.apis.v2.test_versions_live import _rig, _sql


@pytest.fixture
def store() -> Iterator[LiveDatasetStore]:
    runtime = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")
    pool = ConnectionPool(connect=connect_live_as(runtime) if runtime else connect_live, size=6)
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


def test_a_live_pin_before_the_id_map_is_loaded_fails_the_gate(store, tmp_path: Path):
    rig = _rig(store, tmp_path)
    old, _ = _pin(store, rig, target=_other_dataset(rig), pinned=False)
    ai = _ai_copy(rig, old)
    mapped = _gate(store, rig, ai=ai)
    assert (_classes(mapped), mapped.refusals) == ({"unresolved": 1}, ())
    _sql("DELETE FROM datasets.id_map WHERE old_id = %s", _OLD)

    gate = _gate(store, rig, ai=ai)

    assert _classes(gate) == {"dataset_unmapped": 1}
    assert gate.passes is False
    assert gate.outcome.refused == ("id_map_empty",)


def test_an_empty_inventory_fails_the_gate(store, tmp_path: Path):
    rig = _rig(store, tmp_path)

    gate = _gate(store, rig)

    assert (gate.judged, gate.passes, gate.outcome.refused) == ([], False, ("inventory_empty",))


def test_a_live_pin_of_one_unmapped_dataset_fails_and_its_accept_alone_proves_nothing(
    store, tmp_path: Path
):
    rig = _rig(store, tmp_path)
    old, _ = _pin(store, rig, target=_other_dataset(rig), pinned=False)
    ai = _ai_copy(rig, old)
    _sql("DELETE FROM datasets.id_map WHERE old_id = %s", _OLD)
    with store.transaction() as tx:
        assert v2.insert_id_mapping(
            tx,
            v2.IdMapping(
                old_id="spec_" + "6" * 32, new_id=rig.dataset, kind="spec_v1", support="single"
            ),
        )

    gate = _gate(store, rig, ai=ai)

    assert (_classes(gate), gate.refusals) == ({"dataset_unmapped": 1}, ())
    assert [(j.content_version, j.gate_class.value) for j in gate.failing] == [
        (old, "dataset_unmapped")
    ]
    assert gate.passes is False
    accepted = cited_frames_gate_with(store, rig, ai=ai, accept_shortfalls=("dataset_unmapped",))
    assert (accepted.failing, accepted.passes) == ([], False)
    assert accepted.outcome.refused == ("nothing_proven",)
    assert accepted.outcome.summary_fields()["shortfall_accepted"] == {"dataset_unmapped": 1}


def cited_frames_gate_with(store, rig, *, ai, accept_shortfalls):
    """The gate `_gate` runs, with the operator's `accept_shortfalls`."""
    return cited_frames_gate(
        store,
        snapshots=LiveSnapshotReader(store=store, facts_stamp=NO_FACTS),
        pinned=rig.files.pinned,
        working=rig.files.objects,
        ai_frames=ai,
        missing_components=lambda ids: [],
        references=(),
        export=_NO_EXPORT,
        accept_shortfalls=accept_shortfalls,
    )
