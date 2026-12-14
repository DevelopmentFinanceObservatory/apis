"""`datasets-maintenance admin load-id-map` (`dfo_apis.maintenance.upkeep`): reading a rehearsal
and loading its bare-id mappings into `datasets.id_map`, the load over a migrated Postgres
clone."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from dfo_apis.maintenance import upkeep
from dfo_apis.maintenance.cli import main
from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    live_database,  # noqa: F401 (fixture)
)

_RUNTIME = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")

_MAPPED = "spec_" + "a" * 32
_HELD = "spec_" + "b" * 32
_AMBIGUOUS = "spec_" + "c" * 32
_NEW = "spec_" + "d" * 32
_OTHER_NEW = "spec_" + "e" * 32
_RELEASE = "f" * 64


def _rehearsal(tmp_path: Path, *, snapshot_release: str = _RELEASE) -> tuple[Path, Path]:
    references = [
        {"key": "mapped", "spec_id": _MAPPED, "definition": None},
        {"key": "rendered", "spec_id": _MAPPED, "definition": None, "options": {"groupby": []}},
        {"key": "held", "spec_id": _HELD, "definition": None},
        {"key": "held-sibling", "spec_id": _HELD, "definition": None},
        {"key": "first", "spec_id": _AMBIGUOUS, "definition": None},
        {"key": "second", "spec_id": _AMBIGUOUS, "definition": None},
    ]
    outcomes = {
        "mapped": {"status": "publishable", "support": "bytes_equal", "candidate": _NEW},
        "rendered": {"status": "held", "reason": "placement_error"},
        "held": {"status": "held", "reason": "no_family"},
        "held-sibling": {"status": "publishable", "support": "single", "candidate": _NEW},
        "first": {"status": "publishable", "support": "single", "candidate": _NEW},
        "second": {"status": "publishable", "support": "single", "candidate": _OTHER_NEW},
    }
    report = tmp_path / "report.json"
    snapshot = tmp_path / "snapshot.json"
    report.write_text(json.dumps({"release": _RELEASE, "references": outcomes}))
    snapshot.write_text(json.dumps({"release": snapshot_release, "references": references}))
    return report, snapshot


def test_a_rehearsal_reduces_to_its_publishable_bare_ids(tmp_path: Path):
    reduction = upkeep.read_rehearsal(*_rehearsal(tmp_path))

    assert {old: (m.new_id, m.support) for old, m in reduction.mapped.items()} == {
        _MAPPED: (_NEW, "bytes_equal")
    }
    assert (reduction.held, reduction.ambiguous) == ({_HELD}, {_AMBIGUOUS})


@pytest.mark.parametrize(
    "spoil",
    ["not json", "release", "missing outcome", "reference shape"],
)
def test_a_rehearsal_it_cannot_read_is_refused(tmp_path: Path, spoil: str):
    report, snapshot = _rehearsal(
        tmp_path, snapshot_release="0" * 64 if spoil == "release" else _RELEASE
    )
    if spoil == "not json":
        report.write_text("{")
    elif spoil == "missing outcome":
        document = json.loads(report.read_text())
        del document["references"]["mapped"]
        report.write_text(json.dumps(document))
    elif spoil == "reference shape":
        document = json.loads(snapshot.read_text())
        document["references"][0]["spec_id"] = 7
        snapshot.write_text(json.dumps(document))

    with pytest.raises(ValueError):
        upkeep.read_rehearsal(report, snapshot)


def test_the_command_refuses_an_unreadable_rehearsal_before_opening_the_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    report, snapshot = _rehearsal(tmp_path)
    report.write_text("[]")
    monkeypatch.setattr(upkeep, "shared_pool", lambda: pytest.fail("opened the database"))

    assert main(["admin", "load-id-map", str(report), str(snapshot)]) == 1


@pytest.fixture
def store() -> Iterator[LiveDatasetStore]:
    pool = ConnectionPool(connect=connect_live_as(_RUNTIME) if _RUNTIME else connect_live, size=2)
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests")
def test_a_second_load_writes_nothing_and_a_differing_row_conflicts(
    store: LiveDatasetStore, tmp_path: Path
):
    reduction = upkeep.read_rehearsal(*_rehearsal(tmp_path))

    first = upkeep.load_id_map(store, reduction)
    second = upkeep.load_id_map(store, reduction)

    assert first == upkeep.IdMapLoad(
        loaded=1, already_present=0, conflicting=0, skipped_held=1, skipped_ambiguous=1
    )
    assert second == first._replace(loaded=0, already_present=1)
    with store.transaction() as tx:
        assert v2.get_id_mapping(tx, _MAPPED) == v2.IdMapping(
            old_id=_MAPPED, new_id=_NEW, kind="spec_v1", support="bytes_equal"
        )
        assert v2.get_id_mapping(tx, _HELD) is None
        assert v2.get_id_mapping(tx, _AMBIGUOUS) is None
        tx.execute(
            "UPDATE datasets.id_map SET new_id = %s WHERE old_id = %s", (_OTHER_NEW, _MAPPED)
        )

    assert upkeep.load_id_map(store, reduction).conflicting == 1
