"""`admin migrate-pins` over a migrated Postgres clone exits 1 while a pin is left with no v2
home: a pin of a derived rendering, even with its outcome accepted when no pin migrated, and
every pin of a store whose id map has no `spec_v1` row.
Pins are made as `test_pin_migration_live` makes them."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from dfo_apis.maintenance.pin_migration import report_migration
from dfo_apis.stores.database import pinned_map
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from tests.apis.maintenance.test_pin_migration_live import (  # noqa: F401 (pytestmark)
    _OLD,
    _counts,
    _migrate,
    _other_dataset,
    _pin,
    pytestmark,
)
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


def test_a_pin_of_a_derived_rendering_gets_no_v2_home_and_fails_the_run(store, tmp_path: Path):
    rig = _rig(store, tmp_path)
    old, _ = _pin(store, rig, target=_other_dataset(rig))
    _sql(
        "UPDATE datasets.version_record SET base_content_version = %s "
        "WHERE subject_id = %s AND content_version = %s",
        "cv_" + "9" * 32,
        _OLD,
        old,
    )

    migration = _migrate(store, rig)

    with store.transaction() as tx:
        assert pinned_map.get_pinned_mapping(tx, _OLD, old) is None
    assert _counts(migration) == {"derived_rendering": 1}
    outcome = migration.outcome()
    assert (outcome.exit_code, outcome.blocking) == (1, {"derived_rendering": 1})
    assert report_migration(migration, dry_run=False, accepted=()) == 1
    accepted = migration.outcome(accepted=("derived_rendering",))
    assert (accepted.blocking, accepted.refused) == ({}, ("nothing_proven",))
    assert report_migration(migration, dry_run=False, accepted=("derived_rendering",)) == 1


def test_a_run_before_the_id_map_is_loaded_refuses(store, tmp_path: Path):
    rig = _rig(store, tmp_path)
    _pin(store, rig, target=_other_dataset(rig))
    _sql("DELETE FROM datasets.id_map WHERE old_id = %s", _OLD)

    migration = _migrate(store, rig)

    assert (_counts(migration), migration.spec_v1_mappings) == ({"dataset_unmapped": 1}, 0)
    outcome = migration.outcome()
    assert (outcome.exit_code, outcome.refused) == (1, ("id_map_empty",))
