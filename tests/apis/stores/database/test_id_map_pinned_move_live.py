"""1016 applied after 1015 to a database whose `id_map` holds `pinned_cv` rows."""

from __future__ import annotations

from pathlib import Path

from dfo_apis.stores.database.migrate import MIGRATIONS_DIR
from tests.apis.stores.database.test_v2_schema_live import (
    CHECK,
    DATASET,
    NEW_CV,
    OLD_A,
    OLD_CV,
    pytestmark,  # noqa: F401 (the live markers)
    refused,
    staged_database,
)

_MOVE = "1016_v2_id_map_pinned_move.sql"
_BEFORE = sorted(path.name for path in MIGRATIONS_DIR.glob("*.sql") if "1011" <= path.name < _MOVE)


def test_pinned_rows_move_to_the_pair_their_dataset_matches(tmp_path: Path):
    """A's record moves under A; B's dataset is not the version's, and the derived rendering is
    never kept, so neither gets a row. No `pinned_cv` row stays, and none can be written."""
    assert _BEFORE[-1] == "1015_v2_head_activation.sql"
    with staged_database(tmp_path, first=_BEFORE[0]) as (run, apply):
        assert apply(_BEFORE) == _BEFORE
        assert apply([_MOVE]) == [_MOVE]

        assert run(
            "SELECT old_dataset, old_version, dataset_id, new_version, support "
            "FROM datasets.pinned_version_map"
        ) == [(OLD_A, OLD_CV, DATASET, NEW_CV, "rows_equal")]
        assert run("SELECT kind FROM datasets.id_map ORDER BY kind") == [("spec_v1",)]
        pinned = (
            "INSERT INTO datasets.id_map (old_id, new_id, kind, support) "
            "VALUES ('cv_x', %s, 'pinned_cv', 'rows_equal')"
        )
        assert refused(run, pinned, NEW_CV) == CHECK
