"""The v2 schema from 1011 to 1015, applied to a fresh database over rows 1010 left.

Each test migrates an empty database to 1010, seeds what the later files read, applies the
rest, and checks what the database itself refuses: the constraints and the runtime role's
grants. The functions that write these tables are tested with them.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import pg8000.exceptions
import pg8000.legacy
import pytest

from dfo_apis.stores.database.migrate import MIGRATIONS_DIR, apply_pending
from tests.apis.stores.database.live_database import SERVER_DSN, cluster_lock, connect_to

_RUNTIME = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")
_WORKER = os.environ.get("DATASET_STORE_WORKER_DB_USER")

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        not (SERVER_DSN and _RUNTIME and _WORKER),
        reason="set DFO_DATASET_STORE_LIVE_DSN and the runtime and worker role names",
    ),
]

_FROZEN = (
    "1011_v2_pinned_version_map.sql",
    "1012_v2_withdrawal_purge.sql",
    "1013_v2_hold_charge.sql",
    "1014_v2_ops_proof.sql",
    "1015_v2_head_activation.sql",
)
_CHECK = "23514"
_FOREIGN_KEY = "23503"
_DENIED = "42501"

_OLD_A = "spec_" + "a" * 32
_OLD_B = "spec_" + "b" * 32
_DATASET = "spec_" + "d" * 32
_OLD_CV = "cv_old"
_NEW_CV = "cv_" + "1" * 32
_T0 = datetime(2026, 12, 1, tzinfo=UTC)


type Run = Callable[..., list[tuple[Any, ...]]]


@pytest.fixture
def migrated(tmp_path: Path) -> Iterator[Callable[[], Run]]:
    """An empty database migrated to 1010. Calling the fixture's value applies 1011 to 1015,
    asserts that exactly those applied, and returns a statement runner on the database."""
    name = f"v2_schema_t{uuid4().hex[:12]}"
    with cluster_lock() as admin:
        admin.run(f'CREATE DATABASE "{name}"')
    connect = connect_to(name)
    substitutions = {"RUNTIME_DB_USER": cast(str, _RUNTIME), "WORKER_DB_USER": cast(str, _WORKER)}
    staged = tmp_path / "migrations"
    staged.mkdir()
    for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
        if path.name < _FROZEN[0]:
            shutil.copy(path, staged / path.name)
    conn = connect()
    conn.autocommit = True
    run = _runner(conn)

    def rest() -> Run:
        for frozen in _FROZEN:
            shutil.copy(MIGRATIONS_DIR / frozen, staged / frozen)
        applied = apply_pending(connect=connect, migrations_dir=staged, substitutions=substitutions)
        assert applied == list(_FROZEN)
        return run

    try:
        apply_pending(connect=connect, migrations_dir=staged, substitutions=substitutions)
        _seed(run)
        yield rest
    finally:
        conn.close()
        with cluster_lock() as admin:
            admin.run(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


def _runner(conn: pg8000.legacy.Connection) -> Run:
    def run(sql: str, *params: object, role: str | None = None) -> list[tuple[Any, ...]]:
        cursor = conn.cursor()
        try:
            if role is not None:
                cursor.execute(f'SET ROLE "{role}"')
            cursor.execute(sql, params)
            return [tuple(row) for row in cursor.fetchall()] if cursor.description else []
        finally:
            if role is not None:
                cursor.execute("RESET ROLE")
            cursor.close()

    return run


def _refused(run: Run, sql: str, *params: object, role: str | None = None) -> str:
    """The SQLSTATE the database answers `sql` with."""
    with pytest.raises(pg8000.exceptions.DatabaseError) as refused:
        run(sql, *params, role=role)
    return cast(dict, refused.value.args[0])["C"]


def _seed(run: Run) -> None:
    """Dataset `_DATASET` with version `_NEW_CV`, which the old `cv_` maps to. v1 subject A maps
    to the dataset through `spec_v1`, B is a dataset of its own, and both have a record of the
    old `cv_`; a derived rendering of A shares it too."""
    for spec in (_DATASET, _OLD_B):
        run(
            "INSERT INTO datasets.spec_registry "
            "(spec_id, identity_version, identity_bytes, identity_digest) "
            "VALUES (%s, '2', '\\x7b7d', '')",
            spec,
        )
    run(
        "INSERT INTO datasets.v2_dataset (dataset_id, identity_version) VALUES (%s, '2')",
        _DATASET,
    )
    run(
        "INSERT INTO datasets.v2_version (id, dataset_id, built_at, read_at, release, "
        "release_read_at, facts, files) VALUES (%s, %s, %s, %s, NULL, %s, '{}', '{}')",
        _NEW_CV,
        _DATASET,
        _T0,
        _T0,
        _T0,
    )
    for subject, base in ((_OLD_A, None), (_OLD_B, None), ("spec_" + "c" * 32, _OLD_CV)):
        run(
            "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, "
            "schema_version, immutable_body, recorded_at, base_content_version) "
            "VALUES (%s, 'spec', %s, 1, '{}', %s, %s)",
            subject,
            _OLD_CV,
            _T0,
            base,
        )
    run(
        "INSERT INTO datasets.id_map (old_id, new_id, kind, support) "
        "VALUES (%s, %s, 'spec_v1', 'single'), (%s, %s, 'pinned_cv', 'rows_equal')",
        _OLD_A,
        _DATASET,
        _OLD_CV,
        _NEW_CV,
    )


def test_pinned_rows_move_to_the_pair_their_dataset_matches(migrated):
    run = migrated()

    assert run(
        "SELECT old_dataset, old_version, dataset_id, new_version, support "
        "FROM datasets.pinned_version_map"
    ) == [(_OLD_A, _OLD_CV, _DATASET, _NEW_CV, "rows_equal")]
    assert run("SELECT kind FROM datasets.id_map ORDER BY kind") == [("spec_v1",)]
    pinned = (
        "INSERT INTO datasets.id_map (old_id, new_id, kind, support) "
        "VALUES ('cv_x', %s, 'pinned_cv', 'rows_equal')"
    )
    assert _refused(run, pinned, _NEW_CV) == _CHECK


def test_a_purge_row_needs_a_listing_past_the_fence_and_stays_as_written(migrated):
    run = migrated()
    run(
        "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason, withdrawn_at) "
        "VALUES (%s, 'operator', 'takedown', %s)",
        _NEW_CV,
        _T0,
    )
    purge = (
        "INSERT INTO datasets.withdrawal_purge "
        "(version_id, withdrawn_at, writer_deadline, listed_at, verified_by) "
        "VALUES (%s, %s, interval '15 minutes', %s, 'recover')"
    )
    fence = _T0 + timedelta(minutes=15)

    assert _refused(run, purge, _NEW_CV, _T0, fence - timedelta(seconds=1)) == _CHECK
    assert _refused(run, purge, _NEW_CV, fence, fence + timedelta(minutes=15)) == _FOREIGN_KEY
    run(purge, _NEW_CV, _T0, fence, role=_RUNTIME)
    for change in (
        "UPDATE datasets.withdrawal_purge SET verified_by = 'other'",
        "DELETE FROM datasets.withdrawal_purge",
    ):
        assert _refused(run, change, role=_RUNTIME) == _DENIED
    assert run("SELECT verified_by FROM datasets.withdrawal_purge") == [("recover",)]


def test_a_hold_charge_is_a_kind_map_with_its_day(migrated):
    run = migrated()
    hold = (
        "INSERT INTO datasets.hold (version_id, holder_kind, holder_id, charge, charged_at) "
        "VALUES (%s, 'component', %s, %s, %s)"
    )

    assert _refused(run, hold, _NEW_CV, "a", '{"pins": "k"}', None) == _CHECK
    assert _refused(run, hold, _NEW_CV, "b", "[]", _T0) == _CHECK
    run(hold, _NEW_CV, "c", '{"pins": "k"}', _T0, role=_RUNTIME)
    run(hold, _NEW_CV, "d", None, None, role=_RUNTIME)
    assert run("SELECT holder_id FROM datasets.hold ORDER BY holder_id") == [("c",), ("d",)]


def test_an_ops_proof_is_well_formed_and_stays_as_written(migrated):
    run = migrated()
    proof = (
        "INSERT INTO datasets.ops_proof "
        "(normal_form_hash, dataset_id, release, out_digest, input_versions) "
        "VALUES (%s, %s, 'rel-1', %s, %s)"
    )
    nf = "rnf_" + "e" * 32
    out = "out_" + "f" * 32
    inputs = f'{{"a": "{_NEW_CV}"}}'

    assert _refused(run, proof, "rnf_x", _DATASET, out, inputs) == _CHECK
    assert _refused(run, proof, nf, _DATASET, "out_x", inputs) == _CHECK
    assert _refused(run, proof, nf, _DATASET, out, "[]") == _CHECK
    assert _refused(run, proof, nf, "spec_" + "9" * 32, out, inputs) == _FOREIGN_KEY
    run(proof, nf, _DATASET, out, inputs, role=_RUNTIME)
    for change in (
        "UPDATE datasets.ops_proof SET release = 'rel-2'",
        "DELETE FROM datasets.ops_proof",
    ):
        assert _refused(run, change, role=_RUNTIME) == _DENIED


def test_a_head_activation_is_positive_and_set_with_its_read(migrated):
    run = migrated()
    head = (
        "UPDATE datasets.v2_dataset SET head_activation = %s, head_activation_read_at = %s "
        "WHERE dataset_id = %s"
    )

    assert _refused(run, head, 7, None, _DATASET) == _CHECK
    assert _refused(run, head, 0, _T0, _DATASET) == _CHECK
    run(head, 1_765_000_000_000_000, _T0, _DATASET, role=_RUNTIME)
    assert run("SELECT head_activation, head_activation_read_at FROM datasets.v2_dataset") == [
        (1_765_000_000_000_000, _T0)
    ]
