"""The v2 schema from 1011 to 1017, applied to a fresh database over rows 1010 left.

Each test migrates an empty database to 1010, seeds what the later files read, applies the
rest, and checks what the database itself refuses: the constraints and the runtime role's
grants. The functions that write these tables are tested with them.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import pg8000.exceptions
import pg8000.legacy
import pytest

from dfo_apis.stores.database.migrate import (
    MIGRATIONS_DIR,
    apply_pending,
    migration_manifest,
    verify_compatible,
)
from dfo_data_tools.platform.telemetry.job_output import failure_fields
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
_LATER = ("1016_v2_id_map_pinned_move.sql", "1017_v2_version_write.sql")
CHECK = "23514"
_FOREIGN_KEY = "23503"
_DENIED = "42501"

OLD_A = "spec_" + "a" * 32
OLD_B = "spec_" + "b" * 32
DATASET = "spec_" + "d" * 32
OLD_CV = "cv_old"
NEW_CV = "cv_" + "1" * 32
_T0 = datetime(2026, 12, 1, tzinfo=UTC)


type Run = Callable[..., list[tuple[Any, ...]]]
type Apply = Callable[[Sequence[str]], list[str]]


@contextmanager
def staged_database(
    tmp_path: Path, *, first: str, seed_v1: bool = True
) -> Iterator[tuple[Run, Apply]]:
    """An empty database migrated through every file before `first`, holding the rows
    `seed_v1_pinned` writes. Yields a statement runner on it, and a function that applies the
    named files of `MIGRATIONS_DIR` and returns what applied."""
    name = f"v2_schema_t{uuid4().hex[:12]}"
    with cluster_lock() as admin:
        admin.run(f'CREATE DATABASE "{name}"')
    connect = connect_to(name)
    substitutions = {"RUNTIME_DB_USER": cast(str, _RUNTIME), "WORKER_DB_USER": cast(str, _WORKER)}
    staged = tmp_path / "migrations"
    staged.mkdir()
    for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
        if path.name < first:
            shutil.copy(path, staged / path.name)
    conn = connect()
    conn.autocommit = True

    def apply(names: Sequence[str]) -> list[str]:
        for later in names:
            shutil.copy(MIGRATIONS_DIR / later, staged / later)
        return apply_pending(connect=connect, migrations_dir=staged, substitutions=substitutions)

    try:
        apply_pending(connect=connect, migrations_dir=staged, substitutions=substitutions)
        run = _runner(conn)
        if seed_v1:
            seed_v1_pinned(run)
        yield run, apply
    finally:
        conn.close()
        with cluster_lock() as admin:
            admin.run(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


@pytest.fixture
def migrated(tmp_path: Path) -> Iterator[Callable[[], Run]]:
    """An empty database migrated to 1010. Calling the fixture's value applies 1011 to 1015,
    asserts that exactly those applied, and returns a statement runner on the database."""
    with staged_database(tmp_path, first=_FROZEN[0]) as (run, apply):

        def rest() -> Run:
            assert apply(_FROZEN) == list(_FROZEN)
            return run

        yield rest


@pytest.fixture
def migrated_to_1017(tmp_path: Path) -> Iterator[Run]:
    """An empty database migrated through 1017 over the rows 1010 left."""
    with staged_database(tmp_path, first=_FROZEN[0]) as (run, apply):
        assert apply((*_FROZEN, *_LATER)) == [*_FROZEN, *_LATER]
        yield run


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


def refused(run: Run, sql: str, *params: object, role: str | None = None) -> str:
    """The SQLSTATE the database answers `sql` with."""
    with pytest.raises(pg8000.exceptions.DatabaseError) as refused:
        run(sql, *params, role=role)
    return cast(dict, refused.value.args[0])["C"]


def seed_v1_pinned(run: Run) -> None:
    """Dataset `DATASET` with version `NEW_CV`, which an `id_map` row of kind `pinned_cv` maps
    the old `cv_` to. v1 subject A maps to the dataset through `spec_v1`, B is a dataset of its
    own, and both have a record of the old `cv_`; a derived rendering of A shares it too."""
    for spec in (DATASET, OLD_B):
        run(
            "INSERT INTO datasets.spec_registry "
            "(spec_id, identity_version, identity_bytes, identity_digest) "
            "VALUES (%s, '2', '\\x7b7d', '')",
            spec,
        )
    run(
        "INSERT INTO datasets.v2_dataset (dataset_id, identity_version) VALUES (%s, '2')",
        DATASET,
    )
    run(
        "INSERT INTO datasets.v2_version (id, dataset_id, built_at, read_at, release, "
        "release_read_at, facts, files) VALUES (%s, %s, %s, %s, NULL, %s, '{}', '{}')",
        NEW_CV,
        DATASET,
        _T0,
        _T0,
        _T0,
    )
    for subject, base in ((OLD_A, None), (OLD_B, None), ("spec_" + "c" * 32, OLD_CV)):
        run(
            "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, "
            "schema_version, immutable_body, recorded_at, base_content_version) "
            "VALUES (%s, 'spec', %s, 1, '{}', %s, %s)",
            subject,
            OLD_CV,
            _T0,
            base,
        )
    run(
        "INSERT INTO datasets.id_map (old_id, new_id, kind, support) "
        "VALUES (%s, %s, 'spec_v1', 'single'), (%s, %s, 'pinned_cv', 'rows_equal')",
        OLD_A,
        DATASET,
        OLD_CV,
        NEW_CV,
    )


def test_the_pinned_map_leaves_id_map_as_it_was(migrated):
    run = migrated()
    pair = (
        "INSERT INTO datasets.pinned_version_map "
        "(old_dataset, old_version, dataset_id, new_version, support) "
        "VALUES (%s, %s, %s, %s, 'rows_equal')"
    )

    assert run("SELECT kind FROM datasets.id_map ORDER BY kind") == [("pinned_cv",), ("spec_v1",)]
    assert run("SELECT count(*) FROM datasets.pinned_version_map") == [(0,)]
    assert refused(run, pair, OLD_A, OLD_CV, DATASET, "cv_x") == CHECK
    run(pair, OLD_A, OLD_CV, DATASET, NEW_CV, role=_RUNTIME)
    run(pair, OLD_B, OLD_CV, DATASET, NEW_CV, role=_RUNTIME)
    assert run(
        "SELECT old_dataset FROM datasets.pinned_version_map "
        "WHERE dataset_id = %s AND old_version = %s ORDER BY old_dataset",
        DATASET,
        OLD_CV,
    ) == [(OLD_A,), (OLD_B,)]


def test_a_purge_row_needs_a_listing_after_the_withdrawal_and_stays_as_written(
    migrated_to_1017,
):
    run = migrated_to_1017
    run(
        "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason, withdrawn_at) "
        "VALUES (%s, 'operator', 'takedown', %s)",
        NEW_CV,
        _T0,
    )
    purge = (
        "INSERT INTO datasets.withdrawal_purge (version_id, withdrawn_at, listed_at, verified_by) "
        "VALUES (%s, %s, %s, 'recover')"
    )

    assert refused(run, purge, NEW_CV, _T0, _T0 - timedelta(seconds=1)) == CHECK
    assert refused(run, purge, NEW_CV, _T0 + timedelta(seconds=1), _T0 + timedelta(minutes=1)) == (
        _FOREIGN_KEY
    )
    run(purge, NEW_CV, _T0, _T0, role=_RUNTIME)
    for change in (
        "UPDATE datasets.withdrawal_purge SET verified_by = 'other'",
        "DELETE FROM datasets.withdrawal_purge",
    ):
        assert refused(run, change, role=_RUNTIME) == _DENIED
    assert run("SELECT verified_by FROM datasets.withdrawal_purge") == [("recover",)]


def test_a_write_registration_names_a_tier_and_is_never_updated(migrated_to_1017):
    run = migrated_to_1017
    write = (
        "INSERT INTO datasets.version_write (version_id, tier, object_name, inputs) "
        "VALUES (%s, %s, %s, %s)"
    )

    assert refused(run, write, NEW_CV, "ai", f"{NEW_CV}/a", []) == CHECK
    run(write, NEW_CV, "working", f"{NEW_CV}/a", [OLD_CV], role=_RUNTIME)
    run(write, NEW_CV, "pinned", f"{NEW_CV}/a", [], role=_RUNTIME)
    assert refused(run, "UPDATE datasets.version_write SET inputs = '{}'", role=_RUNTIME) == (
        _DENIED
    )
    assert run(
        "SELECT tier FROM datasets.version_write WHERE inputs @> ARRAY[%s]::text[]", OLD_CV
    ) == [("working",)]
    run("DELETE FROM datasets.version_write WHERE tier = 'pinned'", role=_RUNTIME)
    assert run("SELECT count(*) FROM datasets.version_write") == [(1,)]


def test_a_hold_charge_is_a_kind_map_with_its_day(migrated):
    run = migrated()
    hold = (
        "INSERT INTO datasets.hold (version_id, holder_kind, holder_id, charge, charged_at) "
        "VALUES (%s, 'component', %s, %s, %s)"
    )

    assert refused(run, hold, NEW_CV, "a", '{"pins": "k"}', None) == CHECK
    assert refused(run, hold, NEW_CV, "b", "[]", _T0) == CHECK
    run(hold, NEW_CV, "c", '{"pins": "k"}', _T0, role=_RUNTIME)
    run(hold, NEW_CV, "d", None, None, role=_RUNTIME)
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
    inputs = f'{{"a": "{NEW_CV}"}}'

    assert refused(run, proof, "rnf_x", DATASET, out, inputs) == CHECK
    assert refused(run, proof, nf, DATASET, "out_x", inputs) == CHECK
    assert refused(run, proof, nf, DATASET, out, "[]") == CHECK
    assert refused(run, proof, nf, "spec_" + "9" * 32, out, inputs) == _FOREIGN_KEY
    run(proof, nf, DATASET, out, inputs, role=_RUNTIME)
    for change in (
        "UPDATE datasets.ops_proof SET release = 'rel-2'",
        "DELETE FROM datasets.ops_proof",
    ):
        assert refused(run, change, role=_RUNTIME) == _DENIED


def test_a_head_activation_is_positive_and_set_with_its_read(migrated):
    run = migrated()
    head = (
        "UPDATE datasets.v2_dataset SET head_activation = %s, head_activation_read_at = %s "
        "WHERE dataset_id = %s"
    )

    assert refused(run, head, 7, None, DATASET) == CHECK
    assert refused(run, head, 0, _T0, DATASET) == CHECK
    run(head, 1_765_000_000_000_000, _T0, DATASET, role=_RUNTIME)
    assert run("SELECT head_activation, head_activation_read_at FROM datasets.v2_dataset") == [
        (1_765_000_000_000_000, _T0)
    ]


def test_component_settlement_migrates_over_existing_daily_counts(tmp_path: Path) -> None:
    migration = "1020_v2_component_settlement.sql"
    with staged_database(tmp_path, first=migration, seed_v1=False) as (run, apply):
        insert = (
            "INSERT INTO datasets.daily_count (caller_key, class, day) VALUES ('caller', %s, %s)"
        )
        run(insert, "component", _T0.date())
        assert refused(run, insert, "cite", _T0.date()) == CHECK
        assert apply([migration]) == [migration]
        for kind in ("cite", "component-tokenless"):
            run(insert, kind, _T0.date(), role=_RUNTIME)
        assert refused(run, insert, "unknown", _T0.date(), role=_RUNTIME) == CHECK
        assert run("SELECT class FROM datasets.daily_count ORDER BY class") == [
            ("cite",),
            ("component",),
            ("component-tokenless",),
        ]
        run("INSERT INTO datasets.component_hold (component_id) VALUES ('comp_a')", role=_RUNTIME)
        run(
            "INSERT INTO datasets.component_settlement (intent_key, component_id, state) "
            "VALUES ('cancelled', 'comp_a', 'refunded')",
            role=_WORKER,
        )
        assert run("SELECT total FROM datasets.permanent_bytes", role=_WORKER) == [(0,)]


@pytest.mark.parametrize(
    ("kept", "shortened", "sqlstate"),
    [
        ("statement_timeout = '10s'", ("lock_timeout = '5s'", "lock_timeout = '50ms'"), "55P03"),
        (
            "lock_timeout = '5s'",
            ("statement_timeout = '10s'", "statement_timeout = '50ms'"),
            "57014",
        ),
    ],
    ids=["lock", "build"],
)
def test_a_rows_digest_index_past_its_time_limit_is_rolled_back_and_applies_on_the_next_deploy(
    tmp_path: Path, kept: str, shortened: tuple[str, str], sqlstate: str
) -> None:
    """A write under way keeps the build waiting past the shortened limit. The failed run records
    and leaves nothing, and the prior image's writes go on. The next run applies the file, and the
    file after it runs with neither limit. The prior image is then approved to run beside it."""
    name, after = "1025_v2_version_rows_digest.sql", "1026_after.sql"
    with staged_database(tmp_path, first=name, seed_v1=False) as (run, apply):
        staged = tmp_path / "migrations"
        [(database,)] = run("SELECT current_database()")
        connect = connect_to(database)
        prior = migration_manifest(staged)
        source = (MIGRATIONS_DIR / name).read_text()
        assert kept in source and shortened[0] in source
        (staged / name).write_text(source.replace(*shortened))
        written = "UPDATE datasets.v2_version SET built_at = now()"
        writer = connect()
        try:
            writer.cursor().execute(written)
            with pytest.raises(pg8000.exceptions.DatabaseError) as failed:
                apply(())
        finally:
            writer.close()
        assert cast(dict, failed.value.args[0])["C"] == sqlstate
        found = "SELECT to_regclass('datasets.v2_version_rows_sha256') IS NOT NULL"
        assert run(found) == [(False,)]
        run(written)

        (staged / after).write_text(
            "CREATE TABLE datasets.after_index AS SELECT current_setting('lock_timeout') AS waits, "
            "current_setting('statement_timeout') AS runs;"
        )
        assert apply((name,)) == [name, after]
        assert run(found) == [(True,)]
        assert run("SELECT waits, runs FROM datasets.after_index") == [("0", "0")]
        run(written)
        (staged / after).unlink()
        run("DELETE FROM datasets.dataset_store_schema_migrations WHERE version = %s", after)
        assert verify_compatible(connect=connect, other=prior, migrations_dir=staged) == []


_ROWS_DIGEST = "1043_v2_version_rows_digest_required.sql"
_WRITTEN = (
    "INSERT INTO datasets.v2_version (id, dataset_id, built_at, read_at, release, "
    "release_read_at, facts, files) VALUES (%s, %s, now(), now(), 'r', now(), %s, '{}')"
)


@contextmanager
def _before_the_digest_is_required(tmp_path: Path) -> Iterator[tuple[Run, Apply]]:
    """A database of the earlier files with the dataset `DATASET`, which has no version."""
    with staged_database(tmp_path, first=_ROWS_DIGEST, seed_v1=False) as (run, apply):
        run(
            "INSERT INTO datasets.spec_registry "
            "(spec_id, identity_version, identity_bytes, identity_digest) "
            "VALUES (%s, '2', '\\x7b7d', '')",
            DATASET,
        )
        run(
            "INSERT INTO datasets.v2_dataset (dataset_id, identity_version) VALUES (%s, '2')",
            DATASET,
        )
        yield run, apply


def test_versions_without_a_rows_digest_stop_the_file_that_requires_one(tmp_path: Path) -> None:
    required = "SELECT convalidated FROM pg_constraint WHERE conname = %s"
    name = "v2_version_rows_digest_check"
    with _before_the_digest_is_required(tmp_path) as (run, apply):
        run(_WRITTEN, NEW_CV, DATASET, {})
        run(_WRITTEN, "cv_" + "2" * 32, DATASET, {"rows_sha256": "5e0d"})
        with pytest.raises(pg8000.exceptions.DatabaseError) as stopped:
            apply((_ROWS_DIGEST,))
        assert failure_fields(stopped.value) == {
            "sqlstate": "55000",
            "schema": "datasets",
            "table": "v2_version",
            "constraint": name,
        }
        assert run(required, name) == []

        run('UPDATE datasets.v2_version SET facts = facts || \'{"rows_sha256": "5e0d"}\'')
        assert apply(()) == [_ROWS_DIGEST]
        assert run(required, name) == [(True,)]


def test_every_write_of_a_version_states_its_rows_digest(tmp_path: Path) -> None:
    with _before_the_digest_is_required(tmp_path) as (run, apply):
        assert apply((_ROWS_DIGEST,)) == [_ROWS_DIGEST]
        for facts in ({}, {"rows_sha256": None}):
            assert refused(run, _WRITTEN, NEW_CV, DATASET, facts) == CHECK
        run(_WRITTEN, NEW_CV, DATASET, {"rows_sha256": "5e0d"})
        dropped = "UPDATE datasets.v2_version SET facts = facts - 'rows_sha256'"
        assert refused(run, dropped) == CHECK
