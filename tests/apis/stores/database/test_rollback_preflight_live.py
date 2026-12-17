"""`python -m dfo_apis.stores.database.rollback_preflight` against a migrated Postgres clone."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta

import pytest

from dfo_apis.datasets.serving.operations.jobs import LiveJobStore
from dfo_apis.stores.database import pinned_map, rollback_preflight
from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore, Transaction
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    live_database,  # noqa: F401 (fixture)
    live_params,
)

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

_T0 = datetime(2026, 12, 1, tzinfo=UTC)
_DATASET = "spec_" + "d" * 32


@pytest.fixture
def store() -> Iterator[LiveDatasetStore]:
    """The migrator's connection, as the migration job runs the preflight."""
    pool = ConnectionPool(connect=connect_live, size=1)
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


def _cv(n: int) -> str:
    return f"cv_{n:032x}"


def _version(tx: Transaction, n: int, *, release: str | None = "rel-20261201-001") -> None:
    if v2.get_dataset(tx, _DATASET) is None:
        tx.execute(
            "INSERT INTO datasets.spec_registry (spec_id, identity_version, identity_bytes, "
            "identity_digest) VALUES (%s, 'spec2', %s, '')",
            (_DATASET, b"{}"),
        )
        v2.insert_dataset(tx, dataset_id=_DATASET, identity_version="spec2")
    assert v2.insert_version(
        tx,
        v2.Version(
            version_id=_cv(n),
            dataset_id=_DATASET,
            built_at=_T0,
            read_at=_T0,
            release=release,
            release_read_at=_T0,
            facts={"rows_sha256": "5e0d"},
            files={"csv": v2.RecordedFile(object_name=f"working/{n}.csv", bytes=1, sha256="ab")},
            expires_at=_T0 + timedelta(days=30),
        ),
    )


def _floor_safe(store: LiveDatasetStore) -> None:
    """A store the floor takes back: migrations up to `FLOOR_LAST_MIGRATION`, an unkept version
    that never had a hold, and a finished job.

    The clone applies every migration in the tree, and those numbered after the floor stay past
    it until the floor moves, so their bookkeeping rows go."""
    floor = int(rollback_preflight.FLOOR_LAST_MIGRATION.split("_", 1)[0])
    with store.transaction() as tx:
        tx.execute(
            "DELETE FROM datasets.dataset_store_schema_migrations "
            "WHERE split_part(version, '_', 1)::int > %s",
            (floor,),
        )
        _version(tx, 1)
    jobs = LiveJobStore(store=store, backlog_max=100, deadline_seconds=3_600)
    job, _ = jobs.create_or_join(
        kind="build",
        dataset=_DATASET,
        mode="latest",
        build_rule="preflight",
        estimate=Estimate(rows=1, requests=1),
        inline=False,
    )
    with store.transaction() as tx:
        tx.execute("UPDATE datasets.operation SET state = 'done' WHERE id = %s", (job.id,))


def _live_hold(store: LiveDatasetStore) -> str:
    with store.transaction() as tx:
        _version(tx, 2)
        v2.insert_hold(tx, version_id=_cv(2), holder_kind="share", holder_id="s1")
    return _cv(2)


def _released_hold(store: LiveDatasetStore) -> str:
    """A hold placed and released: its holder may have stored the id."""
    with store.transaction() as tx:
        _version(tx, 5)
        v2.insert_hold(tx, version_id=_cv(5), holder_kind="component", holder_id="c1")
        v2.release_hold(tx, version_id=_cv(5), holder_kind="component", holder_id="c1")
    return _cv(5)


def _kept_unheld(store: LiveDatasetStore) -> str:
    with store.transaction() as tx:
        _version(tx, 3)
        v2.mark_kept(tx, _cv(3))
    return _cv(3)


def _migration_past_floor(store: LiveDatasetStore) -> str:
    """A migration numbered one after the floor's newest approved one."""
    floor = int(rollback_preflight.FLOOR_LAST_MIGRATION.split("_", 1)[0])
    name = f"{floor + 1}_after_the_floor.sql"
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.dataset_store_schema_migrations (version, content_sha256) "
            "VALUES (%s, 'ab')",
            (name,),
        )
    return name


def _active_job(store: LiveDatasetStore) -> str:
    job, _ = LiveJobStore(store=store, backlog_max=100, deadline_seconds=3_600).create_or_join(
        kind="build",
        dataset=_DATASET,
        mode="latest",
        build_rule="preflight-active",
        estimate=Estimate(rows=1, requests=1),
        inline=False,
    )
    return job.id


def _pinned_map_row(store: LiveDatasetStore) -> str:
    with store.transaction() as tx:
        pinned_map.insert_pinned_mapping(
            tx, pinned_map.PinnedMapping("spec_" + "a" * 32, "cv_old", _DATASET, _cv(1), "single")
        )
    return "cv_old"


def _releaseless_version(store: LiveDatasetStore) -> str:
    with store.transaction() as tx:
        _version(tx, 4, release=None)
    return _cv(4)


@pytest.mark.parametrize(
    ("seed", "code"),
    [
        pytest.param(_live_hold, "version_held_or_kept", id="live-hold"),
        pytest.param(_released_hold, "version_held_or_kept", id="released-hold"),
        pytest.param(_kept_unheld, "version_held_or_kept", id="kept-at"),
        pytest.param(_migration_past_floor, "migration_past_floor", id="migration"),
        pytest.param(_active_job, "v2_jobs_active", id="active-job"),
        pytest.param(_pinned_map_row, "pins_migrated", id="pinned-map"),
        pytest.param(_releaseless_version, "pins_migrated", id="no-release"),
    ],
)
def test_each_state_the_floor_cannot_take_back_refuses_with_its_code(
    store: LiveDatasetStore,
    seed: Callable[[LiveDatasetStore], str],
    code: rollback_preflight.RefusalCode,
):
    """Beside rows the floor takes back, one state past the point of no return refuses the
    rollback with its own code and names the row."""
    _floor_safe(store)
    assert rollback_preflight.preflight(store) == []

    named = seed(store)

    assert rollback_preflight.preflight(store) == [rollback_preflight.Refusal(code, 1, [named])]


def test_the_command_refuses_naming_each_refusal_and_writes_nothing(
    store: LiveDatasetStore, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    for name, value in live_params().items():
        monkeypatch.setenv(name, value)
    _floor_safe(store)
    assert rollback_preflight.main(["--floor", rollback_preflight.FLOOR_COMMIT]) == 0
    passed = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [(line["event"], line["refused"]) for line in passed] == [
        ("datasets_rollback_preflight", [])
    ]

    held = _live_hold(store)
    _active_job(store)
    assert rollback_preflight.main([]) == rollback_preflight.REFUSED_EXIT
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [(line["event"], line.get("code")) for line in lines] == [
        ("datasets_rollback_refused", "version_held_or_kept"),
        ("datasets_rollback_refused", "v2_jobs_active"),
        ("datasets_rollback_preflight", None),
    ]
    assert lines[0]["sample"] == [held]
    assert lines[-1]["refused"] == ["version_held_or_kept", "v2_jobs_active"]
    assert lines[-1]["floor_commit"] == rollback_preflight.FLOOR_COMMIT
    with store.transaction() as tx:
        assert v2.live_holds(tx, held)


@pytest.mark.parametrize("fault", ["wrong-password", "unnumbered-migration", "other-floor"])
def test_an_unreadable_store_ends_in_the_preflight_line_naming_the_error(
    store: LiveDatasetStore,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fault: str,
):
    for name, value in live_params().items():
        monkeypatch.setenv(name, value)
    argv = ["--floor", "f" * 40 if fault == "other-floor" else rollback_preflight.FLOOR_COMMIT]
    if fault == "wrong-password":
        monkeypatch.setenv("DATASET_STORE_MIGRATOR_DB_PASSWORD", "not-the-password")
    elif fault == "unnumbered-migration":
        with store.transaction() as tx:
            tx.execute(
                "INSERT INTO datasets.dataset_store_schema_migrations (version) "
                "VALUES ('notes.sql')"
            )

    assert rollback_preflight.main(argv) == rollback_preflight.UNCHECKED_EXIT
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [(line["event"], line["severity"]) for line in lines] == [
        ("datasets_rollback_preflight", "ERROR")
    ]
    assert lines[0]["error"]
