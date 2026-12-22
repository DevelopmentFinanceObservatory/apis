"""A migration and a maintenance task that Postgres refuses print the error's names and none of
the row's values. Skipped unless DFO_DATASET_STORE_LIVE_DSN is set."""

import functools
import json
import logging
import traceback
from pathlib import Path

import pytest

from dfo_apis.maintenance import cli, upkeep
from dfo_apis.stores.database import migrate
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    live_database,  # noqa: F401 (fixture)
    live_params,
)

pytestmark = [
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
    pytest.mark.usefixtures("live_database"),
]

_MARKER = "marker-7f3a"
_TABLES = """
CREATE TABLE datasets.job_parent (name text PRIMARY KEY);
CREATE TABLE datasets.job_row (
    name text CONSTRAINT job_row_name UNIQUE,
    size int NOT NULL CONSTRAINT job_row_size CHECK (size > 0),
    parent text CONSTRAINT job_row_parent REFERENCES datasets.job_parent (name)
);
"""
_REFUSED = {
    "unique": (
        f"INSERT INTO datasets.job_row VALUES ('{_MARKER}', 1), ('{_MARKER}', 2)",
        "IntegrityError sqlstate=23505 schema=datasets table=job_row constraint=job_row_name",
    ),
    "check": (
        f"INSERT INTO datasets.job_row VALUES ('{_MARKER}', -1)",
        "ProgrammingError sqlstate=23514 schema=datasets table=job_row constraint=job_row_size",
    ),
    "not_null": (
        f"INSERT INTO datasets.job_row VALUES ('{_MARKER}', NULL)",
        "ProgrammingError sqlstate=23502 schema=datasets table=job_row column=size",
    ),
    "foreign_key": (
        f"INSERT INTO datasets.job_row VALUES ('a', 1, '{_MARKER}')",
        "ProgrammingError sqlstate=23503 schema=datasets table=job_row constraint=job_row_parent",
    ),
    "invalid_input": (f"SELECT '{_MARKER}'::text::int", "ProgrammingError sqlstate=22P02"),
}


@pytest.fixture(autouse=True)
def _settings(live_database: None, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    params = live_params()
    for name, value in {
        **params,
        "DATASET_STORE_RUNTIME_DB_USER": params["DATASET_STORE_MIGRATOR_DB_USER"],
        "DATASET_STORE_RUNTIME_DB_PASSWORD": params["DATASET_STORE_MIGRATOR_DB_PASSWORD"],
        "DATASET_STORE_WORKER_DB_USER": params["DATASET_STORE_MIGRATOR_DB_USER"],
    }.items():
        monkeypatch.setenv(name, value)


@pytest.mark.parametrize("case", _REFUSED)
def test_a_refused_migration_names_the_constraint_and_no_value(
    case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
):
    sql, refusal = _REFUSED[case]
    kind, _, names = refusal.partition(" ")
    (tmp_path / "0001_refused.sql").write_text(_TABLES + sql)
    monkeypatch.setattr(
        migrate, "apply_pending", functools.partial(migrate.apply_pending, migrations_dir=tmp_path)
    )

    status = migrate.main(["up", "--bookkeeping-table", "datasets.job_output_migrations"])

    out, err = capfd.readouterr()
    assert status == 1
    assert _MARKER not in out + err
    (line,) = map(json.loads, err.splitlines())
    assert line["event"] == "job_failed"
    assert line["error"] == f"{kind} step='migration 0001_refused.sql' {names}"


@pytest.mark.parametrize("case", _REFUSED)
def test_a_refused_task_names_the_constraint_and_no_value(
    case: str, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
):
    sql, refusal = _REFUSED[case]

    printed: list[str] = []

    def refused(store: upkeep.DatasetStore) -> int:
        try:
            with store.transaction() as tx:
                tx.execute(_TABLES + sql)
        except Exception as exc:
            printed.append("".join(traceback.format_exception(exc)) + repr(exc) + str(exc.args))
            logging.getLogger("a.library").exception("the write failed")
            raise
        return 0

    monkeypatch.setattr(upkeep, "mark_expired", refused)

    status = cli.main(["age-operations"])

    out, err = capfd.readouterr()
    assert status == 1
    assert _MARKER not in out + err
    # The driver's own error holds no value, however it is printed.
    assert _MARKER not in printed[0]
    assert refusal.split("sqlstate=")[1][:5] in printed[0]
    (failed,) = [
        line
        for line in map(json.loads, out.splitlines())
        if line["event"] == "datasets_maintenance_failed"
    ]
    assert (failed["step"], failed["error"]) == ("mark_expired", refusal)
    assert refusal in json.loads(err)["stack_trace"]
