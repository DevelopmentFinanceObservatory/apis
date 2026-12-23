"""A migration and a maintenance task that Postgres refuses print the error's names and none of
the row's values. Skipped unless DFO_DATASET_STORE_LIVE_DSN is set."""

import functools
import json
import logging
import socket
import subprocess
import sys
import traceback
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

from dfo_apis.maintenance import cli, upkeep
from dfo_apis.stores.database import migrate
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_data_tools.platform.telemetry.cloud_logging import JsonFormatter
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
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
        "DATASETS_SDMX_BASE_URL": "http://127.0.0.1:9",
    }.items():
        monkeypatch.setenv(name, value)


@pytest.fixture
def store(live_database: None) -> Iterator[LiveDatasetStore]:  # noqa: F811
    pool = ConnectionPool(connect=connect_live, size=1)
    yield LiveDatasetStore(connections=pool)
    pool.close_all()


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


def test_an_errors_text_copied_elsewhere_holds_no_value(store: LiveDatasetStore):
    """The text of a refused row's error, in each place a caller can carry it to."""
    sql, refusal = _REFUSED["unique"]
    sqlstate = refusal.split("sqlstate=")[1][:5]
    with store.transaction() as tx:
        tx.execute(_TABLES)
        tx.execute("CREATE TABLE datasets.job_failure (detail text)")

    def reraised() -> None:
        try:
            with store.transaction() as tx:
                tx.execute(sql)
        except Exception as exc:
            raise RuntimeError(f"the write failed: {exc}") from None

    with pytest.raises(RuntimeError) as raised:
        reraised()
    driver_error = raised.value.__context__
    assert driver_error is not None

    with store.transaction() as tx:
        tx.execute("INSERT INTO datasets.job_failure VALUES (%s)", (str(driver_error),))
        stored = tx.fetch_one("SELECT detail FROM datasets.job_failure")
    record = logging.LogRecord("t", logging.ERROR, __file__, 1, f"failed: {driver_error}", (), None)
    record.json_fields = {"failure": str(driver_error)}
    logged = json.loads(JsonFormatter(project="p-1").format(record))

    for text in (str(stored), logged["message"], logged["failure"], str(raised.value)):
        assert sqlstate in text
        assert _MARKER not in text


_SERVICE = """
from fastapi import APIRouter, Body

from dfo_apis.stores.database.provider import shared_pool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_data_tools.platform.web.app import Surface, create_app

router = APIRouter()


@router.post("/api/t/rows")
def write(name: str = Body(embed=True)) -> None:
    with LiveDatasetStore(connections=shared_pool()).transaction() as tx:
        tx.execute("INSERT INTO datasets.job_row VALUES (%s, 1), (%s, 2)", (name, name))


app = create_app(
    [Surface(name="t", prefix="/api/t", router=router, capability_version="v-t", codes={})]
)
"""


@pytest.mark.live
def test_a_running_service_logs_a_refused_row_without_its_values(
    store: LiveDatasetStore, tmp_path: Path
):
    """Uvicorn under the deployed log config, which prints an unhandled error's traceback."""
    with store.transaction() as tx:
        tx.execute(_TABLES)
    (tmp_path / "service.py").write_text(_SERVICE)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    config = Path(__file__).parents[3] / "log-config.json"
    log = tmp_path / "service.log"
    with log.open("w") as output:
        command = [sys.executable, "-m", "uvicorn", "service:app", "--port", str(port)]
        service = subprocess.Popen(
            [*command, "--app-dir", str(tmp_path), "--log-config", str(config)],
            stdout=output,
            stderr=subprocess.STDOUT,
        )
        try:
            transport = httpx.HTTPTransport(retries=8)
            with httpx.Client(transport=transport, timeout=30) as client:
                answer = client.post(f"http://127.0.0.1:{port}/api/t/rows", json={"name": _MARKER})
        finally:
            service.terminate()
            service.wait(timeout=30)

    assert answer.status_code == 500
    assert _MARKER not in answer.text
    lines = log.read_text()
    assert _MARKER not in lines
    failed = [line for line in lines.splitlines() if "Traceback" in line]
    assert failed
    assert all("23505" in line and "job_row_name" in line for line in failed)
