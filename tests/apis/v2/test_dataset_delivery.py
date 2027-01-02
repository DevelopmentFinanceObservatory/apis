"""The mounted dataset reads emit the delivery fields analytics consumes."""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import threading
import time
from collections.abc import Callable
from contextlib import asynccontextmanager, contextmanager, nullcontext
from datetime import UTC, datetime, timedelta
from http.client import HTTPConnection, HTTPResponse, IncompleteRead
from io import BytesIO
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import uvicorn
from fastapi import APIRouter, Request
from fastapi.testclient import TestClient

import dfo_apis.app as entrypoint
from dfo_apis.datasets.admission.principals import Grant, Principals
from dfo_apis.datasets.runtime.delivery import logger
from dfo_apis.stores.artifacts.named import ObjectMissing
from dfo_apis.stores.database.v2_versions import RecordedFile, Version
from dfo_apis.v2 import datasets, mount
from dfo_apis.v2.known import Relocated
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import OpenWaits, PageReads
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from dfo_data_tools.platform.web.app import Surface
from tests.apis.v2.support import facts_of

_DATASET = "spec_" + "a" * 32
_CV = "cv_" + "b" * 32
_ALIAS = "cv_" + "c" * 32
_WITHDRAWN = "cv_" + "d" * 32
_NOW = datetime(2026, 12, 1, tzinfo=UTC)
_CALLER = "ip:" + "a" * 32
_HEADERS = {
    "X-DFO-Caller-Principal": "test-caller-proof",
    "X-DFO-Caller": _CALLER,
    "X-DFO-Surface": "website",
    "X-DFO-User-Agent": "test-browser/1.0",
}


_CSV = (
    b"stat_var,time_period,value,stat_var_label\r\n"
    b"Measure_A,2020,1.0,Measure A\r\nMeasure_B,2020,2.0,Measure B\r\nMeasure_B,2021,3.0,\r\n"
)


def _mounted_app(
    monkeypatch,
    *,
    with_doors: bool,
    admission: str,
    stored_csv: bytes = _CSV,
    lost: int = 0,
    streams: OpenWaits | None = None,
    turn: asyncio.Lock | None = None,
    caller: Callable[[Request], str] = lambda _: "test",
):
    """`lost` bytes of the recorded CSV are not in storage."""
    for flag in (
        "DFO_WORKER_SURFACE",
        "DFO_WARM_BEFORE_READY",
        "DFO_V2_MOUNT_SERVICE",
        "DFO_V2_MOUNT_JOBS",
        "DFO_V2_MOUNT_SEARCH",
        "DFO_V2_MOUNT_GRAPH",
        "DFO_V2_MOUNT_COMPONENTS",
        "DATASETS_SERVICE_TOKEN_AUDIENCE",
    ):
        monkeypatch.delenv(flag, raising=False)
    monkeypatch.setenv("DFO_DATASETS_SURFACE", "true")
    monkeypatch.setenv("DFO_V2_MOUNT_DATASETS", "true")
    monkeypatch.setenv("DFO_CALLER_PRINCIPAL", "test-caller-proof")
    monkeypatch.setenv("DFO_CALLER_HMAC_KEY", "test-caller-digest")
    monkeypatch.setenv("DFO_TRUSTED_PROXY_HOPS", "1")
    monkeypatch.setenv("DFO_BUILD_COMMIT", "c0ffee")
    monkeypatch.setenv("DFO_ADMISSION", admission)
    surface = Surface(
        name="test",
        prefix="/api/test",
        router=APIRouter(),
        capability_version="test",
        codes={},
        classify=lambda exc: None,
    )
    monkeypatch.setattr(entrypoint, "deployed_surfaces", lambda **_: [surface])

    parquet = BytesIO()
    pq.write_table(
        pa.table(
            {
                "stat_var": ["Measure_A", "Measure_B", "Measure_B"],
                "stat_var_label": ["Measure A", "Measure B", "Measure B"],
                "time_period": ["2020", "2020", "2021"],
                "value": [1.0, 2.0, 3.0],
            }
        ),
        parquet,
    )
    fixture = parquet.getvalue()
    file = RecordedFile("csv", bytes=len(stored_csv) + lost, sha256="e" * 64)
    version = Version(
        version_id=_CV,
        dataset_id=_DATASET,
        built_at=_NOW,
        read_at=_NOW,
        release=None,
        release_read_at=_NOW,
        expires_at=_NOW + timedelta(days=1),
        facts=facts_of(rows_sha256="e" * 64, coverage={"rows": 3}, series=[], series_total=2),
        files={"csv": file, "data": RecordedFile("parquet", len(fixture), "f" * 64)},
        manifest={
            "trace": {
                "resolved_stat_vars": [
                    {"ref": "dcid:Measure_B", "observation_count": 2},
                    {"ref": "dcid:Measure_A", "observation_count": 1},
                ]
            }
        },
    )
    reads: list[str] = []
    counted: list[str] = []
    fail_file = set()

    def read_rows(tier, name, size):
        held = {"parquet": fixture, "csv": stored_csv}[name]
        assert size == len(held) + (lost if name == "csv" else 0)
        reads.append(name)
        if name in fail_file:
            raise ObjectMissing(bucket="test", object_name=name)
        return nullcontext(BytesIO(held))

    def signed_url(tier, name, **options):
        assert name == "csv"
        reads.append(name)
        if name in fail_file:
            raise ObjectMissing(bucket="test", object_name=name)
        return f"https://bucket.invalid/csv{'' if options['method'] == 'GET' else '?head'}"

    def resolve_version(tx, *, dataset_id, version_id):
        if version_id == _ALIAS:
            raise Relocated(
                dataset_id=dataset_id,
                version_id=version_id,
                new_dataset_id=dataset_id,
                new_version_id=_CV,
            )
        if version_id == _WITHDRAWN:
            raise ProblemError("version_withdrawn")
        assert (dataset_id, version_id) == (_DATASET, _CV)
        return version

    @asynccontextmanager
    async def open_runtime(cell, *, datasets):
        cell.set(
            SimpleNamespace(
                store=SimpleNamespace(transaction=lambda **_: nullcontext()),
                files=SimpleNamespace(open=read_rows, signed_url=signed_url),
                caller_of=lambda request: SimpleNamespace(key=caller(request)),
                admission=SimpleNamespace(count_file=lambda caller: counted.append(caller.key)),
                page_reads=PageReads(),
                large_sorts=PageReads(2),
                sorting_turn=threading.Lock(),
                column_streams=streams or OpenWaits(1, 8),
                column_turn=turn or asyncio.Lock(),
                request_scope=nullcontext,
                principals=Principals(
                    header="x-dfo-principal", secrets=(("record-reader", Grant.refresh),)
                ),
            )
        )
        try:
            yield
        finally:
            cell.set(None)

    definition = SimpleNamespace(
        dataset=SimpleNamespace(id=_DATASET, identity_version="1"), stored=None
    )
    head = SimpleNamespace(dataset=SimpleNamespace(latest_version=_CV, checked_at=None))
    monkeypatch.setattr(mount, "open_live_runtime", open_runtime)
    monkeypatch.setattr(datasets, "serving_release", lambda runtime: None)
    monkeypatch.setattr(datasets, "between_parties", lambda runtime: lambda _: False)
    monkeypatch.setattr(datasets, "served_definition", lambda tx, dataset_id: definition)
    monkeypatch.setattr(datasets.v2_versions, "get_head", lambda tx, dataset_id: head)
    monkeypatch.setattr(datasets.v2_versions, "get_version", lambda tx, version_id: version)
    monkeypatch.setattr(datasets.v2_versions, "get_withdrawal", lambda tx, version_id: None)
    monkeypatch.setattr(datasets.v2_versions, "database_now", lambda tx: _NOW)
    monkeypatch.setattr(datasets.v2_versions, "data_built_at", lambda tx, version: None)
    monkeypatch.setattr(datasets, "dataset_stale_reason", lambda *args, **kwargs: None)
    monkeypatch.setattr(datasets, "resolve_version", resolve_version)
    monkeypatch.setattr(datasets.v2_versions, "version_sources", lambda tx, version_id: [])
    monkeypatch.setattr(datasets, "later_files", lambda tx, version: {})
    monkeypatch.setattr(datasets, "read_traces", lambda tx, version: {})
    monkeypatch.setattr(datasets, "_frame_view", lambda runtime, version, **_: {})
    return entrypoint.create_app(with_doors=with_doors), reads, fail_file, counted


@pytest.mark.parametrize("with_doors", (True, False), ids=("combined", "v2-only"))
@pytest.mark.parametrize("admission", ("modules", "classes"))
def test_public_delivery_counts_and_caller(monkeypatch, caplog, with_doors, admission):
    app, reads, fail_file, counted = _mounted_app(
        monkeypatch, with_doors=with_doors, admission=admission
    )
    caplog.set_level("INFO", logger=logger.name)
    definition = f"/v2/datasets/{_DATASET}"
    version = f"{definition}/versions/{_CV}"
    rows = f"{version}/data?format=json&page_size=2"
    file = f"{version}/data?format=csv"
    with TestClient(app, follow_redirects=False) as client:
        for path in (definition, version, rows):
            response = client.get(path, headers=_HEADERS)
            assert response.status_code == 200, response.text
            cached = client.get(
                path, headers={**_HEADERS, "If-None-Match": response.headers["etag"]}
            )
            assert cached.status_code == 304
        answer = client.get(file, headers={**_HEADERS, "X-DFO-Mint-Admission": "background"})
        assert (
            answer.status_code == 302 and answer.headers["location"] == "https://bucket.invalid/csv"
        )
        for path in (definition, version, rows):
            assert client.head(path, headers=_HEADERS).status_code == 200
        # Storage refuses a link signed for the other method.
        assert client.head(file, headers=_HEADERS).headers["location"].endswith("csv?head")
        assert client.get(f"{definition}/versions/{_ALIAS}/data").status_code == 308
        assert client.get(f"{definition}/versions/{_WITHDRAWN}").status_code == 410
        assert client.get(rows + "&page_token=not-issued").status_code == 400
        assert client.get(f"{version}/data?format=invalid").status_code == 400
        internal = f"/internal/presentation/datasets/{_DATASET}/versions/{_CV}/drawing"
        assert client.get(internal, headers={"X-DFO-Principal": "record-reader"}).status_code == 200
        fail_file.add("csv")
        assert client.get(file).status_code == 410
        spoofed = {key: value for key, value in _HEADERS.items() if key != "X-DFO-Caller-Principal"}
        spoofed["X-Forwarded-For"] = "203.0.113.8, 198.51.100.1"
        assert client.get(version, headers=spoofed).status_code == 200

    deliveries = [
        getattr(record, JSON_FIELDS_ATTR)
        for record in caplog.records
        if record.name == logger.name and hasattr(record, JSON_FIELDS_ATTR)
    ]
    direct = deliveries.pop()
    assert direct["door"] == "snapshot"
    assert direct["surface"] == "direct"
    assert direct["caller_source"] == "address"
    assert direct["caller"] == "ip:77395a077b53d44af78032c5a713944d"
    assert direct["user_agent"] != _HEADERS["X-DFO-User-Agent"]
    assert [
        (entry["door"], entry["revalidated"], entry["rows_served"]) for entry in deliveries
    ] == [
        ("definition", False, 0),
        ("definition", True, 0),
        ("snapshot", False, 0),
        ("snapshot", True, 0),
        ("observations", False, 2),
        ("observations", True, 0),
        ("file_selector", False, 3),
    ]
    assert {entry["spec_id"] for entry in deliveries} == {_DATASET}
    assert {entry["content_version"] for entry in deliveries} == {_CV}
    assert {entry["rows_available"] for entry in deliveries} == {3}
    assert {entry["series_count"] for entry in deliveries} == {2}
    assert {entry["measure_count"] for entry in deliveries} == {2}
    assert all(entry["measures"] == ["Measure_A", "Measure_B"] for entry in deliveries[:4])
    assert all(entry["measures"] is None for entry in deliveries[4:])
    assert {entry["caller"] for entry in deliveries} == {_CALLER}
    assert {entry["caller_source"] for entry in deliveries} == {"vouched"}
    assert {entry["surface"] for entry in deliveries} == {"website"}
    assert {entry["user_agent"] for entry in deliveries} == {"test-browser/1.0"}
    assert {entry["admission"] for entry in deliveries[:-1]} == {"foreground"}
    assert deliveries[-1]["admission"] == "background"
    assert all(entry["trace_id"] for entry in deliveries)
    assert len({entry["trace_id"] for entry in deliveries}) == len(deliveries)
    assert reads == ["parquet", "parquet", "csv", "parquet", "csv", "csv"]
    assert counted == ["test"]


@pytest.mark.parametrize("admission", ("modules", "classes"))
def test_chosen_columns_are_a_view_of_the_stored_csv(monkeypatch, caplog, admission):
    app, _, fail_file, counted = _mounted_app(monkeypatch, with_doors=False, admission=admission)
    caplog.set_level("INFO", logger=logger.name)
    versions = f"/v2/datasets/{_DATASET}/versions"
    data = f"{versions}/{_CV}/data"
    every = "stat_var, time_period, value, stat_var_label"
    with TestClient(app, follow_redirects=False) as client:
        for query, said in (
            ("columns=", "none of them empty"),
            ("columns=value,,stat_var", "none of them empty"),
            ("columns=value&format=parquet", "format=csv"),
            (
                "columns=value,a,b,c,d,e,f",
                f"no column a, b, c, d, e and 1 more. Its columns: {every}",
            ),
        ):
            refused = client.get(f"{data}?{query}")
            assert refused.status_code == 400, refused.text
            assert (refused.json()["code"], refused.json()["parameter"]) == (
                "request_invalid",
                "columns",
            )
            assert said in refused.json()["detail"]
        assert client.get(f"{versions}/{_WITHDRAWN}/data?columns=value").status_code == 410
        head = client.head(f"{data}?columns=value")
        assert (head.status_code, head.content, counted) == (200, b"", [])
        assert client.head(f"{data}?columns=nonesuch").status_code == 400

        chosen = client.get(f"{data}?columns=value,value", headers=_HEADERS)
        assert chosen.status_code == 200
        assert chosen.content == (
            b"stat_var,time_period,value\r\n"
            b"Measure_A,2020,1.0\r\nMeasure_B,2020,2.0\r\nMeasure_B,2021,3.0\r\n"
        )
        assert chosen.headers["content-type"].startswith("text/csv")
        assert chosen.headers["cache-control"] == "no-store"
        assert not {"etag", "content-length"} & set(chosen.headers)
        assert f'filename="{_CV}-selected-columns.csv"' in chosen.headers["content-disposition"]
        assert head.headers["content-disposition"] == chosen.headers["content-disposition"]
        assert client.get(f"{data}?columns=stat_var_label,value").content == _CSV
        assert counted == ["test", "test"]

        fail_file.add("csv")
        gone = client.get(f"{data}?columns=value")
        assert (gone.status_code, gone.json()["code"]) == (410, "version_expired")
        assert counted == ["test", "test"]
    deliveries = [getattr(record, JSON_FIELDS_ATTR) for record in caplog.records]
    assert [(entry["door"], entry["rows_served"]) for entry in deliveries] == [
        ("file_selector", 3),
        ("file_selector", 3),
    ]


@contextmanager
def _served(app):
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_config=None))
    thread = threading.Thread(target=server.run)
    thread.start()
    try:
        while not server.started:
            assert thread.is_alive()
            time.sleep(0.01)
        yield server.servers[0].sockets[0].getsockname()[1]
    finally:
        server.should_exit = server.force_exit = True
        thread.join()


def _get(port: int, path: str, caller: str = "a") -> tuple[HTTPConnection, HTTPResponse]:
    connection = HTTPConnection("127.0.0.1", port, timeout=30)
    connection.request("GET", path, headers={"X-Who": caller})
    return connection, connection.getresponse()


def _wait_until(done) -> None:
    deadline = time.monotonic() + 10
    while not done():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def test_a_stream_of_columns_that_cannot_finish_ends_short_and_frees_its_slot(monkeypatch):
    stored = _CSV + b"Measure_B,2021,3.0,Measure B\r\n" * 1_000_000
    path = f"/v2/datasets/{_DATASET}/versions/{_CV}/data?columns=value"
    streams, turn = OpenWaits(1, 2), asyncio.Lock()
    app, *_ = _mounted_app(
        monkeypatch,
        with_doors=False,
        admission="modules",
        stored_csv=stored,
        lost=1,
        streams=streams,
        turn=turn,
        caller=lambda request: request.headers["x-who"],
    )
    with _served(app) as port:
        connection, answer = _get(port, path)
        assert answer.status == 200
        _, busy = _get(port, path)
        assert busy.status == 503 and int(busy.headers["retry-after"]) > 0
        assert json.load(busy)["code"] == "capacity_exhausted"
        # The names are checked first, and a stream nobody reads keeps no other from its turn.
        assert _get(port, f"{path},nonesuch")[1].status == 400
        with pytest.raises(IncompleteRead):
            _get(port, path, "b")[1].read()
        assert streams.total == 1
        with pytest.raises(IncompleteRead):
            answer.read()
        _wait_until(lambda: streams.total == 0)

        connection, answer = _get(port, path)
        assert answer.read(1) and streams.total == 1
        answer.close()
        connection.close()
        _wait_until(lambda: streams.total == 0)

        monkeypatch.setattr("dfo_apis.v2.selected_columns.SEND_STALL_SECONDS", 0.2)
        connection, answer = _get(port, path)
        _wait_until(lambda: streams.total == 0)
        with pytest.raises(IncompleteRead):
            answer.read()


def test_a_stream_that_is_never_sent_or_waits_for_its_turn_frees_its_slot(monkeypatch, caplog):
    streams, turn = OpenWaits(1, 2), asyncio.Lock()
    app, *_ = _mounted_app(
        monkeypatch, with_doors=False, admission="modules", streams=streams, turn=turn
    )
    path = f"/v2/datasets/{_DATASET}/versions/{_CV}/data?columns=value"

    with _served(app) as port:
        # Nothing else takes the turn, and only an awaited lock belongs to a loop.
        asyncio.run(turn.acquire())
        connection = HTTPConnection("127.0.0.1", port, timeout=30)
        connection.request("GET", path)
        _wait_until(lambda: streams.total == 1)
        connection.close()
        _wait_until(lambda: streams.total == 0)
        turn.release()
        assert _get(port, path)[1].read().startswith(b"stat_var,time_period,value")
        assert not [record for record in caplog.records if record.levelno >= logging.ERROR]

    def fail(*args, **kwargs):
        raise RuntimeError("no log")

    monkeypatch.setattr(datasets, "delivered", fail)
    gc.disable()
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            assert client.get(path).status_code == 500
        assert streams.total == 0
    finally:
        gc.enable()


def test_rows_newest_first_page_by_page(monkeypatch):
    app, *_ = _mounted_app(monkeypatch, with_doors=False, admission="modules")
    data = f"/v2/datasets/{_DATASET}/versions/{_CV}/data"
    with TestClient(app, follow_redirects=False) as client:

        def page(query):
            return client.get(f"{data}?page_size=2&{query}", headers=_HEADERS)

        first = page("format=json&order=newest").json()
        token = first["next_page_token"]
        rest = page(f"format=json&order=newest&page_token={token}").json()
        values = [row["value"] for row in first["items"] + rest["items"]]
        assert values == [3.0, 2.0, 1.0]
        assert "next_page_token" not in rest

        as_stored = page("format=json").json()
        assert page("format=json&order=file").json() == as_stored
        for refused in (
            f"format=json&page_token={token}",
            f"format=json&order=newest&page_token={as_stored['next_page_token']}",
            "format=csv&order=newest",
            "format=json&order=oldest",
        ):
            assert page(refused).status_code == 400
