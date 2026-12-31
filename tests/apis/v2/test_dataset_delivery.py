"""The mounted dataset reads emit the delivery fields analytics consumes."""

from __future__ import annotations

from contextlib import asynccontextmanager, nullcontext
from datetime import UTC, datetime, timedelta
from io import BytesIO
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi import APIRouter
from fastapi.testclient import TestClient

import dfo_apis.app as entrypoint
from dfo_apis.datasets.admission.principals import Grant, Principals
from dfo_apis.datasets.runtime.delivery import logger
from dfo_apis.stores.artifacts.named import ObjectMissing
from dfo_apis.stores.database.v2_versions import RecordedFile, Version
from dfo_apis.v2 import datasets, mount
from dfo_apis.v2.known import Relocated
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import PageReads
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


def _mounted_app(monkeypatch, *, with_doors: bool, admission: str):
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
    file = RecordedFile(object_name="csv", bytes=3, sha256="e" * 64)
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
        assert (name, size) == ("parquet", len(fixture))
        reads.append(name)
        return nullcontext(BytesIO(fixture))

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
                caller_of=lambda _: "test",
                admission=SimpleNamespace(count_file=counted.append),
                page_reads=PageReads(),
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
