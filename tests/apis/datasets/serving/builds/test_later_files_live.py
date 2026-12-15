"""The xlsx and the bundle a v2 version gets after publication (`builds.later_files`,
`doors.worker.v2_jobs.run_file_job`) against a migrated Postgres clone: the publication's file
jobs, the worker that writes and records each file, a kept version's pinned copy, the xlsx row
ceiling, the licence deny-list, and a crash between the version's commit and the dispatch of its
file jobs."""

from __future__ import annotations

import csv
import io
import json
import os
import signal
import subprocess
import sys
import threading
import zipfile
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import openpyxl
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
import pytest

from dfo_apis.datasets.admission.ledger import ByteLedger, CallerClass
from dfo_apis.datasets.doors.worker import v2_jobs
from dfo_apis.datasets.doors.worker.v2_jobs import run_build_job, run_file_job
from dfo_apis.datasets.serving.builds import later_files
from dfo_apis.datasets.serving.builds.build import BuildServices
from dfo_apis.datasets.serving.builds.files import attempt_prefix
from dfo_apis.datasets.serving.builds.keeping import Holder, keep
from dfo_apis.datasets.serving.builds.later_files import BUNDLE_FILE, XLSX_FILE
from dfo_apis.datasets.serving.builds.takedown import take_down
from dfo_apis.datasets.serving.operations.dispatch import recover_jobs
from dfo_apis.datasets.serving.operations.jobs import (
    FILE_KINDS,
    INTERNAL_ERROR,
    JOB_MAX_ATTEMPTS,
    TOO_MANY_ROWS,
    Job,
    LiveJobStore,
    file_fingerprint,
    insert_file_job,
)
from dfo_apis.datasets.serving.operations.task_client import FakeTaskClient
from dfo_apis.datasets.wire.refusals.mint import MintBackpressure
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from tests.apis.datasets.serving.builds._support import (
    LABELS,
    DirectoryCopies,
    DirectoryObjects,
    build_deps,
    register_definition,
)
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    database_name,
    live_database,  # noqa: F401 (fixture)
)

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

_RUNTIME = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")
_REPO = Path(__file__).resolve().parents[5]
_SITE = "https://site.test"
_BUNDLE_MEMBERS = {
    "README.md",
    "SOURCES.md",
    "CITATION.cff",
    "datapackage.json",
    "data/codes.csv",
    "definition.json",
    "request.json",
}


class _Clock:
    """The database clock's instant, moved forward by `ahead`."""

    def __init__(self) -> None:
        self.ahead = timedelta(0)

    def __call__(self) -> datetime:
        return datetime.now(UTC) + self.ahead


@pytest.fixture
def store() -> Iterator[LiveDatasetStore]:
    pool = ConnectionPool(connect=connect_live_as(_RUNTIME) if _RUNTIME else connect_live, size=4)
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


@pytest.fixture
def clock() -> _Clock:
    return _Clock()


@pytest.fixture
def jobs(store, clock) -> LiveJobStore:
    return LiveJobStore(store=store, now=clock, backlog_max=20, deadline_seconds=3_600)


@pytest.fixture
def objects(tmp_path: Path) -> DirectoryObjects:
    return DirectoryObjects(tmp_path / "bucket")


@pytest.fixture
def copies(objects: DirectoryObjects, tmp_path: Path) -> DirectoryCopies:
    return DirectoryCopies(objects, tmp_path / "pinned")


@pytest.fixture
def services(store, objects, copies) -> BuildServices:
    return BuildServices(
        store=store,
        objects=objects,
        reads={Tier.working: objects, Tier.pinned: copies.target},
        copies=copies,
        site_url=_SITE,
    )


def _sql(statement: str, *params: object) -> list[tuple]:
    connection = connect_live()
    try:
        cursor = connection.cursor()
        cursor.execute(statement, params)
        rows = cursor.fetchall() if cursor.description else []
        connection.commit()
        return [tuple(row) for row in rows]
    finally:
        connection.close()


def _published(
    store, jobs: LiveJobStore, services: BuildServices, *, labels: dict[str, str] = LABELS
) -> tuple[str, str]:
    """Build and publish the dataset's version through a worker job, reading `labels`, and
    return the dataset and the `cv_`."""
    dataset = register_definition(build_deps(store))
    job, _ = jobs.create_or_join(
        kind="build",
        dataset=dataset,
        mode="latest",
        build_rule="r1",
        estimate=Estimate(rows=2, requests=1),
        inline=False,
    )
    claimed = jobs.claim(job.id, submission_count=job.submission_count)
    assert claimed is not None
    run_build_job(
        job=claimed, job_store=jobs, deps=build_deps(store, labels=labels), services=services
    )
    final = jobs.get(job.id)
    assert final is not None and final.result_version is not None, final
    return dataset, final.result_version


def _file_jobs(dataset: str, version_id: str) -> dict[str, tuple[str, str, str | None, str]]:
    rows = _sql(
        "SELECT kind, id, fingerprint, caller, state FROM datasets.operation "
        "WHERE dataset = %s AND kind <> 'build'",
        dataset,
    )
    assert all(row[2].startswith(version_id) for row in rows)
    return {row[0]: (row[1], row[2], row[3], row[4]) for row in rows}


def _run_file(jobs: LiveJobStore, store, services: BuildServices, job_id: str) -> Job:
    job = jobs.get(job_id)
    assert job is not None
    claimed = jobs.claim(job_id, submission_count=job.submission_count)
    assert claimed is not None
    run_file_job(job=claimed, job_store=jobs, deps=build_deps(store), services=services)
    final = jobs.get(job_id)
    assert final is not None
    return final


def _version(store, version_id: str) -> v2.Version:
    with store.transaction() as tx:
        version = v2.get_version(tx, version_id)
    assert version is not None
    return version


def test_publication_leaves_one_pending_file_job_per_file_outside_the_caps(store, jobs, objects):
    dispatched: list[Job] = []
    services = BuildServices(store=store, objects=objects, dispatch=dispatched.append)

    dataset, version_id = _published(store, jobs, services)

    rows = _file_jobs(dataset, version_id)
    assert {kind: rows[kind][1:] for kind in rows} == {
        kind: (file_fingerprint(version_id=version_id, kind=kind), None, "pending")
        for kind in FILE_KINDS
    }
    assert sorted((job.kind, job.file_version) for job in dispatched) == [
        ("bundle", version_id),
        ("xlsx", version_id),
    ]
    # The backlog leaves them out: a worker build still fits under a backlog of 1.
    tight = LiveJobStore(store=store, backlog_max=1, deadline_seconds=3_600)
    _, inserted = tight.create_or_join(
        kind="build",
        dataset=dataset,
        mode="latest",
        build_rule="r1",
        estimate=Estimate(rows=2, requests=1),
        inline=False,
        caller="user:a",
    )
    assert inserted
    assert tight.queued_jobs("user:a") == 1


def test_the_worker_writes_each_file_and_records_it(store, jobs, objects, services):
    dataset, version_id = _published(store, jobs, services)
    rows = _file_jobs(dataset, version_id)

    finals = {kind: _run_file(jobs, store, services, rows[kind][0]) for kind in FILE_KINDS}

    assert {kind: final.status for kind, final in finals.items()} == {
        "xlsx": "succeeded",
        "bundle": "succeeded",
    }
    version = _version(store, version_id)
    for kind, name in (("xlsx", XLSX_FILE), ("bundle", BUNDLE_FILE)):
        recorded = version.files[kind]
        prefix = attempt_prefix(version_id=version_id, job_id=rows[kind][0], attempt=1)
        assert recorded.object_name == prefix + name
        assert recorded.sha256 == objects.sha256(recorded.object_name)
        assert recorded.bytes == (objects.root / recorded.object_name).stat().st_size
    csv_text = (objects.root / version.files["csv"].object_name).read_text()
    csv_rows = list(csv.reader(io.StringIO(csv_text)))
    sheet = openpyxl.load_workbook(objects.root / version.files["xlsx"].object_name)["data"]
    cells = [[cell.value for cell in row] for row in sheet.iter_rows()]
    assert cells[0] == csv_rows[0]
    assert [row[csv_rows[0].index("recipient_label")] for row in cells[1:]] == ["Kenya", "Kenya"]
    assert all(isinstance(row[csv_rows[0].index("value")], int | float) for row in cells[1:])


def test_the_bundle_has_every_named_member_and_the_codes_the_rows_use(
    store, jobs, objects, services
):
    dataset, version_id = _published(store, jobs, services)
    _run_file(jobs, store, services, _file_jobs(dataset, version_id)["bundle"][0])

    version = _version(store, version_id)
    with zipfile.ZipFile(objects.root / version.files["bundle"].object_name) as bundle:
        names = set(bundle.namelist())
        codes = list(csv.DictReader(io.StringIO(bundle.read("data/codes.csv").decode())))
        data = [name for name in names if name.endswith(".csv") and name != "data/codes.csv"]
        request = json.loads(bundle.read("request.json"))
        definition = json.loads(bundle.read("definition.json"))
    assert names >= _BUNDLE_MEMBERS
    assert len(data) == 1
    assert request == {
        "method": "POST",
        "href": f"/v2/datasets/{dataset}/versions?rebuild={version_id}",
        "body": {},
    }
    assert definition
    with zipfile.ZipFile(objects.root / version.files["bundle"].object_name) as bundle:
        readme = bundle.read("README.md").decode()
        package = json.loads(bundle.read("datapackage.json"))
    link = f"{_SITE}/v2/datasets/{dataset}/versions/{version_id}"
    assert link in readme
    assert package["id"] == link
    rows = pq.read_table(objects.root / version.files["parquet"].object_name).to_pylist()
    used = {row[column] for row in rows for column in ("recipient", "stat_var", "provenance")}
    labels = {entry["code"]: entry["label"] for entry in codes}
    assert used <= labels.keys()
    assert labels["country/KEN"] == "Kenya"


def test_a_file_written_after_the_keep_goes_to_the_pinned_bucket(
    store, jobs, objects, copies, services
):
    dataset, version_id = _published(store, jobs, services)
    keep(store, copies, version_id=version_id, holder=Holder(kind="component", id="cmp_a"))

    final = _run_file(jobs, store, services, _file_jobs(dataset, version_id)["xlsx"][0])

    assert final.status == "succeeded"
    recorded = _version(store, version_id).files["xlsx"]
    assert copies.target.sha256(recorded.object_name) == recorded.sha256


def _take_down(store, objects: DirectoryObjects, copies: DirectoryCopies, version_id: str):
    return take_down(
        store,
        {Tier.working: objects, Tier.pinned: copies.target},
        version_id=version_id,
        reason="test",
        withdrawn_by="test",
    )


@pytest.mark.parametrize(
    "patched",
    [
        # The takedown commits before the attempt creates its object.
        pytest.param("write_later_file", id="before-the-upload"),
        # The object is in the working bucket; the takedown commits before the record.
        pytest.param("record_later_file", id="between-upload-and-record"),
    ],
)
def test_a_takedown_during_a_kept_version_s_xlsx_leaves_both_buckets_empty(
    store, jobs, objects, copies, services, monkeypatch, patched
):
    dataset, version_id = _published(store, jobs, services)
    keep(store, copies, version_id=version_id, holder=Holder(kind="component", id="cmp_a"))
    original = getattr(v2_jobs, patched)

    def taken_down_first(*args, **kwargs):
        _take_down(store, objects, copies, version_id)
        assert objects.names() == [] and copies.target.names() == []
        return original(*args, **kwargs)

    monkeypatch.setattr(v2_jobs, patched, taken_down_first)

    final = _run_file(jobs, store, services, _file_jobs(dataset, version_id)["xlsx"][0])

    assert (final.status, final.problem and final.problem["code"]) == (
        "failed",
        "version_withdrawn",
    )
    assert (objects.names(), copies.target.names()) == ([], [])
    assert "xlsx" not in _version(store, version_id).files
    # The takedown ended the version's other file job too.
    assert _file_jobs(dataset, version_id)["bundle"][3] == "failed"


def test_a_file_recorded_before_the_takedown_is_deleted_from_both_buckets(
    store, jobs, objects, copies, services
):
    dataset, version_id = _published(store, jobs, services)
    keep(store, copies, version_id=version_id, holder=Holder(kind="component", id="cmp_a"))
    final = _run_file(jobs, store, services, _file_jobs(dataset, version_id)["xlsx"][0])
    assert final.status == "succeeded"
    recorded = _version(store, version_id).files["xlsx"].object_name
    assert recorded in objects.names() and recorded in copies.target.names()

    outcome = _take_down(store, objects, copies, version_id)

    assert outcome.failed_deletes == []
    assert (objects.names(), copies.target.names()) == ([], [])


def test_a_file_job_of_a_withdrawn_version_fails_before_it_reads(
    store, jobs, objects, copies, services, monkeypatch
):
    dataset, version_id = _published(store, jobs, services)
    _take_down(store, objects, copies, version_id)
    # A job a concurrent publication inserted after the takedown failed the live ones.
    with store.transaction() as tx:
        inserted = insert_file_job(tx, dataset=dataset, version_id=version_id, kind="bundle")
    assert inserted is not None and inserted.status == "queued"
    monkeypatch.setattr(v2_jobs, "_read", lambda *a: pytest.fail("a withdrawn version was read"))

    final = _run_file(jobs, store, services, inserted.id)

    assert (final.status, final.problem and final.problem["code"]) == (
        "failed",
        "version_withdrawn",
    )
    assert (objects.names(), copies.target.names()) == ([], [])


def test_an_xlsx_over_the_row_ceiling_fails_with_too_many_rows(
    store, jobs, objects, services, monkeypatch
):
    dataset, version_id = _published(store, jobs, services)
    monkeypatch.setattr(later_files, "XLSX_MAX_ROWS", 1)

    final = _run_file(jobs, store, services, _file_jobs(dataset, version_id)["xlsx"][0])

    assert final.status == "failed"
    assert final.problem is not None
    assert (final.problem["status"], final.problem["code"]) == (422, "too_many_rows")
    assert "xlsx" not in _version(store, version_id).files
    assert not [name for name in objects.names() if name.endswith(XLSX_FILE)]


def test_an_xlsx_keeps_a_label_with_a_line_break(store, jobs, objects, services, monkeypatch):
    labels = {**LABELS, "country/KEN": "Ken\nya"}
    dataset, version_id = _published(store, jobs, services, labels=labels)
    # A block that ends just after the label's line break, as a CSV past pyarrow's 1 MiB
    # block can somewhere.
    stored_csv = (objects.root / _version(store, version_id).files["csv"].object_name).read_bytes()
    block_size = stored_csv.index(b"Ken\nya") + len(b"Ken\n")
    read_csv = pacsv.read_csv
    monkeypatch.setattr(
        pacsv,
        "read_csv",
        lambda source, **options: read_csv(
            source, read_options=pacsv.ReadOptions(block_size=block_size), **options
        ),
    )

    final = _run_file(jobs, store, services, _file_jobs(dataset, version_id)["xlsx"][0])

    assert final.status == "succeeded", final.problem
    sheet = openpyxl.load_workbook(
        objects.root / _version(store, version_id).files["xlsx"].object_name
    )["data"]
    rows = [[cell.value for cell in row] for row in sheet.iter_rows()]
    column = rows[0].index("recipient_label")
    assert [row[column] for row in rows[1:]] == ["Ken\nya", "Ken\nya"]


def test_an_xlsx_drops_the_characters_a_workbook_cannot_hold(store, jobs, objects, services):
    labels = {**LABELS, "country/KEN": "Ken\x0bya\x1f"}
    dataset, version_id = _published(store, jobs, services, labels=labels)

    final = _run_file(jobs, store, services, _file_jobs(dataset, version_id)["xlsx"][0])

    assert final.status == "succeeded", final.problem
    sheet = openpyxl.load_workbook(
        objects.root / _version(store, version_id).files["xlsx"].object_name
    )["data"]
    rows = [[cell.value for cell in row] for row in sheet.iter_rows()]
    column = rows[0].index("recipient_label")
    assert [row[column] for row in rows[1:]] == ["Kenya", "Kenya"]


def test_an_xlsx_with_a_cell_past_excel_s_limit_fails_with_excel_limit(
    store, jobs, objects, services
):
    labels = {**LABELS, "country/KEN": "K" * 40_000}
    dataset, version_id = _published(store, jobs, services, labels=labels)

    final = _run_file(jobs, store, services, _file_jobs(dataset, version_id)["xlsx"][0])

    assert final.status == "failed"
    assert final.problem is not None
    assert (final.problem["status"], final.problem["code"]) == (422, "excel_limit")
    assert "xlsx" not in _version(store, version_id).files
    assert not [name for name in objects.names() if name.endswith(XLSX_FILE)]


@pytest.mark.parametrize(
    ("problem", "attempts", "restarted"),
    [
        pytest.param(INTERNAL_ERROR, 1, True, id="retry-under-the-cap"),
        pytest.param(INTERNAL_ERROR, JOB_MAX_ATTEMPTS, False, id="retry-at-the-cap"),
        pytest.param(TOO_MANY_ROWS, 1, False, id="fix"),
    ],
)
def test_recover_restarts_a_failed_file_job_only_for_action_retry_under_the_cap(
    store, jobs, services, problem, attempts, restarted
):
    dataset, version_id = _published(store, jobs, services)
    job_id = _file_jobs(dataset, version_id)["xlsx"][0]
    for attempt in range(1, attempts + 1):
        job = jobs.get(job_id)
        assert job is not None
        if job.state == "failed":
            _sql("UPDATE datasets.operation SET state = 'pending' WHERE id = %s", job_id)
        claimed = jobs.claim(job_id, submission_count=job.submission_count)
        assert claimed is not None and claimed.attempt_count == attempt
        jobs.fail(job_id, attempt=attempt, problem=problem)
    tasks = FakeTaskClient()

    recovered = recover_jobs(job_store=jobs, task_client=tasks)

    assert recovered.retried == int(restarted)
    assert (job_id in dict(tasks.enqueued)) is restarted
    after = jobs.get(job_id)
    assert after is not None
    assert after.status == ("queued" if restarted else "failed")
    assert after.attempt_count == attempts


def test_a_file_job_renders_under_the_ledger_charge(store, jobs, objects, services):
    dataset, version_id = _published(store, jobs, services)
    deps = build_deps(store)
    charge = deps.settings.materialise_build_charge_bytes
    ledger = ByteLedger.single(charge)
    deps = replace(
        deps,
        materialise_ledger=ledger,
        settings=deps.settings.model_copy(update={"materialise_wait_seconds": 0.05}),
    )
    held: list[object] = []
    # Another thread holds the whole budget, as a build running beside the file job would.
    holder = threading.Thread(
        target=lambda: held.append(ledger.try_reserve(charge, caller=CallerClass.outside))
    )
    holder.start()
    holder.join()
    assert held[0] is not None
    job_id = _file_jobs(dataset, version_id)["xlsx"][0]
    job = jobs.get(job_id)
    assert job is not None
    claimed = jobs.claim(job_id, submission_count=job.submission_count)
    assert claimed is not None

    with pytest.raises(MintBackpressure):
        run_file_job(job=claimed, job_store=jobs, deps=deps, services=services)

    assert not [name for name in objects.names() if name.endswith(XLSX_FILE)]


def test_a_bundle_of_a_source_on_the_deny_list_fails_before_any_render(
    store, jobs, objects, services, monkeypatch
):
    dataset, version_id = _published(store, jobs, services)
    monkeypatch.setattr(v2_jobs, "restricted_sources", lambda: {"OECD_DAC2A": "no resale"})

    final = _run_file(jobs, store, services, _file_jobs(dataset, version_id)["bundle"][0])

    assert final.problem is not None
    assert (final.problem["status"], final.problem["code"]) == (403, "licence_not_redistributable")
    assert not [name for name in objects.names() if name.endswith(BUNDLE_FILE)]


def test_a_crash_after_the_version_commit_and_before_dispatch_ends_with_both_files(
    store, jobs, clock, objects, services
):
    dataset = register_definition(build_deps(store))
    job, _ = jobs.create_or_join(
        kind="build",
        dataset=dataset,
        mode="latest",
        build_rule="r1",
        estimate=Estimate(rows=2, requests=1),
        inline=False,
    )
    child = subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.apis.datasets.serving.builds._crash_child",
            database_name(),
            str(objects.root),
            "before_dispatch",
            dataset,
            job.id,
            str(job.submission_count),
        ],
        cwd=_REPO,
        env={"SEARCH_GRAPH_BASE": "https://graph.offline.invalid", **os.environ},
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert child.returncode == -signal.SIGKILL, child.stderr[-4_000:]
    built = jobs.get(job.id)
    assert built is not None and built.status == "succeeded" and built.result_version
    version_id = built.result_version
    assert set(_file_jobs(dataset, version_id)) == set(FILE_KINDS)

    clock.ahead = timedelta(minutes=11)
    tasks = FakeTaskClient()
    recovered = recover_jobs(job_store=jobs, task_client=tasks)

    assert recovered.dispatched == 2
    clock.ahead = timedelta(0)
    for job_id, submission in tasks.enqueued:
        claimed = jobs.claim(job_id, submission_count=submission)
        assert claimed is not None
        run_file_job(job=claimed, job_store=jobs, deps=build_deps(store), services=services)
    version = _version(store, version_id)
    assert {"xlsx", "bundle"} <= version.files.keys()
    for kind in FILE_KINDS:
        assert objects.sha256(version.files[kind].object_name) == version.files[kind].sha256


def _built_again(
    store, jobs: LiveJobStore, services: BuildServices, dataset: str, *, labels: dict[str, str]
) -> str:
    """Build and publish the dataset again through a worker job, reading `labels`, and return
    the `cv_`."""
    job, _ = jobs.create_or_join(
        kind="build",
        dataset=dataset,
        mode="latest",
        build_rule="r1",
        estimate=Estimate(rows=2, requests=1),
        inline=False,
    )
    claimed = jobs.claim(job.id, submission_count=job.submission_count)
    assert claimed is not None
    run_build_job(
        job=claimed, job_store=jobs, deps=build_deps(store, labels=labels), services=services
    )
    final = jobs.get(job.id)
    assert final is not None and final.result_version is not None, final
    return final.result_version


def _xlsx_jobs(dataset: str) -> list[tuple[str, str]]:
    return [
        (row[0], row[1])
        for row in _sql(
            "SELECT id, state FROM datasets.operation WHERE dataset = %s AND kind = 'xlsx' "
            "ORDER BY created_at, id",
            dataset,
        )
    ]


def test_a_refresh_while_an_xlsx_renders_fails_its_job_and_the_new_job_writes_from_the_new_csv(
    store, jobs, objects, services, monkeypatch
):
    dataset, version_id = _published(store, jobs, services)
    old_job = _file_jobs(dataset, version_id)["xlsx"][0]
    renamed = {**LABELS, "country/KEN": "Kenya renamed"}
    record = v2_jobs.record_later_file

    def refreshed_first(*args, **kwargs):
        _sql(
            "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day', "
            "built_at = now() - interval '31 days' WHERE id = %s",
            version_id,
        )
        assert _built_again(store, jobs, services, dataset, labels=renamed) == version_id
        return record(*args, **kwargs)

    monkeypatch.setattr(v2_jobs, "record_later_file", refreshed_first)
    old = _run_file(jobs, store, services, old_job)
    monkeypatch.undo()

    assert (old.status, old.problem and old.problem["code"]) == ("failed", "version_expired")
    assert "xlsx" not in _version(store, version_id).files
    (first, _), (new_job, new_state) = _xlsx_jobs(dataset)
    assert (first, new_state) == (old_job, "pending")
    assert _run_file(jobs, store, services, new_job).status == "succeeded"
    version = _version(store, version_id)
    prefix = attempt_prefix(version_id=version_id, job_id=new_job, attempt=1)
    assert version.files["xlsx"].object_name == prefix + XLSX_FILE
    csv_text = (objects.root / version.files["csv"].object_name).read_text()
    assert "Kenya renamed" in csv_text
    sheet = openpyxl.load_workbook(objects.root / version.files["xlsx"].object_name)["data"]
    header = [cell.value for cell in next(sheet.iter_rows())]
    labels = [row[header.index("recipient_label")].value for row in sheet.iter_rows(min_row=2)]
    assert labels == ["Kenya renamed", "Kenya renamed"]


def test_a_file_job_records_nothing_on_a_row_another_build_rewrote_without_failing_it(
    store, jobs, objects, services, monkeypatch
):
    # An image that rewrites the build columns and fails no file job, such as one rolled back
    # past the rewrite's job failure, leaves the old attempt live.
    dataset, version_id = _published(store, jobs, services)
    record = v2_jobs.record_later_file

    def rewritten_first(*args, **kwargs):
        _sql(
            "UPDATE datasets.v2_version SET files = jsonb_set(files, '{parquet,object}', "
            "to_jsonb(%s::text)) WHERE id = %s",
            f"{version_id}/job_other.1/canonical.parquet",
            version_id,
        )
        return record(*args, **kwargs)

    monkeypatch.setattr(v2_jobs, "record_later_file", rewritten_first)

    final = _run_file(jobs, store, services, _file_jobs(dataset, version_id)["xlsx"][0])

    assert (final.status, final.problem and final.problem["code"]) == (
        "failed",
        "version_expired",
    )
    assert "xlsx" not in _version(store, version_id).files
