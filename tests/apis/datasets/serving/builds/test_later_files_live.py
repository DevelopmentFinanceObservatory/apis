"""The xlsx and the bundle a v2 version gets after publication (`builds.later_files`,
`doors.worker.v2_jobs.run_file_job`) against a migrated Postgres clone: the publication's file
jobs, the worker that writes and records each file, a kept version's pinned copy, the xlsx row
ceiling, the licence deny-list, and a crash between the version's commit and the dispatch of its
file jobs."""

from __future__ import annotations

import csv
import html
import io
import json
import os
import signal
import subprocess
import sys
import threading
import zipfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import openpyxl
import pyarrow.parquet as pq
import pytest

from dfo_apis.datasets.admission.ledger import ByteLedger, CallerClass
from dfo_apis.datasets.execution import v2_jobs
from dfo_apis.datasets.execution.v2_jobs import run_build_job, run_file_job
from dfo_apis.datasets.serving.builds import expiry, keeping, later_files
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
    insert_file_jobs,
    insert_missing_file_jobs,
    recover_retries,
)
from dfo_apis.datasets.serving.operations.task_client import FakeTaskClient
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.v2.citation_links import CitedVersion, landing_page
from dfo_data_tools.datacommons.graph.errors import GraphCapExceededError, GraphReadError
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from tests.apis.datasets.serving.builds._support import (
    ATTRIBUTION,
    LABELS,
    DirectoryCopies,
    DirectoryObjects,
    DispatchedJobs,
    assert_expiry_within_working_objects,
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


# The first deferral of the job for a release swap, moved an hour back.
_FIRST_DEFERRED_AN_HOUR_AGO = (
    "UPDATE datasets.operation SET resume_state = jsonb_set(resume_state, "
    "'{swap_deferred_since}', to_jsonb(now() - interval '1 hour')) WHERE id = %s"
)


def _run_file(
    jobs: LiveJobStore,
    store,
    services: BuildServices,
    job_id: str,
    *,
    deps: DefinitionDeps | None = None,
) -> Job:
    job = jobs.get(job_id)
    assert job is not None
    claimed = jobs.claim(job_id, submission_count=job.submission_count)
    assert claimed is not None
    run_file_job(
        job=claimed,
        job_store=jobs,
        deps=build_deps(store) if deps is None else deps,
        services=services,
    )
    final = jobs.get(job_id)
    assert final is not None
    return final


def _version(store, version_id: str) -> v2.Version:
    with store.transaction() as tx:
        version = v2.get_version(tx, version_id)
    assert version is not None
    return version


def test_publication_leaves_one_pending_file_job_per_file_outside_the_caps(store, jobs, objects):
    dispatched = DispatchedJobs()
    services = BuildServices(store=store, objects=objects, dispatch=dispatched)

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
    """Each file job writes its file and records it. A file recorded after publication was
    registered later than the build's names, so the version's expiry stands and stays within
    the working objects' lifecycle."""
    dataset, version_id = _published(store, jobs, services)
    rows = _file_jobs(dataset, version_id)
    published = _version(store, version_id).expires_at

    finals = {kind: _run_file(jobs, store, services, rows[kind][0]) for kind in FILE_KINDS}

    assert {kind: final.status for kind, final in finals.items()} == {
        "xlsx": "succeeded",
        "bundle": "succeeded",
    }
    version = _version(store, version_id)
    assert version.expires_at == published
    assert_expiry_within_working_objects(store, version_id)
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


@pytest.mark.parametrize("set_aside", [False, True])
def test_the_bundle_has_every_named_member_and_the_codes_the_rows_use(
    store, jobs, objects, services, set_aside
):
    """The README also has the version's warnings about its figures, and no other. The bundle
    links the latest data unless the dataset is one the importer set aside."""
    dataset, version_id = _published(store, jobs, services)
    if set_aside:
        with store.transaction() as tx:
            v2.put_held_id(tx, dataset, v2.HeldId("no_family", "0" * 64))
    warnings = [
        {"code": "places_or_donors_overlap", "severity": "warn", "detail": "Kenya counts twice."},
        {"code": "origin_catalogue_stale", "severity": "warn", "detail": "An old catalogue."},
    ]
    _sql(
        "UPDATE datasets.v2_version SET facts = facts || %s::jsonb WHERE id = %s",
        json.dumps(
            {
                "warnings": warnings,
                "title": "ODA to Kenya",
                "sentence": "ODA to Kenya, all years.",
                "unit": {"code": '{"base_year": 2015}', "label": "Constant 2015 US dollars"},
            }
        ),
        version_id,
    )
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
        "href": f"/v2/datasets/{dataset}/versions",
        "body": {"rebuild": version_id},
    }
    assert definition
    with zipfile.ZipFile(objects.root / version.files["bundle"].object_name) as bundle:
        readme = bundle.read("README.md").decode()
        package = json.loads(bundle.read("datapackage.json"))
    versions = f"{_SITE}/v2/datasets/{dataset}/versions"
    assert package["dfo"]["links"].get("latest") == (None if set_aside else versions)
    link = f"{_SITE}/v/{version_id}"
    assert link in readme
    assert readme.startswith("# ODA to Kenya\n\n") and "\nODA to Kenya, all years. " in readme
    assert "Unit: Constant 2015 US dollars" in readme and package["title"] == "ODA to Kenya"
    assert "- Kenya counts twice.\n" in readme and "An old catalogue." not in readme
    assert package["id"] == link
    labels = {entry["code"]: entry["label"] for entry in codes}
    assert labels["country/KEN"] == "Kenya"
    assert f"/v/{version_id}/data?format=bundle" in readme
    assert (f"{versions}?format=csv" in readme) != set_aside


def test_a_file_written_after_the_keep_goes_to_the_pinned_bucket(
    store, jobs, objects, copies, services
):
    dataset, version_id = _published(store, jobs, services)
    keep(store, copies, version_id=version_id, holder=Holder(kind="component", id="cmp_a"))

    final = _run_file(jobs, store, services, _file_jobs(dataset, version_id)["xlsx"][0])

    assert final.status == "succeeded"
    recorded = _version(store, version_id).files["xlsx"]
    assert copies.target.sha256(recorded.object_name) == recorded.sha256


def _marked_for_delete(store, jobs, copies, services) -> tuple[str, str]:
    dataset, version_id = _published(store, jobs, services)
    holder = Holder(kind="component", id="cmp_a")
    keep(store, copies, version_id=version_id, holder=holder)
    keeping.release(store, version_id=version_id, holder=holder)
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 minute' WHERE id = %s",
        version_id,
    )
    assert expiry.mark_expired(store) == 1
    _sql(
        "UPDATE datasets.v2_version SET delete_marked_at = now() - interval '25 hours' "
        "WHERE id = %s",
        version_id,
    )
    return dataset, version_id


def test_a_late_xlsx_cannot_copy_into_a_rebuilt_keep(store, jobs, copies, services, monkeypatch):
    dataset, version_id = _marked_for_delete(store, jobs, copies, services)
    copy = later_files._copy_pinned

    def rebuild_first(*args, **kwargs):
        assert expiry.delete_marked(store, copies.target).versions == [version_id]
        assert _built_again(store, jobs, services, dataset, labels=LABELS) == version_id
        keep(store, copies, version_id=version_id, holder=Holder(kind="component", id="cmp_b"))
        return copy(*args, **kwargs)

    monkeypatch.setattr(later_files, "_copy_pinned", rebuild_first)
    old = _run_file(jobs, store, services, _file_jobs(dataset, version_id)["xlsx"][0])

    assert (old.status, old.problem and old.problem["code"]) == ("failed", "version_expired")
    version = _version(store, version_id)
    assert version.kept_at is not None
    assert "xlsx" not in version.files
    assert copies.target.names() == sorted(f.object_name for f in version.files.values())


def test_a_late_xlsx_cannot_copy_after_a_new_attempt_claims_the_job(
    store, jobs, copies, services, clock, monkeypatch
):
    dataset, version_id = _published(store, jobs, services)
    keep(store, copies, version_id=version_id, holder=Holder(kind="component", id="cmp_a"))
    job_id = _file_jobs(dataset, version_id)["xlsx"][0]
    copy = later_files._copy_pinned

    def reclaim_first(*args, **kwargs):
        current = jobs.get(job_id)
        assert current is not None
        clock.ahead = timedelta(hours=2)
        assert jobs.claim(job_id, submission_count=current.submission_count) is not None
        return copy(*args, **kwargs)

    monkeypatch.setattr(later_files, "_copy_pinned", reclaim_first)
    final = _run_file(jobs, store, services, job_id)

    assert (final.state, final.attempt_count) == ("running", 2)
    version = _version(store, version_id)
    assert copies.target.names() == sorted(f.object_name for f in version.files.values())


@pytest.mark.parametrize("delete_first", [True, False], ids=["delete-first", "copy-first"])
def test_a_late_xlsx_cannot_outlive_the_pinned_delete(
    store, jobs, copies, services, monkeypatch, delete_first
):
    dataset, version_id = _marked_for_delete(store, jobs, copies, services)
    # Stop just after the worker sees the keep, or inside the server-side copy.
    target, name = (later_files, "_copy_pinned") if delete_first else (copies, "copy")
    original = getattr(target, name)
    passes = []

    def competing_delete(*args, **kwargs):
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(expiry.delete_marked, store, copies.target).result()
        passes.append((result.versions, result.deferred))
        return original(*args, **kwargs)

    monkeypatch.setattr(target, name, competing_delete)
    final = _run_file(jobs, store, services, _file_jobs(dataset, version_id)["xlsx"][0])

    assert final.status == "succeeded"
    if delete_first:
        assert passes == [([version_id], [])]
    else:
        assert passes == [([], [version_id])]
        recorded = _version(store, version_id).files["xlsx"]
        assert copies.target.sha256(recorded.object_name) == recorded.sha256
        retry = expiry.delete_marked(store, copies.target)
        assert (retry.versions, retry.deferred) == ([version_id], [])
    assert copies.target.names() == []
    version = _version(store, version_id)
    assert (version.kept_at, version.delete_marked_at) == (None, None)


def test_a_late_xlsx_skips_a_pinned_delete_in_progress(store, jobs, copies, services, monkeypatch):
    dataset, version_id = _marked_for_delete(store, jobs, copies, services)
    entered, release = threading.Event(), threading.Event()
    delete = copies.target.delete
    lock = v2.lock_pinned_copy
    skipped = []

    def pause_delete(name):
        entered.set()
        assert release.wait(10)
        return delete(name)

    def try_copy(*args, **kwargs):
        with ThreadPoolExecutor(max_workers=1) as pool:
            deletion = pool.submit(expiry.delete_marked, store, copies.target)
            try:
                assert entered.wait(10)
                acquired = lock(*args, **kwargs)
                skipped.append(not acquired)
            finally:
                release.set()
            result = deletion.result()
            assert (result.versions, result.failed, result.deferred) == ([version_id], [], [])
            return acquired

    monkeypatch.setattr(copies.target, "delete", pause_delete)
    monkeypatch.setattr(v2, "lock_pinned_copy", try_copy)
    final = _run_file(jobs, store, services, _file_jobs(dataset, version_id)["xlsx"][0])

    assert skipped == [True]
    assert final.status == "succeeded"
    assert copies.target.names() == []
    version = _version(store, version_id)
    assert version.kept_at is None
    assert "xlsx" in version.files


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
        pytest.param("copy", id="during-pinned-copy"),
    ],
)
def test_a_takedown_during_a_kept_version_s_xlsx_leaves_both_buckets_empty(
    store, jobs, objects, copies, services, monkeypatch, patched
):
    dataset, version_id = _published(store, jobs, services)
    keep(store, copies, version_id=version_id, holder=Holder(kind="component", id="cmp_a"))
    target = copies if patched == "copy" else v2_jobs
    original = getattr(target, patched)

    def taken_down_first(*args, **kwargs):
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(_take_down, store, objects, copies, version_id).result()
        assert objects.live_names() == [] and copies.target.live_names() == []
        return original(*args, **kwargs)

    monkeypatch.setattr(target, patched, taken_down_first)

    final = _run_file(jobs, store, services, _file_jobs(dataset, version_id)["xlsx"][0])

    assert (final.status, final.problem and final.problem["code"]) == (
        "failed",
        "version_withdrawn",
    )
    assert (objects.live_names(), copies.target.live_names()) == ([], [])
    assert "xlsx" not in _version(store, version_id).files
    # The takedown ended the version's other file job too.
    assert _file_jobs(dataset, version_id)["bundle"][3] == "failed"


def test_a_file_recorded_before_the_takedown_is_tombstoned_in_both_buckets(
    store, jobs, objects, copies, services
):
    dataset, version_id = _published(store, jobs, services)
    keep(store, copies, version_id=version_id, holder=Holder(kind="component", id="cmp_a"))
    final = _run_file(jobs, store, services, _file_jobs(dataset, version_id)["xlsx"][0])
    assert final.status == "succeeded"
    recorded = _version(store, version_id).files["xlsx"].object_name
    assert recorded in objects.names() and recorded in copies.target.names()

    outcome = _take_down(store, objects, copies, version_id)

    assert (outcome.failed, outcome.withdrawing) == ([], [])
    assert (objects.live_names(), copies.target.live_names()) == ([], [])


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
    assert (objects.live_names(), copies.target.live_names()) == ([], [])


_PARQUET_NEXT = {"method": "GET"}


@pytest.mark.parametrize(
    "over",
    [
        pytest.param("rows", id="rows-past-the-sheet"),
        # The charge, three times the stored Parquet and CSV bytes, is past the class cap.
        pytest.param("charge", id="charge-past-the-cap"),
    ],
)
def test_an_xlsx_over_the_ceiling_fails_with_too_many_rows_before_any_download(
    store, jobs, objects, services, monkeypatch, over
):
    dataset, version_id = _published(store, jobs, services)
    deps = build_deps(store)
    if over == "rows":
        monkeypatch.setattr(later_files, "XLSX_MAX_ROWS", 1)
    else:
        version = _version(store, version_id)
        stored = version.files["data"].bytes + version.files["csv"].bytes
        deps = replace(deps, materialise_ledger=ByteLedger.single(3 * stored - 1))
        deps = replace(
            deps, settings=deps.settings.model_copy(update={"materialise_build_charge_bytes": 1})
        )
    monkeypatch.setattr(v2_jobs, "_read", lambda *a: pytest.fail("the xlsx read a file"))
    monkeypatch.setattr(v2_jobs, "_open", lambda *a: pytest.fail("the xlsx opened a file"))

    final = _run_file(jobs, store, services, _file_jobs(dataset, version_id)["xlsx"][0], deps=deps)

    assert final.status == "failed"
    assert final.problem is not None
    assert (final.problem["status"], final.problem["code"]) == (422, "too_many_rows")
    if over == "charge":
        assert str(later_files.XLSX_MAX_ROWS) not in str(final.problem["detail"])
    assert final.problem["next"] == [
        {
            **_PARQUET_NEXT,
            "href": f"/v2/datasets/{dataset}/versions/{version_id}/data?format=parquet",
        }
    ]
    assert "xlsx" not in _version(store, version_id).files
    assert not [name for name in objects.names() if name.endswith(XLSX_FILE)]


def test_an_xlsx_keeps_a_label_with_a_line_break(store, jobs, objects, services):
    labels = {**LABELS, "country/KEN": "Ken\nya"}
    dataset, version_id = _published(store, jobs, services, labels=labels)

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


def test_an_xlsx_with_a_cell_past_excel_s_limit_fails_with_too_many_rows(
    store, jobs, objects, services
):
    labels = {**LABELS, "country/KEN": "K" * 40_000}
    dataset, version_id = _published(store, jobs, services, labels=labels)

    final = _run_file(jobs, store, services, _file_jobs(dataset, version_id)["xlsx"][0])

    assert final.status == "failed"
    assert final.problem is not None
    assert (final.problem["status"], final.problem["code"]) == (422, "too_many_rows")
    assert "xlsx" not in _version(store, version_id).files
    assert not [name for name in objects.names() if name.endswith(XLSX_FILE)]


@pytest.mark.parametrize(
    ("problem", "attempts", "deferrals", "restarted"),
    [
        pytest.param(INTERNAL_ERROR, 1, 0, True, id="retry-under-the-cap"),
        pytest.param(INTERNAL_ERROR, JOB_MAX_ATTEMPTS, 0, False, id="retry-at-the-cap"),
        pytest.param(INTERNAL_ERROR, JOB_MAX_ATTEMPTS, 1, True, id="retry-with-a-deferral"),
        pytest.param(TOO_MANY_ROWS, 1, 0, False, id="fix"),
    ],
)
def test_recover_restarts_a_failed_file_job_only_for_action_retry_under_the_cap(
    store, jobs, services, problem, attempts, deferrals, restarted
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
    _sql("UPDATE datasets.operation SET deferrals = %s WHERE id = %s", deferrals, job_id)
    failed = jobs.get(job_id)
    assert failed is not None and recover_retries(failed) is restarted
    tasks = FakeTaskClient()

    recovered = recover_jobs(job_store=jobs, task_client=tasks)

    assert recovered.retried == int(restarted)
    assert (job_id in dict(tasks.enqueued)) is restarted
    after = jobs.get(job_id)
    assert after is not None
    assert after.status == ("queued" if restarted else "failed")
    assert after.attempt_count == attempts


def test_a_file_job_that_finds_no_room_goes_back_to_the_queue_until_its_limit(
    store, jobs, objects, services, caplog
):
    dispatched = DispatchedJobs()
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
    services = replace(services, dispatch=dispatched)

    refused = _run_file(jobs, store, services, job_id, deps=deps)

    assert (refused.status, refused.deferrals) == ("queued", 1)
    assert [(job.id, job.submission_count) for job in dispatched] == [
        (job_id, refused.submission_count)
    ]
    assert dispatched.delays == [v2_jobs.NO_ROOM_WAIT_SECONDS]
    assert not [name for name in objects.names() if name.endswith(XLSX_FILE)]
    events = [getattr(record, JSON_FIELDS_ATTR, {}) for record in caplog.records]
    assert [event for event in events if event.get("event") == v2_jobs.LEDGER_REFUSED] == [
        {"event": v2_jobs.LEDGER_REFUSED, "job_id": job_id, "job_kind": "xlsx", "ask_bytes": charge}
    ]
    assert not [event for event in events if event.get("event") == v2_jobs.SWAP_DEFERRED]
    _sql(_FIRST_DEFERRED_AN_HOUR_AGO, job_id)
    ended = [_run_file(jobs, store, services, job_id, deps=deps) for _ in range(3)]
    assert [job.status for job in ended] == ["queued", "queued", "failed"]
    assert ended[-1].problem is not None
    assert (ended[-1].problem["code"], ended[-1].problem["action"]) == (
        "service_unavailable",
        "retry",
    )


@pytest.mark.parametrize("kind", ["xlsx", "bundle"])
def test_a_file_job_refused_by_a_release_swap_goes_back_to_the_queue_and_spends_no_attempt(
    store, jobs, services, kind
):
    dataset, version_id = _published(store, jobs, services)
    dispatched = DispatchedJobs()
    services = replace(services, dispatch=dispatched)
    deps = build_deps(store)
    ledger = ByteLedger.single(deps.settings.materialise_build_charge_bytes)
    deps = replace(
        deps,
        materialise_ledger=ledger,
        settings=deps.settings.model_copy(update={"materialise_wait_seconds": 0.05}),
    )
    job_id = _file_jobs(dataset, version_id)[kind][0]

    with ledger.exclusive():
        refused = _run_file(jobs, store, services, job_id, deps=deps)

    assert (refused.status, refused.attempt_count, refused.deferrals) == ("queued", 1, 1)
    assert [(job.id, job.submission_count) for job in dispatched] == [
        (job_id, refused.submission_count)
    ]
    assert dispatched.delays == [0]

    # Two deferrals an hour apart do not end the job. The fourth refusal does.
    _sql(_FIRST_DEFERRED_AN_HOUR_AGO, job_id)
    with ledger.exclusive():
        for _ in range(2):
            assert _run_file(jobs, store, services, job_id, deps=deps).status == "queued"
        ended = _run_file(jobs, store, services, job_id, deps=deps)
    assert ended.problem is not None
    assert (ended.status, ended.problem["code"], ended.problem["action"]) == (
        "failed",
        "service_unavailable",
        "retry",
    )
    restarted = {job.id: job for job in jobs.retry_failed_file_jobs(limit=10)}[job_id]
    assert (restarted.swap_deferrals, restarted.swap_deferred_since) == (0, None)
    assert _run_file(jobs, store, services, job_id, deps=deps).status == "succeeded"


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


@pytest.mark.parametrize("before_copy", [False, True], ids=["unkept", "pinned"])
def test_a_file_job_records_nothing_on_a_row_another_build_rewrote_without_failing_it(
    store, jobs, copies, services, monkeypatch, before_copy
):
    # An image that rewrites the build columns and fails no file job, such as one rolled back
    # past the rewrite's job failure, leaves the old attempt live.
    dataset, version_id = _published(store, jobs, services)
    if before_copy:
        keep(store, copies, version_id=version_id, holder=Holder(kind="component", id="cmp_a"))
    pinned = copies.target.names()
    target, name = (later_files, "_copy_pinned") if before_copy else (v2_jobs, "record_later_file")
    original = getattr(target, name)

    def rewritten_first(*args, **kwargs):
        _sql(
            "UPDATE datasets.v2_version SET files = jsonb_set(files, '{parquet,object}', "
            "to_jsonb(%s::text)) WHERE id = %s",
            f"{version_id}/job_other.1/canonical.parquet",
            version_id,
        )
        return original(*args, **kwargs)

    monkeypatch.setattr(target, name, rewritten_first)

    final = _run_file(jobs, store, services, _file_jobs(dataset, version_id)["xlsx"][0])

    assert (final.status, final.problem and final.problem["code"]) == (
        "failed",
        "version_expired",
    )
    assert "xlsx" not in _version(store, version_id).files
    assert copies.target.names() == pinned


def _bundle_again(
    store, jobs: LiveJobStore, services: BuildServices, dataset: str, version_id: str, deps
) -> v2.Version:
    """Drop the version's recorded bundle and write it again through a fresh file job read
    under `deps`, and return the row."""
    _sql("UPDATE datasets.v2_version SET files = files - 'bundle' WHERE id = %s", version_id)
    _sql(
        "UPDATE datasets.operation SET state = 'failed' WHERE fingerprint = %s",
        f"{version_id}:bundle",
    )
    with store.transaction() as tx:
        job = insert_file_job(tx, dataset=dataset, version_id=version_id, kind="bundle")
    assert job is not None
    assert _run_file(jobs, store, services, job.id, deps=deps).status == "succeeded"
    return _version(store, version_id)


class _RenamingLookup:
    """An `EnrichmentLookup` whose graph names every node `Renamed` and types it an
    organisation."""

    def lookup(self, refs, *, deadline=None):
        return {ref: {"label": "Renamed", "type": "Organization"} for ref in refs}


def test_a_bundle_s_bytes_are_the_same_under_another_graph(store, jobs, objects, services):
    dataset, version_id = _published(store, jobs, services)
    _run_file(jobs, store, services, _file_jobs(dataset, version_id)["bundle"][0])
    first = _version(store, version_id).files["bundle"]
    # The worker's graph now names every node otherwise and types each an organisation: a
    # bundle read from it would label and kind its codes otherwise.
    other = replace(build_deps(store), enrichment=_RenamingLookup())

    again = _bundle_again(store, jobs, services, dataset, version_id, other).files["bundle"]

    assert again.object_name != first.object_name
    assert again.sha256 == first.sha256
    with zipfile.ZipFile(objects.root / again.object_name) as bundle:
        codes = bundle.read("data/codes.csv").decode()
    assert "Renamed" not in codes and "organisation" not in codes


def test_a_download_says_how_its_publisher_asks_to_be_cited(store, jobs, objects, services):
    dataset, version_id = _published(store, jobs, services)
    queued = _file_jobs(dataset, version_id)
    for kind in ("bundle", "xlsx"):
        assert _run_file(jobs, store, services, queued[kind][0]).status == "succeeded"
    version = _version(store, version_id)

    [cited] = version.facts["citation"]
    assert (cited["ref"], cited["publisher"], cited["attribution"]) == (
        "OECD_DAC2A",
        "OECD",
        ATTRIBUTION,
    )
    with zipfile.ZipFile(objects.root / version.files["bundle"].object_name) as bundle:
        texts = {name: bundle.read(name).decode() for name in bundle.namelist()}
    for stated in ("Publisher: OECD", "Updates: Quarterly", "Drop the totals", "Last update"):
        assert stated in texts["SOURCES.md"]
    assert json.dumps(ATTRIBUTION) in texts["CITATION.cff"]
    assert "as its publisher asks" in texts["README.md"]
    assert "/v2/graph/node/detail?id=OECD_DAC2A" in texts["SOURCES.md"]
    package = json.loads(texts["datapackage.json"])
    assert "OECD" in {each["title"] for each in package["contributors"]}
    workbook = openpyxl.load_workbook(objects.root / version.files["xlsx"].object_name)
    assert workbook.sheetnames == ["data", "sources"]
    header, row = workbook["sources"].iter_rows(values_only=True)
    assert dict(zip(header, row, strict=True))["attribution"] == ATTRIBUTION
    page = landing_page(
        CitedVersion(version=version, data_built_at=None, expired=False), site="https://s"
    )
    assert f"Cite as {version.manifest['citation']['text']}, " in page
    assert html.escape(ATTRIBUTION) in page and ATTRIBUTION not in page


def test_two_publishers_are_both_in_the_bundle_s_sources(store, jobs, objects, services):
    dataset, version_id = _published(store, jobs, services)
    cited = [
        {"source": "OECD DAC2a", "licence": "CC BY 4.0", "url": "https://oecd.example/dac2a"},
        {"source": "World Bank WDI", "licence": "CC BY 4.0", "url": "https://wb.example/wdi"},
    ]
    _sql(
        "UPDATE datasets.v2_version SET facts = jsonb_set(facts, '{citation}', %s::jsonb) "
        "WHERE id = %s",
        json.dumps(cited),
        version_id,
    )

    final = _run_file(jobs, store, services, _file_jobs(dataset, version_id)["bundle"][0])

    assert final.status == "succeeded", final.problem
    with zipfile.ZipFile(
        objects.root / _version(store, version_id).files["bundle"].object_name
    ) as bundle:
        sources = bundle.read("SOURCES.md").decode()
    assert "OECD DAC2a" in sources and "World Bank WDI" in sources


def test_the_bundle_deflates_its_members(store, jobs, objects, services):
    dataset, version_id = _published(store, jobs, services)

    _run_file(jobs, store, services, _file_jobs(dataset, version_id)["bundle"][0])

    with zipfile.ZipFile(
        objects.root / _version(store, version_id).files["bundle"].object_name
    ) as bundle:
        kinds = {info.filename: info.compress_type for info in bundle.infolist()}
    assert set(kinds.values()) == {zipfile.ZIP_DEFLATED}, kinds


def test_the_bundle_reads_the_parquet_footer_and_streams_the_csv(
    store, jobs, objects, services, monkeypatch
):
    dataset, version_id = _published(store, jobs, services)
    version = _version(store, version_id)
    whole: list[str] = []
    read = v2_jobs._read
    monkeypatch.setattr(
        v2_jobs,
        "_read",
        lambda s, v, file_format: whole.append(file_format) or read(s, v, file_format),
    )
    # Every pyarrow path that decodes a Parquet file's rows.
    for name in ("read", "read_row_group", "read_row_groups", "iter_batches"):
        monkeypatch.setattr(
            pq.ParquetFile, name, lambda *a, _n=name, **k: pytest.fail(f"ParquetFile.{_n}")
        )
    monkeypatch.setattr(pq, "read_table", lambda *a, **k: pytest.fail("read_table"))
    opened: dict[str, list[int]] = {}
    open_reader = v2_jobs._open

    @contextmanager
    def counted(s, v, file_format):
        with open_reader(s, v, file_format) as reader:
            sizes = opened.setdefault(file_format, [])
            real_read = reader.read

            def recorded(size=-1):
                data = real_read(size)
                sizes.append(len(data))
                return data

            reader.read = recorded
            yield reader

    monkeypatch.setattr(v2_jobs, "_open", counted)

    final = _run_file(jobs, store, services, _file_jobs(dataset, version_id)["bundle"][0])

    assert final.status == "succeeded", final.problem
    assert whole == ["codes"]
    assert opened["parquet"]
    assert sum(opened["csv"]) == version.files["csv"].bytes
    assert max(opened["csv"]) <= later_files._CSV_CHUNK_BYTES


@pytest.mark.parametrize("withdrawn", ["version", "lineage"])
def test_recover_inserts_no_file_job_for_a_withdrawn_version(
    store, jobs, objects, services, withdrawn: str
):
    """A version withdrawn itself, or inheriting the withdrawal of its input, as the takedown
    of the input writes it, wants no file: recover inserts no job for it."""
    dataset, version_id = _published(store, jobs, services)
    _sql("DELETE FROM datasets.operation WHERE dataset = %s AND kind <> 'build'", dataset)
    with store.transaction() as tx:
        wanted = insert_missing_file_jobs(tx, limit=10)
    _sql("DELETE FROM datasets.operation WHERE dataset = %s AND kind <> 'build'", dataset)
    root = "cv_" + "3" * 32
    if withdrawn == "lineage":
        _sql(
            "UPDATE datasets.v2_version SET inputs = %s::jsonb WHERE id = %s",
            f'{{"x": "{root}"}}',
            version_id,
        )
        _sql(
            "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) "
            "VALUES (%s, 'ops', 'licence'), (%s, %s, 'licence')",
            root,
            version_id,
            f"lineage:{root}",
        )
    else:
        _sql(
            "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) "
            "VALUES (%s, 'ops', 'licence')",
            version_id,
        )

    with store.transaction() as tx:
        missing = insert_missing_file_jobs(tx, limit=10)

    assert {job.kind for job in wanted} == {"xlsx", "bundle"}
    assert missing == []


def test_a_version_without_a_codebook_has_no_bundle_job_until_a_build_completes_it(
    store, jobs, objects, services
):
    dataset, version_id = _published(store, jobs, services)
    # The row a build left before it wrote its codebook: both Parquet files and the CSV, no
    # codebook and no source rows.
    _sql("DELETE FROM datasets.operation WHERE dataset = %s AND kind <> 'build'", dataset)
    _sql(
        "UPDATE datasets.v2_version SET files = files - 'codes', "
        "expires_at = now() - interval '1 day', built_at = now() - interval '31 days' "
        "WHERE id = %s",
        version_id,
    )
    _sql("DELETE FROM datasets.version_source WHERE version_id = %s", version_id)
    with store.transaction() as tx:
        inserted = insert_file_jobs(tx, dataset=dataset, version_id=version_id)
        missing = insert_missing_file_jobs(tx, limit=10)
    assert [job.kind for job in inserted] == ["xlsx"]
    assert missing == []

    assert _built_again(store, jobs, services, dataset, labels=LABELS) == version_id

    assert set(_file_jobs(dataset, version_id)) == {"xlsx", "bundle"}
    assert "codes" in _version(store, version_id).files
    assert (
        _sql("SELECT count(*) FROM datasets.version_source WHERE version_id = %s", version_id)[0][0]
        > 0
    )


class _FailingLookup:
    """An `EnrichmentLookup` whose graph read fails, past its byte cap or upstream: its first
    read, or, with `second`, its read by name alone of the nodes the first left unnamed."""

    def __init__(self, error: Exception, *, second: bool) -> None:
        self.error = error
        self.second = second

    def lookup(self, refs, *, deadline=None):
        if self.second:
            return {ref: {} for ref in refs}
        raise self.error

    def names(self, refs, *, deadline=None):
        raise self.error


@pytest.mark.parametrize("second", [False, True], ids=["first-read", "second-read"])
@pytest.mark.parametrize(
    "error",
    [
        pytest.param(GraphReadError("the graph answered 503"), id="upstream"),
        pytest.param(
            GraphCapExceededError("too big", cap_kind="bytes", observed=10, cap=1),
            id="past-the-cap",
        ),
    ],
)
def test_a_build_whose_label_read_fails_fails_for_a_retry_and_publishes_nothing(
    store, jobs, objects, services, error, second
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
    claimed = jobs.claim(job.id, submission_count=job.submission_count)
    assert claimed is not None
    deps = replace(build_deps(store), enrichment=_FailingLookup(error, second=second))

    run_build_job(job=claimed, job_store=jobs, deps=deps, services=services)

    final = jobs.get(job.id)
    assert final is not None and final.problem is not None
    assert (final.status, final.problem["action"]) == ("failed", "retry")
    assert _sql("SELECT count(*) FROM datasets.v2_version WHERE dataset_id = %s", dataset) == [(0,)]
