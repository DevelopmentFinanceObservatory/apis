"""A v2 build and its publication (`builds.build`, `builds.publication`) against a migrated
Postgres clone: the build core's materialisation over a fake graph and SDMX feed, the files in a
directory bucket, and every v2 row in the live tables. No v1 row or artefact is written."""

from __future__ import annotations

import contextlib
import functools
import gc
import hashlib
import json
import logging
import os
import threading
import weakref
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import jsonschema
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from dfo_analysis_engine.kernel.memberships import SHARED_AMOUNTS_RULES
from dfo_apis.citations import cite_as
from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.admission.ledger import ByteLedger, CallerClass
from dfo_apis.datasets.doors.worker import app as worker_app
from dfo_apis.datasets.doors.worker.oidc import FakeOidcVerifier
from dfo_apis.datasets.execution import v2_jobs
from dfo_apis.datasets.execution.v2_jobs import run_build_job
from dfo_apis.datasets.frames.party_totals import TRACE_KEY
from dfo_apis.datasets.serving.builds import build as build_module
from dfo_apis.datasets.serving.builds import publication, publisher_names
from dfo_apis.datasets.serving.builds.build import BuildServices, JobDispatch
from dfo_apis.datasets.serving.builds.facts import trace_facts
from dfo_apis.datasets.serving.builds.files import (
    CODES_FILE,
    CSV_FILE,
    NAMED_FILE,
    PARQUET_FILE,
    attempt_prefix,
)
from dfo_apis.datasets.serving.builds.publication import (
    VERSION_LIFETIME,
    WORKING_OBJECT_LIFETIME,
    DatasetNotRegistered,
    Published,
    Refused,
    Superseded,
)
from dfo_apis.datasets.serving.builds.staleness import ServingRelease
from dfo_apis.datasets.serving.builds.wrong_figures import FIGURES_DIFFER
from dfo_apis.datasets.serving.operations.dispatch import recover_jobs
from dfo_apis.datasets.serving.operations.jobs import (
    JOB_MAX_ATTEMPTS,
    Job,
    LiveJobStore,
    rebuild_mode,
)
from dfo_apis.datasets.serving.operations.task_client import FakeTaskClient
from dfo_apis.datasets.versions.manifests import stored_description, version_descriptions
from dfo_apis.datasets.versions.manifests.stored_description import StoredDescription
from dfo_apis.datasets.wire.records.versions import DESCRIPTION_BUILD_FAILED_MARKER
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.stores.database import store as store_module
from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database import write_grants
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.database.stored_facts import (
    BUILD_RULES,
    BuildFacts,
    CheckFacts,
    VariableFacts,
    public_facts,
    served_periods,
)
from dfo_apis.stores.database.v2_versions import RecordedFile, VersionSource
from dfo_apis.stores.database.version_id import base_version_id
from dfo_apis.stores.database.write_grants import WriteGrant
from dfo_apis.stores.specs import runtime as identity_runtime
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_apis.stores.specs.registry import V2Stored, store_v2_definition
from dfo_apis.stores.specs.v2 import prepare_definition
from dfo_apis.v2.edits import public_base
from dfo_data_tools.datacommons.graph.errors import GraphCapExceededError, GraphReadError
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.description.records.facts import DescriptionRecord
from dfo_data_tools.description.text import compose
from dfo_data_tools.indexes.binding.release import (
    current_release,
)
from dfo_data_tools.indexes.code_index.model.declarations import DAC2A_BILATERAL, DAC2A_INCLUSIVE
from dfo_data_tools.indexes.code_index.model.types import PartyRow
from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import SeriesAmount
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads import provenance_doc
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from tests.apis.datasets import _composite_doubles as composite_mint
from tests.apis.datasets import _party_totals_doubles as party_fixture
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._materialise_doubles import _swapping_release
from tests.apis.datasets._stored_description_doubles import family_description
from tests.apis.datasets.serving.builds._support import (
    _ACTIVATION,
    _ESTIMATE,
    _STAT_VAR,
    REFRESH_DATE,
    DirectoryObjects,
    DispatchedJobs,
    _built,
    _built_facts,
    _claimed,
    build_deps,
    publish_registered,
    register_definition,
)
from tests.apis.search.support._harness import MATERIALISE_BASE_URL
from tests.apis.search.v2_identity.test_composite_rate_gap import answered
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    live_database,  # noqa: F401 (fixture)
)
from tests.apis.v2.support import contract, facts_of, stored_facts_errors

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

_RUNTIME = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")
_CONTRACT = Path(__file__).resolve().parents[5] / "contract" / "identity-v2"

# The v1 tables a v1 build writes. A v2 build leaves every one empty.
_V1_TABLES = (
    "version_record",
    "materialisation",
    "subject_head",
    "artifact_inventory",
    "artifact_location",
    "version_artifact",
)


@pytest.fixture
def store() -> Iterator[LiveDatasetStore]:
    pool = ConnectionPool(connect=connect_live_as(_RUNTIME) if _RUNTIME else connect_live, size=4)
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


@pytest.fixture
def jobs(store) -> LiveJobStore:
    return LiveJobStore(store=store, backlog_max=20, deadline_seconds=3_600)


@pytest.fixture
def objects(tmp_path: Path) -> DirectoryObjects:
    return DirectoryObjects(tmp_path / "bucket")


# The first deferral of the job for a release swap, moved an hour back.
_FIRST_DEFERRED_AN_HOUR_AGO = (
    "UPDATE datasets.operation SET resume_state = jsonb_set(resume_state, "
    "'{swap_deferred_since}', to_jsonb(now() - interval '1 hour')) WHERE id = %s"
)


def _build_warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    """The warnings the build's progress writer logged: each one a write the fence refused."""
    return [
        record
        for record in caplog.records
        if record.name == build_module.__name__ and record.levelno >= logging.WARNING
    ]


def _build(store, jobs, objects, job: Job, **deps_options) -> Job:
    deps = build_deps(store, **deps_options)
    run_build_job(
        job=job,
        job_store=jobs,
        deps=deps,
        services=BuildServices(store=store, objects=objects),
    )
    final = jobs.get(job.id)
    assert final is not None
    return final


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


def _version(store, version_id: str) -> v2.Version:
    with store.transaction() as tx:
        version = v2.get_version(tx, version_id)
    assert version is not None
    return version


def _working_expiry(version: v2.Version) -> datetime:
    """`VERSION_LIFETIME` after the version's build, capped at `WORKING_OBJECT_LIFETIME` after
    the earliest working-tier registration of its file names."""
    ((registered,),) = _sql(
        "SELECT min(registered_at) FROM datasets.version_write "
        "WHERE version_id = %s AND tier = 'working' AND object_name = ANY (%s::text[])",
        version.version_id,
        [recorded.object_name for recorded in version.files.values()],
    )
    return min(version.built_at + VERSION_LIFETIME, registered + WORKING_OBJECT_LIFETIME)


def _descriptions(store, *version_ids: str) -> dict[str, Any]:
    with store.transaction() as tx:
        return dict(v2.get_descriptions(tx, version_ids))


def _described(dataset: str, version_id: str, name: str, *inputs: DescriptionRecord):
    """A stored description that has `name` for its title, over the short records `inputs`."""
    record = family_description()
    evidence = record.evidence.model_copy(update={"title": name})
    named = {"id": dataset, "content_version": version_id, "evidence": evidence}
    return StoredDescription(record.model_copy(update=named), inputs)


def _dataset(store, dataset_id: str) -> v2.Dataset:
    with store.transaction() as tx:
        dataset = v2.get_dataset(tx, dataset_id)
    assert dataset is not None
    return dataset


@functools.cache
def _version_facts_validator() -> jsonschema.Draft202012Validator:
    document = contract()
    schema = {"$ref": "#/components/schemas/VersionFacts", "components": document["components"]}
    return jsonschema.Draft202012Validator(schema)


def _assert_facts(version: v2.Version, objects: DirectoryObjects, store) -> None:
    """The stored facts, with the members the version row and route 8 add, validate against
    the contract's `VersionFacts`, every observed number is a row value, and the CSV has every
    enrichment column."""
    assert not stored_facts_errors(version.facts)
    facts = public_facts(version.facts)
    files = cast("dict[str, dict[str, object]]", facts["files"])
    assert files == {
        file_format: {
            "bytes": version.files[file_format].bytes,
            "sha256": version.files[file_format].sha256,
        }
        for file_format in ("csv", "parquet")
    }
    body = facts | {
        "id": version.version_id,
        "dataset": {"id": version.dataset_id, "href": f"/v2/datasets/{version.dataset_id}"},
        "built_at": version.built_at.isoformat(),
        "retention": "temporary",
        "expires_at": "2026-12-18T00:00:00Z",
        "files": {
            name: entry
            | {"href": f"/v2/datasets/x/versions/y/data?format={name}", "state": "stored"}
            for name, entry in files.items()
        },
        "cite_as": cite_as(version.version_id, site="https://observatory.example"),
    }
    errors = sorted(_version_facts_validator().iter_errors(body), key=str)
    assert not errors, [f"{list(error.absolute_path)}: {error.message}" for error in errors]
    rows = pq.read_table(objects.root / version.files["parquet"].object_name).to_pylist()
    values = {(row["time_period"], row["value"]) for row in rows}
    series = cast("list[dict[str, Any]]", facts["series"])
    assert facts["series_total"] == len(series) == 1
    for member in ("first", "latest", "lowest", "highest"):
        point = series[0][member]
        assert (point["period"], point["value"]) in values, member
    assert series[0]["label"] == "Kenya"
    preview = cast("list[dict[str, Any]]", facts["preview"])
    assert {(row["period"], row["value"]) for row in preview} == values
    assert {row["recipient"] for row in preview} == {"Kenya"}
    # Stored facts hold no trace: route 10 renders it from the row's manifest and sources.
    assert "trace" not in facts
    assert version.manifest is not None and version.release is not None
    with store.transaction() as tx:
        sources = v2.version_sources(tx, version.version_id)
    trace = trace_facts(
        cast("dict[str, Any]", version.manifest["trace"]),
        release=version.release,
        sources=sources,
        window=None if version.window_end is None else version.window_end.get("window"),
    )
    assert trace["release"] == version.release
    assert facts["release"] == version.release
    assert trace["sources"] == [
        {"source": "OECD_DAC2A", "revision": REFRESH_DATE, "known_by": "refresh_date"}
    ]
    header = (objects.root / version.files["csv"].object_name).read_text().splitlines()[0]
    columns = header.split(",")
    enrichment = [
        "stat_var_label",
        *(
            f"recipient_{field}"
            for field in (
                "label",
                "code",
                "code_system",
                "party_kind",
                "type",
                "party_class",
                "party_whole",
            )
        ),
        "unit_label",
        "measurementMethod_label",
        "provenance_label",
        "currency",
        "price_basis",
        "base_year",
    ]
    assert columns == [*rows[0], *enrichment]


def test_a_worker_build_publishes_one_version_and_writes_no_v1_row(store, jobs, objects, caplog):
    dataset = register_definition(build_deps(store))
    job = _claimed(jobs, dataset)

    with (
        caplog.at_level(logging.WARNING, logger=build_module.__name__),
        caplog.at_level(logging.INFO, logger=v2_jobs.__name__),
    ):
        final = _build(store, jobs, objects, job)

    assert (final.status, final.problem) == ("succeeded", None)
    phases = {
        fields["phase"]: fields
        for record in caplog.records
        if (fields := getattr(record, JSON_FIELDS_ATTR, {})).get("event") == v2_jobs.JOB_PHASE
    }
    assert {
        "queued",
        "check_block",
        "read_definition",
        "requests",
        "build",
        "materialise",
        "write_files",
        "publish",
        "dispatch",
        "total",
    } <= set(phases)
    assert {(each["job_id"], each["attempt"]) for each in phases.values()} == {(job.id, 1)}
    assert phases["total"]["duration_ms"] >= phases["publish"]["duration_ms"] > 0
    # The progress writer stops before publication, so no write follows the job's end.
    assert _build_warnings(caplog) == []
    version_id = final.result_version
    assert version_id is not None
    version = _version(store, version_id)
    prefix = attempt_prefix(version_id=version_id, job_id=job.id, attempt=1)
    assert {fmt: file.object_name for fmt, file in version.files.items()} == {
        "parquet": prefix + PARQUET_FILE,
        "data": prefix + NAMED_FILE,
        "csv": prefix + CSV_FILE,
        "codes": prefix + CODES_FILE,
    }
    for file in version.files.values():
        assert file.sha256 == objects.sha256(file.object_name)
        assert file.bytes == (objects.root / file.object_name).stat().st_size
    assert version.facts["coverage"]["rows"] == 2
    assert version_id == base_version_id(
        dataset_id=dataset, rows_sha256=str(version.facts["rows_sha256"])
    )
    _assert_facts(version, objects, store)
    # The files outlast the version's whole life, so their age cuts nothing off it.
    assert version.expires_at == _working_expiry(version) == version.built_at + VERSION_LIFETIME
    assert version.read_at == job.claimed_at
    assert version.release
    with store.transaction() as tx:
        assert v2.version_sources(tx, version_id) == [
            VersionSource(source="OECD_DAC2A", revision=REFRESH_DATE, known_by="refresh_date")
        ]
    head = _dataset(store, dataset)
    assert head.latest_version == version_id
    assert head.checked_at is not None
    assert head.stale_at is None
    with store.transaction() as tx:
        recorded = v2.get_head(tx, dataset)
        assert recorded is not None and recorded.sources is not None
        assert list(recorded.sources) == v2.version_sources(tx, version_id)
    assert objects.names() == sorted(f.object_name for f in version.files.values())
    for table in _V1_TABLES:
        assert _sql(f"SELECT count(*) FROM datasets.{table}") == [(0,)], table


def test_the_serving_release_is_read_after_the_last_progress_write(
    store, jobs, objects, monkeypatch
):
    """A release that flips while the last heartbeat writes reaches the publication's
    revision comparison."""
    events: list[str] = []
    bound = build_module.current_release()

    class _Service:
        def snapshot(self):
            events.append("snapshot")
            return bound

    monkeypatch.setattr(
        build_module, "current_release", lambda: replace(bound, service=cast(Any, _Service()))
    )
    write = jobs.progress

    def _progress(*args, **kwargs):
        events.append("progress")
        return write(*args, **kwargs)

    monkeypatch.setattr(jobs, "progress", _progress)
    dataset = register_definition(build_deps(store))

    final = _build(store, jobs, objects, _claimed(jobs, dataset))

    assert final.status == "succeeded"
    assert events[-2:] == ["progress", "snapshot"]


def test_the_frame_is_freed_before_the_build_returns_its_reservation(
    store, jobs, objects, monkeypatch
):
    """Publication runs on what the build kept of its frame, so the ledger's bytes go back
    with no frame left in memory."""

    class _Chunks:
        def __init__(self, chunks) -> None:
            self._chunks = chunks

        def __call__(self):
            return self._chunks()

    held: list[weakref.ref] = []
    alive_at_release: list[bool] = []
    materialise = build_module.materialise_definition
    slot = build_module.bounded_materialise_slot

    def _materialise(**options):
        materialised = materialise(**options)
        chunks = _Chunks(materialised.result.frame_chunks)
        held.append(weakref.ref(chunks))
        return replace(materialised, result=replace(materialised.result, frame_chunks=chunks))

    @contextlib.contextmanager
    def _slot(*args, **options):
        with slot(*args, **options):
            yield
        gc.collect()
        alive_at_release.append(held[0]() is not None)

    monkeypatch.setattr(build_module, "materialise_definition", _materialise)
    monkeypatch.setattr(build_module, "bounded_materialise_slot", _slot)
    dataset = register_definition(build_deps(store))

    final = _build(store, jobs, objects, _claimed(jobs, dataset))

    assert final.status == "succeeded"
    assert alive_at_release == [False]


def test_a_build_of_the_same_rows_keeps_the_unexpired_version(store, jobs, objects):
    dataset = register_definition(build_deps(store))
    first = _build(store, jobs, objects, _claimed(jobs, dataset))
    assert first.result_version is not None
    before = _version(store, first.result_version)
    checked = _dataset(store, dataset).checked_at

    # Other labels: a version's id hashes the rows, which hold none.
    second = _build(
        store,
        jobs,
        objects,
        _claimed(jobs, dataset),
        labels={"OECD_DAC2A": "Another name", "country/KEN": "Kenya (renamed)"},
    )

    assert second.result_version == first.result_version
    assert _version(store, first.result_version) == before
    after = _dataset(store, dataset)
    assert after.latest_version == first.result_version
    assert checked is not None and after.checked_at is not None and after.checked_at > checked
    assert after.checked_at == after.head_read_at
    assert _sql("SELECT count(*) FROM datasets.v2_version") == [(1,)]
    # The second attempt's files are orphans the bucket rule removes.
    assert len(objects.names()) == 8


def test_a_build_of_an_expired_version_records_its_new_files(store, jobs, objects):
    dataset = register_definition(build_deps(store))
    first = _build(store, jobs, objects, _claimed(jobs, dataset))
    assert first.result_version is not None
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day', "
        "built_at = now() - interval '31 days', manifest = NULL WHERE id = %s",
        first.result_version,
    )
    expired = _version(store, first.result_version)

    second_job = _claimed(jobs, dataset)
    second = _build(store, jobs, objects, second_job)

    assert second.result_version == first.result_version
    rebuilt = _version(store, first.result_version)
    prefix = attempt_prefix(version_id=first.result_version, job_id=second_job.id, attempt=1)
    assert {f.object_name for f in rebuilt.files.values()} == {
        prefix + PARQUET_FILE,
        prefix + NAMED_FILE,
        prefix + CSV_FILE,
        prefix + CODES_FILE,
    }
    assert rebuilt.built_at > expired.built_at
    assert rebuilt.expires_at == _working_expiry(rebuilt)
    # The rebuild's manifest replaces the expired row's.
    assert rebuilt.manifest is not None and rebuilt.manifest["prepared_at"]
    # The rebuild's read replaces the expired row's.
    assert rebuilt.read_at == second_job.claimed_at
    assert rebuilt.read_at > expired.read_at
    assert rebuilt.facts == expired.facts


def test_an_expired_version_rebuilt_under_new_labels_carries_them_in_files_and_facts(
    store, jobs, objects
):
    dataset = register_definition(build_deps(store))
    first = _build(store, jobs, objects, _claimed(jobs, dataset))
    assert first.result_version is not None
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day', "
        "built_at = now() - interval '31 days' WHERE id = %s",
        first.result_version,
    )

    second = _build(
        store,
        jobs,
        objects,
        _claimed(jobs, dataset),
        labels={"country/KEN": "Kenya renamed", "OECD_DAC2A": "Another name"},
    )

    assert second.result_version == first.result_version
    version = _version(store, first.result_version)
    assert b"Kenya renamed" in (objects.root / version.files["csv"].object_name).read_bytes()
    series = version.facts["series"]
    assert isinstance(series, list)
    assert series[0]["label"] == "Kenya renamed"


def test_a_version_titled_by_its_variable_has_the_publishers_name_of_it(
    store, jobs, objects, monkeypatch
):
    """The title of a calculation is made of those of its inputs."""
    monkeypatch.setattr(compose.blocks, "defined_measure", lambda *_, **__: None)
    monkeypatch.setattr(publisher_names, "publisher_name", {_STAT_VAR: "Aid at 2023 prices"}.get)

    built = _build(store, jobs, objects, _claimed(jobs, register_definition(build_deps(store))))

    sentence = _version(store, built.result_version).facts["sentence"]
    assert isinstance(sentence, str)
    assert sentence.startswith("Aid at 2023 prices")


def test_a_rebuild_leaves_the_latest_version_and_its_check_as_they_were(store, jobs, objects):
    dataset = register_definition(build_deps(store))
    first = _build(store, jobs, objects, _claimed(jobs, dataset))
    assert first.result_version is not None
    _sql(
        "UPDATE datasets.v2_dataset SET latest_version = NULL, checked_at = NULL, "
        "stale_at = now() WHERE dataset_id = %s",
        dataset,
    )

    rebuilt = _build(
        store, jobs, objects, _claimed(jobs, dataset, mode=rebuild_mode(first.result_version))
    )

    assert rebuilt.result_version == first.result_version
    head = _dataset(store, dataset)
    assert (head.latest_version, head.checked_at) == (None, None)
    assert head.stale_at is not None


def _rows(store, objects: DirectoryObjects, version_id: str) -> list[tuple[str, float]]:
    version = _version(store, version_id)
    table = pq.read_table(objects.root / version.files["parquet"].object_name)
    return [(row["time_period"], row["value"]) for row in table.to_pylist()]


def test_a_rebuild_reads_latest_at_the_recorded_year_after_a_newer_one_arrives(
    store, jobs, objects
):
    dataset = register_definition(build_deps(store), window={"kind": "latest"})
    first = _build(store, jobs, objects, _claimed(jobs, dataset))
    assert first.result_version is not None, first.problem
    assert _rows(store, objects, first.result_version) == [("2016", 2000.0)]
    newer = (2015, 2016, 2017)

    rebuilt = _build(
        store,
        jobs,
        objects,
        _claimed(jobs, dataset, mode=rebuild_mode(first.result_version)),
        years=newer,
    )
    fresh = _build(store, jobs, objects, _claimed(jobs, dataset), years=newer)

    assert rebuilt.result_version == first.result_version
    assert fresh.result_version not in (None, first.result_version)
    assert _rows(store, objects, fresh.result_version) == [("2017", 3000.0)]


def test_a_rebuild_reads_the_recorded_month_after_a_newer_month_of_its_year_arrives(
    store, jobs, objects
):
    january = ("2015-12", "2016-01")
    dataset = register_definition(build_deps(store, years=january), window={"kind": "latest"})
    first = _build(store, jobs, objects, _claimed(jobs, dataset), years=january)
    assert first.result_version is not None, first.problem
    assert _rows(store, objects, first.result_version) == [("2016-01", 2000.0)]
    february = (*january, "2016-02")

    rebuilt = _build(
        store,
        jobs,
        objects,
        _claimed(jobs, dataset, mode=rebuild_mode(first.result_version)),
        years=february,
    )
    fresh = _build(store, jobs, objects, _claimed(jobs, dataset), years=february)

    assert rebuilt.result_version == first.result_version
    assert fresh.result_version not in (None, first.result_version)
    assert _rows(store, objects, fresh.result_version) == [("2016-02", 2000.0)]


@pytest.mark.parametrize(
    ("replaced_by", "code"),
    [(None, "version_withdrawn"), ("cv_" + "e" * 32, "version_replaced")],
)
def test_a_withdrawn_cv_is_never_published(store, jobs, objects, caplog, replaced_by, code):
    dataset = register_definition(build_deps(store))
    first = _build(store, jobs, objects, _claimed(jobs, dataset))
    assert first.result_version is not None
    _sql("UPDATE datasets.v2_dataset SET latest_version = NULL WHERE dataset_id = %s", dataset)
    _sql("DELETE FROM datasets.version_source")
    _sql("UPDATE datasets.operation SET result_version = NULL")
    _sql("DELETE FROM datasets.v2_version")
    with store.transaction() as tx:
        v2.insert_withdrawal(
            tx,
            version_id=first.result_version,
            withdrawn_by="ops",
            reason="takedown",
            replaced_by=replaced_by,
        )

    uploaded = objects.names()

    with caplog.at_level(logging.WARNING, logger=build_module.__name__):
        again = _build(store, jobs, objects, _claimed(jobs, dataset))

    assert again.status == "failed"
    assert _build_warnings(caplog) == []
    # The build refused the cv_ before it uploaded the withdrawn bytes again.
    assert objects.names() == uploaded
    assert again.problem is not None and again.problem["code"] == code
    assert again.problem["status"] == 410
    assert _sql("SELECT count(*) FROM datasets.v2_version") == [(0,)]


class _TakenDownMidUpload:
    """`DirectoryObjects` where a takedown of the version lands while the CSV uploads: it
    takes the version's write lock, writes the withdrawal and a tombstone under the name, then
    lets the upload finish."""

    def __init__(self, inner: DirectoryObjects, store: LiveDatasetStore) -> None:
        self.inner = inner
        self._store = store

    @property
    def bucket(self) -> str:
        return self.inner.bucket

    @contextlib.contextmanager
    def create(self, object_name: str, *, grant: WriteGrant, content_type: str):
        with self.inner.create(object_name, grant=grant, content_type=content_type) as sink:
            yield sink
            if object_name.endswith(CSV_FILE):
                with self._store.transaction() as tx:
                    write_grants.lock_version_writes(tx, [grant.version_id])
                    v2.insert_withdrawal(
                        tx, version_id=grant.version_id, withdrawn_by="ops", reason="takedown"
                    )
                assert self.inner.tombstone(object_name)


def test_an_upload_a_takedown_tombstones_fails_and_the_build_answers_withdrawn(
    store, jobs, objects
):
    dataset = register_definition(build_deps(store))
    job = _claimed(jobs, dataset)
    taken_down = _TakenDownMidUpload(objects, store)

    again = _build(store, jobs, taken_down, job)

    [csv] = [name for name in objects.names() if name.endswith(CSV_FILE)]
    assert again.status == "failed"
    assert again.problem is not None
    assert (again.problem["code"], again.problem["status"]) == ("version_withdrawn", 410)
    assert objects.is_tombstone(csv)
    assert _sql("SELECT count(*) FROM datasets.v2_version") == [(0,)]


@pytest.mark.parametrize("named_by", ["inputs", "uncut_versions"])
def test_a_withdrawn_input_refuses_a_derived_version(store, jobs, named_by):
    """The version that a definition without party totals cuts counts as an input."""
    dataset = register_definition(build_deps(store))
    job = _claimed(jobs, dataset)
    input_id = "cv_" + "b" * 32
    with store.transaction() as tx:
        v2.insert_withdrawal(tx, version_id=input_id, withdrawn_by="ops", reason="takedown")

    outcome = publish_registered(
        store,
        job=job,
        built=_built(
            dataset,
            read_at=datetime.now(UTC),
            **{named_by: {"x": input_id} if named_by == "inputs" else (input_id,)},
        ),
        serving=None,
    )

    assert isinstance(outcome, Refused)
    assert outcome.problem["code"] == "version_withdrawn"
    assert input_id in str(outcome.problem["detail"])
    failed = jobs.get(job.id)
    assert failed is not None and failed.status == "failed"
    assert _sql("SELECT count(*) FROM datasets.v2_version") == [(0,)]


def _head(store, dataset: str) -> v2.Dataset:
    with store.transaction() as tx:
        head = v2.get_head(tx, dataset)
    assert head is not None
    return head.dataset


_FIRST, _LATER = "cv_" + "a" * 32, "cv_" + "b" * 32


@pytest.mark.parametrize(
    ("first_short", "head"),
    [pytest.param(False, _FIRST, id="over-full"), pytest.param(True, _LATER, id="over-short")],
)
def test_a_build_at_the_countries_fallback_replaces_only_a_head_at_one(
    store, jobs, first_short, head
):
    """Over a head with the full list of places the job returns that head's version, writes no
    row and holds the head. A takedown's stale mark ends the hold."""
    dataset = register_definition(build_deps(store))
    read_at = datetime.now(UTC)
    first = _built(dataset, read_at=read_at, scope_unsettled=first_short)
    publish_registered(store, job=_claimed(jobs, dataset), built=first, serving=None)
    later = replace(
        first, version_id=_LATER, read_at=read_at + timedelta(hours=1), scope_unsettled=True
    )

    outcome = publish_registered(store, job=_claimed(jobs, dataset), built=later, serving=None)

    assert isinstance(outcome, Published)
    assert (outcome.version_id, outcome.kept, outcome.job.result_version) == (
        head,
        not first_short,
        head,
    )
    row = _head(store, dataset)
    assert (row.latest_version, row.scope_unsettled) == (head, first_short)
    assert (row.head_kept_at is not None) is not first_short
    assert _sql("SELECT count(*) FROM datasets.v2_version") == [(1 + first_short,)]
    with store.transaction() as tx:
        v2.mark_stale_where_latest(tx, [head])
    assert _head(store, dataset).head_kept_at is None


@pytest.mark.parametrize(
    ("short", "blocked"),
    [
        pytest.param(True, False, id="repair"),
        pytest.param(False, False, id="window"),
        pytest.param(True, True, id="blocked-during-the-repair"),
    ],
)
def test_a_failed_repair_of_a_short_scope_returns_the_stored_version(
    store, jobs, objects, monkeypatch, caplog, short, blocked
):
    """A head stale for its scope alone answers when its repair fails. One stale for its age,
    or whose dataset a takedown blocked meanwhile, fails the job."""
    dataset = register_definition(build_deps(store))
    age = timedelta(minutes=20) if short else timedelta(days=2)
    built = _built(dataset, read_at=datetime.now(UTC) - age, scope_unsettled=short)
    publish_registered(store, job=_claimed(jobs, dataset), built=built, serving=None)

    def failing(*_args, **_kwargs):
        if blocked:
            _sql(
                "INSERT INTO datasets.dataset_block (dataset_id, version_id, reason_code, set_by) "
                "VALUES (%s, %s, 'version_withdrawn', 'ops')",
                dataset,
                "cv_" + "8" * 32,
            )
        raise RuntimeError("the build failed")

    monkeypatch.setattr(build_module, "materialise_definition", failing)

    final = _build(store, jobs, objects, _claimed(jobs, dataset))

    kept = short and not blocked
    assert (final.status, final.result_version) == (
        ("succeeded", _FIRST) if kept else ("failed", None)
    )
    row = _head(store, dataset)
    assert row.latest_version == _FIRST
    assert (row.head_kept_at is not None) is kept
    ages = [record.args[-1] for record in caplog.records if "stays" in record.msg]
    assert [round(each / age) for each in ages] == [1] * kept


def _blocked_lock_waits() -> int:
    return _sql("SELECT count(*) FROM pg_locks WHERE NOT granted")[0][0]


def test_a_refused_head_move_and_the_daily_delete_take_the_version_rows_first(
    store, jobs, monkeypatch
):
    """`refuse_withdrawn` moves the head to a withdrawn version that is not the head while
    the daily delete (`v2_versions.delete_definition`) runs on the same dataset. The delete
    starts once the refusal holds the dataset row and waits on a row lock. Both lock the
    version rows before the dataset row, so neither deadlocks: the refusal commits, and the
    delete then finds the job and keeps the dataset."""
    dataset = register_definition(build_deps(store))
    read_at = datetime.now(UTC)
    withdrawn = "cv_" + "c" * 32
    for version_id, at in ((withdrawn, read_at), ("cv_" + "a" * 32, read_at + timedelta(1))):
        built = _built(dataset, read_at=at, version_id=version_id)
        outcome = publish_registered(store, job=_claimed(jobs, dataset), built=built, serving=None)
        assert isinstance(outcome, Published)
    with store.transaction() as tx:
        v2.insert_withdrawal(tx, version_id=withdrawn, withdrawn_by="ops", reason="takedown")
    job = _claimed(jobs, dataset)
    deleted: list[object] = []

    def delete() -> None:
        try:
            with store.transaction() as tx:
                deleted.append(v2.delete_definition(tx, dataset, unused_for="0 seconds"))
        except Exception as exc:
            deleted.append(exc)

    deleting = threading.Thread(target=delete)
    observe_head = v2.observe_head

    def delete_waiting_first(tx, *, dataset_id: str, **kwargs: Any) -> bool:
        tx.execute(
            "SELECT 1 FROM datasets.v2_dataset WHERE dataset_id = %s FOR NO KEY UPDATE",
            (dataset_id,),
        )
        waits = _blocked_lock_waits()
        deleting.start()
        for _ in range(200):
            if _blocked_lock_waits() > waits:
                break
            threading.Event().wait(0.05)
        else:
            raise AssertionError("the delete never waited on a lock")
        return observe_head(tx, dataset_id=dataset_id, **kwargs)

    monkeypatch.setattr(publication.v2_versions, "observe_head", delete_waiting_first)
    later = read_at + timedelta(days=2)

    outcome = publication.refuse_withdrawn(
        store,
        job=job,
        dataset_id=dataset,
        version_id=withdrawn,
        observation=v2.Observation(activation=_ACTIVATION, read_at=later, release_read_at=later),
        sources=(),
    )
    deleting.join(timeout=30)

    assert isinstance(outcome, Refused)
    assert deleted == [None]
    assert _dataset(store, dataset).latest_version == withdrawn


def test_a_version_whose_files_were_registered_long_ago_expires_before_the_bucket_deletes_them(
    store, jobs
):
    """The build registered its file names 30 days before it publishes: the working bucket's
    lifecycle deletes the objects 31 days after their creation, so the version expires a run's
    deadline before that, within one day, rather than `VERSION_LIFETIME` on."""
    dataset = register_definition(build_deps(store))
    job = _claimed(jobs, dataset)
    version_id = "cv_" + "a" * 32
    name = f"{version_id}/{job.id}.1/data.csv"
    with store.transaction() as tx:
        assert isinstance(write_grants.register(tx, version_id, "working", [name]), WriteGrant)
    _sql(
        "UPDATE datasets.version_write SET registered_at = now() - interval '30 days' "
        "WHERE version_id = %s",
        version_id,
    )
    ((registered,),) = _sql(
        "SELECT registered_at FROM datasets.version_write WHERE version_id = %s", version_id
    )

    outcome = publish_registered(
        store,
        job=job,
        built=_built(
            dataset,
            read_at=datetime.now(UTC),
            files={"csv": RecordedFile(object_name=name, bytes=1, sha256="0")},
        ),
        serving=None,
    )

    assert isinstance(outcome, Published)
    version = _version(store, version_id)
    assert version.expires_at == registered + WORKING_OBJECT_LIFETIME
    assert version.expires_at is not None
    assert version.expires_at - version.built_at < timedelta(days=1)


def test_a_version_recording_an_unregistered_file_is_refused_with_nothing_published(store, jobs):
    """Every build registers its names before it writes, so a recorded name with no
    registration is a fault: publication rolls back rather than give an expiry the working
    bucket may not honour, and the job stays running for its attempt to fail."""
    dataset = register_definition(build_deps(store))
    job = _claimed(jobs, dataset)
    version_id = "cv_" + "a" * 32
    registered = f"{version_id}/{job.id}.1/canonical.parquet"
    unregistered = f"{version_id}/{job.id}.1/data.csv"
    with store.transaction() as tx:
        assert isinstance(
            write_grants.register(tx, version_id, "working", [registered]), WriteGrant
        )
    built = _built(
        dataset,
        read_at=datetime.now(UTC),
        files={
            "parquet": RecordedFile(object_name=registered, bytes=1, sha256="0"),
            "csv": RecordedFile(object_name=unregistered, bytes=1, sha256="0"),
        },
    )

    with pytest.raises(publication.UnregisteredFiles) as refused:
        publication.publish_version(store, job=job, built=built, serving=None)

    assert refused.value.names == (unregistered,)
    assert _sql("SELECT count(*) FROM datasets.v2_version") == [(0,)]
    running = jobs.get(job.id)
    assert running is not None and running.status == "running"


def _serving(**revisions: str) -> ServingRelease:
    """A serving release whose pointer was activated after every build's here, and gives each
    source the revision it names, as `Release.source_revision` does."""
    return ServingRelease(
        activation=_ACTIVATION + 1,
        revision=lambda source: revisions[source.removeprefix("dfo/")],
    )


def test_a_source_the_release_moved_marks_the_published_dataset_stale(store, jobs):
    dataset = register_definition(build_deps(store))
    job = _claimed(jobs, dataset)
    sources = (VersionSource(source="dfo/Prov", revision="digest-1", known_by="release"),)

    outcome = publish_registered(
        store,
        job=job,
        built=_built(dataset, read_at=datetime.now(UTC), sources=sources),
        serving=_serving(Prov="digest-2"),
    )

    assert isinstance(outcome, Published)
    assert outcome.latest
    assert _dataset(store, dataset).stale_at is not None


def test_an_older_serving_release_leaves_the_published_head_fresh(store, jobs):
    dataset = register_definition(build_deps(store))
    sources = (VersionSource(source="dfo/Prov", revision="digest-1", known_by="release"),)
    read_at = datetime.now(UTC)
    older = ServingRelease(activation=_ACTIVATION - 1, revision=lambda _: "digest-0")

    outcome = publish_registered(
        store,
        job=_claimed(jobs, dataset),
        built=_built(dataset, read_at=read_at, sources=sources),
        serving=older,
    )

    assert isinstance(outcome, Published)
    assert outcome.latest
    assert _dataset(store, dataset).stale_at is None


def test_a_release_that_moved_another_source_leaves_the_published_head_fresh(store, jobs):
    dataset = register_definition(build_deps(store))
    sources = (VersionSource(source="dfo/Prov", revision="digest-1", known_by="release"),)

    outcome = publish_registered(
        store,
        job=_claimed(jobs, dataset),
        built=_built(dataset, read_at=datetime.now(UTC), sources=sources),
        serving=_serving(Prov="digest-1", Other="other-2"),
    )

    assert isinstance(outcome, Published)
    assert outcome.latest
    assert _dataset(store, dataset).stale_at is None


def test_a_build_that_finds_the_same_rows_records_its_revisions_with_the_head(store, jobs):
    """The version row keeps the revisions of the build that wrote it, and the head those of
    the build that observed it, which the staleness rule reads."""
    dataset = register_definition(build_deps(store))
    start = datetime.now(UTC) - timedelta(days=1)
    first = (VersionSource(source="dfo/Prov", revision="digest-1", known_by="release"),)
    second = (VersionSource(source="dfo/Prov", revision="digest-2", known_by="release"),)
    publish_registered(
        store,
        job=_claimed(jobs, dataset),
        built=_built(dataset, read_at=start, sources=first),
        serving=_serving(Prov="digest-1"),
    )

    again = publish_registered(
        store,
        job=_claimed(jobs, dataset),
        built=_built(dataset, read_at=start + timedelta(hours=1), sources=second),
        serving=_serving(Prov="digest-2"),
    )

    assert isinstance(again, Published)
    assert (again.inserted, again.latest) == (False, True)
    head = _dataset(store, dataset)
    assert head.head_sources_read_at == head.head_read_at == start + timedelta(hours=1)
    with store.transaction() as tx:
        assert v2.version_sources(tx, _A) == list(first)
        recorded = v2.get_head(tx, dataset)
    assert recorded is not None
    assert recorded.sources == second


def _stating(caution: str, *, check: CheckFacts | None = None, amount: str = "USD") -> dict:
    """The facts of a build of the same rows that states `caution`, and `amount` of a variable."""
    variables = {"SV": VariableFacts(amount=SeriesAmount(amount, "current"))}
    return {
        **_built_facts(),
        "warnings": [{"code": "amounts_overlap", "severity": "warn", "detail": caution}],
        "build": BuildFacts(rules=BUILD_RULES, check=check, variables=variables).document,
    }


@pytest.mark.parametrize("kind", ["base", "derived", "imported"])
def test_a_build_of_stored_rows_restates_them_unless_its_check_failed(store, jobs, kind):
    """The rows, the files and what the files rest on stay, unless the build knows the rows by other
    amounts, which the files name them by. A base build checks the list of places, and a derived one
    its amounts."""
    settled = CheckFacts(rules=SHARED_AMOUNTS_RULES) if kind == "derived" else None
    deps = build_deps(store)
    dataset = register_definition(deps)
    inputs = {}
    if kind == "derived":
        base = register_definition(deps, window={"kind": "latest"})
        input_id = "cv_" + "b" * 32
        built = _built(base, version_id=input_id, read_at=datetime.now(UTC))
        publish_registered(store, job=_claimed(jobs, base), built=built, serving=None)
        inputs = {"aid": input_id}

    def publish(facts: dict, *, mode: str = rebuild_mode(_A), **fields) -> None:
        name = f"{_A}/{len(_sql('SELECT 1 FROM datasets.operation'))}/data.csv"
        files = {"csv": RecordedFile(object_name=name, bytes=1, sha256="0")}
        built = _built(
            dataset,
            read_at=datetime.now(UTC),
            facts=facts,
            files=files,
            inputs=inputs,
            **fields,
        )
        job = _claimed(jobs, dataset, mode=mode)
        outcome = publish_registered(store, job=job, built=built, serving=None)
        assert isinstance(outcome, Published)

    publish(_stating("first", check=settled), mode="latest")
    if kind == "imported":
        _sql("UPDATE datasets.v2_version SET release = NULL WHERE id = %s", _A)
    stored = _version(store, _A)

    open_check = CheckFacts(rules=SHARED_AMOUNTS_RULES, tries=1) if kind == "derived" else None
    unchecked = _stating("not checked", check=open_check)

    publish(unchecked, scope_unsettled=kind != "derived")
    assert _version(store, _A) == stored

    # A figure listed as wrong is stated at once, and the caution goes when it is listed no more.
    wrong = {"code": FIGURES_DIFFER, "severity": "warn", "detail": "listed"}
    listed = {**unchecked, "warnings": [*unchecked["warnings"], wrong]}
    publish(listed, scope_unsettled=kind != "derived")
    cautioned = {**stored.facts, "warnings": [*stored.facts["warnings"], wrong]}
    assert _version(store, _A) == replace(stored, facts=cautioned)
    # Neither does it hold back the rules the rows are made under, which the next build is due for.
    _sql("UPDATE datasets.v2_version SET facts = facts #- '{build,rules}' WHERE id = %s", _A)
    publish(unchecked, scope_unsettled=kind != "derived")
    assert _version(store, _A) == stored

    periods = {"latest_years": [{"stat_var": "dcid:SV", "served": 2024}]}
    publish(_stating("second", check=settled), resolved_periods=periods)

    again = _version(store, _A)
    assert [each["detail"] for each in again.facts["warnings"]] == ["second"]
    assert (again.files, again.resolved_periods) == (stored.files, periods)
    if kind != "imported":
        # A build completes a row that no release built, and restates any other.
        assert again.facts["build"] == stored.facts["build"]

    other = _stating("not checked", check=open_check, amount="local")
    publish(other, scope_unsettled=kind != "derived")

    named = _version(store, _A)
    assert named.files != again.files
    facts = cast("dict[str, Any]", named.facts)
    assert facts["build"]["variables"] == other["build"]["variables"]
    assert [each["detail"] for each in facts["warnings"]] == ["second"]
    assert named.resolved_periods == periods


def test_a_publication_ends_with_its_job_and_reads_no_staleness(store, jobs, monkeypatch):
    """The transaction holds the retention lock and the row locks until it ends."""
    deps = build_deps(store)
    base = register_definition(deps)
    derived = register_definition(deps, window={"kind": "latest"})
    publish_registered(
        store,
        job=_claimed(jobs, base),
        built=_built(base, read_at=datetime.now(UTC)),
        serving=None,
    )
    job = _claimed(jobs, derived)
    built = _built(
        derived, version_id="cv_" + "b" * 32, read_at=datetime.now(UTC), inputs={"aid": _A}
    )
    statements: list[str] = []
    fetch_all = store_module._LiveTransaction.fetch_all
    monkeypatch.setattr(
        store_module._LiveTransaction,
        "fetch_all",
        lambda tx, sql, params=(): statements.append(sql) or fetch_all(tx, sql, params),
    )

    outcome = publish_registered(store, job=job, built=built, serving=None)

    assert isinstance(outcome, Published)
    assert statements[-1].startswith("UPDATE datasets.operation SET state = 'done'")


def test_a_stale_attempt_publishes_nothing(store, jobs):
    dataset = register_definition(build_deps(store))
    job = _claimed(jobs, dataset)

    outcome = publish_registered(
        store,
        job=replace(job, attempt_count=job.attempt_count + 1),
        built=_built(dataset, read_at=datetime.now(UTC)),
        serving=None,
    )

    assert isinstance(outcome, Superseded)
    assert _sql("SELECT count(*) FROM datasets.v2_version") == [(0,)]
    assert _sql("SELECT count(*) FROM datasets.v2_dataset") == [(0,)]
    running = jobs.get(job.id)
    assert running is not None and running.status == "running"


def test_an_unregistered_dataset_is_an_internal_error_and_writes_nothing(store, jobs):
    dataset = "spec_" + "c" * 32
    job = _claimed(jobs, dataset)

    with pytest.raises(DatasetNotRegistered):
        publish_registered(
            store,
            job=job,
            built=_built(dataset, read_at=datetime.now(UTC)),
            serving=None,
        )

    assert _sql("SELECT count(*) FROM datasets.v2_dataset") == [(0,)]
    running = jobs.get(job.id)
    assert running is not None and running.status == "running"


def test_a_refused_build_fails_the_job_with_the_synchronous_problem(store, jobs, objects):
    """An unregistered dataset refuses as a retrieval of it does, before any read."""
    job = _claimed(jobs, "spec_" + "c" * 32)

    final = _build(store, jobs, objects, job)

    assert final.status == "failed"
    assert final.problem is not None
    assert (final.problem["status"], final.problem["code"]) == (404, "dataset_unknown")
    assert objects.names() == []


def test_a_composite_whose_dropped_year_has_no_rate_is_built_and_described(
    store, jobs, objects, monkeypatch
):
    """CRS has 2019 and the imputed table does not, so the composite drops 2019 and its missing
    riyal rate. The build keeps 2020 and 2021, and Search describes those years. Without a rate
    for 2021, which it serves, both refuse."""
    identity = composite_mint.riyal_identity()
    spec_id = recompute_identity(identity).spec_id
    deps = build_deps(store)
    deps.registry.register_definition(
        identity_definition=identity, schema_version=1, supplied_spec_id=spec_id
    )
    for rate_years, serves in (((2020, 2021), True), ((2019, 2020), False)):
        graph, transport, coverage = composite_mint.riyal_reads(rate_years)
        job = _claimed(jobs, spec_id)
        run_build_job(
            job=job,
            job_store=jobs,
            deps=replace(
                deps,
                graph=graph,
                sdmx=SdmxClient(base_url=MATERIALISE_BASE_URL, transport=transport),
                enrichment=EnrichmentLookup(graph),
                coverage=coverage,
                rate_cache=RateTableCache(),
            ),
            services=BuildServices(store=store, objects=objects),
        )
        final = jobs.get(job.id)
        part = answered(
            monkeypatch,
            BaseIdentity.model_validate(identity),
            identity_version="spec1",
            service=coverage,
            rated={"USD": frozenset({2019, 2020, 2021}), "SAR": frozenset(rate_years)},
            described=True,
        )
        assert part.status == ("definite" if serves else "no_data"), part
        if serves:
            assert (final.status, final.problem) == ("succeeded", None)
            version = _version(store, final.result_version)
            rows = pq.read_table(objects.root / version.files["parquet"].object_name)
            built = {period[:4] for period in rows["time_period"].to_pylist()}
            described = {str(year.year) for year in part.spec.resolved.headline.recent_years}
            assert built == described == {"2020", "2021"}
        else:
            assert final.status == "failed"
            assert final.problem["code"] == "rate_coverage_gap"
            assert part.no_data.reason == "rate_coverage_gap"


def test_an_older_read_publishes_without_moving_the_latest_version(store, jobs):
    dataset = register_definition(build_deps(store))
    now = datetime.now(UTC)
    newer = publish_registered(
        store,
        job=_claimed(jobs, dataset),
        built=_built(dataset, read_at=now),
        serving=None,
    )
    older = publish_registered(
        store,
        job=_claimed(jobs, dataset),
        built=_built(dataset, read_at=now - timedelta(hours=1), version_id="cv_" + "c" * 32),
        serving=None,
    )

    assert isinstance(newer, Published) and isinstance(older, Published)
    assert (newer.latest, older.latest, older.inserted) == (True, False, True)
    assert _dataset(store, dataset).latest_version == "cv_" + "a" * 32


def _party_deps(store) -> Any:
    """Build deps over `test_serve_party_totals`' flow fixture: Kenya's receipts from France and
    the DAC total, which the code index declares a total in OECD DAC2a."""
    return replace(
        build_deps(store),
        graph=party_fixture._graph(),
        sdmx=SdmxClient(
            base_url="https://datacommons.one.org/core/api",
            transport=party_fixture._sdmx_transport(),
        ),
        enrichment=EnrichmentLookup(party_fixture._graph()),
        code_index=party_fixture._code_index(),
        coverage=party_fixture._coverage_service(),
    )


def _build_with(store, jobs, objects, job: Job, *, deps: Any = None) -> Job:
    """`_build` over `deps`, by default the party fixture's (`_party_deps`)."""
    run_build_job(
        job=job,
        job_store=jobs,
        deps=deps or _party_deps(store),
        services=BuildServices(store=store, objects=objects),
    )
    final = jobs.get(job.id)
    assert final is not None
    return final


def _store_v2(store, definition: dict) -> str:
    """Register the version 2 `definition` as route 5 stores it and return its id."""
    dataset_id, canonical = prepare_definition(definition, rules=identity_runtime.enabled_rules())
    with store.transaction() as tx:
        stored = store_v2_definition(
            tx, dataset_id=dataset_id, canonical=canonical, schema_version=1
        )
    assert stored is V2Stored.NEW
    return dataset_id


@pytest.fixture
def v2_identity(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The identity rules over the contract's fixture taxonomy."""
    taxonomy = identity_runtime.Taxonomy.model_validate_json(
        (_CONTRACT / "taxonomy.fixture.json").read_bytes()
    )
    rules = identity_runtime.IdentityRules(baseline=taxonomy, working=taxonomy, aliases={})
    monkeypatch.setattr(identity_runtime, "runtime_rules", lambda: rules)
    yield


@pytest.mark.parametrize(
    ("composite", "problem"),
    [
        pytest.param(DAC2A_BILATERAL, None, id="one-line"),
        pytest.param(DAC2A_INCLUSIVE, "request_invalid", id="two-lines"),
    ],
)
def test_a_latest_composite_of_one_line_builds_the_year_its_data_reaches(
    store, jobs, objects, monkeypatch, composite, problem
):
    """Each build elects the year, so the dataset keeps its id when a year arrives, and a rebuild
    of a version reads the year that version recorded. A composite whose lines can end in
    different years is refused."""
    packaged = Path(identity_runtime.__file__).with_name("taxonomy")
    rules = identity_runtime.load_rules(packaged)
    monkeypatch.setattr(identity_runtime, "runtime_rules", lambda: rules)
    aid = composite_mint._dac2a_oda_identity("Net") | {
        "facets": {"provenance": {"state": "value", "ref": composite}},
        "requested_window": {"kind": "latest"},
    }
    dataset = _store_v2(store, public_base(aid, rules=rules))
    total = "Amount_FinancialFlow_Net_Disbursement_DAC2aAidType206_Nominal"

    def build(last_year: int, **mode) -> Job:
        held = {total: (composite_mint._DAC2A_FACET, 100, tuple(range(2019, last_year + 1)))}
        graph, transport, coverage = composite_mint.riyal_reads((), populated=held)
        job = _claimed(jobs, dataset, **mode)
        run_build_job(
            job=job,
            job_store=jobs,
            deps=replace(
                build_deps(store),
                graph=graph,
                sdmx=SdmxClient(base_url=MATERIALISE_BASE_URL, transport=transport),
                enrichment=EnrichmentLookup(graph),
                coverage=coverage,
            ),
            services=BuildServices(store=store, objects=objects),
        )
        final = jobs.get(job.id)
        assert final is not None
        return final

    first = build(2021)
    if problem is not None:
        assert first.status == "failed"
        assert first.problem is not None and first.problem["code"] == problem
        return
    assert first.problem is None and first.result_version is not None
    newer = build(2022)
    rebuilt = build(2022, mode=rebuild_mode(first.result_version))

    assert newer.problem is None and newer.result_version is not None
    assert _rows(store, objects, first.result_version) == [("2021", 100.0)]
    assert _rows(store, objects, newer.result_version) == [("2022", 100.0)]
    assert rebuilt.result_version == first.result_version
    resolved = served_periods(_version(store, newer.result_version).resolved_periods)
    assert resolved is not None
    assert (resolved["period"], resolved["rule"]) == ("2022", "latest")


@pytest.mark.parametrize(
    "asked",
    [
        {
            "open_roles": ["provider"],
            "shape": {"measure": "amount", "population_type": "DevelopmentFinance"},
        },
        {"shape": {"variable": party_fixture._MEMBER}},
    ],
    ids=["an-open-party", "a-variable-with-a-party-unstated"],
)
def test_a_definition_leaving_party_totals_out_publishes_the_cut_rows(
    store, jobs, objects, v2_identity, asked
):
    definition = {
        "facets": {
            "measurement_method": "GrantEquivalent",
            "provenance": party_fixture._PROVENANCE,
            "unit": "USD",
        },
        "identity_version": 2,
        "roles": {"recipient": [party_fixture._KENYA]},
        "window": {"kind": "all"},
        **asked,
    }
    versions = {}
    for totals in ("kept", "left_out"):
        dataset = _store_v2(store, dict(definition, party_totals=totals))
        final = _build_with(store, jobs, objects, _claimed(jobs, dataset))
        assert (final.status, final.problem) == ("succeeded", None)
        assert final.result_version is not None
        versions[totals] = _version(store, final.result_version)

    kept, left_out = versions["kept"], versions["left_out"]
    assert kept.version_id != left_out.version_id
    assert kept.facts["rows_sha256"] != left_out.facts["rows_sha256"]
    for version, providers in (
        (kept, {party_fixture._DAC_TOTAL, party_fixture._FRANCE}),
        (left_out, {party_fixture._FRANCE}),
    ):
        rows = pq.read_table(objects.root / version.files["parquet"].object_name).to_pylist()
        assert {row["provider"] for row in rows} == providers
        facts = cast("dict[str, Any]", version.facts)
        assert facts["coverage"]["rows"] == len(rows)
        assert (
            facts["coverage"]["series"]
            == facts["series_total"]
            == len({(row["provider"], row["recipient"]) for row in rows})
        )
        counts = {dimension["name"]: dimension["count"] for dimension in facts["dimensions"]}
        assert counts == {
            "provider": len(providers),
            "recipient": 1,
            "years": len({row["time_period"][:4] for row in rows}),
        }
        assert {(row["period"], row["value"]) for row in facts["preview"]} == {
            (row["time_period"], row["value"]) for row in rows
        }
        assert version.manifest is not None
        manifest = cast("dict[str, Any]", version.manifest)
        assert manifest["coverage"]["rows"] == len(rows)
        assert manifest["series_count"] == facts["series_total"]
    # The v1 manifest records the cut as a v1 cut version's trace does, and the facts name the
    # parties left out.
    assert TRACE_KEY not in cast("dict[str, Any]", kept.manifest)["trace"]
    assert "party_totals_left_out" not in kept.facts
    [entry] = cast("dict[str, Any]", left_out.manifest)["trace"][TRACE_KEY]
    assert (entry["role"], entry["entities"]) == ("provider", [party_fixture._DAC_TOTAL])
    assert left_out.facts["party_totals_left_out"] == [
        {"id": party_fixture._DAC_TOTAL, "label": party_fixture._DAC_TOTAL}
    ]

    # Once the uncut rows are withdrawn, a build that leaves their totals out is refused as well.
    with store.transaction() as tx:
        v2.insert_withdrawal(tx, version_id=kept.version_id, withdrawn_by="ops", reason="takedown")
    again = _build_with(store, jobs, objects, _claimed(jobs, left_out.dataset_id))
    assert again.status == "failed"
    assert again.problem is not None
    assert again.problem["code"] == "version_withdrawn"
    assert kept.version_id in str(again.problem["detail"])


@pytest.mark.parametrize(
    ("totals", "left_out", "held_back"),
    [
        ("kept", [("Italy", 2017), ("EU total", 2015)], "2015 to 2017 (latest year of 2 series)"),
        ("left_out", [("Italy", 2017)], "2017 (latest year of 1 series)"),
    ],
)
def test_a_latest_version_states_the_series_its_year_leaves_out(
    store, jobs, objects, v2_identity, totals, left_out, held_back
):
    """The graph names Italy, and the code index the total that the graph has no name for."""
    dataset = _store_v2(
        store,
        {
            "facets": {
                "measurement_method": "GrantEquivalent",
                "provenance": party_fixture._PROVENANCE,
                "unit": "USD",
            },
            "identity_version": 2,
            "open_roles": ["provider"],
            "party_totals": totals,
            "roles": {"recipient": [party_fixture._KENYA]},
            "shape": {"measure": "amount", "population_type": "DevelopmentFinance"},
            "window": {"kind": "latest"},
        },
    )
    deps = replace(
        _party_deps(store),
        enrichment=EnrichmentLookup(
            FakeMintGraphReader(arcs={"country/ITA": {"name": ("Italy",)}})
        ),
        coverage=party_fixture._coverage_service({"country/ITA": 2017, "EUTotal": 2015}),
        code_index=party_fixture._code_index(
            parties=(
                PartyRow(
                    dcid="EUTotal",
                    kind="total",
                    label="EU total",
                    published=((party_fixture._PROVENANCE, "origin"),),
                ),
            )
        ),
    )

    final = _build_with(store, jobs, objects, _claimed(jobs, dataset), deps=deps)

    assert final.result_version is not None, final.problem
    version = _version(store, final.result_version)
    assert version.facts["coverage"]["held_back"] == [held_back]
    assert "held_back_runs" not in version.facts["coverage"]
    assert served_periods(version.resolved_periods) == {
        "period": "2020",
        "rule": "latest",
        "left_out": [{"label": label, "last_year": year} for label, year in left_out],
    }


# The SHA-256 of each build's facts without its release's id, as canonical JSON, and of its CSV,
# for the plain fixture and both party-totals definitions, with each role's v1 default enrichment
# columns. Moving the build's frame work under its reservation and slicing the CSV's enrichment
# leave every byte as it was.
_FACTS_AND_CSV_SHA256 = {
    "plain": (
        "8fa6044c1ed433591e074d44cb39ce8c6e469c816cca899e8bffbd17539c91a6",
        "954b6dfb6c8c9b1ca70465caffd21d9a29fdd0c27d8a0395fe209d25014ab214",
    ),
    "kept": (
        "bda7e4abb40cd75c7fdc9aa918bda3b6ee6fc69f9f2afe44d514bd7b36fd67ae",
        "1b5787677722fda11092513a40666691180e1e2c525c247e3558ab9279f5b0ca",
    ),
    "left_out": (
        "9d58da64ce8aa0fca4bfc70ad7b62dbae3eea1aa9ad1df73495f8ced30dc7981",
        "9660fbeac37930feaa93f801410f42583b89d7664ba08d71f2a13a628c96f56c",
    ),
}


def _facts_and_csv_sha256(store, objects, final: Job) -> tuple[str, str]:
    assert final.result_version is not None
    version = _version(store, final.result_version)
    # The release's id is a digest of the fixtures it is made from, so any change of theirs moves it.
    facts = dict(version.facts)
    assert facts.pop("release") == current_release().release_id
    build = dict(facts["build"])
    [units] = build.pop("units")
    assert units.pop("stat_var") in ("FlowMember", "MalariaGrantDisbursements")
    assert units == {"unit": "USD", "label": "US dollars"}
    facts["build"] = build
    digest = json.dumps(facts, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(digest).hexdigest(), objects.sha256(version.files["csv"].object_name)


@pytest.mark.parametrize("fault", [None, "mint_record", "describe", "over_the_limit"])
def test_the_facts_and_csv_bytes_of_the_plain_build_are_pinned(
    store, jobs, objects, monkeypatch, caplog, fault
):
    """The build stores its description record beside facts and files that do not change by it. A
    record that cannot be made or is over the limit leaves the version without one and logs one
    line."""
    dataset = register_definition(build_deps(store))

    def fail(*_args, **_options):
        raise ValueError("no record")

    if fault == "mint_record":
        monkeypatch.setattr(version_descriptions, "mint_record", fail)
    elif fault == "describe":
        monkeypatch.setattr(version_descriptions.MintDescriber, "describe", fail)
    elif fault == "over_the_limit":
        monkeypatch.setattr(stored_description, "MAX_BYTES", 1)

    final = _build(store, jobs, objects, _claimed(jobs, dataset))

    assert final.status == "succeeded" and final.result_version is not None
    version = _version(store, final.result_version)
    assert version.version_id == base_version_id(
        dataset_id=dataset, rows_sha256=str(version.facts["rows_sha256"])
    )
    failures = [
        r
        for r in caplog.records
        if DESCRIPTION_BUILD_FAILED_MARKER in r.getMessage()
        or r.name == stored_description.__name__
    ]
    assert len(failures) == (0 if fault is None else 1)
    stored = _descriptions(store, version.version_id)
    if fault is None:
        description = StoredDescription.read(stored[version.version_id])
        assert description is not None and description.inputs == ()
        record = description.record
        assert (record.id, record.content_version) == (dataset, version.version_id)
        assert record.variables is not None and record.series.rows == 2
        # The composer has no words for the fixture's measure, so the facts name it by its variable.
        assert record.evidence.title is None
        assert version.facts["title"] == "MalariaGrantDisbursements to Kenya"
        assert record.evidence.sources
    else:
        assert stored == {}
    digests = _facts_and_csv_sha256(store, objects, final)
    assert digests == _FACTS_AND_CSV_SHA256["plain"]


@pytest.mark.parametrize(
    "raised",
    [GraphReadError("down"), GraphCapExceededError("cap", cap_kind="bytes", cap=1, observed=2)],
    ids=["failed", "over-the-cap"],
)
def test_no_version_is_stored_whose_source_documentation_was_not_read(
    store, jobs, objects, monkeypatch, raised
):
    dataset = register_definition(build_deps(store))

    def read(*_args, **_options):
        raise raised

    monkeypatch.setattr(provenance_doc, "read_provenance_doc", read)
    final = _build(store, jobs, objects, _claimed(jobs, dataset))

    assert final.result_version is None and final.status != "succeeded"
    assert final.problem is None or final.problem["action"] == "retry"


@pytest.mark.parametrize("totals", ["kept", "left_out"])
def test_the_facts_and_csv_bytes_of_a_party_totals_build_are_pinned(
    store, jobs, objects, v2_identity, totals
):
    definition = {
        "facets": {
            "measurement_method": "GrantEquivalent",
            "provenance": party_fixture._PROVENANCE,
            "unit": "USD",
        },
        "identity_version": 2,
        "open_roles": ["provider"],
        "party_totals": totals,
        "roles": {"recipient": [party_fixture._KENYA]},
        "shape": {"measure": "amount", "population_type": "DevelopmentFinance"},
        "window": {"kind": "all"},
    }
    final = _build_with(store, jobs, objects, _claimed(jobs, _store_v2(store, definition)))

    digests = _facts_and_csv_sha256(store, objects, final)
    assert digests == _FACTS_AND_CSV_SHA256[totals]


@pytest.mark.parametrize(("totals", "status"), [("kept", "succeeded"), ("left_out", "failed")])
def test_a_party_totals_cut_past_the_ledger_is_refused_before_it_reserves(
    store, jobs, objects, v2_identity, monkeypatch, totals, status
):
    """A cut prices its rows, here at more than the worker's ledger holds, so the build is
    refused `over_ceiling` (`too_many_rows` on /v2) before it reads or writes anything. The
    same definition keeping its totals reserves the flat build charge and builds."""
    monkeypatch.setattr(pricing, "PARTY_TOTALS_CUT_BYTES_PER_ROW", 2**40)
    definition = {
        "facets": {
            "measurement_method": "GrantEquivalent",
            "provenance": party_fixture._PROVENANCE,
            "unit": "USD",
        },
        "identity_version": 2,
        "open_roles": ["provider"],
        "party_totals": totals,
        "roles": {"recipient": [party_fixture._KENYA]},
        "shape": {"measure": "amount", "population_type": "DevelopmentFinance"},
        "window": {"kind": "all"},
    }
    deps = replace(_party_deps(store), materialise_ledger=ByteLedger.single(480 * 2**20))
    job = _claimed(jobs, _store_v2(store, definition))

    run_build_job(
        job=job,
        job_store=jobs,
        deps=deps,
        services=BuildServices(store=store, objects=objects),
    )

    final = jobs.get(job.id)
    assert final is not None and final.status == status
    if status == "failed":
        assert final.problem is not None and final.problem["code"] == "too_many_rows"
        assert not objects.root.exists() or not any(objects.root.rglob("*.*"))
    assert sum(deps.materialise_ledger.held_by_class().values()) == 0


def test_checked_at_is_the_head_observations_read_time(store, jobs):
    dataset = register_definition(build_deps(store))
    first_read = datetime.now(UTC) - timedelta(hours=2)
    later_read = first_read + timedelta(hours=1)

    publish_registered(
        store,
        job=_claimed(jobs, dataset),
        built=_built(dataset, read_at=first_read),
        serving=None,
    )
    after_first = _dataset(store, dataset)
    # The same cv_, built later under a new release.
    publish_registered(
        store,
        job=_claimed(jobs, dataset),
        built=_built(dataset, read_at=later_read, release_read_at=later_read, release="e" * 64),
        serving=None,
    )
    after_second = _dataset(store, dataset)

    assert after_first.checked_at == after_first.head_read_at == first_read
    assert after_second.checked_at == after_second.head_read_at == later_read


_A = "cv_" + "a" * 32
_B = "cv_" + "b" * 32


@pytest.mark.parametrize(
    ("order", "heads"),
    [
        # A, then B, then A again: the newest observation names A.
        pytest.param(((_A, 0), (_B, 1), (_A, 2)), (_A, _B, _A), id="a-b-a"),
        # A slower attempt that read before B publishes A late and leaves B.
        pytest.param(((_A, 0), (_B, 2), (_A, 1)), (_A, _B, _B), id="late-attempt"),
    ],
)
def test_the_head_is_the_version_the_latest_observation_found(store, jobs, order, heads):
    dataset = register_definition(build_deps(store))
    start = datetime.now(UTC) - timedelta(days=1)

    seen = []
    for version_id, hours in order:
        job = _claimed(jobs, dataset)
        outcome = publish_registered(
            store,
            job=job,
            built=_built(dataset, read_at=start + timedelta(hours=hours), version_id=version_id),
            serving=None,
        )
        assert isinstance(outcome, Published)
        assert outcome.job.result_version == version_id
        seen.append(_dataset(store, dataset).latest_version)

    assert tuple(seen) == heads


@pytest.mark.parametrize("first", ["earlier", "later"])
def test_latest_builds_on_two_rule_revisions_publish_concurrently(store, jobs, monkeypatch, first):
    """Two `latest` jobs of one dataset, on different build-rule revisions, each insert their
    version before either observes the head. The foreign key of each insert holds `KEY SHARE`
    on the dataset row, so the observation's row lock must leave that compatible. Whichever
    observes first, both publish and the later read holds the head."""
    dataset = register_definition(build_deps(store))
    with store.transaction() as tx:
        # The row exists before either publication, as it does once a dataset has a version.
        identity_version = v2.registered_identity_version(tx, dataset)
        assert identity_version is not None
        v2.insert_dataset(tx, dataset_id=dataset, identity_version=identity_version)
    start = datetime.now(UTC) - timedelta(days=1)
    reads = {"earlier": (_A, start, "r1"), "later": (_B, start + timedelta(hours=1), "r2")}
    claimed = {
        name: _claimed(jobs, dataset, build_rule=rule) for name, (_, _, rule) in reads.items()
    }
    assert claimed["earlier"].id != claimed["later"].id
    inserted = threading.Barrier(2, timeout=10)
    observed = threading.Event()
    observe = v2.observe_head

    def observe_after_both_inserts(tx, **arguments):
        inserted.wait()
        if threading.current_thread().name != first:
            # The second observer waits until the first has its row lock, or, while the first
            # is still waiting for one, long enough for it to be waiting.
            observed.wait(timeout=2)
        moved = observe(tx, **arguments)
        observed.set()
        return moved

    monkeypatch.setattr(v2, "observe_head", observe_after_both_inserts)
    outcomes: dict[str, object] = {}

    def publish(name: str) -> None:
        version_id, read_at, _ = reads[name]
        try:
            outcomes[name] = publish_registered(
                store,
                job=claimed[name],
                built=_built(dataset, read_at=read_at, version_id=version_id),
                serving=None,
            )
        except Exception as error:  # the assertion below reports it
            outcomes[name] = error

    threads = [threading.Thread(target=publish, args=(name,), name=name) for name in reads]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=20)

    assert {name: type(outcome) for name, outcome in outcomes.items()} == {
        "earlier": Published,
        "later": Published,
    }, outcomes
    assert _dataset(store, dataset).latest_version == _B
    assert cast(Published, outcomes["later"]).latest


def test_a_named_rebuild_of_an_expired_version_never_reorders_the_head(store, jobs):
    dataset = register_definition(build_deps(store))
    start = datetime.now(UTC) - timedelta(days=1)
    publish_registered(
        store,
        job=_claimed(jobs, dataset),
        built=_built(dataset, read_at=start, version_id=_A),
        serving=None,
    )
    _sql("UPDATE datasets.v2_version SET expires_at = now() - interval '1 day' WHERE id = %s", _A)
    rebuild = publish_registered(
        store,
        job=_claimed(jobs, dataset, mode=rebuild_mode(_A)),
        built=_built(dataset, read_at=start + timedelta(hours=5), version_id=_A),
        serving=None,
    )
    head = _dataset(store, dataset)

    # A latest build that read after A's observation, though before the rebuild's read.
    later = publish_registered(
        store,
        job=_claimed(jobs, dataset),
        built=_built(dataset, read_at=start + timedelta(hours=3), version_id=_B),
        serving=None,
    )

    assert isinstance(rebuild, Published) and rebuild.refreshed
    assert (head.latest_version, head.head_read_at) == (_A, start)
    assert isinstance(later, Published) and later.latest
    assert _dataset(store, dataset).latest_version == _B


def test_an_expired_version_is_rewritten_whole_from_one_build(store, jobs):
    dataset = register_definition(build_deps(store))
    start = datetime.now(UTC) - timedelta(days=1)
    publish_registered(
        store,
        job=_claimed(jobs, dataset),
        built=_built(
            dataset,
            read_at=start,
            sources=(
                VersionSource(source="dc/wdi", revision="2026-11-01", known_by="refresh_date"),
            ),
            resolved_periods={"latest_years": {"x": 2023}},
        ),
        serving=None,
    )
    _sql("UPDATE datasets.v2_version SET expires_at = now() - interval '1 day' WHERE id = %s", _A)
    sources = (VersionSource(source="dfo/crs", revision="digest-2", known_by="release"),)
    second = _built(
        dataset,
        read_at=start + timedelta(hours=1),
        release="e" * 64,
        release_read_at=start - timedelta(hours=1),
        files={"csv": RecordedFile(object_name="cv/job.2/data.csv", bytes=2, sha256="1")},
        facts=facts_of(rows=1, rows_sha256="0" * 64, series=[{"label": "Kenya renamed"}]),
        sources=sources,
        window_end={"window": {"end": "2024"}},
    )

    outcome = publish_registered(
        store,
        job=_claimed(jobs, dataset),
        built=second,
        serving=None,
    )

    assert isinstance(outcome, Published) and outcome.refreshed
    version = _version(store, _A)
    built_fields = (
        "read_at",
        "release",
        "release_read_at",
        "files",
        "facts",
        "window_end",
        "resolved_periods",
        "inputs",
    )
    assert {name: getattr(version, name) for name in built_fields} == {
        name: getattr(second, name) for name in built_fields
    }
    with store.transaction() as tx:
        assert v2.version_sources(tx, _A) == list(sources)


def test_a_rewritten_version_takes_the_description_of_its_new_build(store, jobs):
    """A build with none leaves the one the row has. An unexpired row takes a description where it
    has none, and stays as it was in all else."""
    dataset = register_definition(build_deps(store))
    start = datetime.now(UTC) - timedelta(days=1)
    expired = "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day' WHERE id = %s"
    unbuilt = "UPDATE datasets.v2_version SET release = NULL WHERE id = %s"
    titles = []
    for hour, (name, before) in enumerate(
        [
            (None, None),
            ("filled", None),
            ("live", None),
            ("refreshed", expired),
            (None, expired),
            ("live", None),
            ("completed", unbuilt),
        ]
    ):
        if before is not None:
            _sql(before, _A)
        described = None if name is None else _described(dataset, _A, name)
        read_at = start + timedelta(hours=hour)
        row = None if hour == 0 else _version(store, _A)
        outcome = publish_registered(
            store,
            job=_claimed(jobs, dataset),
            built=_built(dataset, read_at=read_at, description=described),
            serving=None,
        )
        assert isinstance(outcome, Published)
        if name in ("filled", "live"):
            assert not outcome.inserted and not outcome.refreshed
            assert _version(store, _A) == row
            failed = "SELECT kind FROM datasets.operation WHERE state = 'failed'"
            assert _sql(failed) == []
        stored = _descriptions(store, _A).get(_A)
        titles.append(stored and stored["record"]["evidence"]["title"])

    assert titles == [None, "filled", "filled", "refreshed", "refreshed", "refreshed", "completed"]


@pytest.mark.parametrize("flips", [False, True], ids=["swap-still-running", "swap-ends"])
def test_a_job_that_meets_a_release_swap_past_the_refresh_cap_waits_in_the_queue(
    store, jobs, objects, tmp_path, monkeypatch, flips
):
    """A swap outlasts the worker's refresh cap, so the delivery claims its job under the old
    release and asks a ledger the swap holds. Its wait for bytes runs out, or the swap ends
    inside it and replaces the bound release. Either way the job returns to the queue with its
    last attempt unspent, and the next delivery builds it."""
    monkeypatch.setattr(worker_app, "REFRESH_TIMEOUT_SECONDS", 0.05)
    release, swap = _swapping_release(monkeypatch, tmp_path)
    deps = build_deps(store)
    ledger = ByteLedger.single(deps.settings.materialise_build_charge_bytes)
    wait_seconds = 30 if flips else 0.05
    deps = replace(
        deps,
        materialise_ledger=ledger,
        settings=deps.settings.model_copy(update={"materialise_wait_seconds": wait_seconds}),
    )
    swapping, may_end = threading.Event(), threading.Event()

    @contextlib.contextmanager
    def held() -> Iterator[None]:
        swapping.set()
        assert may_end.wait(30)
        yield

    release.register_swap_guard(ledger.exclusive)
    release.register_swap_guard(held)
    dispatched = DispatchedJobs()
    client = TestClient(
        worker_app.build_worker_app(
            deps=deps,
            oidc_verifier=FakeOidcVerifier(),
            worker_url="https://worker.example.org",
            worker_invoker_service_account="invoker@example.iam.gserviceaccount.com",
            release=release,
            job_store=jobs,
            build_services=BuildServices(store=store, objects=objects, dispatch=dispatched),
        )
    )
    job, _ = jobs.create_or_join(
        kind="build",
        dataset=register_definition(deps),
        mode="latest",
        build_rule="r1",
        estimate=_ESTIMATE,
        inline=False,
    )
    _sql(
        "UPDATE datasets.operation SET attempt_count = %s WHERE id = %s",
        JOB_MAX_ATTEMPTS - 1,
        job.id,
    )

    def deliver(submission_count: int) -> Job:
        response = client.post(
            worker_app.RUN_ROUTE_PATH.format(operation_id=job.id),
            json={"operation_id": job.id, "submission_count": submission_count},
            headers={"Authorization": "Bearer t"},
        )
        assert response.status_code == 200, response.text
        delivered = jobs.get(job.id)
        assert delivered is not None
        return delivered

    def end_once_the_job_waits() -> None:
        while not ledger.queued() and not may_end.wait(0.01):
            pass
        may_end.set()

    swapper = threading.Thread(target=swap)
    ender = threading.Thread(target=end_once_the_job_waits)
    swapper.start()
    try:
        assert swapping.wait(30)
        if flips:
            ender.start()
        refused = deliver(job.submission_count)
    finally:
        may_end.set()
        swapper.join(30)
        if flips:
            ender.join(30)

    assert (refused.status, refused.problem) == ("queued", None)
    assert (refused.attempt_count, refused.deferrals) == (JOB_MAX_ATTEMPTS, 1)
    assert [(left.id, left.submission_count) for left in dispatched] == [
        (job.id, refused.submission_count)
    ]
    assert refused.submission_count == job.submission_count + 1
    assert deliver(refused.submission_count).status == "succeeded"


def test_a_worker_build_refused_for_a_full_ledger_fails_for_a_retry_and_logs_what_it_asked(
    store, jobs, objects, caplog
):
    deps = build_deps(store)
    charge = deps.settings.materialise_build_charge_bytes
    ledger = ByteLedger.single(charge)
    assert ledger.try_reserve(charge, caller=CallerClass.outside) is not None
    deps = replace(
        deps,
        materialise_ledger=ledger,
        settings=deps.settings.model_copy(update={"materialise_wait_seconds": 0.05}),
    )
    job = _claimed(jobs, register_definition(deps))

    run_build_job(
        job=job, job_store=jobs, deps=deps, services=BuildServices(store=store, objects=objects)
    )

    final = jobs.get(job.id)
    assert final is not None and final.problem is not None
    assert (final.status, final.problem["code"], final.problem["action"]) == (
        "failed",
        "service_unavailable",
        "retry",
    )
    events = [getattr(record, JSON_FIELDS_ATTR, {}) for record in caplog.records]
    assert [event for event in events if event.get("event") == "datasets_job_ledger_refused"] == [
        {
            "event": "datasets_job_ledger_refused",
            "job_id": job.id,
            "job_kind": "build",
            "ask_bytes": charge,
        }
    ]


def test_a_job_a_swap_keeps_refusing_is_flagged_and_ends_an_hour_after_its_first_deferral(
    store, jobs, objects, caplog
):
    """Each deferral restarts the operation deadline and is dispatched, and the first dispatch
    fails, which leaves the job for the `recover` task."""
    caplog.set_level(logging.INFO)
    deps = build_deps(store)
    ledger = ByteLedger.single(deps.settings.materialise_build_charge_bytes)
    deps = replace(
        deps,
        materialise_ledger=ledger,
        settings=deps.settings.model_copy(update={"materialise_wait_seconds": 0.05}),
    )
    tasks = FakeTaskClient()

    def lost(job: Job, /, *, delay_seconds: int = 0) -> None:
        raise RuntimeError("the queue did not answer")

    def deliver(job: Job, dispatch: JobDispatch | None = None) -> Job:
        run_build_job(
            job=job,
            job_store=jobs,
            deps=deps,
            services=BuildServices(store=store, objects=objects, dispatch=dispatch),
        )
        delivered = jobs.get(job.id)
        assert delivered is not None
        return delivered

    def claim(job: Job) -> Job:
        claimed = jobs.claim(job.id, submission_count=job.submission_count)
        assert claimed is not None
        return claimed

    with ledger.exclusive():
        first = deliver(_claimed(jobs, register_definition(deps)), lost)
        assert (first.status, first.dispatched_at) == ("queued", None)
        _sql(
            "UPDATE datasets.operation SET updated_at = now() - interval '1 hour' WHERE id = %s",
            first.id,
        )
        recover_jobs(job_store=jobs, task_client=tasks)
        assert tasks.enqueued == [(first.id, first.submission_count)]
        second = deliver(claim(first))
        third = deliver(claim(second))
        _sql(_FIRST_DEFERRED_AN_HOUR_AGO, first.id)
        ended = deliver(claim(third))

    assert [job.status for job in (first, second, third)] == ["queued"] * 3
    assert first.swap_deferred_since == third.swap_deferred_since is not None
    assert ended.problem is not None
    assert (ended.status, ended.problem["code"], ended.problem["action"]) == (
        "failed",
        "service_unavailable",
        "retry",
    )
    flagged = [
        (record.levelno, fields["job_id"], fields["deferrals"], fields["ended"])
        for record in caplog.records
        if (fields := getattr(record, JSON_FIELDS_ATTR, {})).get("event")
        == "datasets_job_swap_deferred"
    ]
    assert flagged == [
        (logging.INFO, first.id, 1, False),
        (logging.INFO, first.id, 2, False),
        (logging.WARNING, first.id, 3, False),
        (logging.WARNING, first.id, 3, True),
    ]
