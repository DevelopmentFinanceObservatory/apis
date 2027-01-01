"""`datasets-maintenance admin write-names` (`dfo_apis.maintenance.named_files`) over a migrated
Postgres clone and directory buckets: the versions it writes, those it leaves, and a run stopped
part way."""

from __future__ import annotations

import csv
import io
import json
import logging
import os
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from dfo_apis.datasets.execution import v2_jobs
from dfo_apis.datasets.serving.builds import keeping, publication
from dfo_apis.datasets.serving.builds.keeping import Holder
from dfo_apis.datasets.serving.builds.price_basis import native_prices, stored_amounts
from dfo_apis.datasets.serving.builds.takedown import reconcile_withdrawn, take_down
from dfo_apis.datasets.serving.operations.jobs import FILES_REPLACED
from dfo_apis.maintenance import named_files
from dfo_apis.maintenance.cli import main
from dfo_apis.maintenance.named_files import NamesRun, NameWriter, report_names, write_names
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.materialise.reads.enrichment import NamesByServer
from tests.apis.datasets.serving.builds._support import DirectoryCopies
from tests.apis.maintenance.test_pin_migration_live import (
    _migrate,
    _migrated_before_any_build,
    _other_dataset,
    _pin,
    _with_copies,
)
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    live_database,  # noqa: F401 (fixture)
)
from tests.apis.v2.test_versions_live import _built, _newest_file_job, _Rig, _rig, _sql

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

_NAMED = {"parquet", "data", "csv", "codes"}


@pytest.fixture
def store() -> Iterator[LiveDatasetStore]:
    role = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")
    pool = ConnectionPool(connect=connect_live_as(role) if role else connect_live, size=4)
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


def _writer(rig: _Rig) -> NameWriter:
    return NameWriter(
        store=rig.store,
        reads={Tier.working: rig.files.objects, Tier.pinned: rig.files.pinned},
        objects=rig.files.objects,
        copies=DirectoryCopies(rig.files.objects, rig.files.pinned.root),
        enrichment=NamesByServer(rig.deps.enrichment),
        code_index=rig.deps.code_index,
    )


def _version(store: LiveDatasetStore, version_id: str) -> v2.Version:
    with store.transaction() as tx:
        version = v2.get_version(tx, version_id)
    assert version is not None
    return version


def _without_names(version_id: str) -> None:
    """Leave a built version the files an image with no named Parquet recorded, with an xlsx
    prepared from its CSV."""
    _sql(
        "UPDATE datasets.v2_version SET files = (files - 'data') "
        "|| jsonb_build_object('xlsx', files -> 'csv') WHERE id = %s",
        version_id,
    )


def _state(rig: _Rig) -> list[object]:
    """Every row and object a run can write."""
    return [
        _sql("SELECT to_jsonb(v) FROM datasets.v2_version AS v ORDER BY id"),
        _sql("SELECT to_jsonb(o) FROM datasets.operation AS o ORDER BY id"),
        _sql("SELECT version_id, tier, object_name FROM datasets.version_write ORDER BY 1, 2, 3"),
        sorted(
            p for root in (rig.files.objects.root, rig.files.pinned.root) for p in root.rglob("*")
        ),
    ]


def _working_and_kept(store: LiveDatasetStore, rig: _Rig) -> tuple[str, str]:
    """A built working version with no named Parquet, and one a v1 pin was kept as."""
    _with_copies(rig)
    _, kept = _pin(store, rig, target=_other_dataset(rig))
    _migrate(store, rig)
    working = _built_id(rig)
    _without_names(working)
    return working, kept


def _built_id(rig: _Rig) -> str:
    response = rig.post()
    assert response.status_code in (200, 201), response.text
    return response.json()["id"]


def test_a_run_gives_working_and_kept_versions_their_named_files(store, tmp_path: Path, caplog):
    rig = _rig(store, tmp_path)
    working, kept = _working_and_kept(store, rig)
    _sql(
        "UPDATE datasets.operation SET state = 'running', attempt_count = 1, claimed_at = now(), "
        "lease_seconds = 600 WHERE fingerprint = %s",
        working + ":bundle",
    )
    before = {version_id: _version(store, version_id) for version_id in (working, kept)}
    state = _state(rig)

    counted = write_names(_writer(rig), dry_run=True)

    assert (counted.working, counted.kept, counted.written, dict(counted.left)) == (1, 1, 2, {})
    assert _state(rig) == state

    with caplog.at_level(logging.INFO, logger=publication.__name__):
        run = write_names(_writer(rig))

    assert run == counted
    # The kept version's old CSV stays in the pinned bucket until the version goes.
    orphans = [record.args for record in caplog.records if "in the pinned bucket" in record.message]
    assert orphans == [(kept, 1, before[kept].files["csv"].object_name)]
    for version_id, old in before.items():
        version = _version(store, version_id)
        assert set(version.files) == _NAMED
        assert version.files["parquet"] == old.files["parquet"]
        for file_format, recorded in version.files.items():
            tier, name = keeping.file_location(version, file_format)
            root = rig.files.pinned.root if tier is Tier.pinned else rig.files.objects.root
            assert (root / name).stat().st_size == recorded.bytes
        assert version.facts["files"] == {
            key: {"bytes": version.files[key].bytes, "sha256": version.files[key].sha256}
            for key in ("csv", "parquet")
        }
        # Only the files, and what the facts state of them, are other than before.
        kept_facts = {**version.facts, "files": old.facts["files"]}
        assert replace(version, files=old.files, facts=kept_facts) == old
        # The attempt that read the old CSV has failed for good, and new jobs wait.
        jobs = _sql(
            "SELECT kind, state FROM datasets.operation WHERE fingerprint LIKE %s ORDER BY 1, 2",
            version_id + ":%",
        )
        live = [job for job in jobs if job[1] != "failed"]
        assert live == [("bundle", "pending"), ("xlsx", "pending")]
        if version_id == working:
            assert ("bundle", "failed") in jobs
        path = f"/v2/datasets/{version.dataset_id}/versions/{version_id}/data"
        rows = rig.client.get(path + "?format=json")
        assert rows.status_code == 200, rows.text
        assert rows.json()["items"][0]["recipient_label"] == "Kenya"

    tier, name = keeping.file_location(_version(store, kept), "csv")
    text = (rig.files.pinned.root / name).read_text()
    assert next(csv.DictReader(io.StringIO(text)))["recipient_label"] == "Kenya"
    # Nothing is left, so a second run writes nothing.
    state = _state(rig)
    assert write_names(_writer(rig)) == NamesRun()
    assert _state(rig) == state


def test_a_unit_s_label_states_the_price_basis_that_the_build_stored(store, tmp_path: Path):
    rig = _rig(store, tmp_path)
    version_id = _built(rig)["id"]
    _without_names(version_id)
    version = _version(store, version_id)
    manifest = cast("dict[str, Any]", version.manifest)
    identity = manifest["definition"]["identity"]
    prices = native_prices(
        version.dataset_id,
        identity={**identity, "shape": {**identity["shape"], "measurement_qualifier": "RealValue"}},
        trace=manifest["trace"],
        code_index=None,
    )
    _sql(
        "UPDATE datasets.v2_version SET facts = jsonb_set(facts, '{build,amounts}', %s::jsonb) "
        "#- '{build,units}' WHERE id = %s",
        json.dumps(stored_amounts(prices).document),
        version_id,
    )

    write_names(_writer(rig))

    name = _version(store, version_id).files["csv"].object_name
    text = (rig.files.objects.root / name).read_text()
    assert next(csv.DictReader(io.StringIO(text)))["unit_label"] == "Constant US dollars"


def test_a_unit_has_the_label_that_the_build_stored(store, tmp_path: Path):
    rig = _rig(store, tmp_path)
    version_id = _built(rig)["id"]
    _without_names(version_id)
    _sql(
        "UPDATE datasets.v2_version SET facts = "
        "jsonb_set(facts, '{build,units,0,label}', to_jsonb('Dollars as stored'::text)) "
        "WHERE id = %s",
        version_id,
    )

    write_names(_writer(rig))

    name = _version(store, version_id).files["csv"].object_name
    text = (rig.files.objects.root / name).read_text()
    assert next(csv.DictReader(io.StringIO(text)))["unit_label"] == "Dollars as stored"


def test_the_files_are_those_a_build_writes(store, tmp_path: Path):
    rig = _rig(store, tmp_path)
    version_id = _built(rig)["id"]
    built = _version(store, version_id)
    _without_names(version_id)

    write_names(_writer(rig))

    written = _version(store, version_id)
    assert {key: written.files[key].sha256 for key in _NAMED} == {
        key: built.files[key].sha256 for key in _NAMED
    }


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("taken down", "withdrawn"),
        ("object gone", "unreadable"),
        ("other bytes", "unreadable"),
        ("graph down", "names_unread"),
    ],
)
def test_a_version_it_cannot_write_is_left_and_counted(
    store, tmp_path: Path, monkeypatch, capsys, fault, reason
):
    rig = _rig(store, tmp_path)
    working, kept = _working_and_kept(store, rig)
    if fault == "taken down":
        buckets = {Tier.working: rig.files.objects, Tier.pinned: rig.files.pinned}
        take_down(store, buckets, version_id=kept, reason="licence", withdrawn_by="test")
    elif fault == "object gone":
        name = _version(store, kept).files["parquet"].object_name
        (rig.files.pinned.root / name).unlink()
    elif fault == "other bytes":
        # The object is a canonical frame, and not the one the row records.
        _sql(
            "UPDATE datasets.v2_version "
            "SET files = jsonb_set(files, '{parquet,sha256}', to_jsonb(repeat('0', 64))) "
            "WHERE id = %s",
            kept,
        )
    else:
        read = rig.deps.enrichment.lookup
        calls: list[int] = []

        def failing_once(*args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                raise GraphReadError("the graph is down")
            return read(*args, **kwargs)

        monkeypatch.setattr(rig.deps.enrichment, "lookup", failing_once)

    dry = write_names(_writer(rig), dry_run=True)
    run = write_names(_writer(rig))

    assert (run.working, run.kept, run.written, dict(run.left)) == (1, 1, 1, {reason: 1})
    # A dry run reads the canonical Parquet of each version and no graph.
    assert dict(dry.left) == ({} if reason == "names_unread" else {reason: 1})
    left = [v for v in (working, kept) if set(_version(store, v).files) != _NAMED]
    assert len(left) == 1
    capsys.readouterr()
    assert report_names(run, dry_run=False) == (0 if reason == "withdrawn" else 1)
    line = json.loads(capsys.readouterr().out)
    assert (line["working"], line["kept"], line["written"], line[reason]) == (1, 1, 1, 1)
    if reason == "names_unread":
        assert write_names(_writer(rig)).written == 1
        assert set(_version(store, left[0]).files) == _NAMED


@pytest.mark.parametrize("stop_at", ["write_version_files", "copy_to_pinned", "insert_file_jobs"])
def test_a_run_stopped_at_any_step_leaves_the_version_as_it_was_and_the_next_finishes(
    store, tmp_path: Path, monkeypatch, stop_at
):
    rig = _rig(store, tmp_path)
    _with_copies(rig)
    before = _migrated_before_any_build(store, rig)
    step = getattr(named_files, stop_at)

    def stopped(*args, **kwargs):
        step(*args, **kwargs)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(named_files, stop_at, stopped)
        with pytest.raises(KeyboardInterrupt):
            write_names(_writer(rig))
    assert _version(store, before.version_id) == before

    assert write_names(_writer(rig)).written == 1
    assert set(_version(store, before.version_id).files) == _NAMED


@pytest.mark.parametrize(
    ("step", "after"),
    [
        ("read_build_fields", True),
        ("write_version_files", False),
        ("write_version_files", True),
        ("copy_to_pinned", False),
        ("copy_to_pinned", True),
    ],
)
def test_a_version_taken_down_during_the_run_has_no_live_object_and_records_none(
    store, tmp_path: Path, monkeypatch, step, after
):
    rig = _rig(store, tmp_path)
    _with_copies(rig)
    version_id = _migrated_before_any_build(store, rig).version_id
    buckets = {Tier.working: rig.files.objects, Tier.pinned: rig.files.pinned}
    do = getattr(named_files, step)
    taken = []

    def taken_down_meanwhile(*args, **kwargs):
        done = do(*args, **kwargs) if after else None
        if not taken:
            taken.append(
                take_down(
                    store, buckets, version_id=version_id, reason="licence", withdrawn_by="test"
                )
            )
        return done if after else do(*args, **kwargs)

    monkeypatch.setattr(named_files, step, taken_down_meanwhile)

    assert dict(write_names(_writer(rig)).left) == {"withdrawn": 1}

    (outcome,) = taken
    assert outcome.failed == []
    for tier, bucket in buckets.items():
        names = bucket.names(f"{version_id}/")
        assert all(bucket.is_tombstone(name) for name in names)
        written = [name for name in names if "/names-" in name]
        # Every registered name has a tombstone, written before the takedown or not.
        registered = step != "read_build_fields" and (
            tier is Tier.working or (step == "copy_to_pinned" and after)
        )
        assert sorted(name.rsplit("/", 1)[1] for name in written) == (
            ["codes.json", "data.csv", "data.parquet"] if registered else []
        )
    assert "data" not in _version(store, version_id).files
    assert not _sql(
        "SELECT id FROM datasets.operation WHERE state IN ('pending', 'running') "
        "AND kind IN ('xlsx', 'bundle')"
    )
    # The check after the takedown finds a named object under a name nobody registered.
    stray = f"{version_id}/names-stray.1/data.parquet"
    (rig.files.objects.root / stray).parent.mkdir(parents=True)
    (rig.files.objects.root / stray).write_bytes(b"rows")
    checked = reconcile_withdrawn(store, buckets, tombstone=False, verified_by="test")
    assert checked.late == [f"working:{stray}"]


def test_a_version_kept_while_its_files_are_written_gets_them_in_the_pinned_bucket(
    store, tmp_path: Path, monkeypatch
):
    rig = _rig(store, tmp_path)
    version_id = _built(rig)["id"]
    _sql("UPDATE datasets.v2_version SET files = files - 'data' WHERE id = %s", version_id)
    write = named_files.write_version_files

    def kept_meanwhile(*args, **kwargs):
        written = write(*args, **kwargs)
        copies = DirectoryCopies(rig.files.objects, rig.files.pinned.root)
        keeping.keep(store, copies, version_id=version_id, holder=Holder("component", "c"))
        return written

    monkeypatch.setattr(named_files, "write_version_files", kept_meanwhile)

    run = write_names(_writer(rig))

    assert (run.working, run.kept, run.written) == (1, 0, 1)
    version = _version(store, version_id)
    assert version.kept_at is not None and set(version.files) == _NAMED
    for recorded in version.files.values():
        assert (rig.files.pinned.root / recorded.object_name).is_file()


def test_a_version_built_and_kept_during_the_run_keeps_the_build_s_files(
    store, tmp_path: Path, monkeypatch
):
    rig = _rig(store, tmp_path)
    version_id = _built(rig)["id"]
    _without_names(version_id)
    before = _version(store, version_id)
    write = named_files.write_version_files
    kept: list[v2.Version] = []

    def built_and_kept_meanwhile(*args, **kwargs):
        written = write(*args, **kwargs)
        (rig.files.objects.root / before.files["csv"].object_name).unlink()
        assert rig.post(body=json.dumps({"rebuild": version_id})).status_code in (200, 201)
        copies = DirectoryCopies(rig.files.objects, rig.files.pinned.root)
        keeping.keep(store, copies, version_id=version_id, holder=Holder("component", "c"))
        kept.append(_version(store, version_id))
        return written

    monkeypatch.setattr(named_files, "write_version_files", built_and_kept_meanwhile)

    assert dict(write_names(_writer(rig)).left) == {"changed": 1}
    (built,) = kept
    assert built.files["parquet"] != before.files["parquet"] and built.kept_at is not None
    assert _version(store, version_id) == built


def test_a_version_named_since_it_was_listed_is_done(store, tmp_path: Path, monkeypatch):
    rig = _rig(store, tmp_path)
    version = _version(store, _built(rig)["id"])
    files = {key: file for key, file in version.files.items() if key != "data"}
    listed = iter([[replace(version, files=files)], []])
    monkeypatch.setattr(named_files.v2_versions, "unnamed_versions", lambda *_, **__: next(listed))
    state = _state(rig)

    run = write_names(_writer(rig))

    assert (run.written, dict(run.left)) == (1, {})
    assert _state(rig) == state


def test_a_bundle_attempt_running_when_the_files_are_replaced_records_nothing(
    store, tmp_path: Path, monkeypatch
):
    rig = _rig(store, tmp_path)
    version_id = _built(rig)["id"]
    _without_names(version_id)
    job_id, _ = _newest_file_job(version_id, "bundle")
    claimed = rig.runtime.job_store.claim(job_id, submission_count=0)
    assert claimed is not None
    write = v2_jobs.write_later_file

    def replaced_meanwhile(*args, **kwargs):
        written = write(*args, **kwargs)
        assert write_names(_writer(rig)).written == 1
        return written

    monkeypatch.setattr(v2_jobs, "write_later_file", replaced_meanwhile)

    v2_jobs.run_file_job(
        job=claimed,
        job_store=rig.runtime.job_store,
        deps=rig.deps,
        services=rig.runtime.build_services,
    )

    assert set(_version(store, version_id).files) == _NAMED
    ended = rig.runtime.job_store.get(job_id)
    assert ended is not None
    assert (ended.status, ended.problem) == ("failed", FILES_REPLACED)


def test_a_keep_of_the_files_read_before_the_run_places_no_hold(store, tmp_path: Path):
    """The canonical Parquet, and so the build token, is the same before and after."""
    rig = _rig(store, tmp_path)
    version_id = _built(rig)["id"]
    _without_names(version_id)
    read = _version(store, version_id)
    write_names(_writer(rig))
    copies = DirectoryCopies(rig.files.objects, rig.files.pinned.root)

    with pytest.raises(keeping.VersionRebuilt):
        keeping.keep(store, copies, version_id=version_id, holder=Holder("pin", "p"), built=read)

    assert _sql("SELECT count(*) FROM datasets.hold") == [(0,)]


def test_files_another_writer_recorded_during_the_run_stay(store, tmp_path: Path, monkeypatch):
    rig = _rig(store, tmp_path)
    version_id = _built(rig)["id"]
    _sql("UPDATE datasets.v2_version SET files = files - 'data' WHERE id = %s", version_id)
    write = named_files.write_version_files

    def changed_meanwhile(*args, **kwargs):
        written = write(*args, **kwargs)
        _sql("UPDATE datasets.v2_version SET files = files - 'codes' WHERE id = %s", version_id)
        return written

    monkeypatch.setattr(named_files, "write_version_files", changed_meanwhile)

    assert dict(write_names(_writer(rig)).left) == {"changed": 1}
    assert set(_version(store, version_id).files) == {"parquet", "csv"}


def test_the_command_runs_on_the_settings_the_maintenance_job_has(
    store, tmp_path: Path, monkeypatch, capsys
):
    """The job sets no `DFO_PUBLIC_SITE_URL`, which the worker's build settings require."""
    rig = _rig(store, tmp_path)
    _without_names(_built(rig)["id"])
    writer = _writer(rig)
    monkeypatch.delenv("DFO_PUBLIC_SITE_URL", raising=False)
    for name, value in {
        "DATASETS_GRAPH_BASE_URL": "https://graph.test/core/api",
        "DATASETS_SDMX_BASE_URL": "https://sdmx.test/core/api",
        "DATASETS_ARTIFACT_BUCKET_WORKING": "working",
        "DATASETS_ARTIFACT_BUCKET_PINNED": "pinned",
    }.items():
        monkeypatch.setenv(name, value)
    artifacts = SimpleNamespace(
        named_objects=lambda tier: writer.reads[tier], named_copies=lambda **_: writer.copies
    )
    for name, value in {
        "shared_pool": lambda: store.connections,
        "close_shared_pool": lambda: None,
        "bind_served_release": lambda *_, **__: True,
        "get_catalogue_service": lambda: SimpleNamespace(snapshot=lambda: None),
        "bound_catalogue": lambda _: nullcontext(),
        "build_graph_client": lambda **_: SimpleNamespace(close=lambda: None),
        "EnrichmentLookup": lambda _: rig.deps.enrichment,
        "LiveArtifactStore": lambda **_: artifacts,
    }.items():
        monkeypatch.setattr(named_files, name, value)

    lines = []
    for args in (["--dry-run"], [], ["--dry-run"]):
        capsys.readouterr()
        assert main(["admin", "write-names", *args]) == 0
        lines.append(json.loads(capsys.readouterr().out.splitlines()[-1]))

    assert [(line["dry_run"], line["working"], line["written"]) for line in lines] == [
        (True, 1, 1),
        (False, 1, 1),
        (True, 0, 0),
    ]
