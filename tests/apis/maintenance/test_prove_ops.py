"""`datasets-maintenance admin prove-ops` (`dfo_apis.maintenance.prove_ops.prove_ops_command`):
the snapshot is an object of a bucket pinned by its SHA-256, refused before the database opens
when the bucket lacks it or it has other bytes, a failure of the run, past reading the
snapshot, exits 1 with one `datasets_maintenance_failed` line and no report, and `--map` exits 1
while a bare `ops_` id is left unproven."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import pytest

from dfo_apis.datasets.analysis.builds.ops_proof import OpsOutcome, Unproven
from dfo_apis.datasets.identities.import_v1 import Reference
from dfo_apis.maintenance import conversation_export, prove_ops, way_back
from dfo_apis.maintenance.references import GcsObject
from dfo_data_tools.indexes.binding.release import current_release
from tests.apis.datasets.serving.builds._support import DirectoryObjects
from tests.apis.maintenance._way_back import store_of_version_2_definitions


def _bucket(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    """Serve the files under `root` as the bucket `inputs` (`conversation_export.bucket_reads`)."""

    @contextmanager
    def reads(bucket: str) -> Generator[DirectoryObjects]:
        assert bucket == "inputs"
        yield DirectoryObjects(root, tier="inputs")

    monkeypatch.setattr(conversation_export, "bucket_reads", reads)


@pytest.mark.parametrize(
    ("present", "pinned", "reason"),
    [(True, b"other bytes", "digest_mismatch"), (False, b"{}", "unreadable")],
    ids=["other-bytes", "absent"],
)
def test_a_snapshot_object_absent_or_of_other_bytes_is_refused_before_the_database_opens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    present: bool,
    pinned: bytes,
    reason: str,
):
    if present:
        (tmp_path / "snapshot.json").write_bytes(b"{}")
    _bucket(monkeypatch, tmp_path)
    monkeypatch.setattr(prove_ops, "shared_pool", lambda: pytest.fail("opened the database"))
    lines: list[tuple[str, dict]] = []
    monkeypatch.setattr(prove_ops, "emit", lambda event, **fields: lines.append((event, fields)))

    status = prove_ops.prove_ops_command(
        bucket="inputs",
        snapshot="snapshot.json",
        snapshot_sha256=hashlib.sha256(pinned).hexdigest(),
        dry_run=False,
    )

    assert status == 1
    assert [(event, fields["task"], fields["reason"]) for event, fields in lines] == [
        ("datasets_maintenance_failed", "prove-ops", reason)
    ]
    assert capsys.readouterr().out == ""


def test_a_run_that_raises_exits_1_with_one_failure_line_and_no_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_bytes(b"{}")
    _bucket(monkeypatch, tmp_path)
    reference = Reference(key="r", spec_id="ops_" + "1" * 32, definition=None)
    monkeypatch.setattr(prove_ops, "ops_references", lambda data: ("rel", [reference]))
    monkeypatch.setattr(
        prove_ops,
        "MaintenanceSettings",
        lambda: SimpleNamespace(artifact_bucket_working="w", artifact_bucket_pinned="p"),
    )
    monkeypatch.setattr(prove_ops, "shared_pool", object)
    closed: list[bool] = []
    monkeypatch.setattr(prove_ops, "close_shared_pool", lambda: closed.append(True))
    monkeypatch.setattr(prove_ops, "LiveDatasetStore", lambda **_: object())
    monkeypatch.setattr(prove_ops, "LiveArtifactInventory", lambda **_: object())

    def unreachable(**_):
        raise RuntimeError("storage answered 503")

    monkeypatch.setattr(prove_ops, "LiveArtifactStore", unreachable)
    lines: list[tuple[str, dict]] = []
    monkeypatch.setattr(prove_ops, "emit", lambda event, **fields: lines.append((event, fields)))

    assert (
        prove_ops.prove_ops_command(
            bucket="inputs",
            snapshot=snapshot.name,
            snapshot_sha256=hashlib.sha256(b"{}").hexdigest(),
            dry_run=False,
        )
        == 1
    )

    assert [(event, fields["task"]) for event, fields in lines] == [
        ("datasets_maintenance_failed", "prove-ops")
    ]
    assert lines[0][1]["error"].startswith("RuntimeError")
    assert capsys.readouterr().out == ""
    assert closed == [True]


@pytest.mark.parametrize("to_object", [False, True], ids=["stdout", "object"])
def test_a_mapping_run_that_leaves_an_id_unproven_exits_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    to_object: bool,
):
    (tmp_path / "snapshot.json").write_bytes(b"{}")
    _bucket(monkeypatch, tmp_path)
    ops_id = "ops_" + "1" * 32
    reference = Reference(key="r", spec_id=ops_id, definition=None)
    monkeypatch.setattr(prove_ops, "ops_references", lambda data: ("rel", [reference]))
    monkeypatch.setattr(prove_ops, "MaintenanceSettings", lambda: None)
    monkeypatch.setattr(prove_ops, "shared_pool", object)
    monkeypatch.setattr(prove_ops, "close_shared_pool", lambda: None)
    monkeypatch.setattr(
        prove_ops, "LiveDatasetStore", lambda **_: store_of_version_2_definitions(2)
    )
    prover = SimpleNamespace(
        release="rel",
        prove=lambda ids: [OpsOutcome(ops_id=ops_id, unproven=Unproven("rows_differ", "roots.0"))],
    )

    @contextmanager
    def live_prover(store: object, settings: object) -> Generator[SimpleNamespace]:
        yield prover

    monkeypatch.setattr(prove_ops, "_live_prover", live_prover)
    monkeypatch.setattr(prove_ops, "write_redirects", lambda store, outcomes: {})
    monkeypatch.setattr(prove_ops, "held_redirects", lambda store, held: {})
    written: dict[GcsObject, str] = {}
    monkeypatch.setattr(
        prove_ops,
        "upload_references",
        lambda target, source: written.update({target: source.read_text()}),
    )
    lines: list[tuple[str, dict]] = []
    for module in (prove_ops, way_back):
        monkeypatch.setattr(module, "emit", lambda event, **fields: lines.append((event, fields)))

    status = prove_ops.prove_ops_command(
        bucket="inputs",
        snapshot="snapshot.json",
        snapshot_sha256=hashlib.sha256(b"{}").hexdigest(),
        dry_run=False,
        map_redirects=True,
        out="gs://inputs/run/report.json" if to_object else None,
    )

    assert status == 1
    [(ended, stated), (event, fields)] = lines
    assert (ended, stated["definitions"]) == ("datasets_way_back_ended", 2)
    assert (event, fields["redirects"], fields["found"], fields["completed"]) == (
        "datasets_ops_proved",
        {},
        1,
        0,
    )
    printed = capsys.readouterr().out
    if to_object:
        assert printed == ""
        printed = written[GcsObject(bucket="inputs", name="run/report.json")]
    report = json.loads(printed)
    assert report["references"]["r"]["reason"] == "rows_differ"
    assert report["stopped_at"] == {"r": "roots.0"}


def test_the_prover_counts_years_by_the_coverage_of_the_release_it_runs_on(
    monkeypatch: pytest.MonkeyPatch,
):
    release = current_release()
    monkeypatch.setattr(
        prove_ops, "get_release_service", lambda: SimpleNamespace(snapshot=lambda: release)
    )
    monkeypatch.setattr(
        prove_ops, "get_catalogue_service", lambda: SimpleNamespace(snapshot=lambda: None)
    )
    monkeypatch.setattr(prove_ops, "enabled_rules", lambda: None)
    outside = ("DatasetsBuildSettings", "DatasetsSettings", "LiveArtifactStore", "SdmxClient")
    for name in (*outside, "build_graph_client"):
        monkeypatch.setattr(prove_ops, name, MagicMock())
    settings = SimpleNamespace(artifact_bucket_working="working", artifact_bucket_pinned="pinned")

    with prove_ops._live_prover(cast(Any, None), cast(Any, settings)) as prover:
        assert prover.source.coverage is not None
        for serving in (prover.serving, prover.source.serving):
            assert serving is not None
            assert serving.activation == release.activation


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry-run", "map"])
def test_a_report_that_cannot_be_written_fails_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    dry_run: bool,
):
    (tmp_path / "snapshot.json").write_bytes(b"{}")
    _bucket(monkeypatch, tmp_path)
    monkeypatch.setattr(prove_ops, "ops_references", lambda data: ("rel", []))
    for name in ("MaintenanceSettings", "close_shared_pool", "enabled_rules"):
        monkeypatch.setattr(prove_ops, name, lambda: None)
    monkeypatch.setattr(prove_ops, "shared_pool", object)
    monkeypatch.setattr(
        prove_ops, "LiveDatasetStore", lambda **_: store_of_version_2_definitions(0)
    )
    monkeypatch.setattr(prove_ops, "parents", lambda store, ids, rules: {})
    prover = SimpleNamespace(release="rel", prove=lambda ids: [])

    @contextmanager
    def live_prover(store: object, settings: object) -> Generator[SimpleNamespace]:
        yield prover

    monkeypatch.setattr(prove_ops, "_live_prover", live_prover)
    monkeypatch.setattr(prove_ops, "write_redirects", lambda store, outcomes: {})
    monkeypatch.setattr(prove_ops, "held_redirects", lambda store, held: {})
    lines: list[str] = []
    monkeypatch.setattr(prove_ops, "emit", lambda event, **fields: lines.append(event))

    def taken(target: GcsObject, source: Path) -> None:
        raise RuntimeError("the object has other bytes")

    monkeypatch.setattr(prove_ops, "upload_references", taken)

    status = prove_ops.prove_ops_command(
        bucket="inputs",
        snapshot="snapshot.json",
        snapshot_sha256=hashlib.sha256(b"{}").hexdigest(),
        dry_run=dry_run,
        map_redirects=not dry_run,
        out="gs://inputs/run/report.json",
    )

    assert (status, lines) == (1, ["datasets_maintenance_failed"])
    assert capsys.readouterr().out == ""
