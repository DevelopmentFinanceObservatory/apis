"""`datasets-maintenance admin load-id-map` (`dfo_apis.maintenance.upkeep`): reading a rehearsal,
and loading its bare-id mappings into `datasets.id_map` with each target stored first, over a
migrated Postgres clone. `admin prove-ops --map` (`dfo_apis.maintenance.prove_ops`), which
alone writes an `ops` mapping, in the run that proved it."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import threading
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any, NamedTuple

import pytest

from dfo_analysis_engine.spec.recipe import (
    derived_nodes,
    normal_form,
    normal_form_hash,
    rolling_places,
)
from dfo_apis.datasets.analysis.builds import ops_proof as ops_proof_module
from dfo_apis.datasets.analysis.builds.ops_proof import (
    PROOF_CHECKS,
    OpsProver,
    ProofReason,
    Redirect,
    write_redirects,
)
from dfo_apis.datasets.analysis.builds.plan import CalculationPlan, compute_plan
from dfo_apis.datasets.analysis.builds.stored_inputs import StoredInputs, input_lines
from dfo_apis.datasets.analysis.builds.stored_versions import StoredVersions
from dfo_apis.datasets.analysis.builds.tree import InputVersion, calculation_plan
from dfo_apis.datasets.analysis.recipes.forms import FROZEN_MARK
from dfo_apis.datasets.analysis.runner.answers import evaluation_recipe
from dfo_apis.datasets.analysis.runner.computing import compute_analysis
from dfo_apis.datasets.analysis.runner.requests import AnalysisBounds, ResolvedRoot
from dfo_apis.datasets.identities.import_v1 import Reference
from dfo_apis.datasets.serving.builds.build import release_read_time
from dfo_apis.datasets.serving.builds.staleness import ServingRelease
from dfo_apis.maintenance import conversation_export, upkeep
from dfo_apis.maintenance import prove_ops as prove_ops_module
from dfo_apis.maintenance.cli import main
from dfo_apis.maintenance.prove_ops import prove_ops
from dfo_apis.search.models.terms.vocab import SCHEMA_VERSION
from dfo_apis.stores.database import ops_proofs
from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database.ops_proofs import OpsProof
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.specs import runtime as identity_runtime
from dfo_apis.stores.specs.reader import read_stored_definitions
from dfo_apis.stores.specs.registry import V2Stored, store_v2_definition
from dfo_apis.stores.specs.v2 import prepare_definition
from dfo_data_tools.indexes.binding.release import bound_release, current_release
from dfo_data_tools.materialise.run import dependencies
from tests.apis.datasets.serving.builds._support import DirectoryObjects
from tests.apis.maintenance._way_back import store_of_version_2_definitions
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    live_database,  # noqa: F401 (fixture)
)
from tests.apis.v2.test_derived_build_live import _recipients
from tests.apis.v2.test_versions_live import (
    _CONTRACT,
    _JSON,
    _V2_DEFINITION,
    _imported,
    _rig,
    _sql,
    _store_definition,
)
from tests.apis.v2.test_versions_live import (
    _enable_v2_identity as _enable_fixture_identity,
)
from tests.data_tools.release.support import release_with

_SOURCE = "spec_" + "a" * 32
_HELD = "spec_" + "b" * 32
_AMBIGUOUS = "spec_" + "c" * 32
_UNPUBLISHABLE = "spec_" + "9" * 32
_NEVER_BARE = "spec_" + "8" * 32
_NEW = "spec_" + "d" * 32
_OTHER_NEW = "spec_" + "e" * 32
_RELEASE = "f" * 64
_OPS = "ops_" + "1" * 32


def _live[F: Callable[..., object]](test: F) -> F:
    marks = (
        pytest.mark.skipif(
            not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"
        ),
        pytest.mark.usefixtures("live_database"),
        pytest.mark.live,
    )
    for mark in marks:
        test = mark(test)
    return test


def _read_rehearsal(report: Path, snapshot: Path) -> upkeep.Rehearsal:
    return upkeep.read_rehearsal(report.read_bytes(), snapshot.read_bytes())


def _bucket(monkeypatch: pytest.MonkeyPatch, root: Path) -> DirectoryObjects:
    """Serve the files under `root` as the bucket `inputs` every maintenance input is read
    from (`conversation_export.bucket_reads`)."""
    objects = DirectoryObjects(root, tier="inputs")

    @contextmanager
    def reads(bucket: str) -> Generator[DirectoryObjects]:
        assert bucket == "inputs"
        yield objects

    monkeypatch.setattr(conversation_export, "bucket_reads", reads)
    return objects


def _pinned(flag: str, path: Path, *, sha256: str | None = None) -> list[str]:
    """`--FLAG NAME --FLAG-sha256 HEX` for the file `path`, named relative to its bucket root,
    with its own SHA-256 unless `sha256` is given."""
    digest = sha256 or hashlib.sha256(path.read_bytes()).hexdigest()
    return [f"--{flag}", path.name, f"--{flag}-sha256", digest]


def _enable_v2_identity(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> str:
    """Identity version 2 over the fixture taxonomy, with the import digest a load writes on
    each held record, which it returns."""
    _enable_fixture_identity(monkeypatch, request)
    rules = identity_runtime.runtime_rules()
    digest = identity_runtime.import_digest(rules.baseline, rules.aliases)
    served = dataclasses.replace(rules, import_digest=digest)
    monkeypatch.setattr(identity_runtime, "runtime_rules", lambda: served)
    return digest


def _rehearsal(
    tmp_path: Path,
    *,
    source: str = _SOURCE,
    target: str = _NEW,
    snapshot_release: str = _RELEASE,
) -> tuple[Path, Path]:
    references = [
        {"key": "mapped", "spec_id": source, "definition": None},
        {"key": "rendered", "spec_id": source, "definition": None, "options": {"groupby": []}},
        {"key": "held", "spec_id": _HELD, "definition": None},
        {"key": "held-sibling", "spec_id": _HELD, "definition": None},
        {"key": "first", "spec_id": _AMBIGUOUS, "definition": None},
        {"key": "second", "spec_id": _AMBIGUOUS, "definition": None},
        {"key": "pending", "spec_id": _UNPUBLISHABLE, "definition": None},
        {"key": "unknown", "spec_id": _NEVER_BARE, "definition": None, "options_unknown": True},
    ]
    outcomes = {
        "mapped": {"status": "publishable", "support": "bytes_equal", "candidate": target},
        "rendered": {"status": "held", "reason": "placement_error"},
        "held": {"status": "held", "reason": "no_family"},
        "held-sibling": {"status": "publishable", "support": "single", "candidate": _NEW},
        "first": {"status": "publishable", "support": "single", "candidate": _NEW},
        "second": {"status": "publishable", "support": "single", "candidate": _OTHER_NEW},
        "pending": {"status": "pending", "support": "single", "candidate": _NEW},
        "unknown": {"status": "options_unknown"},
    }
    taxonomy = json.loads((_CONTRACT / "taxonomy.fixture.json").read_text())
    report = tmp_path / "report.json"
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_text(
        json.dumps(
            {
                "release": snapshot_release,
                "taxonomy": taxonomy,
                "aliases": {},
                "references": references,
            }
        )
    )
    digest = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    report.write_text(
        json.dumps(
            {
                "release": _RELEASE,
                "snapshot_sha256": digest,
                "proof_checks": PROOF_CHECKS,
                "references": outcomes,
            }
        )
    )
    return report, snapshot


def test_a_rehearsal_reduces_to_its_publishable_bare_ids(tmp_path: Path):
    rehearsal = _read_rehearsal(*_rehearsal(tmp_path))

    mapped = rehearsal.reduction.mapped
    assert {old: (m.new_id, m.support) for old, m in mapped.items()} == {
        _SOURCE: (_NEW, "bytes_equal")
    }
    reduction = rehearsal.reduction
    assert (reduction.held, reduction.ambiguous, reduction.unpublishable) == (
        {_HELD: "no_family"},
        {_AMBIGUOUS},
        {_UNPUBLISHABLE},
    )
    assert reduction.no_bare_reference == {_NEVER_BARE}
    assert rehearsal.aliases == {}


@pytest.mark.parametrize(
    "spoil",
    [
        "not json",
        "release",
        "missing outcome",
        "reference shape",
        "no taxonomy",
        "snapshot digest",
    ],
)
def test_a_rehearsal_it_cannot_read_is_refused(tmp_path: Path, spoil: str):
    release = "0" * 64 if spoil == "release" else _RELEASE
    report, snapshot = _rehearsal(tmp_path, snapshot_release=release)
    if spoil == "not json":
        report.write_text("{")
    elif spoil == "snapshot digest":
        snapshot.write_text(snapshot.read_text() + " ")
    elif spoil == "missing outcome":
        document = json.loads(report.read_text())
        del document["references"]["mapped"]
        report.write_text(json.dumps(document))
    elif spoil in ("reference shape", "no taxonomy"):
        document = json.loads(snapshot.read_text())
        if spoil == "no taxonomy":
            del document["taxonomy"]
        else:
            document["references"][0]["spec_id"] = 7
        snapshot.write_text(json.dumps(document))
        # The report names the spoilt snapshot, so the snapshot itself is what is refused.
        bound = json.loads(report.read_text())
        bound["snapshot_sha256"] = hashlib.sha256(snapshot.read_bytes()).hexdigest()
        report.write_text(json.dumps(bound))

    with pytest.raises(ValueError):
        _read_rehearsal(report, snapshot)


@pytest.mark.parametrize(
    ("spoil", "refusal"),
    [
        ("unreadable", "rehearsal_unreadable"),
        ("other aliases", "rehearsal_taxonomy_differs"),
    ],
)
def test_the_command_refuses_a_rehearsal_before_opening_the_database(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    capsys: pytest.CaptureFixture[str],
    spoil: str,
    refusal: str,
):
    """An unreadable rehearsal, or one imported under other aliases than the image serves,
    whose held records would state a taxonomy it did not import under."""
    report, snapshot = _rehearsal(tmp_path)
    if spoil == "unreadable":
        report.write_text("[]")
    else:
        _enable_v2_identity(monkeypatch, request)
        document = json.loads(snapshot.read_text())
        document["aliases"] = {"later": "amount"}
        snapshot.write_text(json.dumps(document))
        bound = json.loads(report.read_text())
        bound["snapshot_sha256"] = hashlib.sha256(snapshot.read_bytes()).hexdigest()
        report.write_text(json.dumps(bound))
    monkeypatch.setattr(upkeep, "shared_pool", lambda: pytest.fail("opened the database"))

    _bucket(monkeypatch, tmp_path)

    assert (
        main(
            [
                "admin",
                "load-id-map",
                "--bucket",
                "inputs",
                *_pinned("report", report),
                *_pinned("snapshot", snapshot),
            ]
        )
        == 1
    )
    (line,) = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert line["refusal"] == refusal


@pytest.mark.parametrize("definitions", [0, 3])
def test_the_command_lists_the_ids_no_reference_names_bare_and_the_end_of_the_way_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    capsys: pytest.CaptureFixture[str],
    definitions: int,
):
    """The load registers version 2 definitions, beside which no image from before `/v2` runs."""
    report, snapshot = _rehearsal(tmp_path)
    _enable_v2_identity(monkeypatch, request)
    _bucket(monkeypatch, tmp_path)
    monkeypatch.setattr(upkeep, "serving_digest", lambda rehearsal: "digest")
    monkeypatch.setattr(upkeep, "shared_pool", lambda: None)
    monkeypatch.setattr(upkeep, "close_shared_pool", lambda: None)
    monkeypatch.setattr(
        upkeep, "LiveDatasetStore", lambda **_: store_of_version_2_definitions(definitions)
    )
    counts = upkeep.IdMapLoad(*[0] * len(upkeep.IdMapLoad._fields))
    monkeypatch.setattr(upkeep, "load_id_map", lambda store, rehearsal: counts)

    pins = [*_pinned("report", report), *_pinned("snapshot", snapshot)]
    assert main(["admin", "load-id-map", "--bucket", "inputs", *pins]) == 0
    *way_back, listed, loaded = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [(line["event"], line["code"], line["definitions"]) for line in way_back] == (
        [("datasets_way_back_ended", "v2_definitions_present", definitions)] if definitions else []
    )
    assert (listed["event"], listed["old_ids"]) == (
        "datasets_id_map_no_bare_reference",
        [_NEVER_BARE],
    )
    assert loaded["event"] == "datasets_id_map_loaded"


@pytest.mark.parametrize(
    ("spoil", "reason"),
    [
        ("report", "digest_mismatch"),
        ("snapshot", "digest_mismatch"),
        ("absent", "unreadable"),
    ],
)
def test_the_command_refuses_an_input_object_of_other_bytes_before_opening_the_database(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    spoil: str,
    reason: str,
):
    """Each input is an object of the bucket pinned by the SHA-256 of its bytes. A pin that
    names other bytes, or an object the bucket lacks, refuses before any row is read."""
    report, snapshot = _rehearsal(tmp_path)
    _bucket(monkeypatch, tmp_path)
    monkeypatch.setattr(upkeep, "shared_pool", lambda: pytest.fail("opened the database"))
    wrong = hashlib.sha256(b"other bytes").hexdigest()
    report_pin = _pinned("report", report, sha256=wrong if spoil == "report" else None)
    snapshot_pin = _pinned("snapshot", snapshot, sha256=wrong if spoil == "snapshot" else None)
    if spoil == "absent":
        snapshot.unlink()
        snapshot_pin = ["--snapshot", snapshot.name, "--snapshot-sha256", wrong]

    status = main(["admin", "load-id-map", "--bucket", "inputs", *report_pin, *snapshot_pin])

    assert status == 1
    (line,) = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert (line["event"], line["task"], line["reason"]) == (
        "datasets_maintenance_failed",
        "load-id-map",
        reason,
    )


@pytest.mark.parametrize(
    ("command", "pins"),
    [
        ("load-id-map", ["--report-sha256", "--snapshot-sha256"]),
        ("prove-ops", ["--snapshot-sha256"]),
    ],
)
def test_the_help_lists_the_bucket_and_each_inputs_pin(capsys, command, pins):
    with pytest.raises(SystemExit):
        main(["admin", command, "--help"])

    usage = capsys.readouterr().out
    assert "--bucket" in usage and "DATASETS_ARTIFACT_BUCKET_WORKING" in usage
    for pin in pins:
        assert pin in usage


@pytest.fixture
def store() -> Iterator[LiveDatasetStore]:
    runtime = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")
    pool = ConnectionPool(connect=connect_live_as(runtime) if runtime else connect_live, size=6)
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


def _mappings() -> list[tuple]:
    return _sql("SELECT old_id, new_id, kind, support FROM datasets.id_map ORDER BY old_id")


def _registered(spec_id: str) -> list[tuple]:
    return _sql("SELECT identity_version FROM datasets.spec_registry WHERE spec_id = %s", spec_id)


@_live
def test_a_load_stores_each_target_so_the_redirect_answers_200_and_reruns_write_nothing(
    store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
):
    rig = _rig(store, tmp_path)
    _enable_v2_identity(monkeypatch, request)
    source_id, dataset_id, definition = _imported(rig)
    rehearsal = _read_rehearsal(*_rehearsal(tmp_path, source=source_id, target=dataset_id))

    first = upkeep.load_id_map(store, rehearsal)
    second = upkeep.load_id_map(store, rehearsal)

    assert first == upkeep.IdMapLoad(
        loaded=1,
        already_present=0,
        targets_registered=1,
        held_loaded=1,
        held_already_present=0,
        conflicting=0,
        source_missing=0,
        unproven=0,
        skipped_ambiguous=1,
        skipped_held=1,
        no_bare_reference=1,
    )
    assert second == first._replace(
        loaded=0,
        already_present=1,
        targets_registered=0,
        held_loaded=0,
        held_already_present=1,
    )
    assert _mappings() == [(source_id, dataset_id, "spec_v1", "bytes_equal")]
    assert _sql("SELECT old_id, reason FROM datasets.held_id") == [(_HELD, "no_family")]
    assert _registered(dataset_id) == [("2",)]
    moved = rig.client.get(f"/v2/datasets/{source_id}")
    assert moved.status_code == 308
    followed = rig.client.get(moved.headers["location"])
    assert followed.status_code == 200, followed.text
    _, canonical = prepare_definition(definition, rules=identity_runtime.enabled_rules())
    assert followed.json()["id"] == dataset_id
    assert followed.json()["definition"] == json.loads(canonical)


@_live
def test_a_mapping_whose_source_imports_elsewhere_is_refused_and_stores_nothing(
    store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
):
    rig = _rig(store, tmp_path)
    _enable_v2_identity(monkeypatch, request)
    source_id, _, _ = _imported(rig)
    rehearsal = _read_rehearsal(*_rehearsal(tmp_path, source=source_id, target=_NEW))

    outcome = upkeep.load_id_map(store, rehearsal)

    assert (outcome.conflicting, outcome.loaded, outcome.targets_registered) == (1, 0, 0)
    assert _mappings() == []
    assert _registered(_NEW) == []


@_live
def test_a_target_the_registry_has_other_bytes_under_is_quarantined(
    store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
):
    rig = _rig(store, tmp_path)
    _enable_v2_identity(monkeypatch, request)
    source_id, dataset_id, _ = _imported(rig)
    _sql(
        "INSERT INTO datasets.spec_registry (spec_id, identity_version, identity_bytes, "
        "identity_digest) VALUES (%s, '2', %s, %s)",
        dataset_id,
        b"other bytes",
        hashlib.sha256(b"other bytes").hexdigest(),
    )

    outcome = upkeep.load_id_map(
        store, _read_rehearsal(*_rehearsal(tmp_path, source=source_id, target=dataset_id))
    )

    assert (outcome.conflicting, outcome.loaded) == (1, 0)
    assert _mappings() == []
    assert _sql("SELECT subject_id FROM datasets.identity_quarantine") == [(dataset_id,)]


@_live
def test_a_mapping_the_map_has_elsewhere_rolls_back_its_target(
    store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
):
    rig = _rig(store, tmp_path)
    _enable_v2_identity(monkeypatch, request)
    source_id, dataset_id, _ = _imported(rig)
    with store.transaction() as tx:
        v2.insert_id_mapping(
            tx, v2.IdMapping(old_id=source_id, new_id=_OTHER_NEW, kind="spec_v1", support="single")
        )
    rehearsal = _read_rehearsal(*_rehearsal(tmp_path, source=source_id, target=dataset_id))

    outcome = upkeep.load_id_map(store, rehearsal)

    assert (outcome.conflicting, outcome.loaded, outcome.targets_registered) == (1, 0, 0)
    # The target's registration shared the refused mapping's transaction.
    assert _registered(dataset_id) == []
    assert _sql("SELECT 1 FROM datasets.v2_dataset WHERE dataset_id = %s", dataset_id) == []


@_live
@pytest.mark.parametrize("already", ["mapped", "held"])
def test_an_old_id_is_mapped_or_held_never_both(
    store,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    already: str,
):
    rig = _rig(store, tmp_path)
    _enable_v2_identity(monkeypatch, request)
    source_id, dataset_id, _ = _imported(rig)
    with store.transaction() as tx:
        if already == "mapped":
            # The held old id of the rehearsal already maps elsewhere.
            assert v2.insert_id_mapping(
                tx, v2.IdMapping(old_id=_HELD, new_id=_NEW, kind="spec_v1", support="single")
            )
        else:
            # The mapped old id of the rehearsal is already held.
            v2.put_held_id(tx, source_id, v2.HeldId("merge_unverified", "0" * 64))
    rehearsal = _read_rehearsal(*_rehearsal(tmp_path, source=source_id, target=dataset_id))

    outcome = upkeep.load_id_map(store, rehearsal)

    if already == "mapped":
        assert (outcome.conflicting, outcome.loaded, outcome.held_loaded) == (1, 1, 0)
        assert _sql("SELECT old_id FROM datasets.held_id") == []
    else:
        # The mapping the load imports replaces the held record.
        assert (outcome.conflicting, outcome.loaded, outcome.held_loaded) == (0, 1, 1)
        assert _mappings() == [(source_id, dataset_id, "spec_v1", "bytes_equal")]
        assert _sql("SELECT old_id FROM datasets.held_id") == [(_HELD,)]


@_live
@pytest.mark.parametrize("first", ["mapping", "held"])
def test_concurrent_mapping_and_held_writes_leave_the_old_id_mapped_only(store, first: str):
    """A mapping (`upkeep._write_mapping`) and a held record (`v2.put_held_id`) of one old id,
    written by two transactions open at once: whichever writes first, the old id ends mapped
    and not held."""
    mapping = v2.IdMapping(old_id=_SOURCE, new_id=_NEW, kind="spec_v1", support="single")
    held = v2.HeldId("no_family", "0" * 64)

    def write_mapping(tx) -> None:
        upkeep._write_mapping(tx, mapping)

    def write_held(tx) -> None:
        v2.put_held_id(tx, _SOURCE, held)

    writes = [write_mapping, write_held] if first == "mapping" else [write_held, write_mapping]
    failures: list[BaseException] = []

    def second() -> None:
        try:
            with store.transaction() as tx:
                writes[1](tx)
        except BaseException as exc:
            failures.append(exc)

    with store.transaction() as tx:
        writes[0](tx)
        sibling = threading.Thread(target=second)
        sibling.start()
        # The sibling reaches its write while this transaction is still open.
        sibling.join(timeout=0.5)
    sibling.join(timeout=10)

    assert not sibling.is_alive()
    assert failures == []
    assert _mappings() == [(_SOURCE, _NEW, "spec_v1", "single")]
    assert _sql("SELECT old_id FROM datasets.held_id") == []


@_live
@pytest.mark.parametrize(
    ("recorded", "outcome"),
    [
        pytest.param("taxonomy-a", "held_loaded", id="held-under-another-taxonomy"),
        pytest.param("same-taxonomy", "conflicting", id="held-for-another-reason"),
    ],
)
def test_a_held_record_made_under_another_taxonomy_is_replaced(
    store,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    recorded: str,
    outcome: str,
):
    """`_HELD` recorded as `merge_unverified` under taxonomy A, then held as `no_family` by a
    load under taxonomy B: the load replaces the record with B's reason and digest. A record
    made under B's own taxonomy for another reason is refused as conflicting."""
    rig = _rig(store, tmp_path)
    digest_b = _enable_v2_identity(monkeypatch, request)
    source_id, dataset_id, _ = _imported(rig)
    rehearsal = _read_rehearsal(*_rehearsal(tmp_path, source=source_id, target=dataset_id))
    digest_a = "0" * 64 if recorded == "taxonomy-a" else digest_b
    with store.transaction() as tx:
        v2.put_held_id(tx, _HELD, v2.HeldId("merge_unverified", digest_a))

    loaded = upkeep.load_id_map(store, rehearsal)

    assert getattr(loaded, outcome) == 1
    expected = (
        ("no_family", digest_b) if outcome == "held_loaded" else ("merge_unverified", digest_a)
    )
    assert _sql(
        "SELECT reason, taxonomy_digest FROM datasets.held_id WHERE old_id = %s", _HELD
    ) == [expected]


@_live
def test_a_source_the_registry_lacks_is_refused(
    store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
):
    _rig(store, tmp_path)
    _enable_v2_identity(monkeypatch, request)
    rehearsal = _read_rehearsal(*_rehearsal(tmp_path))

    outcome = upkeep.load_id_map(store, rehearsal)

    assert (outcome.source_missing, outcome.loaded) == (1, 0)
    assert _mappings() == []


@_live
@pytest.mark.parametrize("target", ["registered", "missing", "quarantined"])
def test_an_ops_id_the_report_calls_publishable_with_no_proof_is_refused(
    store,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    target: str,
):
    rig = _rig(store, tmp_path)
    _enable_v2_identity(monkeypatch, request)
    dataset_id, canonical = prepare_definition(
        _V2_DEFINITION, rules=identity_runtime.enabled_rules()
    )
    if target != "missing":
        with store.transaction() as tx:
            stored = store_v2_definition(
                tx, dataset_id=dataset_id, canonical=canonical, schema_version=SCHEMA_VERSION
            )
        assert stored is V2Stored.NEW
    if target == "quarantined":
        _sql(
            "INSERT INTO datasets.identity_quarantine (id_kind, subject_id, held_bytes, "
            "incoming_bytes) VALUES ('spec', %s, %s, %s)",
            dataset_id,
            b"held",
            b"incoming",
        )
    report, snapshot = _rehearsal(tmp_path, source=_OPS, target=dataset_id)

    outcome = upkeep.load_id_map(store, _read_rehearsal(report, snapshot))

    assert (outcome.unproven, outcome.loaded, outcome.conflicting) == (1, 0, 0)
    assert _mappings() == []
    assert rig.client.get(f"/v2/datasets/{_OPS}").status_code != 308


def _ops_rehearsal(tmp_path: Path, outcomes: dict[str, dict[str, str]]) -> tuple[Path, Path]:
    """A rehearsal of one `ops_` reference, its outcome the one `admin prove-ops` gave."""
    report, snapshot = _rehearsal(tmp_path)
    document = json.loads(snapshot.read_text())
    [(key, _)] = outcomes.items()
    document["references"] = [{"key": key, "spec_id": _OPS_OF[key], "definition": None}]
    snapshot.write_text(json.dumps(document))
    report.write_text(
        json.dumps(
            {
                "release": _RELEASE,
                "snapshot_sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
                "proof_checks": PROOF_CHECKS,
                "references": outcomes,
            }
        )
    )
    return report, snapshot


_OPS_OF: dict[str, str] = {}


class _Proved(NamedTuple):
    rig: Any
    prover: OpsProver
    ops_id: str
    ocv: str
    derived_id: str
    head: str
    body: dict[str, Any]
    normal_form_hash: str


class _VersionOne(StoredVersions):
    """A version 1 run's reader, whose roots record the party columns their request asked for."""

    def resolve_read(self, read: Any) -> ResolvedRoot:
        resolved = super().resolve_read(read)
        asked = {**resolved.rendering, "columns": ["party_class", "party_kind", "party_whole"]}
        return dataclasses.replace(
            resolved, record={**resolved.record, "options": asked}, rendering=asked
        )


def _source(
    rig: Any, store: LiveDatasetStore, *, reader: type[StoredVersions] = StoredVersions
) -> StoredVersions:
    return reader(
        stored_inputs=StoredInputs(store=store, code_index=rig.deps.code_index),
        reads=rig.runtime.build_services.reads,
        enrichment=rig.deps.enrichment,
        groupby_index=rig.deps.code_index,
    )


def _proved(
    store: LiveDatasetStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> _Proved:
    """A rank over a built base that the analysis runner computed and recorded, as the stored
    recipe of one `ops_` frame, and the prover over the base's release."""
    rig = _rig(store, tmp_path)
    _enable_v2_identity(monkeypatch, request)
    rules = identity_runtime.enabled_rules()
    _, base, definition = _imported(rig)
    _store_definition(store, base, definition)
    built = rig.client.post(f"/v2/datasets/{base}/versions", content="{}", headers=_JSON)
    assert built.status_code in (200, 201), built.text
    [(head, release)] = _sql(
        "SELECT v.id, v.release FROM datasets.v2_dataset d "
        "JOIN datasets.v2_version v ON v.id = d.latest_version WHERE d.dataset_id = %s",
        base,
    )
    # The analysis runner computes a rank over the base and records its recipe. The steps are
    # named as the decompiler names them, so the proven dataset is this definition's.
    derive = {
        "identity_version": 2,
        "inputs": {"in0": base},
        "steps": [{"as": "step0", "op": "rank", "input": "in0", "by": "value"}],
    }
    derived_id, _ = prepare_definition(derive, rules=rules)
    source = _source(rig, store)
    recipe, ops_id, ocv = _record(store, source, derive, head=head, rules=rules)
    _OPS_OF["recipe"] = ops_id
    _OPS_OF["sibling"] = ops_id
    prover = OpsProver(
        store=store,
        source=source,
        release=release,
        serving=ServingRelease.of(current_release()),
        rules=rules,
    )
    body = recipe.stored_body()
    return _Proved(rig, prover, ops_id, ocv, derived_id, head, body, recipe.normal_form_hash)


def _record(
    store: LiveDatasetStore,
    source: StoredVersions,
    derive: dict[str, Any],
    *,
    head: str,
    rules: Any,
) -> tuple[Any, str, str]:
    """Compute the derived definition `derive` over its inputs at `head` with the analysis
    runner, and store the recipe it records as the one recipe of its `ops_` frame. Return the
    recipe, the `ops_` id and the frame's content version."""
    derived = json.loads(prepare_definition(derive, rules=rules)[1])
    with store.transaction() as tx:
        lines = input_lines(tx, derived, code_index=source.groupby_index)
    computed = compute_plan(
        calculation_plan(
            derived,
            versions={
                name: InputVersion(dataset_id=dataset, version_id=head)
                for name, dataset in derived["inputs"].items()
            },
            lines=lines,
        ),
        source=source,
    )
    recipe = evaluation_recipe(computed.evaluation, computed.roots)
    frame = computed.evaluation.tree["frame"]
    ops_id, ocv = frame["spec_id"], frame["content_version"]
    _sql(
        "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, "
        "schema_version, immutable_body, recorded_at, prepared_at, definition, coverage, "
        "citation, trace, warnings) VALUES (%s, 'spec', %s, 1, '{}', now(), now(), '{}', '{}', "
        "'{}', '{}', '[]')",
        ops_id,
        ocv,
    )
    _sql(
        "INSERT INTO datasets.frame_recipe (subject_id, content_version, normal_form_hash, "
        "replay_key, recipe, recorded_at) VALUES (%s, %s, %s, %s, %s::jsonb, now())",
        ops_id,
        ocv,
        recipe.normal_form_hash,
        recipe.replay_key,
        json.dumps(recipe.stored_body()),
    )
    return recipe, ops_id, ocv


def _store_recipe(proved: _Proved, *, content_version: str, body: dict[str, Any]) -> None:
    """Store another recipe of `proved.ops_id`'s frames, at `content_version`, sharing the
    normal form of the first."""
    replay_key = "rpk_" + hashlib.sha256(content_version.encode()).hexdigest()[:32]
    _sql(
        "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, "
        "schema_version, immutable_body, recorded_at, prepared_at, definition, coverage, "
        "citation, trace, warnings) VALUES (%s, 'spec', %s, 1, '{}', now(), now(), '{}', '{}', "
        "'{}', '{}', '[]')",
        proved.ops_id,
        content_version,
    )
    _sql(
        "INSERT INTO datasets.frame_recipe (subject_id, content_version, normal_form_hash, "
        "replay_key, recipe, recorded_at) VALUES (%s, %s, %s, %s, %s::jsonb, now())",
        proved.ops_id,
        content_version,
        proved.normal_form_hash,
        replay_key,
        json.dumps(body),
    )


def _rerun(proved: _Proved) -> OpsProver:
    """A later run of `proved.prover`: the same store, source, release and rules, nothing
    proven yet."""
    return OpsProver(
        store=proved.prover.store,
        source=proved.prover.source,
        release=proved.prover.release,
        serving=proved.prover.serving,
        rules=proved.prover.rules,
    )


def _counted_rows_checks(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The `ops_` id of each rows check (`ops_proof.rows_digests`) run from now on."""
    compared: list[str] = []
    rows = ops_proof_module.rows_digests

    def counted(pair: Any, *args: Any, **kwargs: Any) -> Any:
        compared.append(pair.spec_id)
        return rows(pair, *args, **kwargs)

    monkeypatch.setattr(ops_proof_module, "rows_digests", counted)
    return compared


@_live
def test_a_proven_ops_id_gets_its_redirect_in_the_run_that_proved_it(
    store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
):
    proved = _proved(store, tmp_path, monkeypatch, request)
    rig, ops_id, derived_id = proved.rig, proved.ops_id, proved.derived_id

    outcomes = proved.prover.prove([ops_id])

    assert [outcome.dataset_id for outcome in outcomes] == [derived_id]
    [(target, input_versions)] = _sql(
        "SELECT dataset_id, input_versions FROM datasets.ops_proof WHERE normal_form_hash = %s",
        proved.normal_form_hash,
    )
    assert (target, input_versions) == (derived_id, {"in0": proved.head})
    assert _mappings() == []

    assert write_redirects(store, outcomes) == {ops_id: Redirect.LOADED}
    assert _mappings() == [(ops_id, derived_id, "ops", "rows_equal")]
    moved = rig.client.get(f"/v2/datasets/{ops_id}")
    assert moved.status_code == 308, moved.text
    assert moved.headers["location"] == f"/v2/datasets/{derived_id}"
    assert write_redirects(store, outcomes) == {ops_id: Redirect.ALREADY_PRESENT}


def _governed(body: dict[str, Any]) -> list[tuple[dict[str, Any], str, int]]:
    """Each literal period a rolling reference governs in `body`'s tree: the object holding
    it, its key there, and the reference's offset."""
    return [
        (holder, key, reference.offset)
        for node in derived_nodes(body["tree"])
        for holder, key, reference in rolling_places(node["op_spec"]["parameters"])
    ]


def _restore(proved: _Proved, body: dict[str, Any]) -> None:
    """Rewrite `proved`'s stored recipe as `body`, of the same normal form."""
    _sql(
        "UPDATE datasets.frame_recipe SET recipe = %s::jsonb WHERE subject_id = %s",
        json.dumps(body),
        proved.ops_id,
    )


def _prove_ops_command(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    store: LiveDatasetStore,
    prover: OpsProver,
    snapshot: Path,
) -> tuple[int, dict[str, Any]]:
    """Run `admin prove-ops SNAPSHOT --map` with `prover` as the live prover over `store`, and
    give its exit status and its report."""

    @contextmanager
    def live_prover(store: object, settings: object) -> Generator[OpsProver]:
        yield prover

    monkeypatch.setattr(prove_ops_module, "_live_prover", live_prover)
    monkeypatch.setattr(prove_ops_module, "MaintenanceSettings", lambda: None)
    monkeypatch.setattr(prove_ops_module, "shared_pool", object)
    monkeypatch.setattr(prove_ops_module, "close_shared_pool", lambda: None)
    monkeypatch.setattr(prove_ops_module, "LiveDatasetStore", lambda connections: store)
    _bucket(monkeypatch, snapshot.parent)
    status = main(
        ["admin", "prove-ops", "--bucket", "inputs", *_pinned("snapshot", snapshot), "--map"]
    )
    # The report is the first line; the run's log lines follow it.
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert "datasets_way_back_ended" in {line.get("event") for line in lines}
    (report,) = [line for line in lines if "proof_checks" in line]
    return status, report


def _snapshot(tmp_path: Path, references: list[dict[str, Any]]) -> Path:
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_text(json.dumps({"release": _RELEASE, "references": references}))
    return snapshot


@_live
def test_rolling_recipe_proves_against_a_later_head(
    store,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    capsys: pytest.CaptureFixture[str],
):
    proved = _proved(store, tmp_path, monkeypatch, request)
    body = json.loads(json.dumps(proved.body))
    governed = _governed(body)
    assert governed
    # The runner filled the literals from the head's latest period, 2016.
    assert [holder[key] for holder, key, _ in governed] == [
        str(2016 + offset) for _, _, offset in governed
    ]
    # The recipe was recorded when 2015 was the latest period.
    for holder, key, offset in governed:
        holder[key] = str(2015 + offset)
    _restore(proved, body)
    snapshot = _snapshot(
        tmp_path, [{"key": "recipe", "spec_id": proved.ops_id, "definition": None}]
    )

    status, report = _prove_ops_command(monkeypatch, capsys, store, proved.prover, snapshot)

    assert status == 0
    assert report["references"] == {
        "recipe": {"status": "publishable", "support": "rows_equal", "candidate": proved.derived_id}
    }
    assert report["redirects"] == {proved.ops_id: "loaded"}
    assert _mappings() == [(proved.ops_id, proved.derived_id, "ops", "rows_equal")]


@_live
@pytest.mark.parametrize(
    ("options", "redirect", "mappings"),
    [
        ({"columns": ["value"]}, "held", 0),
        ({"groupby": {"by": ["time_period"], "op": "sum"}}, "loaded", 1),
    ],
    ids=["option", "rendering"],
)
def test_an_ops_id_the_rehearsal_holds_gets_no_redirect(
    store,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    capsys: pytest.CaptureFixture[str],
    options: dict[str, Any],
    redirect: str,
    mappings: int,
):
    proved = _proved(store, tmp_path, monkeypatch, request)
    # The bare id is proven; a reference made with an option the run proves nothing for holds
    # the id in the rehearsal, and one made with a rendering is skipped there.
    snapshot = _snapshot(
        tmp_path,
        [
            {"key": "bare", "spec_id": proved.ops_id, "definition": None},
            {"key": "optioned", "spec_id": proved.ops_id, "definition": None, "options": options},
        ],
    )

    status, report = _prove_ops_command(monkeypatch, capsys, store, proved.prover, snapshot)

    assert status == 0
    assert report["references"]["bare"]["status"] == "publishable"
    assert report["redirects"] == {proved.ops_id: redirect}
    assert len(_mappings()) == mappings


@_live
def test_a_recipe_that_leaves_a_rolling_literal_out_is_proven_beside_the_batch(
    store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
):
    proved = _proved(store, tmp_path, monkeypatch, request)
    base = _sql("SELECT dataset_id FROM datasets.v2_version WHERE id = %s", proved.head)[0][0]
    _, other_id, _ = _record(
        store,
        proved.prover.source,
        {
            "identity_version": 2,
            "inputs": {"in0": base},
            "steps": [{"as": "step0", "op": "rank", "input": "in0", "by": "value", "limit": 3}],
        },
        head=proved.head,
        rules=proved.prover.rules,
    )
    # The stored form a `latest` run fills: the governed literals left out.
    body = json.loads(json.dumps(proved.body))
    governed = _governed(body)
    assert governed
    for holder, key, _ in governed:
        del holder[key]
    _restore(proved, body)

    outcomes = proved.prover.prove([proved.ops_id, other_id])

    assert [outcome.unproven for outcome in outcomes] == [None, None]
    assert write_redirects(store, outcomes) == {
        proved.ops_id: Redirect.LOADED,
        other_id: Redirect.LOADED,
    }


@_live
def test_a_recipe_committed_after_the_locked_read_keeps_its_ops_id_unmapped(
    store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
):
    proved = _proved(store, tmp_path, monkeypatch, request)
    outcomes = proved.prover.prove([proved.ops_id])
    read = ops_proofs.recipes_of

    def then_recorded(tx: Any, subject_ids: Any, *, lock: bool = False) -> Any:
        recipes = read(tx, subject_ids, lock=lock)
        if lock:
            # A lock `FOR SHARE` on the rows read does not stop a new row committing.
            _store_recipe(proved, content_version="ocv_" + "6" * 32, body=proved.body)
        return recipes

    monkeypatch.setattr(ops_proofs, "recipes_of", then_recorded)

    assert write_redirects(store, outcomes) == {proved.ops_id: Redirect.UNPROVEN}
    assert _mappings() == []


@_live
def test_a_head_frame_is_read_once_a_run(
    store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
):
    proved = _proved(store, tmp_path, monkeypatch, request)
    _store_recipe(proved, content_version="ocv_" + "8" * 32, body=proved.body)
    reads: list[str] = []
    frame = OpsProver._frame

    def counted(self: OpsProver, version: Any, lines: Any, dataset_id: str) -> Any:
        reads.append(version.version_id)
        return frame(self, version, lines, dataset_id)

    monkeypatch.setattr(OpsProver, "_frame", counted)

    assert proved.prover.prove([proved.ops_id])[0].dataset_id == proved.derived_id
    assert reads == [proved.head]


@_live
def test_a_recipe_summing_recipients_is_proven_over_the_kinds_a_build_reads(
    store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
):
    rig = _rig(store, tmp_path)
    _enable_v2_identity(monkeypatch, request)
    rules = identity_runtime.enabled_rules()
    _, base = _recipients(rig, {"country/GHA": 1000, "country/KEN": 3000})
    built = rig.client.post(f"/v2/datasets/{base}/versions", content="{}", headers=_JSON)
    assert built.status_code in (200, 201), built.text
    [(head, release)] = _sql(
        "SELECT v.id, v.release FROM datasets.v2_dataset d "
        "JOIN datasets.v2_version v ON v.id = d.latest_version WHERE d.dataset_id = %s",
        base,
    )
    step = {"as": "step0", "op": "aggregate", "input": "in0", "by": ["period"], "operation": "sum"}
    derive = {"identity_version": 2, "inputs": {"in0": base}, "steps": [step]}
    derived_id, _ = prepare_definition(derive, rules=rules)
    source = _source(rig, store)
    version_one = _source(rig, store, reader=_VersionOne).reading(derive)
    _, ops_id, _ = _record(store, version_one, derive, head=head, rules=rules)

    [outcome] = OpsProver(
        store=store,
        source=source,
        release=release,
        serving=ServingRelease.of(current_release()),
        rules=rules,
    ).prove([ops_id])

    assert (outcome.unproven, outcome.dataset_id) == (None, derived_id)
    with store.transaction() as tx:
        _, stored = read_stored_definitions(tx, [base])
    read = ops_proof_module.parents(store, [ops_id], rules=rules)
    assert read == {base: json.loads(stored[base].identity_bytes)}


@_live
def test_load_id_map_writes_no_ops_mapping_from_a_stored_row(
    store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
):
    proved = _proved(store, tmp_path, monkeypatch, request)
    reference = Reference(key="recipe", spec_id=proved.ops_id, definition=None)
    # A run without `--map` stores the proof row and writes no redirect.
    outcomes = prove_ops(proved.prover, [reference])
    assert outcomes["recipe"]["status"] == "publishable"
    assert _sql("SELECT count(*) FROM datasets.ops_proof") == [(1,)]
    # A rehearsal without the run's outcomes sets every `ops_` id aside.
    set_aside = {"recipe": {"status": "held", "reason": "placement_error"}}
    first_pass = _read_rehearsal(*_ops_rehearsal(tmp_path, set_aside))
    first = upkeep.load_id_map(store, first_pass)
    assert (first.held_loaded, first.unproven, first.conflicting) == (1, 0, 0)
    rehearsal = _read_rehearsal(*_ops_rehearsal(tmp_path, outcomes))

    refused = upkeep.load_id_map(store, rehearsal)

    assert (refused.loaded, refused.unproven, refused.already_present) == (0, 1, 0)
    assert _mappings() == []

    assert write_redirects(store, _rerun(proved).prove([proved.ops_id])) == {
        proved.ops_id: Redirect.LOADED
    }
    counted = upkeep.load_id_map(store, rehearsal)

    assert (counted.loaded, counted.unproven, counted.already_present) == (0, 0, 1)
    assert _mappings() == [(proved.ops_id, proved.derived_id, "ops", "rows_equal")]
    # The first rehearsal still sets the mapped id aside, so loading it again conflicts.
    assert upkeep.load_id_map(store, first_pass).conflicting == 1


@_live
def test_a_frozen_recipe_of_a_proven_normal_form_keeps_its_ops_id_unmapped(
    store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
):
    proved = _proved(store, tmp_path, monkeypatch, request)
    assert proved.prover.prove([proved.ops_id])[0].dataset_id == proved.derived_id
    # A second frame of the id, its recipe accepted as never replaying, shares the proven
    # normal form.
    _store_recipe(
        proved,
        content_version="ocv_" + "9" * 32,
        body={**proved.body, FROZEN_MARK: "never replays"},
    )

    outcomes = _rerun(proved).prove([proved.ops_id])

    assert [outcome.unproven.reason for outcome in outcomes if outcome.unproven] == [
        "not_replayable"
    ]
    assert write_redirects(store, outcomes) == {}
    assert _mappings() == []


@_live
@pytest.mark.parametrize("first", ["mapping", "held"])
def test_a_proven_mapping_and_a_concurrent_held_write_leave_the_ops_id_mapped_only(
    store,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    first: str,
):
    """A proven `ops` mapping (`ops_proofs.insert_proven_mapping`) and a held record
    (`v2.put_held_id`) of one `ops_` id, written by two transactions open at once: whichever
    writes first, the second waits on the id's lock and the id ends mapped and not held."""
    proved = _proved(store, tmp_path, monkeypatch, request)
    assert proved.prover.prove([proved.ops_id])[0].dataset_id == proved.derived_id
    held = v2.HeldId("no_family", "0" * 64)

    def write_mapping(tx) -> None:
        locked = ops_proofs.recipes_of(tx, [proved.ops_id], lock=True)
        proven = [recipe.content_version for recipe in locked]
        assert ops_proofs.insert_proven_mapping(
            tx, old_id=proved.ops_id, new_id=proved.derived_id, proven=proven
        )

    def write_held(tx) -> None:
        v2.put_held_id(tx, proved.ops_id, held)

    writes = [write_mapping, write_held] if first == "mapping" else [write_held, write_mapping]
    failures: list[BaseException] = []

    def second() -> None:
        try:
            with store.transaction() as tx:
                writes[1](tx)
        except BaseException as exc:
            failures.append(exc)

    with store.transaction() as tx:
        writes[0](tx)
        sibling = threading.Thread(target=second)
        sibling.start()
        # The sibling reaches its write while this transaction is still open.
        sibling.join(timeout=0.5)
    sibling.join(timeout=10)

    assert not sibling.is_alive()
    assert failures == []
    assert _mappings() == [(proved.ops_id, proved.derived_id, "ops", "rows_equal")]
    assert _sql("SELECT old_id FROM datasets.held_id") == []


@_live
def test_a_proof_whose_dataset_row_is_gone_is_proven_again_and_mapped(
    store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
):
    proved = _proved(store, tmp_path, monkeypatch, request)
    assert proved.prover.prove([proved.ops_id])[0].dataset_id == proved.derived_id
    # The daily delete removes the unused definition's dataset row; its proof row stays.
    _sql("DELETE FROM datasets.v2_dataset WHERE dataset_id = %s", proved.derived_id)

    outcomes = _rerun(proved).prove([proved.ops_id])

    assert write_redirects(store, outcomes) == {proved.ops_id: Redirect.LOADED}
    assert proved.rig.client.get(f"/v2/datasets/{proved.ops_id}").status_code == 308


@_live
def test_a_proof_naming_a_gone_dataset_other_than_the_one_proven_now_stays_unproven(
    store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
):
    proved = _proved(store, tmp_path, monkeypatch, request)
    reference = Reference(key="recipe", spec_id=proved.ops_id, definition=None)
    assert prove_ops(proved.prover, [reference])["recipe"]["status"] == "publishable"
    # The stored proof names another dataset, as one proven under other identity rules would,
    # and the daily delete removed both dataset rows.
    [base] = [
        dataset
        for (dataset,) in _sql(
            "SELECT d.dataset_id FROM datasets.v2_dataset d WHERE d.latest_version IS NOT NULL"
        )
    ]
    other_id, other = prepare_definition(
        {
            "identity_version": 2,
            "inputs": {"in0": base},
            "steps": [{"as": "step0", "op": "rank", "input": "in0", "by": "value", "limit": 3}],
        },
        rules=proved.prover.rules,
    )
    with store.transaction() as tx:
        store_v2_definition(tx, dataset_id=other_id, canonical=other, schema_version=SCHEMA_VERSION)
    _sql(
        "UPDATE datasets.ops_proof SET dataset_id = %s WHERE normal_form_hash = %s",
        other_id,
        proved.normal_form_hash,
    )
    _sql(
        "DELETE FROM datasets.v2_dataset WHERE dataset_id = ANY(%s)",
        [other_id, proved.derived_id],
    )
    rerun = OpsProver(
        store=store,
        source=proved.prover.source,
        release=proved.prover.release,
        serving=proved.prover.serving,
        rules=proved.prover.rules,
    )

    assert prove_ops(rerun, [reference]) == {
        "recipe": {"status": "held", "reason": "proof_target_moved"}
    }
    assert (
        _sql(
            "SELECT dataset_id FROM datasets.v2_dataset WHERE dataset_id = ANY(%s)",
            [other_id, proved.derived_id],
        )
        == []
    )


@_live
def test_a_recipe_is_proven_over_a_head_that_a_later_release_left_unchanged(
    store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
):
    """A later release that gives the base's source another revision leaves the recipe unproven
    until a build finds the same rows, which keeps the version and the release it names."""
    monkeypatch.setattr(
        dependencies,
        "run_imported_data",
        lambda *, stat_vars, provenances: current_release().imported_data,
    )
    proved = _proved(store, tmp_path, monkeypatch, request)
    [(base, built_under)] = _sql(
        "SELECT dataset_id, release FROM datasets.v2_version WHERE id = %s", proved.head
    )
    first = current_release()
    assert first.activation is not None
    later = release_with(
        read_timestamp=(release_read_time(first) + timedelta(days=1)).isoformat(),
        import_execution_id="exec-2",
        activation=first.activation + 1,
    )
    with bound_release(later):
        prover = dataclasses.replace(
            _rerun(proved), release=later.release_id, serving=ServingRelease.of(later)
        )
        [moved] = prover.prove([proved.ops_id])
        built = proved.rig.client.post(f"/v2/datasets/{base}/versions", content="{}", headers=_JSON)
        [found] = prover.prove([proved.ops_id])
        # A head past its refresh window holds too.
        _sql(
            "UPDATE datasets.v2_dataset SET head_read_at = t.at, head_sources_read_at = t.at, "
            "head_activation_read_at = t.at FROM (SELECT now() - interval '30 days' AS at) AS t WHERE dataset_id = %s",
            base,
        )
        [aged] = prover.prove([proved.ops_id])
        _sql("UPDATE datasets.v2_dataset SET stale_at = now() WHERE dataset_id = %s", base)
        [marked] = prover.prove([proved.ops_id])

    assert moved.unproven is not None
    assert moved.unproven.reason is ProofReason.INPUT_UNBUILT
    assert (built.status_code, built.json()["id"]) == (201, proved.head)
    assert built_under != later.release_id
    assert (found.unproven, found.dataset_id) == (None, proved.derived_id)
    assert aged == found
    assert marked.unproven == moved.unproven


@_live
def test_a_recipe_over_the_analysis_ceiling_is_unproven_and_the_batch_goes_on(
    store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
):
    proved = _proved(store, tmp_path, monkeypatch, request)
    base = _sql("SELECT dataset_id FROM datasets.v2_version WHERE id = %s", proved.head)[0][0]
    # A rank of a rank has one node more than the one rank, which a ceiling of three admits.
    twice = {
        "identity_version": 2,
        "inputs": {"in0": base},
        "steps": [
            {"as": "step0", "op": "rank", "input": "in0", "by": "value", "limit": 3},
            {"as": "step1", "op": "rank", "input": "step0", "by": "value"},
        ],
    }
    _, wide_id, _ = _record(
        store, proved.prover.source, twice, head=proved.head, rules=proved.prover.rules
    )
    bounds = AnalysisBounds(max_nodes=3)
    prover = OpsProver(
        store=store,
        source=proved.prover.source,
        release=proved.prover.release,
        serving=proved.prover.serving,
        rules=proved.prover.rules,
        compute=lambda request, source: (
            (compute_plan if isinstance(request, CalculationPlan) else compute_analysis)(
                request, source=source, bounds=bounds
            ).output_digest
        ),
    )

    outcomes = prove_ops(
        prover,
        [
            Reference(key="wide", spec_id=wide_id, definition=None),
            Reference(key="recipe", spec_id=proved.ops_id, definition=None),
        ],
    )

    assert outcomes == {
        "wide": {"status": "held", "reason": "over_ceiling"},
        "recipe": {
            "status": "publishable",
            "support": "rows_equal",
            "candidate": proved.derived_id,
        },
    }


@_live
def test_a_population_bound_to_a_selection_is_held_and_maps_nothing(
    store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
):
    proved = _proved(store, tmp_path, monkeypatch, request)
    reference = Reference(key="recipe", spec_id=proved.ops_id, definition=None)
    assert prove_ops(proved.prover, [reference])["recipe"]["status"] == "publishable"
    # The stored recipe's rank counts its latest period over Kenya alone, as a card's selection
    # binds it, which no definition states.
    body = json.loads(json.dumps(proved.body))
    overlay = body["tree"]["op_spec"]["parameters"]["rolling"]
    [population] = overlay["population"]
    overlay["population"] = [{**population, "bindings": {"observationAbout": ["country/KEN"]}}]
    _sql(
        "UPDATE datasets.frame_recipe SET recipe = %s::jsonb, normal_form_hash = %s "
        "WHERE subject_id = %s",
        json.dumps(body),
        normal_form_hash(normal_form(body["tree"], body["roots"])),
        proved.ops_id,
    )
    rerun = OpsProver(
        store=store,
        source=proved.prover.source,
        release=proved.prover.release,
        serving=proved.prover.serving,
        rules=proved.prover.rules,
    )

    outcomes = prove_ops(rerun, [reference])

    assert outcomes == {"recipe": {"status": "held", "reason": "population"}}
    loaded = upkeep.load_id_map(store, _read_rehearsal(*_ops_rehearsal(tmp_path, outcomes)))
    assert (loaded.loaded, loaded.skipped_held) == (0, 1)
    assert _mappings() == []
    assert proved.rig.client.get(f"/v2/datasets/{proved.ops_id}").status_code != 308


@_live
def test_a_recipe_recorded_after_the_proof_keeps_its_ops_id_unmapped(
    store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
):
    proved = _proved(store, tmp_path, monkeypatch, request)
    outcomes = proved.prover.prove([proved.ops_id])
    assert outcomes[0].dataset_id == proved.derived_id
    # Another frame of the id is recorded after the proof, under the proven normal form.
    _store_recipe(proved, content_version="ocv_" + "8" * 32, body=proved.body)

    assert write_redirects(store, outcomes) == {proved.ops_id: Redirect.RECIPES_CHANGED}
    assert _mappings() == []
    assert proved.rig.client.get(f"/v2/datasets/{proved.ops_id}").status_code != 308


@_live
def test_a_stored_proof_is_not_evidence_for_a_later_run(
    store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
):
    proved = _proved(store, tmp_path, monkeypatch, request)
    reference = Reference(key="recipe", spec_id=proved.ops_id, definition=None)
    assert prove_ops(proved.prover, [reference])["recipe"]["status"] == "publishable"
    compared = _counted_rows_checks(monkeypatch)

    # The heads, the release and the recipes are as the stored proof row records them.
    assert prove_ops(_rerun(proved), [reference])["recipe"]["status"] == "publishable"
    assert compared == [proved.ops_id]


@_live
def test_head_moved_within_a_release_runs_the_rows_check_again(
    store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
):
    proved = _proved(store, tmp_path, monkeypatch, request)
    compared = _counted_rows_checks(monkeypatch)
    prover = proved.prover
    assert prover.prove([proved.ops_id])[0].dataset_id == proved.derived_id
    assert prover.prove([proved.ops_id])[0].dataset_id == proved.derived_id
    assert compared == [proved.ops_id]
    # A rebuild on the same graph release moves the base's head to a new version of it.
    moved = "cv_" + "7" * 32
    _sql(
        "INSERT INTO datasets.v2_version (id, dataset_id, built_at, read_at, release, "
        "release_read_at, facts, files, window_end, resolved_periods, inputs, manifest) "
        "SELECT %s, dataset_id, built_at + interval '1 second', read_at, release, "
        "release_read_at, facts, files, window_end, resolved_periods, inputs, manifest "
        "FROM datasets.v2_version WHERE id = %s",
        moved,
        proved.head,
    )
    _sql(
        "UPDATE datasets.v2_dataset SET latest_version = %s "
        "WHERE dataset_id = (SELECT dataset_id FROM datasets.v2_version WHERE id = %s)",
        moved,
        moved,
    )

    assert prover.prove([proved.ops_id])[0].dataset_id == proved.derived_id

    assert compared == [proved.ops_id, proved.ops_id]
    assert sorted(
        proof.input_versions["in0"]
        for proof in prover.proven.values()
        if isinstance(proof, OpsProof)
    ) == sorted([proved.head, moved])


@_live
def test_a_recipe_whose_stored_normal_form_its_body_does_not_give_maps_nothing(
    store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
):
    proved = _proved(store, tmp_path, monkeypatch, request)
    reference = Reference(key="recipe", spec_id=proved.ops_id, definition=None)
    assert prove_ops(proved.prover, [reference])["recipe"]["status"] == "publishable"
    # The body changes in its normal form, and the row keeps the hash whose proof is stored.
    body = json.loads(json.dumps(proved.body))
    overlay = body["tree"]["op_spec"]["parameters"]["rolling"]
    [population] = overlay["population"]
    overlay["population"] = [{**population, "bindings": {"observationAbout": ["country/KEN"]}}]
    _restore(proved, body)
    outcomes = _rerun(proved).prove([proved.ops_id])

    assert [str(outcome.unproven.reason) for outcome in outcomes if outcome.unproven] == [
        "normal_form_mismatch"
    ]
    assert write_redirects(store, outcomes) == {}
    assert _mappings() == []


@_live
def test_a_redirect_an_earlier_run_wrote_for_an_id_now_held_fails_the_run(
    store,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    capsys: pytest.CaptureFixture[str],
):
    proved = _proved(store, tmp_path, monkeypatch, request)
    bare = {"key": "bare", "spec_id": proved.ops_id, "definition": None}
    status, report = _prove_ops_command(
        monkeypatch, capsys, store, proved.prover, _snapshot(tmp_path, [bare])
    )
    assert (status, report["redirects"]) == (0, {proved.ops_id: "loaded"})
    mapped = _mappings()
    # The next snapshot also references the id with an option the run proves nothing for.
    optioned = {**bare, "key": "optioned", "options": {"columns": ["value"]}}
    snapshot = _snapshot(tmp_path, [bare, optioned])

    status, report = _prove_ops_command(monkeypatch, capsys, store, _rerun(proved), snapshot)

    assert status == 1
    assert report["redirects"] == {proved.ops_id: "held_mapped"}
    assert report["held_mapped"] == {proved.ops_id: proved.derived_id}
    assert _mappings() == mapped == [(proved.ops_id, proved.derived_id, "ops", "rows_equal")]
