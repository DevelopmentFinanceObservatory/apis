"""`datasets-maintenance admin load-id-map` (`dfo_apis.maintenance.upkeep`): reading a rehearsal,
and loading its bare-id mappings into `datasets.id_map` with each target stored first, over a
migrated Postgres clone."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from dfo_apis.datasets.analysis.builds.build import StoredVersions, input_lines
from dfo_apis.datasets.analysis.builds.ops_proof import OpsProver
from dfo_apis.datasets.analysis.builds.tree import InputVersion, derived_request
from dfo_apis.datasets.analysis.runner.answers import evaluation_recipe
from dfo_apis.datasets.analysis.runner.computing import compute_analysis
from dfo_apis.datasets.identities.import_v1 import Reference, import_digest
from dfo_apis.maintenance import upkeep
from dfo_apis.maintenance.cli import main
from dfo_apis.maintenance.prove_ops import prove_ops
from dfo_apis.search.models.terms.vocab import SCHEMA_VERSION
from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.specs import runtime as identity_runtime
from dfo_apis.stores.specs.registry import V2Stored, store_v2_definition
from dfo_apis.stores.specs.v2 import prepare_definition
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    live_database,  # noqa: F401 (fixture)
)
from tests.apis.v2.test_versions_live import (
    _CONTRACT,
    _JSON,
    _V2_DEFINITION,
    _enable_v2_identity,
    _imported,
    _rig,
    _sql,
    _store_definition,
)

_SOURCE = "spec_" + "a" * 32
_HELD = "spec_" + "b" * 32
_AMBIGUOUS = "spec_" + "c" * 32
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
    ]
    outcomes = {
        "mapped": {"status": "publishable", "support": "bytes_equal", "candidate": target},
        "rendered": {"status": "held", "reason": "placement_error"},
        "held": {"status": "held", "reason": "no_family"},
        "held-sibling": {"status": "publishable", "support": "single", "candidate": _NEW},
        "first": {"status": "publishable", "support": "single", "candidate": _NEW},
        "second": {"status": "publishable", "support": "single", "candidate": _OTHER_NEW},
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
        json.dumps({"release": _RELEASE, "snapshot_sha256": digest, "references": outcomes})
    )
    return report, snapshot


def test_a_rehearsal_reduces_to_its_publishable_bare_ids(tmp_path: Path):
    rehearsal = upkeep.read_rehearsal(*_rehearsal(tmp_path))

    mapped = rehearsal.reduction.mapped
    assert {old: (m.new_id, m.support) for old, m in mapped.items()} == {
        _SOURCE: (_NEW, "bytes_equal")
    }
    assert (rehearsal.reduction.held, rehearsal.reduction.ambiguous) == (
        {_HELD: "no_family"},
        {_AMBIGUOUS},
    )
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
        upkeep.read_rehearsal(report, snapshot)


def test_the_command_refuses_an_unreadable_rehearsal_before_opening_the_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    report, snapshot = _rehearsal(tmp_path)
    report.write_text("[]")
    monkeypatch.setattr(upkeep, "shared_pool", lambda: pytest.fail("opened the database"))

    assert main(["admin", "load-id-map", str(report), str(snapshot)]) == 1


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
    rehearsal = upkeep.read_rehearsal(*_rehearsal(tmp_path, source=source_id, target=dataset_id))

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
    rehearsal = upkeep.read_rehearsal(*_rehearsal(tmp_path, source=source_id, target=_NEW))

    outcome = upkeep.load_id_map(store, rehearsal)

    assert (outcome.conflicting, outcome.loaded, outcome.targets_registered) == (1, 0, 0)
    assert _mappings() == []
    assert _registered(_NEW) == []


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
    rehearsal = upkeep.read_rehearsal(*_rehearsal(tmp_path, source=source_id, target=dataset_id))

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
    rehearsal = upkeep.read_rehearsal(*_rehearsal(tmp_path, source=source_id, target=dataset_id))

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
    _enable_v2_identity(monkeypatch, request)
    source_id, dataset_id, _ = _imported(rig)
    rehearsal = upkeep.read_rehearsal(*_rehearsal(tmp_path, source=source_id, target=dataset_id))
    digest_b = import_digest(rehearsal.taxonomy, rehearsal.aliases)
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
    rehearsal = upkeep.read_rehearsal(*_rehearsal(tmp_path))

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
    rehearsal = upkeep.read_rehearsal(*_rehearsal(tmp_path, source=_OPS, target=dataset_id))

    outcome = upkeep.load_id_map(store, rehearsal)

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
                "references": outcomes,
            }
        )
    )
    return report, snapshot


_OPS_OF: dict[str, str] = {}


@_live
def test_a_recipe_the_runner_wrote_is_proven_loaded_and_its_ops_id_answers_308(
    store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
):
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
    derived_id, canonical = prepare_definition(derive, rules=rules)
    derived = json.loads(canonical)
    source = StoredVersions(
        store=store, reads=rig.runtime.build_services.reads, groupby_index=rig.deps.code_index
    )
    with store.transaction() as tx:
        lines = input_lines(tx, derived)
    computed = compute_analysis(
        derived_request(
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
    _OPS_OF["recipe"] = ops_id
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

    prover = OpsProver(store=store, source=source, release=release, rules=rules)
    reference = Reference(key="recipe", spec_id=ops_id, definition=None)
    outcomes = prove_ops(prover, [reference])

    assert outcomes == {
        "recipe": {"status": "publishable", "support": "rows_equal", "candidate": derived_id}
    }
    [(proved, input_versions)] = _sql(
        "SELECT dataset_id, input_versions FROM datasets.ops_proof WHERE normal_form_hash = %s",
        recipe.normal_form_hash,
    )
    assert (proved, input_versions) == (derived_id, {"in0": head})

    loaded = upkeep.load_id_map(store, upkeep.read_rehearsal(*_ops_rehearsal(tmp_path, outcomes)))

    assert (loaded.loaded, loaded.unproven) == (1, 0)
    assert _mappings() == [(ops_id, derived_id, "ops", "rows_equal")]
    moved = rig.client.get(f"/v2/datasets/{ops_id}")
    assert moved.status_code == 308, moved.text
    assert moved.headers["location"] == f"/v2/datasets/{derived_id}"
