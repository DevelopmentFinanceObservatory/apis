# ruff: noqa: F811 (tests take the imported fixtures by name)
"""A takedown of a dataset whose version 1 and version 2 ids no stored row binds, against a
migrated Postgres clone. The ids are computed from the version 1 definition
(`identities.dataset_ids`)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

import pytest
from dfo_frame_grammar import mint_content_version
from dfo_spec_kit import identity

from dfo_apis.datasets.identities.import_v1 import Reference, V2Ids, import_base, v2_ids
from dfo_apis.datasets.serving.builds.publication import Published, Refused
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from dfo_apis.datasets.wire.records.versions import VersionWrite
from dfo_apis.stores.database.v2_versions import withdrawn_dataset_ids
from dfo_apis.stores.database.version_id import base_version_id
from dfo_apis.stores.dataset_records.snapshot import (
    EVERY_FACTS_ROW,
    FrameLineage,
    LiveSnapshotReader,
    SnapshotRevoked,
)
from dfo_apis.stores.specs.runtime import runtime_rules
from tests.apis.datasets.serving.builds._support import build_deps, publish_registered
from tests.apis.datasets.serving.builds.test_build_live import (
    _built,
    _built_facts,
    _claimed,
    _sql,
)
from tests.apis.datasets.serving.builds.test_dataset_block_live import (
    _v1_record,
    lift,  # noqa: F401 (fixture)
)
from tests.apis.datasets.serving.builds.test_takedown_live import (
    _publish,
    buckets,  # noqa: F401 (fixture)
    command,  # noqa: F401 (fixture)
    jobs,  # noqa: F401 (fixture)
    store,  # noqa: F401 (fixture)
)
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    live_database,  # noqa: F401 (fixture)
)

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

# The digest every version `_built` makes has, and those of a cut and of corrected rows.
_ROWS, _CUT_ROWS, _CORRECTED = "0" * 64, "c" * 64, "d" * 64
_V1, _CUT = (mint_content_version(frame_sha256=rows) for rows in (_ROWS, _CUT_ROWS))
_FLOWS = {
    "kind": "statvar_schema",
    "population_type": "FinancialFlow",
    "measured_property": "amount",
    "stat_type": "measuredValue",
    "measurement_qualifier": "Nominal",
}


def _definition(shape: Mapping[str, str], *bound: tuple[str, str | None], **fields) -> dict:
    slots = [
        {
            "property": name,
            "binding": {"state": "value", "ref": ref} if ref else {"state": "unbound"},
        }
        for name, ref in bound
    ]
    return {
        "identity_version": "spec1",
        "shape": dict(shape),
        "slots": slots,
        "entities": {"destination": ["country/ETH"]},
        "requested_window": {"kind": "all"},
        **fields,
    }


# One family holds a variable it reads and another shares its five-tuple. The provider is open, so
# it has an id with party totals kept and one with them left out in each.
_OPEN = _definition(
    _FLOWS | {"measured_property": "attributedAmount"},
    ("dac2aAidType", "DAC2aAidType106"),
    ("financialFlowType", "Disbursement"),
    ("nettingBasis", "Gross"),
    open_roles=["origin"],
)
_SEVEN = _definition(
    _FLOWS,
    ("crsCooperationModality", None),
    ("crsPurpose", None),
    ("crsTypeOfFinance", None),
    ("crsTypeOfFlow", None),
    ("financialFlowType", "Disbursement"),
    ("nettingBasis", "Gross"),
    entities={"destination": ["country/VNM"], "origin": ["country/KOR"]},
)
# It imports to the ids of `_OPEN`, since the import drops a slot that binds nothing.
_OPEN_TWICE = {
    **_OPEN,
    "slots": [*_OPEN["slots"], {"property": "crsSector", "binding": {"state": "unbound"}}],
}
_NO_FAMILY = _definition(_FLOWS | {"population_type": "NoFamilyHasThis"})
_PINNED = _definition({"kind": "stat_var", "id": "Count_Person"})
# A graph role and a public axis cannot share a wire key, so it has no version 2 form.
_NOT_IMPORTED = _definition(_FLOWS, entities={"provider": ["country/KEN"]})


def _ids(definition: Mapping[str, Any]) -> V2Ids:
    return v2_ids(identity.spec_id_from_value(definition), definition, runtime_rules())


def _cv(dataset: str, rows: str = _ROWS) -> str:
    return base_version_id(dataset_id=dataset, rows_sha256=rows)


def _posted(store, definition: Mapping[str, Any]) -> str:
    """Store the version 1 `definition`, as a post to `/api` does."""
    spec_id = identity.spec_id_from_value(definition)
    build_deps(store).registry.register_definition(
        identity_definition=dict(definition), schema_version=1, supplied_spec_id=spec_id
    )
    return spec_id


def _recorded(store, dataset: str, *, cut: bool = False) -> None:
    writer = LiveVersionRecordWriter(store=store)
    writer.record_version(replace(_v1_record(dataset, _V1), frame_sha256=_ROWS))
    if cut:
        writer.record_version(replace(_v1_record(dataset, _CUT, base=_V1), frame_sha256=_CUT_ROWS))


def _api_build(store, dataset: str, rows: str):
    """What a build of `dataset` through `/api` that found `rows` records, or its refusal."""
    record = _v1_record(dataset, mint_content_version(frame_sha256=rows))
    return LiveVersionRecordWriter(store=store).write_version(
        VersionWrite(record=replace(record, frame_sha256=rows), read_at=datetime.now(UTC))
    )


def _v2_dataset(dataset: str, definition: bytes = b"") -> None:
    """Register a version 2 id, with the canonical `definition` where a test reads it."""
    _sql(
        "INSERT INTO datasets.spec_registry (spec_id, identity_version, identity_bytes, "
        "identity_digest) VALUES (%s, '2', %s, '') ON CONFLICT DO NOTHING",
        dataset,
        definition,
    )


def _both_totals(definition: Mapping[str, Any]) -> dict[str, str]:
    """Register the two version 2 datasets of the version 1 `definition`, by party totals."""
    spec_id, rules = identity.spec_id_from_value(definition), runtime_rules()
    reference = Reference(key=spec_id, spec_id=spec_id, definition=dict(definition))
    base = json.loads(import_base(reference, rules.baseline, rules.baseline, dict(rules.aliases)))
    datasets = {}
    for totals in ("kept", "left_out"):
        canonical = identity.canonicalize({**base, "party_totals": totals})
        datasets[totals] = identity.mint_spec_id(canonical)
        _v2_dataset(datasets[totals], canonical)
    assert set(datasets.values()) == _ids(definition).imported
    return datasets


def _v2_build(store, jobs, dataset: str, rows: str):
    _v2_dataset(dataset)
    built = _built(dataset, version_id=_cv(dataset, rows), read_at=datetime.now(UTC))
    return publish_registered(
        store,
        job=_claimed(jobs, dataset),
        built=replace(built, facts={**built.facts, "rows_sha256": rows}),
        serving=None,
    )


def _line(lines: Sequence[Mapping[str, Any]], event: str) -> Mapping[str, Any]:
    return next(line for line in lines if line["event"] == event)


@pytest.mark.parametrize("lifted_by", ["v1", "v2"])
def test_a_takedown_behind_api_closes_every_id_its_definition_imports_to(
    store, jobs, buckets, command, lift, lifted_by
):
    """The block covers the ids of the import. The withdrawn rows, and those of the cut without
    party totals, are refused under them after the lift too, and corrected rows build."""
    dataset, ids = _posted(store, _OPEN), _ids(_OPEN)
    _recorded(store, dataset, cut=True)
    everywhere = {dataset, *ids.possible}

    status, lines = command(buckets, f"{dataset}@{_V1}", dry_run=True)

    planned = lines[-1]
    assert (status, planned["would_block"]) == (0, sorted({dataset, *ids.imported}))
    assert planned["dataset_ids"] == {
        each: "blocked" if each in {dataset, *ids.imported} else "rows refused"
        for each in everywhere
    }
    assert planned["refused_in_v2"] == sorted(
        _cv(each, rows) for each in everywhere for rows in (_ROWS, _CUT_ROWS)
    )
    assert _sql("SELECT 1 FROM datasets.dataset_block") == []

    status, lines = command(buckets, f"{dataset}@{_V1}")

    taken = _line(lines, "datasets_version_taken_down")
    assert (status, taken["blocked_datasets"]) == (0, planned["would_block"])
    for each in sorted(ids.imported):
        assert isinstance(_v2_build(store, jobs, each, _CORRECTED), Refused)

    named = dataset if lifted_by == "v1" else min(ids.imported)
    status, line = lift(named, "--apply")

    assert status == 0
    assert {block["dataset"] for block in line["blocks"]} == {dataset, *ids.imported}
    assert line["still_refused_by"] is None
    for each in sorted(ids.imported):
        for rows in (_ROWS, _CUT_ROWS):
            refused = _v2_build(store, jobs, each, rows)
            assert isinstance(refused, Refused)
            assert refused.problem["code"] == "version_withdrawn"
        assert isinstance(_v2_build(store, jobs, each, _CORRECTED), Published)
    assert _api_build(store, dataset, _CORRECTED).state.revocation is None


@pytest.mark.parametrize("definition", [_OPEN, _SEVEN], ids=["two-families", "seven-ids"])
def test_a_dataset_of_another_family_builds_other_rows_under_the_block(
    store, jobs, buckets, command, definition
):
    dataset, ids = _posted(store, definition), _ids(definition)
    _recorded(store, dataset)
    status, lines = command(buckets, f"{dataset}@{_V1}")
    assert status == 0
    effects = _line(lines, "datasets_version_taken_down")["dataset_ids"]
    assert effects.keys() == {dataset, *ids.possible}

    others = sorted(ids.possible - ids.imported)
    assert others
    assert {effects[each] for each in others} == {"rows refused"}
    assert isinstance(_v2_build(store, jobs, others[0], _ROWS), Refused)
    assert isinstance(_v2_build(store, jobs, others[0], _CORRECTED), Published)


def test_a_standing_version_under_another_familys_id_is_named(store, jobs, buckets, command):
    """It has files of its own, so it stays up until its own takedown, and the run exits 4. The run
    is on an image other than the one that serves, which its line says and the next command
    accepts too."""
    dataset, ids = _posted(store, _OPEN), _ids(_OPEN)
    _recorded(store, dataset)
    other = min(ids.possible - ids.imported)
    _v2_dataset(other)
    version = _cv(other)
    _publish(store, jobs, buckets, other, version)

    serving = "b" * 40
    for dry_run, event in (
        (True, "datasets_takedown_planned"),
        (False, "datasets_version_taken_down"),
    ):
        status, lines = command(
            buckets,
            f"{dataset}@{_V1}",
            dry_run=dry_run,
            serving=serving,
            accept_other_image=True,
        )
        line = _line(lines, event)
        assert (status, line["standing_in_v2"]) == (4, [version])
        assert version not in line["refused_in_v2"]
        assert (line["serving_commit"], line["other_image_accepted"]) == (serving, True)
        assert line["image_commit"] not in (serving, "unknown")
    unfinished = _line(lines, "datasets_takedown_unfinished")
    [step] = [step for step in unfinished["next"] if f"admin takedown {version}" in step]
    for printed in (step, unfinished["command"]):
        assert f" --serving {serving} --accept-other-image" in printed

    assert command(buckets, version)[0] == 0
    assert command(buckets, f"{dataset}@{_V1}")[0] == 0


@pytest.mark.parametrize(
    ("posted", "lifted_by"), [("before", "v1"), ("before", "v2"), ("after", "v2")]
)
def test_a_takedown_in_v2_closes_the_api_dataset_that_imports_to_it(
    store, jobs, buckets, command, lift, posted, lifted_by
):
    """A version 1 dataset is found by its rows and its definition. One first posted after the
    takedown is refused as it builds. Another dataset with equal rows stays up and is named."""
    ids = _ids(_OPEN)
    dataset, v2_dataset = identity.spec_id_from_value(_OPEN), min(ids.imported)
    other = _posted(store, _NO_FAMILY)
    _recorded(store, other)
    if posted == "before":
        _posted(store, _OPEN)
        _recorded(store, dataset)
    _v2_dataset(v2_dataset)
    version = _cv(v2_dataset)
    _publish(store, jobs, buckets, v2_dataset, version)
    closed = [f"{dataset}@{_V1}"] if posted == "before" else []

    status, lines = command(buckets, version, dry_run=True)
    planned = _line(lines, "datasets_takedown_planned")
    assert (status, planned["would_revoke"]) == (0, closed)
    status, lines = command(buckets, version)

    taken = _line(lines, "datasets_version_taken_down")
    assert (status, taken["revoked_pairs"]) == (0, closed)
    blocked = {v2_dataset, *([dataset] if posted == "before" else [])}
    assert planned["would_block"] == taken["blocked_datasets"] == sorted(blocked)
    with store.transaction() as tx:
        assert withdrawn_dataset_ids(tx) == blocked
    named = [
        (line["dataset"], line["other_version"])
        for line in lines
        if line["event"] == "datasets_takedown_other_version"
    ]
    assert named == [(other, _V1)]
    _posted(store, _OPEN)
    for rows in (_ROWS, _CORRECTED):
        with pytest.raises(SnapshotRevoked):
            _api_build(store, dataset, rows)

    assert lift(dataset if lifted_by == "v1" else v2_dataset, "--apply")[0] == 0
    assert _sql("SELECT 1 FROM datasets.dataset_block WHERE lifted_at IS NULL") == []
    # A repeat after the lift sets no new block.
    assert command(buckets, version)[0] == 0
    assert _sql("SELECT 1 FROM datasets.dataset_block WHERE lifted_at IS NULL") == []
    assert _api_build(store, dataset, _ROWS).state.revocation is not None
    assert _api_build(store, dataset, _CORRECTED).state.revocation is None
    assert _api_build(store, other, _CORRECTED).state.revocation is None


@pytest.mark.parametrize("definition", [_NO_FAMILY, _PINNED], ids=["no-family", "pinned"])
def test_a_definition_the_importer_does_not_publish_is_covered(
    store, jobs, buckets, command, definition
):
    dataset, ids = _posted(store, definition), _ids(definition)
    _recorded(store, dataset)

    status, lines = command(buckets, f"{dataset}@{_V1}")

    taken = _line(lines, "datasets_version_taken_down")
    assert (status, taken["uncovered_in_v2"]) == (0, {})
    (v2_dataset,) = ids.imported
    assert isinstance(_v2_build(store, jobs, v2_dataset, _CORRECTED), Refused)


def test_a_definition_that_cannot_be_imported_is_named_on_every_run(store, buckets, command):
    dataset = _posted(store, _NOT_IMPORTED)
    _recorded(store, dataset)

    for dry_run in (True, False, False):
        status, lines = command(buckets, f"{dataset}@{_V1}", dry_run=dry_run)
        line = _line(lines, "datasets_takedown_not_covered")
        assert (status, line["dataset"], line["reason"]) == (4, dataset, "placement_error")
    taken = _line(lines, "datasets_version_taken_down")
    assert taken["uncovered_in_v2"] == {dataset: "placement_error"}
    assert taken["blocked_datasets"] == [dataset]


def test_a_version_with_no_digest_blocks_the_ids_of_the_import(store, jobs, buckets, command):
    """Its rows cannot be refused by id, so the block alone closes the dataset in v2."""
    dataset, ids = _posted(store, _OPEN), _ids(_OPEN)
    LiveVersionRecordWriter(store=store).record_version(_v1_record(dataset, _V1))

    _, lines = command(buckets, f"{dataset}@{_V1}")

    taken = _line(lines, "datasets_version_taken_down")
    assert taken["api_versions_unsearched_named"] == {f"{dataset}@{_V1}": "digest"}
    assert taken["blocked_datasets"] == sorted({dataset, *ids.imported})
    assert isinstance(_v2_build(store, jobs, min(ids.imported), _CORRECTED), Refused)


def test_a_takedown_behind_api_closes_a_second_definition_of_the_dataset(store, buckets, command):
    """Two version 1 definitions import to the same ids and hold the rows. The takedown of one
    revokes the other, closes an analysis whose recipe names it, and keeps Search from both."""
    dataset, second = _posted(store, _OPEN), _posted(store, _OPEN_TWICE)
    assert dataset != second
    assert _ids(_OPEN) == _ids(_OPEN_TWICE)
    for each in (dataset, second):
        _recorded(store, each)
    analysis = ("ops_" + "a" * 32, "ocv_" + "a" * 32)
    LiveVersionRecordWriter(store=store).record_version(
        replace(
            _v1_record(*analysis),
            facts=FrameLineage(input_content_versions=[_V1]),
            recipe_roots=((second, _V1),),
        )
    )
    recipe = {"roots": [{"dataset": {"spec_id": second, "content_version": _V1}}]}
    _sql(
        "INSERT INTO datasets.frame_recipe (subject_id, content_version, normal_form_hash, "
        "replay_key, recipe, recorded_at) VALUES (%s, %s, 'n', 'r', %s::jsonb, now())",
        *analysis,
        json.dumps(recipe),
    )

    reader = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)
    before = reader.read_version_state(*analysis)
    assert before is not None and before.revocation is None

    status, lines = command(buckets, f"{dataset}@{_V1}")

    taken = _line(lines, "datasets_version_taken_down")
    assert (status, taken["revoked_pairs"]) == (
        0,
        sorted(f"{each}@{_V1}" for each in (dataset, second)),
    )
    after = reader.read_version_state(*analysis)
    assert after is not None and after.revocation is not None
    with store.transaction() as tx:
        assert {dataset, second} <= withdrawn_dataset_ids(tx)


def test_a_takedown_in_v2_finds_a_record_with_an_id_of_an_older_rule(store, jobs, buckets, command):
    """The digest of the record is that of the rows, and its id is not the one they mint."""
    dataset, v2_dataset = _posted(store, _OPEN), min(_ids(_OPEN).imported)
    older = "cv_" + "9" * 32
    LiveVersionRecordWriter(store=store).record_version(
        replace(_v1_record(dataset, older), frame_sha256=_ROWS)
    )
    _v2_dataset(v2_dataset)
    _publish(store, jobs, buckets, v2_dataset, _cv(v2_dataset))

    status, lines = command(buckets, _cv(v2_dataset))

    taken = _line(lines, "datasets_version_taken_down")
    assert (status, taken["revoked_pairs"]) == (0, [f"{dataset}@{older}"])


@pytest.mark.parametrize("taken", ["kept", "left_out", "api"])
def test_a_standing_version_with_the_other_party_totals_is_named(
    store, jobs, buckets, command, lift, taken
):
    """It has the same figures by country under another digest. It stays up until its own takedown.
    A version built after the lift, from the corrected source, is not named."""
    datasets = _both_totals(_OPEN)
    other = "kept" if taken == "left_out" else "left_out"
    version = _cv(datasets[other], _CUT_ROWS)
    facts = {**_built_facts(), "rows_sha256": _CUT_ROWS}
    _publish(store, jobs, buckets, datasets[other], version, facts=facts)
    if taken == "api":
        dataset = _posted(store, _OPEN)
        _recorded(store, dataset)
        named = f"{dataset}@{_V1}"
    else:
        dataset, named = datasets[taken], _cv(datasets[taken])
        _publish(store, jobs, buckets, dataset, named)

    for dry_run, event in (
        (True, "datasets_takedown_planned"),
        (False, "datasets_version_taken_down"),
    ):
        status, lines = command(buckets, named, dry_run=dry_run)
        assert (status, _line(lines, event)["standing_in_v2"]) == (4, [version])
    steps = _line(lines, "datasets_takedown_unfinished")["next"]
    assert [step for step in steps if f"admin takedown {version}" in step]
    assert _sql("SELECT 1 FROM datasets.withdrawal WHERE version_id = %s", version) == []

    assert command(buckets, version)[0] == 0
    assert command(buckets, named)[0] == 0
    # The lift of the v1 dataset covers both.
    for each in (dataset,) if taken == "api" else (dataset, datasets[other]):
        assert lift(each, "--apply")[0] == 0
    assert _sql("SELECT 1 FROM datasets.dataset_block WHERE lifted_at IS NULL") == []
    assert isinstance(_v2_build(store, jobs, datasets[other], _CORRECTED), Published)
    status, lines = command(buckets, named)
    line = _line(lines, "datasets_version_taken_down")
    assert (status, line["standing_in_v2"]) == (0, [])


def test_api_refuses_rows_withdrawn_under_the_id_of_another_family(store, jobs, buckets, command):
    """A definition does not say which family a search picks, so the rows are refused under each.
    The dataset is not blocked, and its other rows build."""
    dataset, ids = _posted(store, _OPEN), _ids(_OPEN)
    other = min(ids.possible - ids.imported)
    _v2_dataset(other)
    _publish(store, jobs, buckets, other, _cv(other))
    assert command(buckets, _cv(other))[0] == 0

    assert _api_build(store, dataset, _ROWS).state.revocation is not None
    assert _api_build(store, dataset, _CORRECTED).state.revocation is None
