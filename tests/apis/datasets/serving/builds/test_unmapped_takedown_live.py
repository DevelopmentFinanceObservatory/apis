# ruff: noqa: F811 (tests take the imported fixtures by name)
"""A takedown of a dataset whose version 1 and version 2 ids no stored row binds, against a
migrated Postgres clone. The ids are computed from the version 1 definition
(`identities.dataset_ids`)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest
from dfo_frame_grammar import mint_content_version
from dfo_spec_kit import identity

from dfo_apis.datasets.identities.import_v1 import Held, Reference, V2Ids, import_base, v2_ids
from dfo_apis.datasets.serving.builds.keeping import import_refusal
from dfo_apis.datasets.serving.builds.publication import Published, Refused
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from dfo_apis.datasets.wire.records.versions import VersionWrite
from dfo_apis.maintenance import upkeep
from dfo_apis.search.families.dataset_content import (
    lookup_names,
    version_2_ids,
    withdrawn_names,
)
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.v2_versions import read_withdrawn_datasets
from dfo_apis.stores.database.version_id import base_version_id
from dfo_apis.stores.dataset_records.snapshot import (
    EVERY_FACTS_ROW,
    FrameLineage,
    LiveSnapshotReader,
    SnapshotRevoked,
)
from dfo_apis.stores.specs.issued import admitting
from dfo_apis.stores.specs.runtime import (
    import_search_query,
    registry_bytes,
    registry_projection,
    runtime_rules,
)
from dfo_data_tools.indexes.binding.release import bound_release
from tests.apis.datasets.serving.builds._support import (
    _built,
    _built_facts,
    _claimed,
    build_deps,
    publish_registered,
)
from tests.apis.datasets.serving.builds.test_build_live import _sql
from tests.apis.datasets.serving.builds.test_dataset_block_live import (
    _count_rows,
    _describe,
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
_READ_BY_OPEN = "provenance/OECDDAC2A"
"""The dataset the code index elects for it."""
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
_SEVERAL = _definition(
    _FLOWS,
    ("climatePolicyObjective", None),
    ("dac2bAidType", None),
    ("financialFlowType", None),
    ("nettingBasis", None),
    entities={"destination": ["country/KEN"], "origin": ["country/GBR"]},
)
# It imports to the ids of `_OPEN`, since the import drops a slot that binds nothing.
_OPEN_TWICE = {
    **_OPEN,
    "slots": [*_OPEN["slots"], {"property": "crsSector", "binding": {"state": "unbound"}}],
}
_OPEN_THRICE = {
    **_OPEN_TWICE,
    "slots": [*_OPEN_TWICE["slots"], {"property": "crsPurpose", "binding": {"state": "unbound"}}],
}
_NO_FAMILY = _definition(_FLOWS | {"population_type": "NoFamilyHasThis"})
_WDI, _CENSUS = "dc/base/WorldDevelopmentIndicators", "dc/base/Kenya_Census"
# Several datasets publish it, and the code index elects none of them.
_GROWTH = _definition(
    {"kind": "statvar_schema", "population_type": "EconomicActivity"}
    | {"measured_property": "amount", "stat_type": "growthRate"},
    ("activitySource", "GrossDomesticProduction"),
    ("economicSector", None),
    ("schoolGradeLevel", None),
    entities={"observationAbout": ["country/KEN"]},
)
_PINNED = _definition({"kind": "stat_var", "id": "Count_Person"})
# A graph role and a public axis cannot share a wire key, so it has no version 2 form.
_NOT_IMPORTED = _definition(_FLOWS, entities={"provider": ["country/KEN"]})


def _withdrawn_ids(tx: Transaction) -> frozenset[str]:
    return frozenset().union(*(each.ids for each in read_withdrawn_datasets(tx)))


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


def _recorded(store, dataset: str, *, cut: bool = False, rows: int = 1) -> None:
    writer = LiveVersionRecordWriter(store=store)
    writer.record_version(replace(_v1_record(dataset, _V1), frame_sha256=_ROWS))
    if cut:
        writer.record_version(replace(_v1_record(dataset, _CUT, base=_V1), frame_sha256=_CUT_ROWS))
    _count_rows(rows)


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


def _read_from(source: str) -> dict[str, Any]:
    """What a version records when its rows are those of `source`."""
    return {"trace": {"facets": [{"axis": "provenance", "ref": source}]}}


def _v2_build(store, jobs, dataset: str, rows: str, *, source: str | None = None):
    _v2_dataset(dataset)
    built = _built(
        dataset,
        version_id=_cv(dataset, rows),
        read_at=datetime.now(UTC),
        manifest=None if source is None else _read_from(source),
    )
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
        assert (status, line["standing_versions"]) == (4, {version: "same_rows"})
        assert version not in line["refused_in_v2"]
        assert (line["serving_commit"], line["other_image_accepted"]) == (serving, True)
        assert line["image_commit"] not in (serving, "unknown")
    unfinished = _line(lines, "datasets_takedown_unfinished")
    [step] = [step for step in unfinished["next"] if f"admin takedown {version}" in step]
    for printed in (step, unfinished["command"]):
        assert f" --serving={serving} --accept-other-image" in printed

    # Each row names its source, so equal rows are the same figures.
    assert command(buckets, f"{dataset}@{_V1}", accept_standing=[version])[0] == 4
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
    assert (status, planned["would_revoke"]) == (4, closed)
    assert planned["standing_versions"] == {f"{other}@{_V1}": "same_rows"}
    status, lines = command(buckets, version)

    taken = _line(lines, "datasets_version_taken_down")
    assert (status, taken["revoked_pairs"]) == (4, closed)
    blocked = {v2_dataset, *([dataset] if posted == "before" else [])}
    assert planned["would_block"] == taken["blocked_datasets"] == sorted(blocked)
    with store.transaction() as tx:
        assert _withdrawn_ids(tx) == blocked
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
    assert command(buckets, version)[0] == 4
    assert _sql("SELECT 1 FROM datasets.dataset_block WHERE lifted_at IS NULL") == []
    assert _api_build(store, dataset, _ROWS).state.revocation is not None
    assert _api_build(store, dataset, _CORRECTED).state.revocation is None
    assert _api_build(store, other, _CORRECTED).state.revocation is None


def test_a_block_in_v2_refuses_the_api_build_of_a_definition_the_importer_cannot_place(
    store, jobs, buckets, command
):
    """The slots of the definition are of two families, so its import is refused. `/v2` reads it
    afresh in the family of the dataset the code index elects, and a takedown there holds on
    `/api` too."""
    with pytest.raises(Held):
        _ids(_SEVERAL)
    (v2_dataset,) = version_2_ids(_SEVERAL)
    dataset = _posted(store, _SEVERAL)
    _v2_dataset(v2_dataset)
    _publish(store, jobs, buckets, v2_dataset, _cv(v2_dataset))

    command(buckets, _cv(v2_dataset))

    for rows in (_ROWS, _CORRECTED):
        with pytest.raises(SnapshotRevoked):
            _api_build(store, dataset, rows)


def _in_two_units(definition: Mapping[str, Any]) -> dict[str, str]:
    """Register the version 2 dataset of `definition` in the unit of its source and in constant
    euros."""
    unit = {"currency": "EUR", "prices": "constant", "base_year": 2022}
    datasets = {}
    for name, facets in (
        ("native", {}),
        ("constant", {"unit": {"state": "value", "request": unit}}),
    ):
        canonical = registry_bytes({**import_search_query(dict(definition)), "facets": facets})
        datasets[name] = identity.mint_spec_id(canonical)
        _v2_dataset(datasets[name], canonical)
    return datasets


@pytest.mark.parametrize("two_ids", [_both_totals, _in_two_units], ids=["totals", "units"])
def test_a_lift_names_every_id_that_still_withholds_the_figures(
    store, jobs, buckets, command, lift, two_ids
):
    """`/v2` can give one content two ids, and no row binds them. Search shows its figures once
    both have a version that is not withdrawn. The command names the other id until then, after a
    build of the first too, when it finds no block of its own left to lift."""
    first, second = two_ids(_OPEN).values()
    for dataset in (first, second):
        _sql(
            "INSERT INTO datasets.spec_definition (spec_id, schema_version, definition) "
            "VALUES (%s, 2, '{}')",
            dataset,
        )
        _publish(store, jobs, buckets, dataset, _cv(dataset))
    # The block of either refuses a build of the other, so both are up before the first goes.
    for dataset in (first, second):
        command(buckets, _cv(dataset))
    shown_as = lookup_names(BaseIdentity.model_validate(_OPEN))

    def shown() -> bool:
        """Whether Search shows the figures (`search.engine.withheld_figures`)."""
        with store.transaction() as tx:
            return shown_as.isdisjoint(withdrawn_names(read_withdrawn_datasets(tx)))

    def withheld_by(*flags: str) -> tuple[int, object]:
        status, line = lift(first, *flags)
        assert line["figures_not_told"] == []
        return status, line["figures_withheld_by"]

    assert withheld_by() == (0, {first: "build", second: "lift"})
    assert withheld_by("--apply") == (0, {first: "build", second: "lift"})
    lift(second, "--apply")
    assert withheld_by("--apply") == (1, {first: "build", second: "build"})
    _publish(store, jobs, buckets, first, _cv(first, _CORRECTED))
    assert not shown()
    assert withheld_by("--apply") == (1, {second: "build"})
    _publish(store, jobs, buckets, second, _cv(second, _CORRECTED))
    assert shown()
    assert withheld_by("--apply") == (1, {})


def _under_every_id(definition: Mapping[str, Any]) -> dict[str, BaseIdentity]:
    """The version 1 `definition`, and those `/v2` stores of its content: with party totals kept and
    left out, and with the source it reads named."""
    identities = {"api": BaseIdentity.model_validate(definition)}
    source = {"provenance": {"state": "value", "ref": _READ_BY_OPEN}}
    query = {**import_search_query(dict(definition)), "party_totals": "kept"}
    for way, stated in {
        "kept": query,
        "left_out": {**query, "party_totals": "left_out"},
        "named": {**query, "facets": source},
    }.items():
        document = registry_projection(json.loads(registry_bytes(stated)), "2")
        with admitting(2):
            identities[way] = BaseIdentity.model_validate(document)
    return identities


def _withheld(store) -> set[str]:
    """The ways of stating `_OPEN` that Search shows no figure of."""
    with store.transaction() as tx:
        names = withdrawn_names(read_withdrawn_datasets(tx))
    stated = _under_every_id(_OPEN).items()
    return {way for way, identity in stated if not names.isdisjoint(lookup_names(identity))}


def test_a_takedown_in_v2_withholds_the_content_under_every_id_until_a_build(
    store, jobs, buckets, command, lift
):
    """The dataset names its source, so neither a row nor an import leads from it to the others."""
    ways = _under_every_id(_OPEN)
    canonical = registry_bytes(ways["named"].model_dump(mode="json", exclude_none=True))
    named, dataset = identity.mint_spec_id(canonical), _posted(store, _OPEN)
    assert named not in _ids(_OPEN).possible
    _v2_dataset(named, canonical)
    _publish(store, jobs, buckets, named, _cv(named))
    assert _withheld(store) == set()

    command(buckets, _cv(named))

    assert _withheld(store) == ways.keys()
    with pytest.raises(SnapshotRevoked):
        _api_build(store, dataset, _CORRECTED)
    # The block keeps the names, so the content stays known once the definition is gone.
    _sql("UPDATE datasets.spec_registry SET identity_bytes = '' WHERE spec_id = %s", named)
    assert _withheld(store) == ways.keys()

    assert lift(named, "--apply")[0] == 0
    assert _withheld(store) == ways.keys()
    _publish(store, jobs, buckets, named, _cv(named, _CORRECTED))
    assert _withheld(store) == set()
    assert _api_build(store, dataset, _CORRECTED).state.revocation is None


def _head(dataset: str, version: str, *, age: str = "0") -> None:
    """Make `version` the one the head of `dataset` behind `/api` names, built `age` ago."""
    _sql(
        "INSERT INTO datasets.subject_head (subject_id, content_version, confirmed_at, "
        "materialised_at) VALUES (%s, %s, now(), now() - %s::interval) "
        "ON CONFLICT (subject_id) DO UPDATE SET content_version = excluded.content_version, "
        "materialised_at = excluded.materialised_at",
        dataset,
        version,
        age,
    )


def test_a_takedown_behind_api_withholds_the_content_under_every_id_until_a_build(
    store, buckets, command, lift
):
    dataset = _posted(store, _OPEN)
    _recorded(store, dataset)
    _head(dataset, _V1)
    assert _withheld(store) == set()

    assert command(buckets, f"{dataset}@{_V1}")[0] == 0

    assert _withheld(store) == _under_every_id(_OPEN).keys()
    with pytest.raises(SnapshotRevoked):
        _api_build(store, dataset, _CORRECTED)
    status, line = lift(dataset, "--apply")
    assert (status, line["figures_withheld_by"]) == (0, {dataset: "build"})
    assert _withheld(store) == _under_every_id(_OPEN).keys()
    assert _api_build(store, dataset, _CORRECTED).state.revocation is None
    _head(dataset, mint_content_version(frame_sha256=_CORRECTED))
    assert _withheld(store) == set()


@pytest.mark.parametrize("bound", ["directly", "by-the-posted-id"])
def test_a_build_under_the_id_served_now_shows_the_figures_only_while_no_block_stands(
    store, buckets, command, lift, bound
):
    """An export of the code index moved the served id of a dataset, so no build writes the head of
    the earlier id again."""
    earlier, now, posted = (_posted(store, each) for each in (_OPEN, _OPEN_TWICE, _OPEN_THRICE))
    for pair in [(earlier, now)] if bound == "directly" else [(posted, earlier), (posted, now)]:
        _sql(
            "INSERT INTO datasets.spec_alias (posted_spec_id, served_spec_id) VALUES (%s, %s)",
            *pair,
        )
    corrected = mint_content_version(frame_sha256=_CORRECTED)
    _recorded(store, earlier)
    _head(earlier, _V1)
    assert command(buckets, f"{earlier}@{_V1}")[0] == 0
    assert lift(earlier, "--apply")[1]["figures_withheld_by"] == {earlier: "build"}
    every = _under_every_id(_OPEN).keys()

    # The withdrawn rows are refused under the new id too, and a build from before the takedown
    # says nothing of the corrected source.
    assert _api_build(store, now, _ROWS).state.revocation is not None
    assert _api_build(store, now, _CORRECTED).state.revocation is None
    _head(now, corrected, age="1 day")
    assert _withheld(store) == every
    _head(now, corrected)
    assert _withheld(store) == set()

    unbound = _both_totals(_OPEN)["kept"]
    for blocked in (earlier, now, posted, unbound):
        _sql(
            "INSERT INTO datasets.dataset_block (dataset_id, version_id, reason_code, set_by) "
            "VALUES (%s, %s, 'version_withdrawn', 'ops')",
            blocked,
            _CUT,
        )
        assert _withheld(store) == every, blocked
        assert lift(blocked, "--apply")[1]["figures_withheld_by"] == {}

    command(buckets, f"{now}@{corrected}")
    assert lift(now, "--apply")[1]["figures_withheld_by"] == {earlier: "build", now: "build"}
    assert _withheld(store) == every


@pytest.mark.parametrize("ended_by", ["lift", "source-corrected"])
def test_a_dataset_without_a_head_behind_api_is_withheld_until_a_newer_version(
    store, buckets, command, lift, ended_by
):
    """The newest version that groups or cuts no other stands in for the head. A takedown whose
    source is corrected needs no lift, and its lines name the dataset that has to be built."""
    dataset, corrected = _posted(store, _OPEN), ended_by == "source-corrected"
    _recorded(store, dataset, cut=True)
    named = [dataset] if corrected else None
    for dry_run in (True, False):
        status, lines = command(
            buckets, f"{dataset}@{_V1}", dry_run=dry_run, source_corrected=corrected
        )
        assert status == 0
        event = "takedown_planned" if dry_run else "version_taken_down"
        assert _line(lines, f"datasets_{event}").get("figures_hidden_until_built") == named
    if not corrected:
        assert lift(dataset, "--apply")[0] == 0

    assert _withheld(store) == _under_every_id(_OPEN).keys()
    assert _api_build(store, dataset, _CORRECTED).state.revocation is None
    assert _withheld(store) == set()


def _on_v2(definition: Mapping[str, Any], source: str | None = None) -> tuple[str, BaseIdentity]:
    """The version 2 dataset of the version 1 `definition`, registered, with `source` named or its
    source left open."""
    stated = import_search_query(dict(definition))
    if source is not None:
        stated = {**stated, "facets": {"provenance": {"state": "value", "ref": source}}}
    canonical = registry_bytes(stated)
    dataset = identity.mint_spec_id(canonical)
    _v2_dataset(dataset, canonical)
    with admitting(2):
        return dataset, BaseIdentity.model_validate(registry_projection(json.loads(canonical), "2"))


@pytest.mark.parametrize("definition", [_GROWTH, _PINNED], ids=["several-sources", "pinned"])
def test_a_dataset_that_names_no_source_is_taken_down_as_the_source_it_read(
    store, jobs, buckets, command, definition
):
    """The definition does not say which source it reads, and its version does. The dataset that
    names that source goes with it on every surface, and the one of another source stays."""
    dataset = _posted(store, definition)
    _recorded(store, dataset)
    _sql(
        "UPDATE datasets.version_record SET trace = %s::jsonb",
        json.dumps(_read_from(_WDI)["trace"]),
    )
    (same, stated), (other, elsewhere) = (_on_v2(definition, each) for each in (_WDI, _CENSUS))

    assert command(buckets, f"{dataset}@{_V1}")[0] == 0

    with store.transaction() as tx:
        withdrawn = withdrawn_names(read_withdrawn_datasets(tx))
    assert not withdrawn.isdisjoint(lookup_names(stated))
    assert withdrawn.isdisjoint(lookup_names(elsewhere))
    refused = _v2_build(store, jobs, same, _CORRECTED, source=_WDI)
    assert isinstance(refused, Refused)
    assert refused.problem["code"] == "version_withdrawn"
    assert isinstance(_v2_build(store, jobs, other, _CORRECTED, source=_CENSUS), Published)


def _source_changed(store) -> str:
    """The dataset of `_GROWTH`, whose version `_V1` read one source and whose latest another."""
    dataset = _posted(store, _GROWTH)
    _recorded(store, dataset)
    LiveVersionRecordWriter(store=store).record_version(
        replace(_v1_record(dataset, _CUT), frame_sha256=_CUT_ROWS)
    )
    for version, source in ((_V1, _WDI), (_CUT, _CENSUS)):
        _sql(
            "UPDATE datasets.version_record SET trace = %s::jsonb WHERE content_version = %s",
            json.dumps(_read_from(source)["trace"]),
            version,
        )
    _sql(
        "INSERT INTO datasets.subject_head (subject_id, content_version, confirmed_at, "
        "materialised_at) VALUES (%s, %s, now(), now())",
        dataset,
        _CUT,
    )
    return dataset


def test_a_takedown_closes_the_older_version_that_read_the_same_source(
    store, jobs, buckets, command
):
    """No id leads from the dataset that names its source to the one that does not, and the latest
    version of that read another."""
    dataset = _source_changed(store)
    named, _ = _on_v2(_GROWTH, _WDI)
    _publish(store, jobs, buckets, named, _cv(named), manifest=_read_from(_WDI))

    _, lines = command(buckets, _cv(named))

    assert _line(lines, "datasets_version_taken_down")["revoked_pairs"] == [f"{dataset}@{_V1}"]


def test_a_takedown_of_an_older_version_names_the_source_it_read(store, buckets, command):
    """The latest version read another source, whose dataset holds sound figures."""
    dataset = _source_changed(store)
    (_, taken), (_, sound) = (_on_v2(_GROWTH, each) for each in (_WDI, _CENSUS))

    command(buckets, f"{dataset}@{_V1}")

    with store.transaction() as tx:
        withdrawn = withdrawn_names(read_withdrawn_datasets(tx))
    assert not withdrawn.isdisjoint(lookup_names(taken))
    assert withdrawn.isdisjoint(lookup_names(sound))


def test_a_repeated_takedown_in_v2_names_the_content_of_a_block_without_names(
    store, jobs, buckets, command
):
    dataset, _ = _on_v2(_GROWTH, _WDI)
    _publish(store, jobs, buckets, dataset, _cv(dataset), manifest=_read_from(_WDI))
    command(buckets, _cv(dataset))
    stored = "SELECT content_names FROM datasets.dataset_block"
    names = _sql(stored)
    _sql("UPDATE datasets.dataset_block SET content_names = NULL")

    _, lines = command(buckets, _cv(dataset))

    assert _line(lines, "datasets_version_taken_down")["names_added"] == [dataset]
    assert _sql(stored) == names != [([],)]


def test_a_build_that_names_no_source_is_refused_by_the_block_of_the_source_it_read(
    store, jobs, buckets, command
):
    named, _ = _on_v2(_GROWTH, _WDI)
    plain, _ = _on_v2(_GROWTH)
    _publish(store, jobs, buckets, named, _cv(named), manifest=_read_from(_WDI))

    command(buckets, _cv(named))

    with store.transaction() as tx:
        refusal = import_refusal(tx, plain, sources=[_WDI])
        assert refusal is not None and refusal.pairs == {(named, _cv(named))}
        assert import_refusal(tx, plain, sources=[_CENSUS]) is None
    assert isinstance(_v2_build(store, jobs, plain, _CORRECTED, source=_WDI), Refused)
    assert isinstance(_v2_build(store, jobs, plain, _CORRECTED, source=_CENSUS), Published)


@pytest.mark.unbound_release
@pytest.mark.parametrize("served", [True, False])
def test_a_takedown_reads_the_served_release_or_says_that_it_could_not(
    store, buckets, command, monkeypatch, _fixture_index_release, served
):
    """The job binds no release of its own, and without one a content has no names to keep."""
    with bound_release(_fixture_index_release):
        dataset, other = _posted(store, _OPEN), _posted(store, _NO_FAMILY)
        _recorded(store, dataset)
    with monkeypatch.context() as patched:
        if not served:
            patched.setattr(upkeep, "get_release_service", lambda: SimpleNamespace())
        _, planned = command(buckets, f"{dataset}@{_V1}", dry_run=True)
        _, lines = command(buckets, f"{dataset}@{_V1}")

    taken = _line(lines, "datasets_version_taken_down")
    assert ["release_unread" in each for each in (planned[-1], taken)] == [not served] * 2
    kept = _sql("SELECT cardinality(content_names) > 0 FROM datasets.dataset_block")
    assert {each for (each,) in kept} == {served}
    # A build cannot compare its content either, so it fails as one to try again.
    with pytest.raises(DatasetsStoreUnavailable):
        _api_build(store, other, _CORRECTED)

    # A repeated takedown completes the blocks that lack names, and says which.
    _, lines = command(buckets, f"{dataset}@{_V1}")
    again = _line(lines, "datasets_version_taken_down")
    assert again["names_added"] == ([] if served else taken["blocked_datasets"])
    assert _sql("SELECT 1 FROM datasets.dataset_block WHERE cardinality(content_names) = 0") == []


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

    named = f"{dataset}@{_V1}"
    status, lines = command(buckets, named)

    taken = _line(lines, "datasets_version_taken_down")
    assert (status, taken["base_rows_sha256"]) == (4, None)
    assert taken["standing_versions"] == {named: "not_searched:digest"}
    # Equal rows elsewhere were not searched, so the empty list is no answer.
    assert (taken["other_versions"], taken["other_versions_found"]) == (None, 0)
    assert named in taken["other_versions_no_rows_digest"]
    # The entry asks for a search by hand, which the id of the dataset does not accept.
    for accepted, exit_code in ((dataset, 4), (named, 0)):
        assert command(buckets, named, accept_standing=[accepted])[0] == exit_code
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
        assert {dataset, second} <= _withdrawn_ids(tx)


def test_a_version_with_the_other_party_totals_is_accepted_or_taken_down(
    store, jobs, buckets, command, lift
):
    """Nothing recorded says whether it has the withdrawn figures, so an operator who read it can
    accept it, by its id, on each run. A lift does not say which source was corrected, so a version
    built after it is named too."""
    datasets = _both_totals(_OPEN)
    named, version = _cv(datasets["kept"]), _cv(datasets["left_out"], _CUT_ROWS)
    _publish(store, jobs, buckets, datasets["kept"], named)
    facts = {**_built_facts(), "rows_sha256": _CUT_ROWS}
    _publish(store, jobs, buckets, datasets["left_out"], version, facts=facts)

    for unrelated in ("cv_" + "9" * 32, datasets["kept"]):
        assert command(buckets, named, accept_standing=[unrelated], dry_run=True)[0] == 4
    status, lines = command(buckets, named, accept_standing=[datasets["left_out"]], dry_run=True)
    assert (status, lines[-1]["standing_accepted"]) == (0, [version])
    for dry_run, event in (
        (True, "datasets_takedown_planned"),
        (False, "datasets_version_taken_down"),
    ):
        status, lines = command(buckets, named, dry_run=dry_run, accept_standing=[version])
        line = _line(lines, event)
        assert (status, line["standing_accepted"]) == (0, [version])
        assert line["standing_versions"] == {version: "other_party_totals"}

    assert command(buckets, version)[0] == 0
    for each in datasets.values():
        assert lift(each, "--apply")[0] == 0
    assert isinstance(_v2_build(store, jobs, datasets["left_out"], _CORRECTED), Published)
    status, lines = command(buckets, named)
    line = _line(lines, "datasets_version_taken_down")
    later = {_cv(datasets["left_out"], _CORRECTED): "other_party_totals"}
    assert (status, line["standing_versions"]) == (4, later)


@pytest.mark.parametrize(
    ("other", "source", "named"),
    [("v2", _WDI, True), ("v2", _CENSUS, False), ("api", _WDI, True), ("api", _CENSUS, False)],
)
def test_a_stored_version_in_another_unit_is_named_until_it_is_accepted(
    store, jobs, buckets, command, monkeypatch, other, source, named
):
    """Nothing public uses it and its rows are other ones, so only its content ties it. It is no
    match when it read another source, and a version of another variable is not compared at all."""

    def read(variable: str, source: str) -> dict[str, Any]:
        trace = {**_read_from(source)["trace"], "resolved_stat_vars": [{"ref": variable}]}
        return {"trace": trace}

    facts = {**_built_facts(), "rows_sha256": _CUT_ROWS}
    units = _in_two_units(_PINNED)
    down, stays = units["constant"], units["native"]
    manifest = read("dcid:Count_Person", _WDI)
    _publish(store, jobs, buckets, down, _cv(down), manifest=manifest)
    unrelated, _ = _on_v2(_GROWTH, _WDI)
    version = _cv(unrelated, _CORRECTED)
    corrected = {**facts, "rows_sha256": _CORRECTED}
    manifest = read("dcid:Growth", _WDI)
    _publish(store, jobs, buckets, unrelated, version, manifest=manifest, facts=corrected)
    manifest = read("Count_Person", source)
    if other == "v2":
        name = _cv(stays, _CUT_ROWS)
        _publish(store, jobs, buckets, stays, name, manifest=manifest, facts=facts)
    else:
        stays = _posted(store, _PINNED)
        _api_build(store, stays, _CUT_ROWS)
        _sql("UPDATE datasets.version_record SET trace = %s::jsonb", json.dumps(manifest["trace"]))
        name = f"{stays}@{_CUT}"
    parsed: set[str] = set()
    known_datasets = v2_versions.known_datasets

    def recorded(tx, ids, **options):
        parsed.update(ids)
        return known_datasets(tx, ids, **options)

    monkeypatch.setattr(v2_versions, "known_datasets", recorded)
    standing = {name: "same_content"} if named else {}

    for dry_run, event in (
        (True, "datasets_takedown_planned"),
        (False, "datasets_version_taken_down"),
        (False, "datasets_version_taken_down"),
    ):
        parsed.clear()
        status, lines = command(buckets, _cv(down), dry_run=dry_run)
        assert (status, _line(lines, event)["standing_versions"]) == (4 if named else 0, standing)
        assert stays in parsed
        assert not dry_run or unrelated not in parsed
    for accepted in (name, stays) if named else ():
        assert command(buckets, _cv(down), accept_standing=[accepted])[0] == 0


def test_a_dataset_id_accepts_the_doubtful_versions_of_it_that_the_run_names(
    store, jobs, buckets, command
):
    """The line lists each version, and one with the withdrawn rows is still to be taken down."""
    datasets, dataset = _both_totals(_OPEN), _posted(store, _OPEN)
    named = _cv(datasets["left_out"])
    _publish(store, jobs, buckets, datasets["left_out"], named)
    _sql(
        "INSERT INTO datasets.id_map (old_id, new_id, kind, support) "
        "VALUES (%s, %s, 'spec_v1', 'single')",
        dataset,
        datasets["kept"],
    )
    for rows in (_CUT_ROWS, _CORRECTED):
        _api_build(store, dataset, rows)
    doubtful = sorted(
        f"{dataset}@{mint_content_version(frame_sha256=rows)}" for rows in (_CUT_ROWS, _CORRECTED)
    )

    status, lines = command(buckets, named, accept_standing=[dataset], dry_run=True)
    line = _line(lines, "datasets_takedown_planned")
    assert (status, line["standing_accepted"]) == (0, doubtful)

    unplaced = _posted(store, _NOT_IMPORTED)
    _recorded(store, unplaced)
    status, lines = command(buckets, named, accept_standing=[dataset, unplaced])
    line = _line(lines, "datasets_version_taken_down")
    assert (status, line["standing_accepted"]) == (4, doubtful)
    assert line["standing_versions"][f"{unplaced}@{_V1}"] == "same_rows"


@pytest.mark.parametrize("taken", ["kept", "api"])
def test_equal_rows_of_another_dataset_are_named_until_they_are_taken_down(
    store, jobs, buckets, command, taken
):
    """Each row names its source, so they are the same figures and nobody can accept them."""
    datasets, dataset = _both_totals(_OPEN), _posted(store, _OPEN)
    _recorded(store, dataset)
    named = f"{dataset}@{_V1}"
    if taken == "kept":
        named = _cv(datasets["kept"])
        _publish(store, jobs, buckets, datasets["kept"], named)
    api, v2 = _posted(store, _PINNED), "spec_" + "7" * 32
    _recorded(store, api)
    _v2_dataset(v2)
    _publish(store, jobs, buckets, v2, _cv(v2))
    standing = {f"{api}@{_V1}": "same_rows", _cv(v2): "same_rows"}

    for dry_run, event in (
        (True, "datasets_takedown_planned"),
        (False, "datasets_version_taken_down"),
    ):
        status, lines = command(buckets, named, dry_run=dry_run)
        assert (status, _line(lines, event)["standing_versions"]) == (4, standing)
    status, lines = command(buckets, named, accept_standing=[api, v2])
    line = _line(lines, "datasets_version_taken_down")
    assert (status, line["standing_versions"], line["standing_accepted"]) == (4, standing, [])
    assert [command(buckets, each)[0] for each in standing] == [4, 0]
    assert command(buckets, named)[0] == 0


@pytest.mark.parametrize("why", ["version", "dataset"])
def test_a_repeat_after_the_row_of_the_version_is_gone_names_what_it_cannot_compare(
    store, jobs, buckets, command, why
):
    """The block still names the dataset, whose `/api` record has other rows than any known.
    Without the block nothing names the dataset, and the version itself stands for it."""
    kept, dataset = _both_totals(_OPEN)["kept"], _posted(store, _OPEN)
    named = _cv(kept)
    _sql(
        "INSERT INTO datasets.id_map (old_id, new_id, kind, support) "
        "VALUES (%s, %s, 'spec_v1', 'single')",
        dataset,
        kept,
    )
    _api_build(store, dataset, _CORRECTED)
    _publish(store, jobs, buckets, kept, named)
    assert command(buckets, named)[0] == 0
    _sql("UPDATE datasets.v2_dataset SET latest_version = NULL")
    _sql("DELETE FROM datasets.operation WHERE result_version = %s", named)
    _sql("DELETE FROM datasets.v2_version WHERE id = %s", named)
    other = f"{dataset}@{mint_content_version(frame_sha256=_CORRECTED)}"
    standing = {other: "not_compared:version", named: "not_searched:digest"}
    if why == "dataset":
        _sql("DELETE FROM datasets.dataset_block WHERE version_id = %s", named)
        standing = {named: "not_compared:dataset"}

    status, lines = command(buckets, named)
    line = _line(lines, "datasets_version_taken_down")
    assert (status, line["standing_versions"]) == (4, standing)
    assert line["versions_not_compared"] == 1
    assert command(buckets, named, accept_standing=list(standing))[0] == 0


@pytest.mark.parametrize("taken", ["kept", "api"])
def test_a_definition_that_cannot_be_imported_is_named_for_its_equal_rows(
    store, jobs, buckets, command, taken
):
    """It holds the withdrawn rows, so it cannot be accepted. Its own takedown ends it."""
    unplaced = _posted(store, _NOT_IMPORTED)
    _recorded(store, unplaced)
    if taken == "api":
        named = f"{_posted(store, _OPEN)}@{_V1}"
        _recorded(store, named.partition("@")[0])
    else:
        dataset = _both_totals(_OPEN)["kept"]
        named = _cv(dataset)
        _publish(store, jobs, buckets, dataset, named)
    standing = f"{unplaced}@{_V1}"

    status, lines = command(buckets, named, accept_standing=[standing, unplaced])

    line = _line(lines, "datasets_version_taken_down")
    assert (status, line["standing_versions"]) == (4, {standing: "same_rows"})
    assert line["standing_accepted"] == []
    command(buckets, standing)
    assert command(buckets, named)[0] == 0


_RECORDS = ("digest", "older", "bare", "older_bare")
"""A v1 record: with its digest and today's id, with an id an older rule minted, and each of these
without a digest."""


def _cells(down: str, standing: str, cut: bool, bound: str, *outcomes: str):
    """One row of the grid, with an outcome for each of `_RECORDS`, or one for a digest alone."""
    for record, outcome in zip(_RECORDS, outcomes, strict=False):
        yield pytest.param(
            down,
            standing,
            cut,
            bound,
            record,
            outcome,
            id=f"{down}-{standing}-{'cut' if cut else 'whole'}-{bound}-{record}",
        )


_GRID = [
    cell
    for row in (
        _cells("api", "api", False, "none", "closed", "closed", "closed", "same_content"),
        _cells("api", "api", False, "id_map", "closed", "closed", "closed", "not_compared:digest"),
        _cells("api", "api_cut", True, "none", "closed"),
        _cells(
            "api", "kept", False, "none", "refused", "refused", "refused", "not_compared:digest"
        ),
        _cells(
            "api", "kept", False, "id_map", "refused", "refused", "refused", "not_compared:digest"
        ),
        _cells("api", "kept", False, "map", "refused", "refused", "refused", "refused"),
        _cells("api", "left_out", False, "none", *["other_party_totals"] * 4),
        _cells("api", "left_out", True, "none", "cut"),
        _cells("api_cut", "api", True, "none", "closed"),
        _cells("api_cut", "api_cut", True, "none", "closed"),
        _cells("api_cut", "kept", True, "none", "refused"),
        _cells("api_cut", "left_out", True, "none", "cut"),
        _cells("api_cut", "left_out", True, "map", "cut", "cut", "cut", "cut"),
        _cells("kept", "api", False, "none", "closed", "closed", "closed", "same_content"),
        _cells("kept", "api", False, "id_map", "closed", "closed", "closed", "not_compared:digest"),
        _cells("kept", "api", False, "map", *["closed"] * 4),
        _cells("kept", "api_cut", True, "none", *["closed"] * 4),
        _cells("kept", "left_out", False, "none", "other_party_totals"),
        _cells("kept", "left_out", True, "none", "cut"),
        _cells("left_out", "api", False, "none", *["same_content"] * 4),
        _cells("left_out", "api", False, "id_map", *["other_party_totals"] * 4),
        _cells("left_out", "api", False, "map_alone", *["other_party_totals"] * 4),
        _cells("left_out", "api", True, "none", *["uncut_base"] * 4),
        _cells("left_out", "api_cut", True, "none", "closed", "closed", "closed", "same_content"),
        _cells("left_out", "api_cut", True, "id_map", "closed", "closed", "closed", "same_content"),
        _cells("left_out", "api_cut", True, "map", *["closed"] * 4),
        _cells("left_out", "kept", False, "none", "other_party_totals"),
        _cells("left_out", "kept", True, "none", "uncut_base"),
    )
    for cell in row
]
"""What a takedown of one version does with another that stands: a v1 version with the party totals
(`api`) or its `api_cut` without them, and a v2 one with them `kept` or `left_out`. `cut` says
whether v1 recorded the cut. `bound` is the row that binds the v1 dataset: none, one of the id map,
one of the version map too, or that one alone. Two v2 versions of one definition with one `party_totals` and the
same rows are one version."""


@pytest.mark.parametrize(("down", "standing", "cut", "bound", "record", "outcome"), _GRID)
def test_a_takedown_closes_or_names_each_version_with_the_figures(
    store, jobs, buckets, command, down, standing, cut, bound, record, outcome
):
    datasets = _both_totals(_OPEN)
    rows = {"api": _ROWS, "api_cut": _CUT_ROWS, "kept": _ROWS, "left_out": _CUT_ROWS}
    # The record tried is the v1 version that stands, or that is taken down beside a v2 one.
    tried = standing if standing.startswith("api") else down
    v2 = {"api": "kept", "api_cut": "left_out"}

    def recorded(definition: Mapping[str, Any], kinds: Sequence[str], tried: str | None) -> dict:
        dataset, names, base = _posted(store, definition), {}, None
        for kind in kinds:
            how = record if kind == tried else "digest"
            version = mint_content_version(frame_sha256=rows[kind])
            if how.startswith("older"):
                version = "cv_" + "9" * 32
            LiveVersionRecordWriter(store=store).record_version(
                replace(
                    _v1_record(dataset, version, base=base),
                    frame_sha256=None if how.endswith("bare") else rows[kind],
                )
            )
            names[kind], base = f"{dataset}@{version}", version
        _count_rows()
        if bound in ("id_map", "map"):
            _sql(
                "INSERT INTO datasets.id_map (old_id, new_id, kind, support) "
                "VALUES (%s, %s, 'spec_v1', 'single')",
                dataset,
                datasets["kept"],
            )
        if bound.startswith("map"):
            _sql(
                "INSERT INTO datasets.pinned_version_map "
                "(old_dataset, old_version, dataset_id, new_version, support) "
                "VALUES (%s, %s, %s, %s, 'single')",
                *names[tried].split("@"),
                datasets[v2[tried]],
                _cv(datasets[v2[tried]], rows[tried]),
            )
        return names

    kinds = ("api", "api_cut") if cut else ("api",)
    names: dict[str, str] = {}
    if cut or {down, standing} & v2.keys():
        both = down in v2 and standing in v2
        names = recorded(_OPEN, kinds, None if both else tried)
    down_name = names.get(down)
    if down == standing or (down in v2 and standing in v2 and bound == "id_map"):
        names = recorded(_OPEN_TWICE, kinds, tried)
    for kind in {down, standing} & datasets.keys():
        names[kind] = _cv(datasets[kind], rows[kind])
        facts = {**_built_facts(), "rows_sha256": rows[kind]}
        _publish(store, jobs, buckets, datasets[kind], names[kind], facts=facts)
    down_name, name = down_name or names[down], names[standing]

    seen = []
    for event in ("planned", "taken_down", "taken_down"):
        status, lines = command(buckets, down_name, dry_run=event == "planned")
        if status == 1:
            [line] = lines
            seen.append("refused" if f" {name} " in " ".join(line["next"]) else "failed")
            continue
        line = _line(lines, f"datasets_{'takedown' if event == 'planned' else 'version'}_{event}")
        named = line["standing_versions"]
        assert status == (4 if named else 0)
        # A version closed is named too when no digest says who else has its rows.
        if name in named and named[name] != "not_searched:digest":
            seen.append(named[name])
        elif name in line["would_revoke" if event == "planned" else "revoked_pairs"] or _sql(
            "SELECT 1 FROM datasets.version_revocation WHERE subject_id = %s "
            "AND content_version = %s",
            *name.split("@"),
        ):
            seen.append("closed")
        else:
            seen.append("not found")
    assert seen == [outcome] * 3


@pytest.mark.parametrize("described_by", ["v2", "revoked"])
def test_api_refuses_rows_withdrawn_under_the_id_of_another_family(
    store, jobs, buckets, command, described_by
):
    """A definition does not say which family a search picks, so the rows are refused under each,
    once a stored version says what they are: the one taken down, or a revoked record of another
    dataset whose id an older rule minted. The dataset is not blocked, and its other rows build."""
    dataset, ids = _posted(store, _OPEN), _ids(_OPEN)
    other = min(ids.possible - ids.imported)
    _v2_dataset(other)
    _publish(store, jobs, buckets, other, _cv(other))
    if described_by == "v2":
        _describe(_cv(other))
    assert command(buckets, _cv(other))[0] == 0
    if described_by == "revoked":
        first, older = _posted(store, _PINNED), "cv_" + "9" * 32
        LiveVersionRecordWriter(store=store).record_version(
            replace(_v1_record(first, older), frame_sha256=_ROWS)
        )
        _count_rows()
        _sql(
            "INSERT INTO datasets.version_revocation (subject_id, content_version, revoked_at) "
            "VALUES (%s, %s, now())",
            first,
            older,
        )

    assert _api_build(store, dataset, _ROWS).state.revocation is not None
    assert _api_build(store, dataset, _CORRECTED).state.revocation is None
