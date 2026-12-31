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

from dfo_apis.datasets.frames.withheld import checked_rows
from dfo_apis.datasets.identities.import_v1 import Held, Reference, V2Ids, import_base, v2_ids
from dfo_apis.datasets.serving.builds.keeping import import_refusal
from dfo_apis.datasets.serving.builds.publication import Published, Refused
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from dfo_apis.datasets.wire.records.versions import VersionWrite
from dfo_apis.maintenance import takedown_command
from dfo_apis.search.families.dataset_content import (
    lookup_names,
    version_2_ids,
    withdrawn_names,
)
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.stores.database import api_heads
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.v2_versions import read_withdrawn_datasets
from dfo_apis.stores.database.version_id import base_version_id
from dfo_apis.stores.dataset_records.snapshot import (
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


# These builds read no withdrawn row, so a block or an id is what refuses one.
_COMPARED = checked_rows((), [frozenset({"NoWithdrawnVariable"})])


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
        VersionWrite(
            record=replace(record, frame_sha256=rows),
            read_at=datetime.now(UTC),
            rows_checked=_COMPARED,
        )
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
        rows_checked=_COMPARED,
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


def test_a_block_behind_api_covers_every_id_its_definition_imports_to(
    store, jobs, buckets, command, lift
):
    """The ids are in no table that binds them, so a build compares the content of its dataset with
    that of the blocked one."""
    dataset, imported = _posted(store, _OPEN), sorted(_both_totals(_OPEN).values())
    _recorded(store, dataset, cut=True)

    status, lines = command(buckets, f"{dataset}@{_V1}")

    taken = _line(lines, "datasets_version_taken_down")
    assert (status, taken["blocked_datasets"]) == (0, [dataset])
    for each in imported:
        assert isinstance(_v2_build(store, jobs, each, _CORRECTED), Refused)
    assert lift(dataset, "--apply")[0] == 0
    for each in imported:
        assert isinstance(_v2_build(store, jobs, each, _CORRECTED), Published)
    # No row leads from the dataset to them, so their builds do not end what it withholds.
    assert _withheld(store) == _under_every_id(_OPEN).keys()
    assert _api_build(store, dataset, _CORRECTED).state.revocation is None


@pytest.mark.parametrize("definition", [_OPEN, _SEVEN], ids=["two-families", "seven-ids"])
def test_a_dataset_of_another_family_builds_under_the_block(
    store, jobs, buckets, command, definition
):
    dataset, ids = _posted(store, definition), _ids(definition)
    _recorded(store, dataset)
    assert command(buckets, f"{dataset}@{_V1}")[0] == 0

    others = sorted(ids.possible - ids.imported)
    assert others
    assert isinstance(_v2_build(store, jobs, others[0], _CORRECTED), Published)


def test_a_block_in_v2_refuses_the_api_dataset_that_imports_to_it(
    store, jobs, buckets, command, lift
):
    """A version 1 dataset first posted after the takedown is refused as it builds. After the lift
    its other rows build, and the withdrawn ones stay refused."""
    v2_dataset = min(_ids(_OPEN).imported)
    _v2_dataset(v2_dataset)
    version = _cv(v2_dataset)
    _publish(store, jobs, buckets, v2_dataset, version)

    status, lines = command(buckets, version)

    taken = _line(lines, "datasets_version_taken_down")
    assert (status, taken["blocked_datasets"]) == (0, [v2_dataset])
    with store.transaction() as tx:
        assert _withdrawn_ids(tx) == {v2_dataset}
    dataset = _posted(store, _OPEN)
    for rows in (_ROWS, _CORRECTED):
        with pytest.raises(SnapshotRevoked):
            _api_build(store, dataset, rows)

    assert lift(v2_dataset, "--apply")[0] == 0
    # A repeat after the lift sets no new block.
    assert command(buckets, version)[0] == 0
    assert _sql("SELECT 1 FROM datasets.dataset_block WHERE lifted_at IS NULL") == []
    assert _api_build(store, dataset, _ROWS).state.revocation is not None
    assert _api_build(store, dataset, _CORRECTED).state.revocation is None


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

    # A build from before the takedown says nothing of the corrected source.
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
    status, lines = command(buckets, f"{dataset}@{_V1}", source_corrected=corrected)
    taken = _line(lines, "datasets_version_taken_down")
    assert (status, taken["open_datasets"]) == (0, [dataset] if corrected else [])
    if not corrected:
        assert lift(dataset, "--apply")[0] == 0

    assert _withheld(store) == _under_every_id(_OPEN).keys()
    assert _api_build(store, dataset, _CORRECTED).state.revocation is None
    assert _withheld(store) == set()


def _mapped(dataset: str, moved: str) -> None:
    _sql(
        "INSERT INTO datasets.id_map (old_id, new_id, kind, support) "
        "VALUES (%s, %s, 'spec_v1', 'single')",
        dataset,
        moved,
    )


def _stale(dataset: str) -> bool:
    return _sql(
        "SELECT stale_at IS NOT NULL FROM datasets.v2_dataset WHERE dataset_id = %s",
        dataset,
    ) == [(True,)]


@pytest.mark.parametrize("bound", ["directly", "by-the-posted-id"])
def test_a_build_on_v2_after_the_lift_shows_the_figures_of_a_dataset_behind_api(
    store, jobs, buckets, command, lift, bound
):
    """Version 1 has no build once it is gone, so the `/v2` dataset the id map leads to stands in
    for its head. A version from before the takedown does not, and neither does one that is
    withdrawn."""
    dataset, posted = _posted(store, _OPEN), _posted(store, _OPEN_TWICE)
    moved = _both_totals(_OPEN)["kept"]
    if bound == "directly":
        _mapped(dataset, moved)
    else:
        _sql(
            "INSERT INTO datasets.spec_alias (posted_spec_id, served_spec_id) VALUES (%s, %s)",
            posted,
            dataset,
        )
        _mapped(posted, moved)
    _recorded(store, dataset)
    _head(dataset, _V1)
    assert isinstance(_v2_build(store, jobs, moved, _CORRECTED), Published)
    every = _under_every_id(_OPEN).keys()

    assert command(buckets, f"{dataset}@{_V1}")[0] == 0
    assert isinstance(_v2_build(store, jobs, moved, _CORRECTED), Refused)
    assert _withheld(store) == every
    assert not _stale(moved)

    assert lift(dataset, "--apply")[1]["figures_withheld_by"] == {dataset: "build"}
    assert _withheld(store) == every
    assert _stale(moved)
    # `/v2` gives the withdrawn rows another id, which no takedown closed. A build that finds them
    # read a source that was not corrected.
    assert isinstance(_v2_build(store, jobs, moved, _ROWS), Published)
    assert _withheld(store) == every
    # The build finds the same sound version as before the takedown, and observes it again.
    assert isinstance(_v2_build(store, jobs, moved, _CORRECTED), Published)
    assert _withheld(store) == set()

    assert command(buckets, f"{dataset}@{_V1}", again=True)[0] == 0
    assert _withheld(store) == every
    assert lift(dataset, "--apply")[1]["figures_withheld_by"] == {dataset: "build"}
    assert isinstance(_v2_build(store, jobs, moved, _CORRECTED), Published)
    assert _withheld(store) == set()

    command(buckets, _cv(moved, _CORRECTED))
    assert _withheld(store) == every
    assert lift(moved, "--apply")[1]["figures_withheld_by"].keys() == {dataset, moved}


def test_a_later_takedown_of_another_version_of_a_dataset_behind_api_needs_a_build_after_it(
    store, jobs, buckets, command, lift
):
    """The current version is closed as a match of the one named, and has no block of its own."""
    dataset, moved = _posted(store, _OPEN), _both_totals(_OPEN)["kept"]
    _mapped(dataset, moved)
    _recorded(store, dataset)
    current = mint_content_version(frame_sha256=_CUT_ROWS)
    LiveVersionRecordWriter(store=store).record_version(
        replace(_v1_record(dataset, current), frame_sha256=_CUT_ROWS)
    )
    _head(dataset, current)
    every = _under_every_id(_OPEN).keys()

    command(buckets, f"{dataset}@{_V1}")
    _sql(
        "INSERT INTO datasets.version_revocation (subject_id, content_version, revoked_at) "
        "VALUES (%s, %s, now()) ON CONFLICT DO NOTHING",
        dataset,
        current,
    )
    lift(dataset, "--apply")
    # The source still gives the rows of the current version, which has the wrong figure too.
    assert isinstance(_v2_build(store, jobs, moved, _CUT_ROWS), Published)
    assert _withheld(store) == every
    assert isinstance(_v2_build(store, jobs, moved, _CORRECTED), Published)
    assert _withheld(store) == set()

    command(buckets, f"{dataset}@{_V1}", again=True)
    assert _withheld(store) == every
    lift(dataset, "--apply")
    assert _withheld(store) == every
    assert isinstance(_v2_build(store, jobs, moved, _CORRECTED), Published)
    assert _withheld(store) == set()


@pytest.mark.parametrize("rows", [_ROWS, _CUT_ROWS, _CORRECTED])
def test_the_database_names_rows_as_version_1_did(rows):
    named = api_heads.v1_version("%s::text")
    assert _sql(f"SELECT {named}", rows) == [(mint_content_version(frame_sha256=rows),)]


def test_a_takedown_with_the_source_corrected_asks_for_a_build_of_the_v2_dataset(
    store, jobs, buckets, command
):
    dataset, moved = _posted(store, _OPEN), _both_totals(_OPEN)["kept"]
    _mapped(dataset, moved)
    _recorded(store, dataset)
    assert isinstance(_v2_build(store, jobs, moved, _CORRECTED), Published)

    status, lines = command(buckets, f"{dataset}@{_V1}", source_corrected=True)

    assert (status, _line(lines, "datasets_version_taken_down")["stale_datasets"]) == (0, [moved])
    assert _withheld(store) == _under_every_id(_OPEN).keys()
    assert isinstance(_v2_build(store, jobs, moved, _CORRECTED), Published)
    assert _withheld(store) == set()


def _on_v2(
    definition: Mapping[str, Any], source: str | None = None, **stating: str
) -> tuple[str, BaseIdentity]:
    """The version 2 dataset of the version 1 `definition`, registered, with `source` named or its
    source left open, and the members of `stating` added."""
    stated = {**import_search_query(dict(definition)), **stating}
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
            patched.setattr(takedown_command, "get_release_service", lambda: SimpleNamespace())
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
def test_a_definition_the_importer_does_not_publish_is_blocked(
    store, jobs, buckets, command, definition
):
    dataset, imported = _posted(store, definition), _ids(definition).imported
    registered = {_on_v2(definition)[0]}
    if definition is _PINNED:
        # The definition of a variable with no role has an id for each `party_totals`.
        registered.add(_on_v2(definition, party_totals="left_out")[0])
    assert registered == imported
    _recorded(store, dataset)

    assert command(buckets, f"{dataset}@{_V1}")[0] == 0

    for each in imported:
        assert isinstance(_v2_build(store, jobs, each, _CORRECTED), Refused)


def test_a_version_with_no_digest_blocks_the_ids_of_the_import(store, jobs, buckets, command):
    """Its rows cannot be refused by id, so the block closes the dataset in v2."""
    dataset, v2_dataset = _posted(store, _OPEN), _both_totals(_OPEN)["kept"]
    LiveVersionRecordWriter(store=store).record_version(_v1_record(dataset, _V1))
    assert command(buckets, f"{dataset}@{_V1}")[0] == 0
    assert isinstance(_v2_build(store, jobs, v2_dataset, _CORRECTED), Refused)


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
