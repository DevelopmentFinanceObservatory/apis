# ruff: noqa: F811 (tests take the imported fixtures by name)
"""The source rows an operator names with `admin withhold-rows`, and the builds that read one,
against a migrated Postgres clone. The feed holds `_STAT_VAR` for Kenya in 2015 and 2016."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from dfo_apis.datasets.frames.withheld import checked_rows
from dfo_apis.datasets.serving.builds import build as build_module
from dfo_apis.datasets.serving.builds.publication import Published, Refused
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from dfo_apis.datasets.wire.records.versions import VersionWrite
from dfo_apis.maintenance import cli, withhold_rows
from dfo_apis.stores.database import dataset_blocks, v2_versions, withheld_rows
from dfo_apis.stores.database.withheld_rows import WithheldRows
from dfo_apis.stores.dataset_records.snapshot import SnapshotRevoked
from tests.apis.datasets.serving.builds._support import (
    _STAT_VAR,
    _built,
    _claimed,
    build_deps,
    publish_registered,
    register_definition,
)
from tests.apis.datasets.serving.builds.test_build_live import (
    _build,
    _dataset,
    _sql,
    jobs,  # noqa: F401 (fixture)
    objects,  # noqa: F401 (fixture)
    store,  # noqa: F401 (fixture)
)
from tests.apis.datasets.serving.builds.test_dataset_block_live import _V1, _v1_record
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    live_database,  # noqa: F401 (fixture)
)

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

# A version of another dataset, taken down.
_ELSEWHERE = "spec_" + "7" * 32
_TAKEN_DOWN = "cv_" + "7" * 32
_NAMED = "variable={variable};nodes=country/KEN;periods={periods}"


def _block() -> None:
    _sql(
        "INSERT INTO datasets.dataset_block (dataset_id, version_id, reason_code, set_by) "
        "VALUES (%s, %s, 'version_withdrawn', 'ops')",
        _ELSEWHERE,
        _TAKEN_DOWN,
    )


def _name(store, *, variable: str = _STAT_VAR, periods: str = "2016") -> None:
    rows = withhold_rows.named_rows(_NAMED.format(variable=variable, periods=periods))
    with store.transaction() as tx:
        v2_versions.lock_retention(tx, exclusive=True)
        withheld_rows.replace_rows(tx, _TAKEN_DOWN, [rows.of(_TAKEN_DOWN)], set_by="ops")


def _lift(store) -> None:
    with store.transaction() as tx:
        dataset_blocks.lift(tx, _ELSEWHERE, lifted_by="ops", reason="corrected")


def _only(year: int) -> dict[str, object]:
    return {"kind": "range", "start_year": year, "end_year": year}


def test_every_build_that_reads_a_named_row_is_refused_until_the_lift(store, jobs, objects):
    deps = build_deps(store)
    both_years, sound = register_definition(deps), register_definition(deps, window=_only(2015))
    first = _build(store, jobs, objects, _claimed(jobs, both_years))
    _block()
    _name(store)
    uploaded = set(objects.names())

    refused = _build(store, jobs, objects, _claimed(jobs, both_years))
    published = _build(store, jobs, objects, _claimed(jobs, sound))

    assert refused.status == "failed" and refused.problem is not None
    assert (refused.problem["code"], refused.problem["status"]) == ("version_withdrawn", 410)
    assert _TAKEN_DOWN in str(refused.problem["detail"])
    # The version that stands stays the latest, and the refused rows reached no bucket.
    assert _dataset(store, both_years).latest_version == first.result_version
    assert published.status == "succeeded", published.problem
    assert {name.split("/")[0] for name in set(objects.names()) - uploaded} == {
        published.result_version
    }

    _lift(store)
    assert _build(store, jobs, objects, _claimed(jobs, both_years)).status == "succeeded"


def test_a_row_named_while_a_build_runs_refuses_its_publication(store, jobs, objects, monkeypatch):
    dataset = register_definition(build_deps(store))
    _block()
    publish = build_module.publish_version

    def named_first(*args, **kwargs):
        _name(store)
        return publish(*args, **kwargs)

    monkeypatch.setattr(build_module, "publish_version", named_first)

    refused = _build(store, jobs, objects, _claimed(jobs, dataset))

    assert refused.status == "failed" and refused.problem is not None
    assert refused.problem["code"] == "version_withdrawn"
    assert _sql("SELECT count(*) FROM datasets.v2_version") == [(0,)]


@pytest.mark.parametrize(
    ("variables", "known", "outcome"),
    [
        (frozenset({_STAT_VAR}), False, Refused),
        (None, False, Refused),
        (frozenset({"OTHER"}), False, Published),
        (frozenset({_STAT_VAR}), True, Published),
    ],
    ids=["same-variable", "variables-unknown", "other-variable", "compared"],
)
def test_publication_compares_what_the_build_did_not(store, jobs, variables, known, outcome):
    """Its rows are freed by then, so one named since counts by its variable alone."""
    dataset = register_definition(build_deps(store))
    _block()
    _name(store)
    with store.transaction() as tx:
        entries: frozenset[WithheldRows] = withheld_rows.refusing(tx, read_at=None)
    checked = checked_rows(entries if known else (), [variables])

    published = publish_registered(
        store,
        job=_claimed(jobs, dataset),
        built=_built(dataset, read_at=datetime.now(UTC), rows_checked=checked),
        serving=None,
    )

    assert isinstance(published, outcome)


def test_a_v1_write_obeys_the_named_rows_until_the_lift(store):
    dataset = register_definition(build_deps(store))
    writer = LiveVersionRecordWriter(store=store)
    _block()
    _name(store)

    def write(*, known: bool) -> None:
        read_at = writer.refuse_blocked(dataset)
        entries = writer.withheld_rows(read_at=read_at) if known else {}
        checked = checked_rows(entries, [frozenset({_STAT_VAR})])
        writer.write_version(
            VersionWrite(record=_v1_record(dataset, _V1), read_at=read_at, rows_checked=checked)
        )

    with pytest.raises(SnapshotRevoked) as refused:
        write(known=False)
    assert (refused.value.id, refused.value.content_version) == (_ELSEWHERE, _TAKEN_DOWN)
    assert _sql("SELECT count(*) FROM datasets.version_record") == [(0,)]

    write(known=True)
    assert _sql("SELECT count(*) FROM datasets.version_record") == [(1,)]
    _lift(store)
    assert not writer.withheld_rows(read_at=writer.refuse_blocked(dataset))


def test_the_command_replaces_the_rows_of_a_blocked_version(store, monkeypatch):
    emitted: list[tuple[str, dict]] = []
    monkeypatch.setattr(withhold_rows, "shared_pool", lambda: None)
    monkeypatch.setattr(withhold_rows, "close_shared_pool", lambda: None)
    monkeypatch.setattr(withhold_rows, "LiveDatasetStore", lambda connections: store)
    monkeypatch.setattr(
        withhold_rows, "emit", lambda event, **fields: emitted.append((event, fields))
    )

    def run(*options: str) -> tuple[int, str]:
        status = cli.main(["admin", "withhold-rows", _TAKEN_DOWN, *options, "--by", "Ada"])
        return status, emitted[-1][0]

    def stored() -> list[tuple]:
        return _sql("SELECT stat_var, first_period, set_by FROM datasets.withheld_rows ORDER BY 2")

    in_2015 = ("--rows", "variable=SV;periods=2015")
    in_2016 = ("--rows", "variable=SV;periods=2016")
    assert run(*in_2015, "--apply") == (1, "datasets_maintenance_failed")
    _block()
    assert run(*in_2015) == (0, "datasets_rows_withhold_planned")
    assert stored() == []
    assert run(*in_2015, "--apply") == (0, "datasets_rows_withheld")
    assert run(*in_2016, *in_2016, "--apply") == (0, "datasets_rows_withheld")
    assert stored() == [("SV", "2016", "Ada")]
    with store.transaction() as tx:
        assert withheld_rows.standing(tx) == withheld_rows.of_version(tx, _TAKEN_DOWN)
    assert [each["periods"] for each in emitted[-1][1]["replaces"]] == [["2015", "2015"]]
    assert run("--clear", "--apply") == (0, "datasets_rows_withheld")
    assert stored() == []
