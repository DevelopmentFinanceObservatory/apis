"""Rollback coverage for the version 1 Dataset and Presentation doors."""

from __future__ import annotations

import json
from typing import Any

import pytest

from dfo_apis.datasets.versions.manifests.description_record import backfill_record
from dfo_apis.maintenance import descriptions
from dfo_apis.maintenance.descriptions import run_backfill_descriptions
from tests.apis.datasets import _groupby_doubles as family_fixture_fixtures
from tests.apis.datasets import _party_totals_doubles as party_fixture_fixtures
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._description_doubles import (
    GROUPBY_OPTIONS,
    forget_record,
    read_record,
    version_rows,
)
from tests.apis.datasets._legacy_description_doubles import (
    datasets_client,
    mint_definition,
    mint_family,
)
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.datasets.doors.stored.test_description_backfill import (
    _BACKFILL_AT,
    _backfill,
)
from tests.apis.datasets.serving.reads import test_serve_groupby_collapse as family_fixture
from tests.apis.datasets.serving.reads import test_serve_party_totals as party_fixture


def test_a_version_holding_a_minted_record_keeps_it() -> None:
    store = FakeVersionRecordDatasetStore()
    manifest = mint_definition(datasets_client(store))
    spec_id, content_version = manifest["definition"]["spec_id"], manifest["content_version"]
    minted = read_record(store, subject_id=spec_id, content_version=content_version)

    assert _backfill(store) == 0

    kept = read_record(store, subject_id=spec_id, content_version=content_version)
    assert kept == minted
    assert kept is not None
    assert kept.basis == "mint"


def test_a_collapse_is_backfilled_from_its_base_versions_record() -> None:
    """A multi-contributor collapse the new image wrote without a record, whose manifest no
    longer lists `stat_vars_summed`, gains the sum step the mint gives it from its base's
    record, backfilled first."""
    store = FakeVersionRecordDatasetStore()
    collapsed = mint_family(datasets_client(store, fixture="family"), options=GROUPBY_OPTIONS)
    spec_id, content_version = collapsed["definition"]["spec_id"], collapsed["content_version"]
    minted = read_record(store, subject_id=spec_id, content_version=content_version)
    assert minted is not None
    assert [step.op for step in minted.steps or []] == ["sum_variables"]
    assert "stat_vars_summed" not in {warning["code"] for warning in collapsed["warnings"]}
    for version in version_rows(store, spec_id):
        forget_record(store, subject_id=spec_id, content_version=version)

    assert _backfill(store) == 0
    record = read_record(store, subject_id=spec_id, content_version=content_version)

    assert record is not None
    assert record.basis == "backfill"
    assert record.steps == minted.steps
    assert record.variables == minted.variables
    assert record.variables is not None
    assert [
        (dimension.property, dimension.within_set, dimension.values)
        for dimension in record.variables.dimensions or ()
    ] == [("testAxis", ["TestAxisA", "TestAxisB"], [])]


@pytest.mark.parametrize(
    ("declared", "warned"),
    [(family_fixture_fixtures._TWO_MEMBERS, True), (family_fixture_fixtures._ONE_MEMBER, False)],
    ids=["two-reporters", "one-reporter"],
)
def test_a_backfilled_collapse_states_the_reporters_summed_caveat_its_mint_states(
    declared: Any, warned: bool
) -> None:
    """A collapse whose manifest warns `reporters_summed` is backfilled with the flag on its
    sum step and the caveat pointing at it, as its minted record holds them; one whose
    manifest does not holds neither."""
    store = FakeVersionRecordDatasetStore()
    spec_id, sidecar = family_fixture_fixtures._ledger_spec()
    summed = family_fixture._mint(
        family_fixture._ledger_client(declared=declared, version_store=store),
        spec_id=spec_id,
        sidecar=sidecar,
        options={"bundle": False, "groupby": {"by": ["recipient"], "op": "sum"}},
    )
    content_version = summed["content_version"]
    assert ("reporters_summed" in {w["code"] for w in summed["warnings"]}) is warned
    minted = read_record(store, subject_id=spec_id, content_version=content_version)
    assert minted is not None
    for version in version_rows(store, spec_id):
        forget_record(store, subject_id=spec_id, content_version=version)

    assert (
        run_backfill_descriptions(
            store=store,
            artifact_store=FakeArtifactStore(),
            code_index=family_fixture_fixtures._ledger_code_index(declared),
            now=lambda: _BACKFILL_AT,
        )
        == 0
    )
    record = read_record(store, subject_id=spec_id, content_version=content_version)

    assert record is not None and record.basis == "backfill"
    assert record.steps == minted.steps
    assert record.caveats == minted.caveats
    (sum_step,) = [step for step in record.known_steps if step.op == "sum_variables"]
    assert (sum_step.reporters_summed is True) is warned
    assert [
        caveat.step for caveat in record.caveats or [] if caveat.kind == "reporters_summed"
    ] == ([sum_step.id] if warned else [])


@pytest.mark.parametrize(
    ("groupby_recorded", "frame_summed_recorded"),
    [(False, True), (True, True), (True, False)],
    ids=["cut", "cut-with-a-groupby", "unrecorded-cut-with-both-files"],
)
def test_a_party_totals_cut_is_backfilled_from_its_base_without_a_sum_step(
    groupby_recorded: bool, frame_summed_recorded: bool
) -> None:
    """A cut version sums nothing, so its backfilled record keeps its base's steps, as the
    record its mint wrote does. Its record says so (`frame_summed`) even when its files record
    a groupby, as they do when a groupby left the cut frame unchanged. A cut recorded without
    `frame_summed` that links a file minted with no groupby beside the groupby file holds the
    cut frame, as the frames that serve it read it (`recorded_rendering.own_frame_mode`)."""
    client, store, spec_id, sidecar = party_fixture._rig()
    cut = party_fixture._mint(client, spec_id=spec_id, sidecar=sidecar, options=party_fixture._CUT)
    content_version = cut["content_version"]
    (base_version,) = version_rows(store, spec_id) - {content_version}
    minted = read_record(store, subject_id=spec_id, content_version=content_version)
    assert minted is not None
    assert "sum_variables" not in [step.op for step in minted.known_steps]
    for version in version_rows(store, spec_id):
        forget_record(store, subject_id=spec_id, content_version=version)
    if groupby_recorded:
        with store.transaction() as tx:
            (cut_file,) = [
                row
                for row in tx.fetch_all(
                    "SELECT rendering_key, rendering FROM datasets.version_artifact "
                    "WHERE subject_id = %s AND content_version = %s",
                    (spec_id, content_version),
                )
                if row["rendering"].get("without_party_totals") is True
            ]
            if not frame_summed_recorded:
                tx.execute(
                    "UPDATE datasets.version_record SET frame_summed = NULL "
                    "WHERE subject_id = %s AND content_version = %s",
                    (spec_id, content_version),
                )
                tx.execute(
                    "INSERT INTO datasets.version_artifact (subject_id, content_version, "
                    "artifact_digest, rendering_key, rendering, media_type) "
                    "SELECT subject_id, content_version, artifact_digest, %s, rendering, "
                    "media_type FROM datasets.version_artifact "
                    "WHERE subject_id = %s AND content_version = %s AND rendering_key = %s",
                    (
                        "plain-" + cut_file["rendering_key"],
                        spec_id,
                        content_version,
                        cut_file["rendering_key"],
                    ),
                )
            tx.execute(
                "UPDATE datasets.version_artifact SET rendering = %s "
                "WHERE subject_id = %s AND content_version = %s AND rendering_key = %s",
                (
                    {**cut_file["rendering"], "groupby": {"by": ["provider"], "op": "sum"}},
                    spec_id,
                    content_version,
                    cut_file["rendering_key"],
                ),
            )

    assert (
        run_backfill_descriptions(
            store=store,
            artifact_store=FakeArtifactStore(),
            code_index=party_fixture_fixtures._code_index(),
            now=lambda: _BACKFILL_AT,
        )
        == 0
    )
    record = read_record(store, subject_id=spec_id, content_version=content_version)
    base = read_record(store, subject_id=spec_id, content_version=base_version)

    assert record is not None and base is not None
    assert record.basis == "backfill"
    assert record.known_steps == base.known_steps
    assert "sum_variables" not in [step.op for step in record.known_steps]


def test_a_collapse_whose_base_failed_waits_for_a_run_that_backfills_the_base(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A collapse whose base failed earlier in the run gets no stepless record: it is logged
    with both content versions and counted as failed, so the next run derives its sum step
    from the base's record."""
    store = FakeVersionRecordDatasetStore()
    collapsed = mint_family(datasets_client(store, fixture="family"), options=GROUPBY_OPTIONS)
    spec_id, content_version = collapsed["definition"]["spec_id"], collapsed["content_version"]
    minted = read_record(store, subject_id=spec_id, content_version=content_version)
    assert minted is not None
    (base_version,) = version_rows(store, spec_id) - {content_version}
    for version in version_rows(store, spec_id):
        forget_record(store, subject_id=spec_id, content_version=version)

    def failing_base(version: Any, **kwargs: Any) -> Any:
        if version.content_version == base_version:
            raise ValueError("a defect in the base's body")
        return backfill_record(version, **kwargs)

    monkeypatch.setattr(descriptions, "backfill_record", failing_base)
    assert _backfill(store) == 0

    assert read_record(store, subject_id=spec_id, content_version=content_version) is None
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [
        (line["subject_id"], line["content_version"], line["base_content_version"])
        for line in lines
        if line["event"] == "datasets_description_backfill_base_unrecorded"
    ] == [(spec_id, content_version, base_version)]
    assert [
        (line["backfilled"], line["failed"])
        for line in lines
        if line["event"] == "datasets_descriptions_backfilled"
    ] == [(0, 2)]

    monkeypatch.setattr(descriptions, "backfill_record", backfill_record)
    assert _backfill(store) == 0

    record = read_record(store, subject_id=spec_id, content_version=content_version)
    assert record is not None
    assert record.steps == minted.steps
