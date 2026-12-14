"""`maintenance diff-recipes`: each stored recipe computed again on its own root versions, read
from live store SQL and an in-memory bucket, compared with its stored frame, and nothing
written."""

from __future__ import annotations

import copy
import dataclasses
import functools
import gc
import hashlib
import io
import json
import weakref
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest
from dfo_frame_grammar import Frame

from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_apis.datasets.admission import ledger
from dfo_apis.datasets.admission.ledger import CapacityOverCeiling, Reservation
from dfo_apis.datasets.analysis.published import (
    record_published_frame,
    store_published_frame,
    write_frame_recipe,
)
from dfo_apis.datasets.analysis.recipes.forms import form_faults, recipe_hashes
from dfo_apis.datasets.analysis.roots.frame_refs import (
    frame_ref_for,
    frame_ref_under,
)
from dfo_apis.datasets.analysis.roots.source import (
    frame_from_frame_layout,
)
from dfo_apis.datasets.analysis.runner import computing, recording
from dfo_apis.datasets.analysis.runner import requests as analysis
from dfo_apis.datasets.analysis.runner.answers import (
    run_analysis,
)
from dfo_apis.datasets.analysis.runner.computing import (
    compute_analysis,
)
from dfo_apis.datasets.analysis.runner.requests import (
    AnalysisBounds,
    AnalysisRequest,
    AnalysisResult,
    DerivedRoot,
    FrameUnavailable,
    RootExpired,
    RootRenderingUnreadable,
)
from dfo_apis.datasets.doors.computed.publish import (
    held_stored_frame_hash,
)
from dfo_apis.datasets.render.renditions import (
    STATISTICS_MEDIA_TYPE,
    artifact_rendering,
    linked_stored_frame,
)
from dfo_apis.datasets.runtime.config import DEFAULT_FRAME1_DECODE_MAX_BYTES, frame1_decode_fitting
from dfo_apis.datasets.versions.storage.version_store import (
    LiveVersionRecordWriter,
    rendering_key,
    rendering_key_under,
)
from dfo_apis.datasets.wire.models.mint import MintOptions
from dfo_apis.datasets.wire.models.publish import Recipe
from dfo_apis.datasets.wire.records.versions import RENDER_FORMAT, SUM_RULE, ArtifactRecord
from dfo_apis.datasets.wire.refusals.mint import MintBackpressure
from dfo_apis.datasets.wire.refusals.store_errors import DatasetsStoreUnavailable
from dfo_apis.maintenance import frame1_backfill
from dfo_apis.maintenance.cli import (
    main,
)
from dfo_apis.maintenance.recipes import replay as recipe_replay
from dfo_apis.maintenance.recipes import upgrades
from dfo_apis.maintenance.recipes.golden import CASE_FILE, cases
from dfo_apis.maintenance.recipes.replay import StoredRootSource
from dfo_apis.maintenance.recipes.upgrades import (
    run_diff_recipes,
    run_record_recipe_golden,
    stored_recipe_pairs,
)
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.dataset_records.snapshot import StoredArtifactLocation
from dfo_data_tools.materialise.frames.frame_build import build_frame
from dfo_data_tools.materialise.output.formats import (
    FRAME1_MEDIA_TYPE,
    read_canonical_frame,
    write_frame1,
)
from tests.apis.datasets._analysis_doubles import (
    AID,
    AID_V1,
    POPULATION,
    POPULATION_V1,
    FakeRootSource,
    Stores,
    aid_frame,
    dataset,
    population_frame,
    record_frame,
    source,
    step,
    strip_rolling_rule,
)
from tests.apis.datasets._frame_doubles import (
    FRAME1_PAST_DECODE_CAP,
    link_frame1_only,
    record_frame1_size,
    spy_on_requests,
)
from tests.apis.datasets._held_io import refuse_held_transactions
from tests.apis.datasets._render_inputs import PREPARED_AT, SITE
from tests.apis.datasets.analysis.runner.test_normalise_recipes import (
    _FLOW,
    _FRAME_LAYOUT,
    _ROLES,
    _hashes,
    _op,
    _roles_coverage,
    _root,
    _run,
    _store_recipe,
    _store_version,
)

_PER_PERSON = step(
    "quotient_of",
    dataset(AID, AID_V1),
    dataset(POPULATION, POPULATION_V1),
    on={"destination": "place"},
)
_SUMMED = step("aggregate", dataset(AID, AID_V1), group_by=["origin"], aggregation="sum")
_COMPARED = step("compare", dataset(AID, AID_V1), dataset(AID, AID_V1), on=["financingRecipient"])


def _store_root(stores: Stores, spec_id: str, content_version: str, frame: Frame) -> None:
    """Record a root version holding `frame` as its stored frame."""
    record_frame(stores, spec_id=spec_id, content_version=content_version, frame=frame)


def _analysed(stores: Stores, *trees: dict[str, Any]) -> None:
    for tree in trees:
        run_analysis(
            AnalysisRequest.model_validate({"tree": tree}),
            source=source(stores),
            stores=stores.analysis(),
        )


def _diff(stores: Stores) -> tuple[int, list[dict[str, Any]]]:
    report = io.StringIO()
    differs = run_diff_recipes(
        store=stores.store,
        artifact_store=stores.artifact_store,
        report=report,
        now=lambda: stores.now,
    )
    return differs, [json.loads(line) for line in report.getvalue().splitlines()]


def _counts(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    (line,) = [
        json.loads(line)
        for line in capsys.readouterr().out.splitlines()
        if "datasets_recipes_diffed" in line
    ]
    return line


def test_recipes_on_their_own_roots_are_equal(capsys: pytest.CaptureFixture[str]) -> None:
    stores = Stores()
    _store_root(stores, AID, AID_V1, aid_frame())
    _store_root(stores, POPULATION, POPULATION_V1, population_frame())
    _analysed(stores, _PER_PERSON, _COMPARED)

    differs, lines = _diff(stores)

    counts = _counts(capsys)
    assert differs == 0 and lines == []
    assert counts["equal"] == 2
    assert counts["families"]["compare"]["equal"] == 1
    assert counts["families"]["other"]["equal"] == 1


def test_a_match_over_a_root_marked_rendering_shared_is_unproven(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A recipe whose replay matches its stored frame, but which marks a root
    `rendering_shared`, is not signed off as `equal`: that root's recorded options may be
    another request's, so it is listed as `rendering_unproven`, naming the root, with the
    comparison kept, and the run does not count it as differing."""
    stores = Stores()
    _store_root(stores, AID, AID_V1, aid_frame())
    _analysed(stores, _SUMMED)
    ((spec_id, content_version),) = stored_recipe_pairs(stores.store)
    record = stores.recipe_store.read_recipe(spec_id=spec_id, content_version=content_version)
    assert record is not None
    marked = [{**root, "rendering_shared": True} for root in record.body["roots"]]
    with stores.store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.frame_recipe SET recipe = %s "
            "WHERE subject_id = %s AND content_version = %s",
            ({**record.body, "roots": marked}, spec_id, content_version),
        )

    differs, (line,) = _diff(stores)

    assert (differs, line["outcome"]) == (0, "rendering_unproven")
    assert line["computed"] == line["stored"]
    assert f"{AID}@{AID_V1}" in line["detail"]
    assert _counts(capsys)["rendering_unproven"] == 1


def test_a_root_whose_stored_frame_changed_differs(capsys: pytest.CaptureFixture[str]) -> None:
    stores = Stores()
    _store_root(stores, AID, AID_V1, aid_frame(scale=2.0))
    _store_root(stores, POPULATION, POPULATION_V1, population_frame())
    _analysed(stores, _PER_PERSON)

    differs, lines = _diff(stores)

    assert differs == 1
    (line,) = lines
    assert line["outcome"] == "differs" and line["family"] == "other"
    assert line["stored"]["output_digest"] != line["computed"]["output_digest"]
    assert _counts(capsys)["severity"] == "ERROR"


def test_a_recipe_whose_rolling_entry_does_not_parse_is_unreadable_by_its_verdict(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The verdict reads such a body as no recipe the runner walks (`body_unreadable`), so the
    replay refuses it as a run storing nothing does, fails nothing, and sorts it by its verbs."""
    stores = Stores()
    tree = step(
        "growth",
        dataset(AID, AID_V1),
        entity_by=["destination"],
        window_start={"anchor": "latest", "offset": -1},
        window_end={"anchor": "latest", "offset": 0},
    )
    ref = run_analysis(
        AnalysisRequest.model_validate({"tree": tree}),
        source=source(stores),
        stores=stores.analysis(),
    ).evaluation.ref
    strip_rolling_rule(stores, spec_id=ref.spec_id, content_version=ref.content_version)

    differs, lines = _diff(stores)

    assert differs == 0
    (line,) = lines
    assert (line["spec_id"], line["outcome"], line["family"]) == (
        ref.spec_id,
        "roots_unreadable",
        "other",
    )
    assert _counts(capsys)["roots_unreadable"] == 1


def test_a_recipe_holding_no_roots_is_unreadable_by_its_verdict(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A body without `roots` is no recipe the runner walks, so the replay counts it
    `roots_unreadable` (`body_unreadable`) and fails nothing."""
    stores = Stores()
    _store_root(stores, AID, AID_V1, aid_frame())
    _analysed(stores, _SUMMED)
    ((spec_id, content_version),) = stored_recipe_pairs(stores.store)
    record = stores.recipe_store.read_recipe(spec_id=spec_id, content_version=content_version)
    assert record is not None
    rootless = {key: value for key, value in record.body.items() if key != "roots"}
    with stores.store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.frame_recipe SET recipe = %s "
            "WHERE subject_id = %s AND content_version = %s",
            (rootless, spec_id, content_version),
        )

    differs, (line,) = _diff(stores)

    assert differs == 0
    assert (line["outcome"], line["detail"], line["family"]) == (
        "roots_unreadable",
        "body_unreadable",
        "other",
    )
    assert _counts(capsys)["roots_unreadable"] == 1


def test_a_root_no_longer_stored_is_unreadable(capsys: pytest.CaptureFixture[str]) -> None:
    stores = Stores()
    _store_root(stores, AID, AID_V1, aid_frame())
    _analysed(stores, _PER_PERSON)

    differs, lines = _diff(stores)

    assert differs == 0
    assert [line["outcome"] for line in lines] == ["roots_unreadable"]
    assert _counts(capsys)["roots_unreadable"] == 1


@pytest.mark.parametrize("gone", ["past-retention", "bytes-gone"])
def test_a_stored_frame_past_retention_is_unreadable(
    capsys: pytest.CaptureFixture[str], gone: str
) -> None:
    """A stored frame no longer held is unreadable, whether its records say so before the
    recipe is computed or its bytes are found gone after it was."""
    stores = Stores()
    _store_root(stores, AID, AID_V1, aid_frame())
    _store_root(stores, POPULATION, POPULATION_V1, population_frame())
    _analysed(stores, _PER_PERSON)
    if gone == "past-retention":
        stores.now += timedelta(days=31)
    else:
        [(spec_id, content_version)] = upgrades.stored_recipe_pairs(stores.store)
        location = StoredRootSource(
            snapshot_reader=stores.snapshot_reader,
            artifact_store=stores.artifact_store,
            recipes=stores.recipe_store,
            now=lambda: stores.now,
            frame1_max_bytes=DEFAULT_FRAME1_DECODE_MAX_BYTES,
        ).locate_output(spec_id=spec_id, content_version=content_version)
        assert location is not None
        for bucket in stores.gcs.buckets.values():
            bucket.objects.pop(location.object_name, None)

    differs, lines = _diff(stores)

    assert differs == 0
    assert [(line["outcome"], line["stored"], line["computed"]) for line in lines] == [
        ("frame_unreadable", None, None)
    ]
    assert _counts(capsys)["frame_unreadable"] == 1


@pytest.mark.parametrize(
    ("held_as", "size", "outcome"),
    [
        pytest.param("root", "past-serving-cap", "equal", id="root-within-job-budget"),
        pytest.param("root", "past-job-budget", "over_job_budget", id="root-past-job-budget"),
        pytest.param("stored", "past-job-budget", "over_job_budget", id="stored-past-job-budget"),
    ],
)
def test_a_frame1_document_is_read_within_the_job_budget(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    held_as: str,
    size: str,
    outcome: str,
) -> None:
    """A root or stored frame held as a frame1 document is bounded by the largest document
    whose decode fits the job's budget (`maintenance._job_budget_bytes`), so one past the
    serving decode cap replays. One past the job's bound refuses before it is requested: the
    replay compares nothing and reports `over_job_budget`, which every run refuses alike, so
    it fails nothing and the line is at `WARNING`."""
    stores = Stores()
    _store_root(stores, AID, AID_V1, aid_frame())
    _store_root(stores, POPULATION, POPULATION_V1, population_frame())
    _analysed(stores, _PER_PERSON)
    budget = frame1_backfill.job_budget_bytes()
    bound = frame1_decode_fitting(budget)
    assert bound >= FRAME1_PAST_DECODE_CAP
    [(spec_id, content_version)] = upgrades.stored_recipe_pairs(stores.store)
    pair = (AID, AID_V1) if held_as == "root" else (spec_id, content_version)
    digest = link_frame1_only(
        stores.store, stores.artifact_store, subject_id=pair[0], content_version=pair[1]
    )
    recorded = FRAME1_PAST_DECODE_CAP if size == "past-serving-cap" else bound + 1
    record_frame1_size(stores.store, digest=digest, size_bytes=recorded)
    requested = spy_on_requests(monkeypatch, stores.artifact_store, digest=digest)

    found, lines = _diff(stores)

    counts = _counts(capsys)
    assert found == 0
    assert counts[outcome] == 1
    if outcome == "equal":
        assert lines == [] and counts["severity"] == "INFO"
        assert requested
        return
    (line,) = lines
    assert (line["outcome"], line["computed"]) == ("over_job_budget", None)
    assert line["detail"].startswith(f"bytes: {recorded} past {bound}, job budget {budget}: ")
    assert counts["severity"] == "WARNING"
    assert requested == []


@pytest.mark.parametrize(
    ("bound", "outcome", "differs"),
    [
        pytest.param("root_rows", "over_ceiling", 0, id="root-rows-over-ceiling"),
        pytest.param("output_rows", "differs", 1, id="output-rows-differs"),
    ],
)
def test_a_row_cap_refusal_is_over_ceiling_unless_the_output_outgrew_the_stored_one(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    bound: str,
    outcome: str,
    differs: int,
) -> None:
    """Roots past the root-row cap refuse before anything is compared. An output past the rows
    the publish door stores differs, since the stored output was published under that cap."""
    stores = Stores()
    _store_root(stores, AID, AID_V1, aid_frame())
    _store_root(stores, POPULATION, POPULATION_V1, population_frame())
    _analysed(stores, _PER_PERSON)
    if bound == "root_rows":
        monkeypatch.setattr(
            recipe_replay,
            "compute_analysis",
            functools.partial(compute_analysis, bounds=AnalysisBounds(max_root_rows=1)),
        )
    else:
        monkeypatch.setattr(computing, "PUBLISH_MAX_ROWS", 1)
        monkeypatch.setattr(recording, "PUBLISH_MAX_ROWS", 1)

    found, lines = _diff(stores)

    assert found == differs
    (line,) = lines
    assert (line["outcome"], line["computed"]) == (outcome, None)
    assert line["detail"].startswith(f"analysis_{bound}: ")
    assert _counts(capsys)[outcome] == 1


@pytest.mark.parametrize(
    ("failure", "outcome"),
    [
        pytest.param(MintBackpressure(), "unavailable", id="backpressure"),
        pytest.param(DatasetsStoreUnavailable("store down"), "unavailable", id="store-down"),
        pytest.param(
            CapacityOverCeiling("past the cap", ceiling_kind="bytes", count=2, cap=1),
            "over_job_budget",
            id="capacity",
        ),
        pytest.param(RuntimeError("a defect"), "differs", id="defect"),
    ],
)
def test_a_run_that_cannot_compute_now_is_unavailable_and_a_defect_differs(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    failure: Exception,
    outcome: str,
) -> None:
    """Backpressure or a store that failed says nothing about the recipe and a rerun can get
    past it, so it counts as `unavailable`. A failure of any other kind is a fault in the
    runner and differs. Either fails the task: a run whose every recipe was unavailable
    compared nothing, so it exits non-zero at `ERROR` as a difference does. A refusal for
    capacity under the job's budget refuses every run alike, so it counts as
    `over_job_budget` and fails nothing, at `WARNING`."""
    stores = Stores()
    _store_root(stores, AID, AID_V1, aid_frame())
    _store_root(stores, POPULATION, POPULATION_V1, population_frame())
    _analysed(stores, _PER_PERSON)

    def failing(*args: object, **kwargs: object) -> object:
        raise failure

    monkeypatch.setattr(recipe_replay, "compute_analysis", failing)

    found, lines = _diff(stores)

    (line,) = lines
    assert (line["outcome"], line["computed"]) == (outcome, None)
    fails = outcome != "over_job_budget"
    assert found == int(fails)
    counts = _counts(capsys)
    assert [counts[name] for name in ("unavailable", "differs", "over_job_budget")] == [
        int(outcome == name) for name in ("unavailable", "differs", "over_job_budget")
    ]
    assert (counts["equal"], counts["severity"]) == (0, "ERROR" if fails else "WARNING")


@pytest.mark.parametrize("command", ["diff-recipes", "record-recipe-golden"])
def test_every_frame_a_maintenance_replay_holds_is_reserved_and_freed_before_release(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, command: str
) -> None:
    """Each stored frame and root a replay or a recorded case reads is read under a ledger
    reservation, the frames read and the frame computed are unreachable when it is given
    back, and no record is read or written under it (`refuse_held_transactions`). A replay
    holds twice, once to compute and once to read the stored frame; a recorded case once."""
    stores = Stores()
    _store_root(stores, AID, AID_V1, aid_frame())
    _store_root(stores, POPULATION, POPULATION_V1, population_frame())
    _analysed(stores, _PER_PERSON, _COMPARED)
    alive: list[weakref.ref[object]] = []
    held_at_read: list[bool] = []
    alive_at_release: list[int] = []

    def watched(read: Any) -> Any:
        def reading(*args: Any, **kwargs: Any) -> Any:
            held_at_read.append(ledger.held_reservation_var.get() is not None)
            frame = read(*args, **kwargs)
            if frame is not None:
                alive.append(weakref.ref(frame))
            return frame

        return reading

    class Tracked(computing.Computed):
        def __init__(self, **fields: Any) -> None:
            super().__init__(**fields)
            alive.append(weakref.ref(self))

    release = Reservation.release

    def recorded(reservation: Reservation) -> None:
        gc.collect()
        alive_at_release.append(sum(ref() is not None for ref in alive))
        release(reservation)

    for name in ("read", "read_output"):
        monkeypatch.setattr(StoredRootSource, name, watched(getattr(StoredRootSource, name)))
    monkeypatch.setattr(computing, "Computed", Tracked)
    monkeypatch.setattr(recording, "Computed", Tracked)
    monkeypatch.setattr(Reservation, "release", recorded)
    refused = refuse_held_transactions(monkeypatch)

    if command == "diff-recipes":
        assert _diff(stores)[0] == 0
    else:
        run_record_recipe_golden(
            store=stores.store,
            artifact_store=stores.artifact_store,
            out=tmp_path,
            limit=10,
            max_bytes=10_000_000,
            origin="synthetic",
            now=lambda: stores.now,
        )
        assert len(list(tmp_path.glob("*/case.json"))) == 2

    assert alive
    assert held_at_read
    assert all(held_at_read), held_at_read
    assert refused == []
    assert alive_at_release == [0] * (4 if command == "diff-recipes" else 2)


def _objects(stores: Stores) -> dict[str, dict[str, bytes]]:
    return {name: dict(bucket.objects) for name, bucket in stores.gcs.buckets.items()}


def test_a_diff_writes_to_no_store(capsys: pytest.CaptureFixture[str]) -> None:
    """A diff that reads changed and missing roots changes no database row and no object."""
    stores = Stores()
    _store_root(stores, AID, AID_V1, aid_frame(scale=2.0))
    _analysed(stores, _PER_PERSON, _SUMMED)
    changes, objects = stores.store.total_changes, _objects(stores)

    differs, lines = _diff(stores)

    assert differs == 1
    assert sorted(line["outcome"] for line in lines) == ["differs", "roots_unreadable"]
    assert stores.store.total_changes == changes
    assert _objects(stores) == objects


def test_the_command_exits_non_zero_when_a_recipe_differs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    seen: dict[str, Any] = {}

    def run(task: str, job: Any) -> int:
        seen["task"] = task
        seen["report"] = job.keywords["report"].name
        return 1

    monkeypatch.setattr("dfo_apis.maintenance.upkeep.run_over_artifacts", run)
    monkeypatch.setattr("dfo_apis.maintenance.descriptions.run_over_artifacts", run)
    monkeypatch.setattr("dfo_apis.maintenance.frame1_backfill.run_over_artifacts", run)
    monkeypatch.setattr("dfo_apis.maintenance.frame_facts_backfills.run_over_artifacts", run)
    monkeypatch.setattr("dfo_apis.maintenance.recipes.upgrades.run_over_artifacts", run)
    report = tmp_path / "diff.jsonl"

    assert main(["diff-recipes", "--report", str(report)]) == 1
    assert seen == {"task": "diff-recipes", "report": str(report)}


def _roots_swapped(node: Any) -> Any:
    """`node` with root indices 0 and 1 swapped."""
    if isinstance(node, dict):
        if "root" in node:
            return {**node, "root": 1 - node["root"]}
        return {key: _roots_swapped(value) for key, value in node.items()}
    if isinstance(node, list):
        return [_roots_swapped(value) for value in node]
    return node


def test_a_recipe_storing_its_roots_in_another_order_is_equal(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The run numbers its roots in its own order, so a stored root is matched to the root the
    run read by its record, not by its index."""
    stores = Stores()
    _store_root(stores, AID, AID_V1, aid_frame())
    _store_root(stores, POPULATION, POPULATION_V1, population_frame())
    _analysed(stores, _PER_PERSON)
    with stores.store.transaction() as tx:
        row = tx.fetch_one("SELECT recipe FROM datasets.frame_recipe", ())
        assert row is not None
        recipe = dict(row["recipe"])  # ty: ignore[no-matching-overload] -- the fake decodes JSON
        recipe["roots"].reverse()
        recipe["tree"] = _roots_swapped(recipe["tree"])
        tx.execute("UPDATE datasets.frame_recipe SET recipe = %s", (json.dumps(recipe),))

    differs, lines = _diff(stores)

    assert lines == []
    assert differs == 0
    assert _counts(capsys)["equal"] == 1


def test_a_counted_copy_of_a_root_matches_the_root_the_run_merged_it_into(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A run merges two stored roots alike in the members the runner records
    (`recipe_store.root_merge_key`) and keeps the first; the second, a copy carrying a mint
    record's `stat_var_count`, still matches the root the run read, so the replay is equal."""
    stores = Stores()
    _store_root(stores, AID, AID_V1, aid_frame())
    _analysed(stores, _COMPARED)
    ((spec_id, content_version),) = stored_recipe_pairs(stores.store)
    record = stores.recipe_store.read_recipe(spec_id=spec_id, content_version=content_version)
    assert record is not None
    body = copy.deepcopy(dict(record.body))
    (root,) = body["roots"]
    body["roots"] = [root, {**root, "stat_var_count": 3}]
    (second,) = [slot for slot in body["tree"]["inputs"] if slot != "frame_ref"]
    body["tree"]["inputs"][second]["root"] = 1
    with stores.store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.frame_recipe SET recipe = %s "
            "WHERE subject_id = %s AND content_version = %s",
            (body, spec_id, content_version),
        )

    differs, lines = _diff(stores)

    assert (differs, lines) == (0, [])
    assert _counts(capsys)["equal"] == 1


_PURPOSE = "stat_var_crsPurpose"
_LABEL_CELL, _DCID_CELL = "Basic education", "dcid:CRS_11220"
_PURPOSE_ROOT = {"spec_id": AID, "content_version": AID_V1, "rendering": {"columns": [_PURPOSE]}}


def _purpose_file(cell: str) -> bytes:
    """A frame-layout file of two recipients, Kenya's purpose cell holding `cell`."""
    rows = [
        {
            "stat_var": "dcid:Amount_ODA",
            "financingRecipient": recipient,
            _PURPOSE: purpose,
            "time_period": "2022",
            "value": value,
            "unit": "USDollar",
        }
        for recipient, purpose, value in (("country/KEN", cell, 10.0), ("country/NGA", "x", 20.0))
    ]
    sink = io.BytesIO()
    pq.write_table(build_frame(role_keys=["financingRecipient", _PURPOSE], rows=rows).table, sink)
    return sink.getvalue()


def _link_purpose_file(stores: Stores, cell: str, *, render_format: str | None) -> str:
    """Link the file of `cell` to the aid version under the key of `render_format`, first seen
    one hour after the last file, so a later link is the newer file, and return its digest."""
    return _link_file(
        stores, _purpose_file(cell), options={"columns": [_PURPOSE]}, render_format=render_format
    )


def _link_file(
    stores: Stores, data: bytes, *, options: dict[str, Any], render_format: str | None
) -> str:
    """Link `data` to the aid version as the frame-layout file of the mint `options` under the
    key of `render_format`, first seen one hour after the last file, and return its digest."""
    stores.now += timedelta(hours=1)
    stored = stores.artifact_store.put(data, tier=Tier.working)
    rendering = artifact_rendering(
        MintOptions.model_validate({**_FRAME_LAYOUT, **options}), site=SITE
    )
    LiveVersionRecordWriter(store=stores.store, now=lambda: stores.now).record_artifact(
        subject_id=AID,
        content_version=AID_V1,
        artifact=ArtifactRecord(
            artifact_digest=stored.digest, rendering=rendering, media_type=STATISTICS_MEDIA_TYPE
        ),
    )
    with stores.store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.version_artifact SET rendering_key = %s WHERE artifact_digest = %s",
            (_link_key(rendering, render_format=render_format), stored.digest),
        )
        tx.execute(
            "UPDATE datasets.artifact_inventory SET created_at = %s WHERE artifact_digest = %s",
            (stores.now, stored.digest),
        )
    return stored.digest


def _link_key(rendering: dict[str, object], *, render_format: str | None) -> str:
    """The key `rendering` is linked under in `render_format`, or for `None` the key a
    frame-layout file was linked under before its key carried a render format: the SHA-256 of
    its sorted JSON."""
    if render_format is None:
        return hashlib.sha256(json.dumps(rendering, sort_keys=True).encode()).hexdigest()
    if render_format == RENDER_FORMAT:
        return rendering_key(rendering)
    return rendering_key_under(
        rendering, None, render_format=render_format, sum_rule=None, party_roles=None
    )


_EARLIER_FORMAT = "axis_dcid"
"""The render format frame-layout files were written in before `RENDER_FORMAT`."""


class _FormatNamedSource(FakeRootSource):
    """`FakeRootSource` naming a root with columns as `analysis_roots.frame_ref_under` names it
    under `render_format`, or, given `artifact_digest`, as data-mcp names it by the digest of
    the file it read, recording the digest."""

    def __init__(
        self, *, render_format: str | None, artifact_digest: str | None = None, **held: Any
    ) -> None:
        super().__init__(**held)
        self.render_format = render_format
        self.artifact_digest = artifact_digest

    def resolve(self, root, *, latest, trace_id, path_words=None):
        resolved = super().resolve(root, latest=latest, trace_id=trace_id, path_words=path_words)
        options = resolved.record["options"]
        frame = frame_ref_under(
            spec_id=resolved.dataset.spec_id,
            content_version=resolved.dataset.content_version,
            columns=options.get("columns") or (),
            groupby=None,
            without_party_totals=False,
            enrichment_stamp=None,
            render_format=self.render_format,
            sum_rule=None,
        )
        record = {**resolved.record, "frame": frame.model_dump()}
        if self.artifact_digest is not None:
            preimage = f"{frame.content_version}:{self.artifact_digest}".encode()
            frame = frame.model_copy(
                update={"content_version": f"cv_{hashlib.sha256(preimage).hexdigest()[:32]}"}
            )
            record = {
                **record,
                "frame": frame.model_dump(),
                "artifact_digest": self.artifact_digest,
            }
        return dataclasses.replace(resolved, frame=frame, record=record)


def _purpose_recipe(
    stores: Stores, cell: str, *, render_format: str | None, artifact_digest: str | None = None
) -> AnalysisResult:
    """Store the recipe of a filter keeping the purpose `cell` over the aid root read with its
    purpose column, as a run named under `render_format`, or by `artifact_digest`, reading the
    file of `cell` stores it."""
    held = _FormatNamedSource(
        render_format=render_format,
        artifact_digest=artifact_digest,
        frames={(AID, AID_V1): frame_from_frame_layout(_purpose_file(cell))},
        newest={AID: AID_V1},
        recipes=stores.recipe_store,
    )
    keep = {
        "verb": "filter",
        "arguments": {
            "predicates": [{"kind": "category_match", "column": _PURPOSE, "values": [cell]}]
        },
        "inputs": {"data": _PURPOSE_ROOT},
    }
    return run_analysis(
        AnalysisRequest.model_validate({"tree": keep}), source=held, stores=stores.analysis()
    )


@pytest.mark.parametrize(
    ("cell", "render_format"),
    [
        pytest.param(_LABEL_CELL, None, id="label-cells-before-the-format"),
        pytest.param(_DCID_CELL, RENDER_FORMAT, id="dcid-cells-under-the-format"),
    ],
)
def test_a_root_reads_the_file_of_the_format_its_frame_names_with_both_held(
    capsys: pytest.CaptureFixture[str], cell: str, render_format: str | None
) -> None:
    """With a label-cell file linked before frame-layout keys carried a format and a newer
    dcid-cell file linked under `RENDER_FORMAT`, each recipe reads the file its frame pair
    names, so its predicate keeps the row it kept when it was stored."""
    stores = Stores()
    _store_root(stores, AID, AID_V1, aid_frame())
    _link_purpose_file(stores, _LABEL_CELL, render_format=None)
    _link_purpose_file(stores, _DCID_CELL, render_format=RENDER_FORMAT)
    stored = _purpose_recipe(stores, cell, render_format=render_format)

    differs, lines = _diff(stores)

    assert stored.evaluation.summary["rows"] == 1
    assert (differs, lines) == (0, [])
    assert _counts(capsys)["equal"] == 1


def test_a_root_named_under_an_earlier_format_reads_the_file_of_that_format(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A recipe recorded before a format change names its frame under the format its file was
    written in. With that file and a newer one under `RENDER_FORMAT` held, it reads its own, so
    its predicate keeps the row it kept when it was stored."""
    stores = Stores()
    _store_root(stores, AID, AID_V1, aid_frame())
    _link_purpose_file(stores, _LABEL_CELL, render_format=_EARLIER_FORMAT)
    _link_purpose_file(stores, _DCID_CELL, render_format=RENDER_FORMAT)
    stored = _purpose_recipe(stores, _LABEL_CELL, render_format=_EARLIER_FORMAT)

    differs, lines = _diff(stores)

    assert stored.evaluation.summary["rows"] == 1
    assert (differs, lines) == (0, [])
    assert _counts(capsys)["equal"] == 1


@pytest.mark.parametrize(
    ("render_format", "unreadable"),
    [
        pytest.param(None, RootExpired, id="its-format-s-file-gone"),
        pytest.param(_EARLIER_FORMAT, RootExpired, id="an-earlier-format-s-file-gone"),
        pytest.param("another_format", RootRenderingUnreadable, id="a-format-not-read"),
    ],
)
def test_a_root_whose_format_s_file_is_not_held_is_unreadable(
    capsys: pytest.CaptureFixture[str],
    render_format: str | None,
    unreadable: type[FrameUnavailable],
) -> None:
    """A recipe whose frame pair names a format with no file held, or a format this build does
    not read, is unreadable, though a file of its rendering in `RENDER_FORMAT` is held."""
    stores = Stores()
    _store_root(stores, AID, AID_V1, aid_frame())
    _link_purpose_file(stores, _DCID_CELL, render_format=RENDER_FORMAT)
    stored = _purpose_recipe(stores, _LABEL_CELL, render_format=render_format).evaluation.ref

    differs, lines = _diff(stores)

    assert differs == 0
    assert [line["outcome"] for line in lines] == ["roots_unreadable"]
    assert _counts(capsys)["roots_unreadable"] == 1
    replay = StoredRootSource(
        snapshot_reader=stores.snapshot_reader,
        artifact_store=stores.artifact_store,
        recipes=stores.recipe_store,
        now=lambda: stores.now,
        frame1_max_bytes=DEFAULT_FRAME1_DECODE_MAX_BYTES,
    )
    tree = DerivedRoot(spec_id=stored.spec_id, content_version=stored.content_version)
    with pytest.raises(unreadable):
        compute_analysis(AnalysisRequest(tree=tree), source=replay)


@pytest.mark.parametrize("rendering_alone", [False, True], ids=["file-stated", "rendering-alone"])
@pytest.mark.parametrize("cell", [_LABEL_CELL, _DCID_CELL])
def test_a_digest_named_root_reads_the_file_of_its_digest_with_both_held(
    capsys: pytest.CaptureFixture[str], cell: str, rendering_alone: bool
) -> None:
    """A root record carrying `artifact_digest`, its frame named by that digest as data-mcp
    names it, reads the file holding those bytes, the older or the newer, so its predicate keeps
    the row it kept when it was stored. A record whose options state the rendering alone reads
    the frame-layout Parquet file the route's request defaults them to."""
    stores = Stores()
    _store_root(stores, AID, AID_V1, aid_frame())
    digests = {
        _LABEL_CELL: _link_purpose_file(stores, _LABEL_CELL, render_format=None),
        _DCID_CELL: _link_purpose_file(stores, _DCID_CELL, render_format=RENDER_FORMAT),
    }
    stored = _purpose_recipe(stores, cell, render_format=None, artifact_digest=digests[cell])
    if rendering_alone:
        # A version 1 data-mcp row: its root options state the columns alone.
        with stores.store.transaction() as tx:
            row = tx.fetch_one("SELECT recipe FROM datasets.frame_recipe", ())
            assert row is not None
            recipe = dict(row["recipe"])  # ty: ignore[no-matching-overload] -- the fake decodes JSON
            recipe["schema_version"] = 1
            recipe["roots"] = [
                {**root, "options": {"columns": root["options"]["columns"]}}
                for root in recipe["roots"]
            ]
            tx.execute("UPDATE datasets.frame_recipe SET recipe = %s", (json.dumps(recipe),))

    differs, lines = _diff(stores)

    assert stored.evaluation.summary["rows"] == 1
    assert (differs, lines) == (0, [])
    assert _counts(capsys)["equal"] == 1


def test_a_digest_named_root_whose_file_is_gone_is_unreadable(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A root record whose `artifact_digest` names a file the version no longer links is
    unreadable as expired, though a file of its rendering is held."""
    stores = Stores()
    _store_root(stores, AID, AID_V1, aid_frame())
    _link_purpose_file(stores, _DCID_CELL, render_format=RENDER_FORMAT)
    gone = stores.artifact_store.put(_purpose_file(_LABEL_CELL), tier=Tier.working).digest
    stored = _purpose_recipe(
        stores, _LABEL_CELL, render_format=None, artifact_digest=gone
    ).evaluation.ref

    differs, lines = _diff(stores)

    assert differs == 0
    assert [line["outcome"] for line in lines] == ["roots_unreadable"]
    assert _counts(capsys)["roots_unreadable"] == 1
    replay = StoredRootSource(
        snapshot_reader=stores.snapshot_reader,
        artifact_store=stores.artifact_store,
        recipes=stores.recipe_store,
        now=lambda: stores.now,
        frame1_max_bytes=DEFAULT_FRAME1_DECODE_MAX_BYTES,
    )
    tree = DerivedRoot(spec_id=stored.spec_id, content_version=stored.content_version)
    with pytest.raises(RootExpired):
        compute_analysis(AnalysisRequest(tree=tree), source=replay)


@pytest.mark.parametrize("sum_rule", [None, SUM_RULE], ids=["before-the-rule", "under-the-rule"])
def test_a_summed_root_reads_the_file_of_the_sum_rule_its_frame_names(
    sum_rule: str | None,
) -> None:
    """With a summed file linked before keys carried a sum rule and a newer one linked under
    `SUM_RULE`, a recipe's summed root reads the file of the rule its frame pair names, which
    added the sums it read when it was stored."""
    options = {
        "format": "parquet",
        "bundle": False,
        "layout": "frame",
        "columns": [_PURPOSE],
        "groupby": {"by": ["time_period"], "op": "sum"},
    }
    rendering = artifact_rendering(MintOptions.model_validate(options), site=recipe_replay.NO_SITE)
    held_at = datetime(2026, 1, 1, tzinfo=UTC)

    def linked(rule: str | None, digest: str, age: timedelta) -> StoredArtifactLocation:
        return StoredArtifactLocation(
            artifact_digest=digest,
            rendering_key=rendering_key_under(
                rendering, None, render_format=RENDER_FORMAT, sum_rule=rule, party_roles=None
            ),
            rendering=rendering,
            media_type="application/vnd.apache.parquet",
            size_bytes=1,
            created_at=held_at - age,
            stored_at=held_at - age,
            tier="working",
            bucket="b",
            object_name=digest,
        )

    files = [linked(None, "a" * 64, timedelta(days=2)), linked(SUM_RULE, "b" * 64, timedelta())]
    named = {
        "spec_id": AID,
        "content_version": AID_V1,
        "columns": [_PURPOSE],
        "groupby": options["groupby"],
        "enrichment_stamp": None,
    }
    frame = (
        frame_ref_for(**named)
        if sum_rule is not None
        else frame_ref_under(
            **named, without_party_totals=False, render_format=RENDER_FORMAT, sum_rule=None
        )
    )
    record = {
        "frame": frame.model_dump(),
        "dataset": {"spec_id": AID, "content_version": AID_V1},
        "options": options,
    }

    read = recipe_replay.recorded_file(record, files)

    assert read is not None
    assert read.artifact_digest == ("b" if sum_rule is not None else "a") * 64


_LABEL_ONLY = ["financingRecipient_label"]
_GOLDEN_CASES = cases(Path(__file__).parents[2] / "fixtures" / "analysis_golden")


def _label_file() -> bytes:
    """A frame-layout file of two recipients holding their labels, as a mint asked for the
    recipient label alone writes it."""
    rows = [
        {
            "stat_var": "dcid:Amount_ODA",
            "financingRecipient": recipient,
            "financingRecipient_label": label,
            "origin": "country/DEU",
            "time_period": "2022",
            "value": value,
            "unit": "USDollar",
        }
        for recipient, label, value in (
            ("country/KEN", "Kenya", 10.0),
            ("country/NGA", "Nigeria", 20.0),
        )
    ]
    sink = io.BytesIO()
    frame = build_frame(
        role_keys=["financingRecipient", "financingRecipient_label", "origin"], rows=rows
    )
    pq.write_table(frame.table, sink)
    return sink.getvalue()


def _label_only_body(stores: Stores) -> tuple[FrameRef, Frame, dict[str, Any]]:
    """Run a sum over the aid root read with the recipient label alone, and return its pair, its
    frame, and the recipe data-mcp's publish path sent for it at schema version 1: its root the
    mint record it copied, the frame named by the digest of the label-only file it read."""
    # A mint's version, whose coverage gives the sweep its flow roles.
    _store_version(stores, AID, AID_V1, _roles_coverage(_ROLES[_FLOW]))
    data = _label_file()
    digest = _link_file(stores, data, options={"columns": _LABEL_ONLY}, render_format=None)
    held = _FormatNamedSource(
        render_format=None,
        artifact_digest=digest,
        frames={(AID, AID_V1): frame_from_frame_layout(data)},
        newest={AID: AID_V1},
        recipes=stores.recipe_store,
    )
    root = {**dataset(AID, AID_V1), "rendering": {"columns": _LABEL_ONLY}}
    tree = step("aggregate", root, aggregation="sum", group_by=["financingRecipient"])
    evaluation = run_analysis(
        AnalysisRequest.model_validate({"tree": tree}), source=held, stores=stores.analysis()
    ).evaluation
    ref = evaluation.ref
    stored = stores.recipe_store.read_recipe(
        spec_id=ref.spec_id, content_version=ref.content_version
    )
    assert stored is not None
    roots = [
        {**root, "stat_var_count": 2, "rendering_shared": False} for root in stored.body["roots"]
    ]
    body = {
        key: value
        for key, value in {**stored.body, "schema_version": 1, "roots": roots}.items()
        if key not in ("normal_form_hash", "replay_key")
    }
    normal, key = _hashes(body)
    # The run frees its frame once stored, so the frame is the one it stored at the pair.
    frame = linked_stored_frame(
        stores.snapshot_reader.read_artifact_locations(ref.spec_id, ref.content_version),
        artifact_store=stores.artifact_store,
        now=stores.now,
    )
    assert frame is not None
    return ref, frame, {**body, "normal_form_hash": normal, "replay_key": key}


def _copied_label_only_recipe(stores: Stores) -> tuple[str, str]:
    """Store, at schema version 1, the recipe of `_label_only_body`. Return its pair."""
    ref, _, body = _label_only_body(stores)
    _store_recipe(stores, ref.spec_id, ref.content_version, body)
    return ref.spec_id, ref.content_version


def _put(stores: Stores, ref: FrameRef, frame: Frame, recipe: Recipe) -> None:
    """Send `recipe` as the recipe route does (`PUT .../recipe`)."""
    write_frame_recipe(
        recipe_store=stores.recipe_store,
        spec_id=ref.spec_id,
        content_version=ref.content_version,
        recipe=recipe,
    )


def _publish(stores: Stores, ref: FrameRef, frame: Frame, recipe: Recipe) -> None:
    """Send `recipe` with its frame as the publish door does
    (`POST /api/datasets/frames/publish`): store the frame, then record it."""
    stored = store_published_frame(
        frame=frame,
        spec_id=ref.spec_id,
        content_version=ref.content_version,
        artifact_store=stores.artifact_store,
        site=SITE,
        prepared_at=PREPARED_AT,
    )
    record_published_frame(
        stored,
        input_content_versions=[AID_V1],
        snapshot_reader=stores.snapshot_reader,
        version_writer=stores.version_writer,
        stored_frame_hash=held_stored_frame_hash(
            ledger=None, wait_seconds=0.0, artifact_store=stores.artifact_store, now=PREPARED_AT
        ),
        recipe=recipe,
        recipe_store=stores.recipe_store,
    )


@pytest.mark.parametrize("send", [_put, _publish], ids=["recipe-route", "publish-door"])
def test_a_version_1_recipe_is_stored_in_the_form_the_sweep_writes(
    send: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    """A version 1 recipe sent through a storing route is stored as the sweep would write it:
    at version 2, its copied label-only root widened with the options it was read with kept in
    `read_options`, under the hashes of that form, and archived replay reads the file it read."""
    stores = Stores()
    ref, frame, body = _label_only_body(stores)
    with stores.store.transaction() as tx:
        tx.execute(
            "DELETE FROM datasets.frame_recipe WHERE subject_id = %s AND content_version = %s",
            (ref.spec_id, ref.content_version),
        )

    send(stores, ref, frame, Recipe.model_validate(body))

    stored = stores.recipe_store.read_recipe(
        spec_id=ref.spec_id, content_version=ref.content_version
    )
    assert stored is not None
    assert stored.body["schema_version"] == 2
    assert form_faults(stored.body) == []
    assert (stored.normal_form_hash, stored.replay_key) == recipe_hashes(stored.body)
    (root,) = stored.body["roots"]
    assert root["read_options"] == {**_FRAME_LAYOUT, "columns": _LABEL_ONLY}
    assert _run(stores) == 0
    capsys.readouterr()
    assert _diff(stores) == (0, [])
    counts = _counts(capsys)
    assert counts["equal"] == 1
    assert counts["read_options_recipes"] == {
        **dict.fromkeys(counts["read_options_recipes"], 0),
        "equal": 1,
    }


def test_a_swept_label_only_copy_replays_on_the_file_it_read(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The sweep widens a copied flow root asking for the recipient label alone to the flow
    enrichment, the request data-mcp's former replay sent. Its stored frame was computed from
    the label-only file, which the version still holds, and the replay reads that file after
    the sweep as before it."""
    stores = Stores()
    spec_id, content_version = _copied_label_only_recipe(stores)

    assert _diff(stores) == (0, [])
    assert _counts(capsys)["equal"] == 1

    assert _run(stores) == 0
    swept = stores.recipe_store.read_recipe(spec_id=spec_id, content_version=content_version)
    assert swept is not None
    (root,) = swept.body["roots"]
    assert root["options"]["columns"] == [
        "financingProvider_type",
        "financingRecipient_label",
        "financingRecipient_type",
        "party_class",
        "party_kind",
        "party_whole",
    ]
    assert root["read_options"] == {**_FRAME_LAYOUT, "columns": _LABEL_ONLY}
    capsys.readouterr()

    assert _diff(stores) == (0, [])
    counts = _counts(capsys)
    assert counts["equal"] == 1
    assert counts["read_options_recipes"] == {
        **dict.fromkeys(counts["read_options_recipes"], 0),
        "equal": 1,
    }


# The parity of archived replay across the sweep, over every root request it rewrites.


def _stored_frame(stores: Stores, spec_id: str, content_version: str, frame: Frame) -> str:
    """Link `frame` to the version as its stored frame, a frame1 document, and return the
    document's digest."""
    document = io.BytesIO()
    write_frame1((frame,), sink=document)
    stored = stores.artifact_store.put(document.getvalue(), tier=Tier.working)
    LiveVersionRecordWriter(store=stores.store, now=lambda: stores.now).record_artifact(
        subject_id=spec_id,
        content_version=content_version,
        artifact=ArtifactRecord(
            artifact_digest=stored.digest,
            rendering={"format": "frame1"},
            media_type=FRAME1_MEDIA_TYPE,
        ),
    )
    return stored.digest


def _located(stores: Stores, pair: tuple[str, str]) -> list[str]:
    """The digest of the file archived replay reads for each root of the recipe of `pair`, in
    root order, or the class of what it raises for a root it cannot read."""
    replay = StoredRootSource(
        snapshot_reader=stores.snapshot_reader,
        artifact_store=stores.artifact_store,
        recipes=stores.recipe_store,
        now=lambda: stores.now,
        frame1_max_bytes=DEFAULT_FRAME1_DECODE_MAX_BYTES,
    )
    body = replay.recipe(spec_id=pair[0], content_version=pair[1])
    assert body is not None
    node = DerivedRoot.model_construct(spec_id=pair[0], content_version=pair[1])
    try:
        # The roots a run storing nothing expands the recipe over, as the runner reads them.
        roots = analysis.recipe_roots(
            node, body, stores_answer=False, refuse_unmigrated=True, pinned=True
        )
    except FrameUnavailable as unread:
        return [type(unread).__name__] * len(body["roots"])
    located: list[str] = []
    for root in roots:
        try:
            resolved = replay.resolve(root, latest=False, trace_id=None)
        except FrameUnavailable as unread:
            located.append(type(unread).__name__)
            continue
        assert isinstance(resolved.source, recipe_replay.Located)
        located.append(resolved.source.location.artifact_digest)
    return located


def _copied(options: dict[str, Any]) -> dict[str, Any]:
    """A root data-mcp's publish path copied from the mint record of a read of the aid version
    with `options`, its frame named by the digest of the file it read."""
    return {
        "schema_version": 1,
        "frame": {"spec_id": AID, "content_version": "cv_" + "7" * 32},
        "dataset": dataset(AID, AID_V1),
        "options": options,
        "scope": {},
        "stat_var_count": 2,
        "rendering_shared": False,
    }


def _recorded(options: dict[str, Any] | None) -> dict[str, Any]:
    """A root the runner recorded for a read of the aid version with `options`, its frame
    named under `RENDER_FORMAT` and `SUM_RULE` for its columns, as the runner names it today,
    else the version's own pair."""
    columns = (options or {}).get("columns")
    frame = (
        frame_ref_under(
            spec_id=AID,
            content_version=AID_V1,
            columns=columns,
            groupby=options.get("groupby"),
            without_party_totals=options.get("without_party_totals") is True,
            enrichment_stamp=None,
            render_format=RENDER_FORMAT,
            sum_rule=SUM_RULE,
        ).model_dump()
        if options and columns
        else dataset(AID, AID_V1)
    )
    return {
        "schema_version": 1,
        "frame": frame,
        "dataset": dataset(AID, AID_V1),
        "options": options,
        "scope": {},
    }


_UNSORTED = ["party_whole", "party_kind", "party_class", "financingRecipient_type"]


@pytest.mark.parametrize(
    "root",
    [
        pytest.param(_copied({**_FRAME_LAYOUT, "columns": _LABEL_ONLY}), id="copy-label-only"),
        pytest.param(_copied({**_FRAME_LAYOUT, "columns": []}), id="copy-no-columns"),
        pytest.param(
            _copied({**_FRAME_LAYOUT, "columns": ["financingRecipient_type"]}),
            id="copy-type-selection",
        ),
        pytest.param(_copied({**_FRAME_LAYOUT, "columns": ["kind"]}), id="copy-kind-token"),
        pytest.param(
            _copied({**_FRAME_LAYOUT, "columns": ["party_kind"], "without_party_totals": True}),
            id="copy-cut-kinds",
        ),
        pytest.param(
            _copied({**_FRAME_LAYOUT, "columns": _LABEL_ONLY, "without_party_totals": True}),
            id="copy-cut-labels",
        ),
        pytest.param(
            _recorded({**_FRAME_LAYOUT, "columns": ["kind", "financingRecipient_type"]}),
            id="runner-kind-token",
        ),
        pytest.param(_recorded({**_FRAME_LAYOUT, "columns": _UNSORTED}), id="runner-unsorted"),
        pytest.param(
            _recorded(
                {
                    **_FRAME_LAYOUT,
                    "columns": _UNSORTED,
                    "groupby": {"by": ["time_period", "origin"], "op": "sum"},
                }
            ),
            id="runner-unsorted-groupby",
        ),
        pytest.param(_recorded({"columns": _UNSORTED}), id="runner-no-file-stated"),
        pytest.param(_recorded(None), id="runner-null-options"),
    ],
)
def test_archived_replay_reads_the_file_it_read_before_the_sweep(root: dict[str, Any]) -> None:
    """Each root request the sweep rewrites resolves, in archived replay, to the file it
    resolved to before, the file of its columns or else its version's stored frame, though a
    newer file of its rewritten request is linked since. A root whose options state no file
    reads the frame-layout file, the route's default (`root_options.filled_options`)."""
    stores = Stores()
    _store_version(stores, AID, AID_V1, _roles_coverage(_ROLES[_FLOW]))
    read = _stored_frame(stores, AID, AID_V1, aid_frame())
    stored = root["options"] or {}
    if stored.get("columns"):
        render_format = None if "stat_var_count" in root else RENDER_FORMAT
        read = _link_file(
            stores, _purpose_file("read"), options=stored, render_format=render_format
        )
        if "stat_var_count" in root:
            root = {**root, "artifact_digest": read}
    pair = ("ops_parity", "ocv_parity")
    recipe = {
        "tree": {"frame": {"spec_id": "ops_node", "content_version": "ocv_node"}, "root": 0},
        "roots": [root],
        "execution_identity": "engine-1",
    }
    recipe |= dict(zip(("normal_form_hash", "replay_key"), _hashes(recipe), strict=True))
    _store_recipe(stores, *pair, recipe)
    before = _located(stores, pair)
    assert before == [read]

    assert _run(stores) == 0
    swept = stores.recipe_store.read_recipe(spec_id=pair[0], content_version=pair[1])
    assert swept is not None
    (rewritten,) = swept.body["roots"]
    assert rewritten["options"] != root["options"]
    assert rewritten["read_options"] == stored
    # A file of the rewritten request, the newest of the version's.
    _link_file(
        stores,
        _purpose_file("rewritten"),
        options=rewritten["options"],
        render_format=RENDER_FORMAT,
    )

    assert _located(stores, pair) == before


def test_roots_whose_read_options_differ_read_their_own_files_under_one_request() -> None:
    """Two roots the sweep rewrote to the same request, each read from its own file, resolve in
    archived replay to the file each read: the replay names a root by the options it was read
    with (`root_options.read_options`), so neither takes the other's record."""
    stores = Stores()
    _store_version(stores, AID, AID_V1, _roles_coverage(_ROLES[_FLOW]))
    rewritten = {**_FRAME_LAYOUT, "columns": ["financingRecipient_label", "party_kind"]}
    roots: list[dict[str, Any]] = []
    for cell, columns in (("label", _LABEL_ONLY), ("type", ["financingRecipient_type"])):
        read = {**_FRAME_LAYOUT, "columns": columns}
        digest = _link_file(stores, _purpose_file(cell), options=read, render_format=None)
        roots.append({**_copied(rewritten), "read_options": read, "artifact_digest": digest})
    pair = ("ops_twins", "ocv_twins")
    recipe = {
        "schema_version": 2,
        "tree": {"frame": {"spec_id": "ops_node", "content_version": "ocv_node"}, "root": 0},
        "roots": roots,
        "execution_identity": "engine-1",
    }
    recipe |= dict(zip(("normal_form_hash", "replay_key"), _hashes(recipe), strict=True))
    _store_recipe(stores, *pair, recipe)

    assert _located(stores, pair) == [root["artifact_digest"] for root in roots]


def test_roots_alike_but_for_the_file_they_read_read_their_own_files() -> None:
    """Two copied roots of one version and rendering, each read from its own file, resolve in
    archived replay to the file each read: the plan keeps them two by the file each pins
    (`recipe_store.PINNED_FILE`), so neither takes the other's record."""
    stores = Stores()
    _store_version(stores, AID, AID_V1, _roles_coverage(_ROLES[_FLOW]))
    read = {**_FRAME_LAYOUT, "columns": _LABEL_ONLY}
    # One version links one file under each key, so the two files are linked under the keys
    # of two render formats, which a root naming its file by digest does not read.
    roots = [
        {
            **_copied(read),
            "artifact_digest": _link_file(
                stores, _purpose_file(cell), options=read, render_format=render_format
            ),
        }
        for cell, render_format in (("first", None), ("second", RENDER_FORMAT))
    ]
    pair = ("ops_digests", "ocv_digests")
    recipe = {
        "schema_version": 2,
        "tree": _op("compare", {"frame_ref": _root(0), "right_frame_ref": _root(1)}),
        "roots": roots,
        "execution_identity": "engine-1",
    }
    recipe |= dict(zip(("normal_form_hash", "replay_key"), _hashes(recipe), strict=True))
    _store_recipe(stores, *pair, recipe)

    assert _located(stores, pair) == [root["artifact_digest"] for root in roots]


def test_roots_the_sweep_rewrites_to_one_request_stay_two_roots() -> None:
    """Two copied roots read from two files with different options, which the sweep rewrites
    to one request, resolve in archived replay to the file each read before the sweep and
    after it: the roots stay two (`recipe_store.root_merge_key`), each keeping the
    `read_options` and `artifact_digest` its file is located by."""
    stores = Stores()
    _store_version(stores, AID, AID_V1, _roles_coverage(_ROLES[_FLOW]))
    roots: list[dict[str, Any]] = []
    for cell, columns in (("kind", ["kind"]), ("type", ["financingRecipient_type"])):
        read = {**_FRAME_LAYOUT, "columns": columns}
        digest = _link_file(stores, _purpose_file(cell), options=read, render_format=None)
        roots.append({**_copied(read), "artifact_digest": digest})
    pair = ("ops_files", "ocv_files")
    recipe = {
        "tree": _op("compare", {"frame_ref": _root(0), "right_frame_ref": _root(1)}),
        "roots": roots,
        "execution_identity": "engine-1",
    }
    recipe |= dict(zip(("normal_form_hash", "replay_key"), _hashes(recipe), strict=True))
    _store_recipe(stores, *pair, recipe)
    files = [root["artifact_digest"] for root in roots]
    assert _located(stores, pair) == files

    _run(stores)
    swept = stores.recipe_store.read_recipe(spec_id=pair[0], content_version=pair[1])
    assert swept is not None and swept.body["schema_version"] == 2
    first, second = swept.body["roots"]
    assert first["options"] == second["options"]

    assert _located(stores, pair) == files


@pytest.mark.parametrize("case", _GOLDEN_CASES, ids=lambda case: case.name)
def test_archived_replay_of_a_recorded_case_reads_the_same_files_after_the_sweep(
    case: Path,
) -> None:
    """Each recorded recipe (`tests/fixtures/analysis_golden`), stored at schema version 1 over
    its recorded root frames, resolves each root to the same file after the sweep as before."""
    stores = Stores()
    body = json.loads((case / CASE_FILE).read_text())
    frames: dict[tuple[str, str], str] = {}
    for held in body["roots"]:
        version = (held["dataset"]["spec_id"], held["dataset"]["content_version"])
        frame = read_canonical_frame((case / held["file"]).read_bytes())
        _store_version(stores, *version, {"rows": frame.num_rows})
        frames[version] = _stored_frame(stores, *version, frame)
    pair = (body["spec_id"], body["content_version"])
    recipe = {
        key: value
        for key, value in body["recipe"].items()
        if key not in ("normal_form_hash", "replay_key")
    } | {"schema_version": 1}
    recipe |= dict(zip(("normal_form_hash", "replay_key"), _hashes(recipe), strict=True))
    _store_recipe(stores, *pair, recipe)
    before = _located(stores, pair)

    assert _run(stores) == 0
    swept = stores.recipe_store.read_recipe(spec_id=pair[0], content_version=pair[1])
    assert swept is not None and swept.body["schema_version"] == 2

    assert before == [
        frames[(root["dataset"]["spec_id"], root["dataset"]["content_version"])]
        for root in recipe["roots"]
    ]
    assert _located(stores, pair) == before
