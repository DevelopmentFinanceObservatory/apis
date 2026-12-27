"""The analysis door through the app factory: the ready body and its stored frame, a rerun
answered from its stored body, a request joining a run of its key, the pending answer, refusals
with their fix, the anchor route, a full analysis pool that still serves stored answers, and a
request waiting for a keying thread.

The door's roots come from a double source (`_analysis_doubles.FakeRootSource`) in place of
`LiveRootSource`; the frame, its version and its recipe go through the live store SQL."""

from __future__ import annotations

import contextvars
import copy
import dataclasses
import gc
import hashlib
import logging
import threading
import time
import weakref
from dataclasses import replace
from typing import Any, Literal, cast

import pytest
from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import UnitRequest
from fastapi.testclient import TestClient

import dfo_apis.datasets.analysis.runner.requests as analysis
import dfo_apis.datasets.doors.computed.analysis as analysis_door
import dfo_apis.presentation.reads.newest_frames as newest_frames
from dfo_analysis_engine.refusal import AnalysisRefused, Refusal
from dfo_analysis_engine.run import calls as engine_calls
from dfo_analysis_engine.run.calls import CarriedFacts
from dfo_analysis_engine.run.summary import facts_json
from dfo_analysis_engine.spec.frame_ref import FrameRef as EngineFrameRef
from dfo_analysis_engine.spec.op_spec import Verb
from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.admission.admission import bounded_materialise_slot
from dfo_apis.datasets.admission.ledger import CallerClass, Reservation, holding
from dfo_apis.datasets.admission.pricing import Price, PriceKind
from dfo_apis.datasets.analysis.published import (
    PUBLISH_MAX_ROWS,
    PublishRecordMissing,
    comparable_frame_copies,
)
from dfo_apis.datasets.analysis.recipes import forms
from dfo_apis.datasets.analysis.roots.plans import CarriedReads
from dfo_apis.datasets.analysis.roots.source import LiveRootSource
from dfo_apis.datasets.analysis.runner import answers as runner_answers
from dfo_apis.datasets.analysis.runner import computing, verification
from dfo_apis.datasets.analysis.runner import recording as runner_recording
from dfo_apis.datasets.analysis.runner.answers import OVERLAP_UNCHECKED, UNCHECKED_FOR
from dfo_apis.datasets.analysis.runner.requests import (
    DatasetRoot,
    LocatedRoot,
    ResolvedRoot,
    RootExpired,
    SpecRoot,
)
from dfo_apis.datasets.analysis.runner.runtime import RunningAnalyses
from dfo_apis.datasets.doors.computed import analysis_routes
from dfo_apis.datasets.doors.computed.analysis import AnalysisBackpressure
from dfo_apis.datasets.execution import verify as record_verification
from dfo_apis.datasets.execution.deps import DepsCell
from dfo_apis.datasets.render import renditions
from dfo_apis.datasets.render.renditions import Frame1PastDecodeBound
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings, Frame1DecodeSettings
from dfo_apis.datasets.versions.storage.version_lister import LiveVersionLister
from dfo_apis.presentation.reads.newest_frames import DatasetsNewestFrames, NewestPending
from dfo_apis.stores.dataset_records.snapshot import SnapshotRevoked, StoredArtifactLocation
from dfo_apis.stores.specs.registry import LiveSpecRegistry
from dfo_data_tools.assembler.core.ports import FrameRef
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.indexes.binding.release import bound_release_or_none
from dfo_data_tools.materialise.frames.frame_build import build_frame
from dfo_data_tools.materialise.vocabulary.errors import OverCeilingError
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from dfo_data_tools.release.serving.service import get_release_service
from tests.apis.datasets._analysis_doubles import (
    AID,
    AID_V1,
    AID_V2,
    POPULATION,
    POPULATION_V1,
    CarryingRootSource,
    FakeRootSource,
    Stores,
    aid_frame,
    dataset,
    ref_of,
    source,
    step,
)
from tests.apis.datasets._app_factories import make_client
from tests.apis.datasets._deps_doubles import settings_with
from tests.apis.datasets.support.fixtures import FakeDatasetStore

_PATH = "/api/datasets/analysis"
_TREE = step(
    "quotient_of",
    dataset(AID, AID_V1),
    dataset(POPULATION, POPULATION_V1),
    on={"destination": "place"},
)


def _client(
    stores: Stores,
    roots: FakeRootSource,
    monkeypatch: pytest.MonkeyPatch,
    *,
    shared: tuple[DepsCell, RunningAnalyses] | None = None,
    graph: object | None = None,
    **settings: Any,
) -> TestClient:
    monkeypatch.setattr(analysis_door, "LiveRootSource", lambda **_: roots)
    monkeypatch.setattr(analysis_routes, "LiveRootSource", lambda **_: roots)
    monkeypatch.setattr(record_verification, "LiveRootSource", lambda **_: roots)
    # `materialise_builds` sizes the ledger (`make_app`). The rest are settings fields.
    builds = settings.pop("materialise_builds", None)
    resolved = settings_with(DatasetsBuildSettings.from_env(), update=settings)
    cell, running = shared if shared is not None else (None, None)
    return make_client(
        deps_cell=cell,
        running_analyses=running,
        materialise_builds=builds,
        graph=graph,
        registry=LiveSpecRegistry(store=FakeDatasetStore()),
        settings=resolved,
        artifact_store=stores.artifact_store,
        snapshot_reader=stores.snapshot_reader,
        version_writer=stores.version_writer,
        recipe_store=stores.recipe_store,
        version_lister=LiveVersionLister(store=stores.store),
        now=lambda: stores.now,
    )


class _RecordingRows(FakeRootSource):
    """`FakeRootSource` whose roots record `rows` rows each, whatever their frames hold."""

    def __init__(self, base: FakeRootSource, rows: int) -> None:
        self.__dict__.update(base.__dict__)
        self.recorded = rows

    def locate(self, root: ResolvedRoot) -> LocatedRoot:
        return LocatedRoot.of(replace(root, rows=self.recorded))


@pytest.mark.parametrize(
    ("rows", "status"),
    [pytest.param(100_000, 200, id="within-the-cap"), pytest.param(300_000, 422, id="past-it")],
)
def test_a_run_past_its_class_cap_refuses_from_records_and_reads_nothing(
    monkeypatch: pytest.MonkeyPatch, rows: int, status: int
) -> None:
    """A run is priced from its roots' recorded rows and its verbs before it reads a root
    (`pricing.analysis`): two roots of 100,000 rows under a `quotient_of`, a row-growing verb,
    fit the outside cap and answer. Two of 300,000 hold 2,130 bytes a root row above their
    reads, past the 960 MiB cap, so the run refuses `over_ceiling` (`bytes`) with no root read
    and no ledger reservation taken."""
    stores = Stores()
    roots = _RecordingRows(source(stores), rows)
    shared = (DepsCell(), RunningAnalyses())
    with _client(stores, roots, monkeypatch, shared=shared) as client:
        response = client.post(_PATH, json={"tree": _TREE})
        ledger = shared[0].get().materialise_ledger

    assert response.status_code == status, response.text
    held = pricing.analysis_bytes(
        roots=[pricing.RootRead(rows=rows, held=pricing.root_read_bytes(None, rows=rows))] * 2,
        steps=[pricing.Step(Verb.QUOTIENT_OF)],
        max_join_rows=DatasetsBuildSettings.from_env().analysis_max_join_rows,
    )
    cap = ledger.cap(CallerClass.outside)
    if status == 200:
        assert held <= cap
        assert roots.reads == 2
        return
    body = response.json()
    assert (body["code"], body["ceiling_kind"]) == ("over_ceiling", "bytes")
    assert (body["count"], body["cap"]) == (held, cap)
    assert roots.reads == 0
    assert sum(ledger.held_by_class().values()) == 0


def test_a_tree_answers_its_stored_frame_and_a_rerun_answers_the_same_reading_no_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stores = Stores()
    roots = source(stores)
    with _client(stores, roots, monkeypatch) as client:
        first = client.post(_PATH, json={"tree": _TREE})
        versions = stores.version_count()
        reads = roots.reads
        again = client.post(_PATH, json={"tree": _TREE})
        capabilities = client.get("/api/datasets/capabilities").json()

    assert first.status_code == 200, first.text
    body = first.json()
    assert body["execution_identity"] == capabilities["analysis_execution_identity"]
    assert body["status"] == "ready"
    member = body["ref"]["members"][0]
    assert member["output_digest"] == body["output_digest"]
    assert body["summary"]["verb"] == "quotient_of"
    assert body["rows"] == body["summary"]["rows"] == 4
    assert body["role_keys"] == ["financingRecipient", "financingRecipient_party_kind"]
    assert body["execution_identity"]["engine_version"] == "0.9.2"
    assert first.headers["cache-control"] == "no-store"
    assert stores.snapshot_reader.read_version(member["spec"]["spec_id"], member["content_version"])
    assert again.json() == body
    assert stores.version_count() == versions
    assert reads == 2
    assert roots.reads == reads


def test_a_root_still_building_answers_202_with_retry_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stores = Stores()
    roots = source(stores, pending={AID: "op_aid"})
    with _client(stores, roots, monkeypatch) as client:
        response = client.post(
            _PATH, json={"tree": step("aggregate", {"spec_id": AID}, aggregation="sum")}
        )

    assert response.status_code == 202, response.text
    assert response.json() == {"status": "pending", "retry_after_s": 2.0, "operations": ["op_aid"]}
    assert response.headers["retry-after"] == "2"


def test_a_dataset_of_several_readings_refuses_with_its_fix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stores = Stores()
    tree = step(
        "aggregate", {"ref": ref_of((AID, AID_V1), (POPULATION, POPULATION_V1))}, aggregation="sum"
    )
    with _client(stores, source(stores), monkeypatch) as client:
        response = client.post(_PATH, json={"tree": tree})

    assert response.status_code == 422, response.text
    problem = response.json()
    assert problem["code"] == "several_members"
    assert problem["retry_mode"] == "correct_and_retry"
    assert problem["fix"]["spec_ids"] == [AID, POPULATION]
    assert response.headers["content-type"] == "application/problem+json"


def test_an_engine_refusal_answers_its_code_retry_mode_and_fix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stores = Stores()
    tree = step("aggregate", dataset(AID, AID_V1), aggregation="median_of_means")
    with _client(stores, source(stores), monkeypatch) as client:
        response = client.post(_PATH, json={"tree": tree})

    assert response.status_code == 422, response.text
    problem = response.json()
    assert problem["code"] == "operation_uncovered"
    assert problem["retry_mode"] == "correct_and_retry"
    assert "sum" in problem["fix"]["supported"]
    assert stores.version_count() == 0


def _shares(scale: float = 1.0) -> Frame:
    """A per cent of one place in three years."""
    return build_frame(
        role_keys=["observationAbout"],
        rows=[
            {
                "stat_var": "dcid:Percent_Share",
                "observationAbout": "country/KEN",
                "time_period": year,
                "value": value * scale,
                "unit": "Percent",
            }
            for year, value in (("2020", 1.0), ("2021", 2.0), ("2022", 6.0))
        ],
    )


class _KnowingRatios(FakeRootSource):
    """`FakeRootSource` that tells a ratio as the surface's own source does."""

    is_ratio = LiveRootSource.is_ratio


def _shares_source(stores: Stores, kind: type[FakeRootSource]) -> FakeRootSource:
    """The rows of `source`, and two versions of `_shares` under the dataset of the aid."""
    held = source(stores)
    frames = {**held.frames, (AID, AID_V1): _shares(), (AID, AID_V2): _shares(2.0)}
    return kind(frames=frames, newest=held.newest, recipes=held.recipes)


def test_a_sum_of_a_ratio_over_several_years_refuses_with_its_periods(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stores = Stores()
    shares = dataset(AID, AID_V1)
    period = {"kind": "ordered_threshold", "column": "time_period", "op": "eq", "value": "2021"}

    def total(data: object, aggregation: str = "sum") -> dict:
        return step("aggregate", data, aggregation=aggregation, group_by=["observationAbout"])

    with _client(stores, _shares_source(stores, _KnowingRatios), monkeypatch) as client:
        refused = client.post(_PATH, json={"tree": total(shares)})
        stored = stores.version_count()
        one_year = client.post(
            _PATH, json={"tree": total(step("filter", shares, predicates=[period]))}
        )
        mean = client.post(_PATH, json={"tree": total(shares, "mean")})

    assert refused.status_code == 422, refused.text
    problem = refused.json()
    assert (problem["code"], problem["retry_mode"]) == (
        "composed_unit_sum_unsupported",
        "correct_and_retry",
    )
    assert problem["fix"] == {
        "verb": "aggregate",
        "unit": "Percent",
        "periods": ["2020", "2021", "2022"],
    }
    assert stored == 0
    assert one_year.status_code == 200, one_year.text
    assert mean.status_code == 200, mean.text


def test_the_ratio_of_two_totals_over_several_years_is_computed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It is what the refusal of a sum of a ratio over years says to ask for."""
    stores = Stores()
    held = source(stores)
    roots = _KnowingRatios(frames=held.frames, newest=held.newest, recipes=held.recipes)
    aid = step(
        "aggregate",
        dataset(AID, AID_V1),
        aggregation="sum",
        group_by=["stat_var", "financingRecipient"],
    )
    people = step(
        "aggregate",
        dataset(POPULATION, POPULATION_V1),
        aggregation="sum",
        group_by=["stat_var", "observationAbout"],
    )
    tree = step("quotient_of", aid, people, on={"financingRecipient": "observationAbout"})
    with _client(stores, roots, monkeypatch) as client:
        answer = client.post(_PATH, json={"tree": tree})

    assert answer.status_code == 200, answer.text


def test_a_stored_sum_of_a_ratio_over_years_is_computed_again_on_newer_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A chart that draws it goes on with the newer data, and no new calculation reads it."""
    stores = Stores()
    shared = (DepsCell(), RunningAnalyses())
    tree = step("aggregate", dataset(AID, AID_V1), aggregation="sum", group_by=["observationAbout"])
    with _client(stores, _shares_source(stores, FakeRootSource), monkeypatch) as client:
        first = client.post(_PATH, json={"tree": tree})
    assert first.status_code == 200, first.text
    member = first.json()["ref"]["members"][0]
    frame = FrameRef(spec_id=member["spec"]["spec_id"], content_version=member["content_version"])
    calculation = dataset(frame.spec_id, frame.content_version)

    roots = _shares_source(stores, _KnowingRatios)
    monkeypatch.setattr(newest_frames, "LiveRootSource", lambda **_: roots)
    check = DatasetsNewestFrames(shared[0], running=shared[1], budget_seconds=5)
    with _client(
        stores, roots, monkeypatch, shared=shared, verify_principal=_PROBE_PRINCIPAL
    ) as client:
        same = client.post(_PATH, json={"tree": calculation})
        verified = client.post(_PATH, json={"tree": calculation, "verify": True}, headers=_PROBE)
        moved = check.newest(frame, rendering=None)
        again = client.post(_PATH, json={"tree": calculation, "latest": True})
        on_newer = client.post(_PATH, json={"tree": tree, "latest": True})
        over = step("rank", calculation, rank_by=["observationAbout"])
        read = client.post(_PATH, json={"tree": over})

    assert same.json()["ref"] == first.json()["ref"]
    assert verified.json()["outcome"] == "same"
    assert isinstance(moved, FrameRef)
    assert moved != frame
    member = again.json()["ref"]["members"][0]
    assert member["content_version"] == moved.content_version
    assert on_newer.status_code == 422, on_newer.text
    assert read.json()["code"] == "composed_unit_sum_unsupported"


def test_the_anchor_route_answers_the_latest_period_and_stores_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stores = Stores()
    body = {"roots": [dataset(AID, AID_V1)], "populations": [{"spec_id": AID, "bindings": {}}]}
    with _client(stores, source(stores), monkeypatch) as client:
        response = client.post(f"{_PATH}/anchor", json=body)

    assert response.status_code == 200, response.text
    assert response.json() == {
        "period": "2022",
        "rule": "half1",
        "left_out": [],
        "roots": [{"spec_id": AID, "content_version": AID_V1}],
    }
    assert stores.version_count() == 0


def test_a_rolling_step_over_a_two_sided_verb_stores_its_slots_and_replays_on_latest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stored recipe names each frame slot in its op-specs, so a `latest` replay walks both
    sides of the `quotient_of` as the first run did and, with no newer version of either
    dataset, answers the same frame."""
    stores = Stores()
    roots = source(stores, newest={AID: AID_V1, POPULATION: POPULATION_V1})
    tree = step(
        "growth",
        _TREE,
        entity_by=["destination"],
        window_start={"anchor": "latest", "offset": -1},
        window_end={"anchor": "latest", "offset": 0},
    )
    with _client(stores, roots, monkeypatch) as client:
        first = client.post(_PATH, json={"tree": tree})
        assert first.status_code == 200, first.text
        member = first.json()["ref"]["members"][0]
        stored = {
            "spec_id": member["spec"]["spec_id"],
            "content_version": member["content_version"],
        }
        replayed = client.post(_PATH, json={"tree": stored, "latest": True})

    recipe = stores.recipe_store.read_recipe(**stored)
    assert recipe is not None
    growth = recipe.body["tree"]["op_spec"]
    quotient = recipe.body["tree"]["inputs"]["frame_ref"]["op_spec"]
    assert "frame_ref" in growth
    assert "frame_ref" in quotient
    assert "denominator_frame_ref" in quotient["parameters"]
    assert growth["parameters"]["rolling"]["population"] == [
        {
            "pair": [[{"spec_id": AID, "bindings": {}}], [{"spec_id": POPULATION, "bindings": {}}]],
            "keys": {"financingRecipient": "observationAbout"},
        }
    ]
    assert replayed.status_code == 200, replayed.text
    assert replayed.json()["ref"] == first.json()["ref"]


def test_a_stored_growth_leaving_its_rolling_bound_for_latest_to_fill_replays_on_latest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stored growth whose `rolling.window_start` governs a `window_start` the op-spec leaves
    out, which a `latest` run fills (`op_spec.latest_fills`), replays on `latest` as the
    recipe stating it does."""
    stores = Stores()
    roots = source(stores, newest={AID: AID_V1, POPULATION: POPULATION_V1})
    tree = step(
        "growth",
        dataset(AID, AID_V1),
        entity_by=["destination"],
        window_start={"anchor": "latest", "offset": -1},
        window_end={"anchor": "latest", "offset": 0},
    )
    with _client(stores, roots, monkeypatch) as client:
        first = client.post(_PATH, json={"tree": tree})
        assert first.status_code == 200, first.text
        member = first.json()["ref"]["members"][0]
        stored = {
            "spec_id": member["spec"]["spec_id"],
            "content_version": member["content_version"],
        }
        recipe = stores.recipe_store.read_recipe(**stored)
        assert recipe is not None
        body = copy.deepcopy(dict(recipe.body))
        parameters = body["tree"]["op_spec"]["parameters"]
        assert "window_start" in parameters["rolling"]
        del parameters["window_start"]
        normal, key = forms.recipe_hashes(body)
        with stores.store.transaction() as tx:
            tx.execute(
                "UPDATE datasets.frame_recipe SET recipe = %s, normal_form_hash = %s, "
                "replay_key = %s WHERE subject_id = %s AND content_version = %s",
                (
                    {**body, "normal_form_hash": normal, "replay_key": key},
                    normal,
                    key,
                    stored["spec_id"],
                    stored["content_version"],
                ),
            )
        replayed = client.post(_PATH, json={"tree": stored, "latest": True})

    assert replayed.status_code == 200, replayed.text
    assert replayed.json()["ref"]["members"][0]["content_version"] == stored["content_version"]


def test_a_rolling_rank_whose_anchor_only_roots_come_reversed_answers_the_first_runs_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Anchor roots the tree does not read name a set, so a run listing them in the other
    order stores the same recipe and answers the first run's frame, and a row a runner
    stored with them numbered in that other order names the same recipe too."""
    stores = Stores()
    latest = {"anchor": "latest", "offset": 0}
    tree = step(
        "rank",
        dataset(AID, AID_V1),
        rank_by=["destination"],
        window_start=latest,
        window_end=latest,
        rolling={
            "population": [
                {"spec_id": AID, "bindings": {}},
                {"spec_id": POPULATION, "bindings": {}},
            ]
        },
    )
    named = [dataset(AID, AID_V2), dataset(POPULATION, POPULATION_V1)]
    with _client(stores, source(stores), monkeypatch) as client:
        first = client.post(_PATH, json={"tree": tree, "anchor_roots": named})
        reversed_ = client.post(_PATH, json={"tree": tree, "anchor_roots": named[::-1]})

    assert first.status_code == 200, first.text
    assert reversed_.status_code == 200, reversed_.text
    assert reversed_.json()["ref"] == first.json()["ref"]
    member = first.json()["ref"]["members"][0]
    recipe = stores.recipe_store.read_recipe(
        spec_id=member["spec"]["spec_id"], content_version=member["content_version"]
    )
    assert recipe is not None
    body = recipe.body
    read, *anchor_only = body["roots"]
    assert len(anchor_only) == 2
    swap = {0: 0, 1: 2, 2: 1}
    anchors = [{**node, "root": swap[node["root"]]} for node in body["tree"]["anchor_roots"]]
    numbered_otherwise = {
        **body,
        "tree": {**body["tree"], "anchor_roots": sorted(anchors, key=lambda node: node["root"])},
        "roots": [read, *anchor_only[::-1]],
    }
    assert forms.recipe_hashes(numbered_otherwise) != forms.recipe_hashes(body)
    assert forms.runner_form(numbered_otherwise) == forms.runner_form(body)


def test_the_anchor_route_refuses_roots_past_the_root_row_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stores = Stores()
    body = {"roots": [dataset(AID, AID_V1)], "populations": [{"spec_id": AID, "bindings": {}}]}
    with _client(stores, source(stores), monkeypatch, analysis_max_root_rows=1) as client:
        response = client.post(f"{_PATH}/anchor", json=body)

    assert response.status_code == 422, response.text
    problem = response.json()
    assert problem["retry_mode"] == "correct_and_retry"
    assert problem["fix"]["ceiling_kind"] == "analysis_root_rows"
    assert problem["fix"]["cap"] == 1


class _GatedSource(FakeRootSource):
    """Holds every resolve until `release` is set, counting each that starts."""

    def __init__(self, base: FakeRootSource) -> None:
        super().__init__(frames=base.frames, newest=base.newest, recipes=base.recipes)
        self.started = threading.Semaphore(0)
        self.release = threading.Event()

    def resolve(self, root, *, latest, trace_id, path_words=None):
        self.started.release()
        assert self.release.wait(5)
        return super().resolve(root, latest=latest, trace_id=trace_id, path_words=path_words)


def test_a_verification_leaves_an_analysis_thread_free_for_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two analysis threads: a verification holding one refuses another 503 once its wait
    for a thread ends, shortened to a fifth of a second, and a run still starts beside it."""
    monkeypatch.setattr(analysis_routes, "RUN_WAIT_SECONDS", 0.2)
    stores = Stores()
    roots = _GatedSource(source(stores))
    roots.release.set()
    with _client(
        stores,
        roots,
        monkeypatch,
        analysis_max_concurrency=2,
        verify_principal=_PROBE_PRINCIPAL,
    ) as client:
        stored = _stored_pair(client)
        roots.release.clear()
        roots.started = threading.Semaphore(0)
        verify = {"tree": stored, "verify": True}
        answers: list[Any] = []
        verifying = threading.Thread(
            target=lambda: answers.append(client.post(_PATH, json=verify, headers=_PROBE))
        )
        verifying.start()
        assert roots.started.acquire(timeout=5)
        refused = client.post(_PATH, json=verify, headers=_PROBE)
        running = threading.Thread(
            target=lambda: answers.append(client.post(_PATH, json={"tree": _TREE}))
        )
        running.start()
        run_started = roots.started.acquire(timeout=5)
        roots.release.set()
        verifying.join(5)
        running.join(5)

    assert refused.status_code == 503, refused.text
    assert refused.json()["code"] == "service_unavailable"
    assert run_started
    assert [answer.status_code for answer in answers] == [200, 200]


def test_a_verification_takes_outside_bytes_beside_background_work_and_none_while_an_ask_waits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ledger of two outside builds has one held by background work, which fills the
    background cap. A verification reserves within the outside cap, so it answers beside the
    background work. With the other outside build held and an outside ask waiting for bytes,
    a verification refuses 503 at once and takes nothing ahead of the waiting ask."""
    stores = Stores()
    roots = source(stores)
    shared = (DepsCell(), RunningAnalyses())
    with _client(
        stores,
        roots,
        monkeypatch,
        shared=shared,
        materialise_builds=2,
        verify_principal=_PROBE_PRINCIPAL,
    ) as client:
        stored = _stored_pair(client)
        verify = {"tree": stored, "verify": True}
        ledger = shared[0].get().materialise_ledger
        background = ledger.try_reserve(ledger.build_charge, caller=CallerClass.background)
        assert background is not None
        outside = None
        try:
            beside_background = client.post(_PATH, json=verify, headers=_PROBE)
            outside = ledger.try_reserve(ledger.build_charge, caller=CallerClass.outside)
            assert outside is not None
            granted: list[Reservation | None] = []
            waiting = threading.Thread(
                target=lambda: granted.append(
                    ledger.reserve(ledger.build_charge, caller=CallerClass.outside, timeout=2)
                )
            )
            waiting.start()
            deadline = time.monotonic() + 5
            while ledger.queued() == 0 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert ledger.queued() == 1
            behind_a_waiter = client.post(_PATH, json=verify, headers=_PROBE)
            held_then = ledger.held_by_class()
        finally:
            background.release()
            if outside is not None:
                outside.release()
        waiting.join(5)
        for reservation in granted:
            if reservation is not None:
                reservation.release()

    assert beside_background.status_code == 200, beside_background.text
    assert beside_background.json()["outcome"] == "same"
    assert behind_a_waiter.status_code == 503, behind_a_waiter.text
    assert behind_a_waiter.json()["code"] == "service_unavailable"
    assert held_then == {
        CallerClass.studio: 0,
        CallerClass.outside: ledger.build_charge,
        CallerClass.background: ledger.build_charge,
    }


def test_a_verification_never_waits_for_ledger_bytes_in_any_slot_it_reaches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the outside cap held, a slot the verification reaches beyond its run permit (the
    in-memory render of an aged-out root) refuses at once instead of waiting out its wait."""
    stores = Stores()
    roots = source(stores)
    shared = (DepsCell(), RunningAnalyses())
    with _client(
        stores,
        roots,
        monkeypatch,
        shared=shared,
        materialise_builds=1,
        verify_principal=_PROBE_PRINCIPAL,
    ) as client:
        stored = _stored_pair(client)
        ledger = shared[0].get().materialise_ledger

        def slot_like_an_unstored_render(*args: Any, **kwargs: Any) -> Any:
            with bounded_materialise_slot(
                ledger, charge=Price(ledger.flat_charge, PriceKind.render), wait_seconds=5.0
            ):
                raise AssertionError("the outside cap is held")

        monkeypatch.setattr(record_verification, "verify_analysis", slot_like_an_unstored_render)
        held = ledger.try_reserve(ledger.build_charge, caller=CallerClass.outside)
        assert held is not None
        try:
            started = time.monotonic()
            refused = client.post(_PATH, json={"tree": stored, "verify": True}, headers=_PROBE)
            waited = time.monotonic() - started
        finally:
            held.release()

    assert refused.status_code == 503, refused.text
    assert refused.json()["code"] == "service_unavailable"
    assert waited < 2.0


class _ReadBlockingSource(FakeRootSource):
    """Holds every frame read until `release` is set."""

    def __init__(self, base: FakeRootSource) -> None:
        super().__init__(frames=base.frames, newest=base.newest, recipes=base.recipes)
        self.entered = threading.Event()
        self.release = threading.Event()

    def read(self, root: LocatedRoot) -> Frame:
        self.entered.set()
        assert self.release.wait(5)
        return super().read(root)


_OTHER_TREE = step("aggregate", dataset(AID, AID_V1), aggregation="sum")
_UNSTORED_TREE = step("aggregate", dataset(POPULATION, POPULATION_V1), aggregation="sum")
_DELIVERY_LOGGER = "dfo_apis.datasets.runtime.delivery"


def _timing_names(response: Any) -> list[str]:
    """The phase and count names of `response`'s `Server-Timing` header."""
    return [part.split(";")[0] for part in response.headers["server-timing"].split(", ")]


def _wait_for_calls(caplog: pytest.LogCaptureFixture, count: int) -> None:
    """Wait until the door has logged `count` calls, each logged as the request enters it."""
    ends = time.monotonic() + 5
    while sum(record.getMessage() == "analysis call" for record in caplog.records) < count:
        assert time.monotonic() < ends, "the door never logged the calls"
        time.sleep(0.01)


def _delivery_lines(caplog: pytest.LogCaptureFixture) -> list[dict[str, Any]]:
    """Each `datasets.delivery` line logged so far, without its trace id."""
    return [
        {key: value for key, value in fields.items() if key != "trace_id"}
        for record in caplog.records
        if record.name == _DELIVERY_LOGGER and (fields := getattr(record, JSON_FIELDS_ATTR, None))
    ]


def test_a_stored_answer_answers_while_every_analysis_thread_and_permit_is_held(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """One analysis thread and one materialise permit, both held by a run reading its roots: a
    stored answer still answers its body, `Server-Timing` names and delivery line as when the
    threads were free, while a run with no stored answer refuses 503 once its wait for a
    thread ends, shortened here to a fifth of a second."""
    monkeypatch.setattr(analysis_routes, "RUN_WAIT_SECONDS", 0.2)
    stores = Stores()
    roots = _ReadBlockingSource(source(stores))
    roots.release.set()
    with (
        _client(
            stores,
            roots,
            monkeypatch,
            analysis_max_concurrency=1,
            materialise_builds=1,
        ) as client,
        caplog.at_level(logging.INFO, logger=_DELIVERY_LOGGER),
    ):
        computed = client.post(_PATH, json={"tree": _TREE})
        assert computed.status_code == 200, computed.text
        computed_lines = _delivery_lines(caplog)
        free = client.post(_PATH, json={"tree": _TREE})
        roots.release.clear()
        roots.entered.clear()
        held = threading.Thread(target=lambda: client.post(_PATH, json={"tree": _OTHER_TREE}))
        held.start()
        assert roots.entered.wait(5)
        caplog.clear()
        stored = client.post(_PATH, json={"tree": _TREE})
        stored_lines = _delivery_lines(caplog)
        refused = client.post(_PATH, json={"tree": _UNSTORED_TREE})
        roots.release.set()
        held.join(5)

    assert stored.status_code == 200, stored.text
    assert stored.content == computed.content
    assert stored.headers["cache-control"] == "no-store"
    assert free.content == computed.content
    assert _timing_names(stored) == _timing_names(free)
    assert len(computed_lines) == 1
    assert stored_lines == computed_lines
    assert refused.status_code == 503, refused.text
    assert refused.json()["code"] == "service_unavailable"


class _FailingReads(_ReadBlockingSource):
    """Raises `error` on every frame read once it is set."""

    error: Exception | None = None

    def read(self, root: LocatedRoot) -> Frame:
        if self.error is not None:
            raise self.error
        return super().read(root)


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (None, 200),
        (AnalysisBackpressure(), 200),
        (GraphReadError("the graph is down"), 200),
        (SnapshotRevoked(id=AID, content_version=AID_V1, reason=None), 410),
    ],
    ids=["no-thread", "busy", "graph-down", "taken-down"],
)
def test_an_answer_due_a_new_check_answers_where_its_run_cannot(
    monkeypatch: pytest.MonkeyPatch, error: Exception | None, status: int
) -> None:
    """One analysis thread. Without `error` another run holds it, and with it the run gets the
    thread and fails. A run that failed for another reason than want of capacity is not made
    again for `UNCHECKED_FOR`."""
    clock = 0.0
    shared = (DepsCell(), RunningAnalyses(timer=lambda: clock))
    monkeypatch.setattr(analysis_routes, "RUN_WAIT_SECONDS", 0.2)
    stores = Stores()
    roots = _FailingReads(source(stores))
    roots.release.set()
    with _client(stores, roots, monkeypatch, shared=shared, analysis_max_concurrency=1) as client:
        computed = client.post(_PATH, json={"tree": _TREE})
        assert computed.status_code == 200, computed.text
        with stores.store.transaction() as tx:
            [row] = tx.fetch_all("SELECT request_key FROM datasets.analysis_answer")
        stored = stores.recipe_store.read_answer(request_key=str(row["request_key"]))
        assert stored is not None
        marked = {**(stored.facts_basis or {}), OVERLAP_UNCHECKED: True}
        stores.recipe_store.write_answer(replace(stored, facts_basis=marked))
        stores.now += UNCHECKED_FOR

        held = threading.Thread(target=lambda: client.post(_PATH, json={"tree": _OTHER_TREE}))
        if error is None:
            roots.release.clear()
            roots.entered.clear()
            held.start()
            assert roots.entered.wait(5)
        roots.error = error
        reads = roots.reads
        answered = client.post(_PATH, json={"tree": _TREE})
        assert roots.reads == reads
        roots.error = None
        roots.release.set()
        if error is None:
            held.join(5)
        if isinstance(error, GraphReadError):
            reads = roots.reads
            assert client.post(_PATH, json={"tree": _TREE}).content == computed.content
            assert roots.reads == reads
            clock = UNCHECKED_FOR.total_seconds()
        again = client.post(_PATH, json={"tree": _TREE})

    assert answered.status_code == status, answered.text
    if status == 200:
        assert answered.content == computed.content
    # With a free thread the tree runs, and its answer has no mark.
    assert again.status_code == 200, again.text
    assert roots.reads > reads
    fresh = stores.recipe_store.read_answer(request_key=stored.request_key)
    assert fresh is not None and OVERLAP_UNCHECKED not in (fresh.facts_basis or {})


class _CountingOnResolve(FakeRootSource):
    """Enters a ledger slot of the flat charge on `ledger` for every resolve of a root of
    `counted`, as a root whose StatVars are counted from its stored frame, noting the thread
    of each and setting `on_analysis` once one runs off the keying threads."""

    def __init__(self, base: FakeRootSource, *, counted: str) -> None:
        super().__init__(frames=base.frames, newest=base.newest, recipes=base.recipes)
        self.counted = counted
        self.ledger: Any = None
        self.threads: list[str] = []
        self.on_analysis = threading.Event()
        # What a live source names when keying defers the run to its analysis thread.
        self.versions: dict[str, str] = {}
        self.carried = CarriedReads()

    def resolve(self, root: Any, **kwargs: Any) -> ResolvedRoot:
        if root.spec_id == self.counted and self.ledger is not None:
            thread = threading.current_thread().name
            self.threads.append(thread)
            if not thread.startswith("datasets-analysis-key"):
                self.on_analysis.set()
            with bounded_materialise_slot(self.ledger, charge=pricing.build(1), wait_seconds=10.0):
                pass
        return super().resolve(root, **kwargs)


def test_a_full_ledger_never_holds_a_keying_thread_and_a_stored_answer_still_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With one keying thread and the ledger full, a request whose keying reaches a ledger
    slot refuses it at once on the keying thread and is keyed on its analysis thread, where
    the slot waits. Meanwhile a stored answer keys on the one keying thread and answers, and
    the waiting run computes once the bytes are free."""
    stores = Stores()
    roots = _CountingOnResolve(source(stores), counted=POPULATION)
    shared = (DepsCell(), RunningAnalyses())
    with _client(
        stores,
        roots,
        monkeypatch,
        shared=shared,
        analysis_key_max_concurrency=1,
        materialise_builds=1,
    ) as client:
        computed = client.post(_PATH, json={"tree": _OTHER_TREE})
        assert computed.status_code == 200, computed.text
        ledger = shared[0].get().materialise_ledger
        roots.ledger = ledger
        held = ledger.try_reserve(ledger.cap(CallerClass.outside), caller=CallerClass.outside)
        assert held is not None
        answered: list[Any] = []
        counting = threading.Thread(
            target=lambda: answered.append(client.post(_PATH, json={"tree": _UNSTORED_TREE}))
        )
        counting.start()
        try:
            assert roots.on_analysis.wait(5), roots.threads
            stored = client.post(_PATH, json={"tree": _OTHER_TREE})
        finally:
            held.release()
            counting.join(15)

    assert stored.status_code == 200, stored.text
    assert stored.content == computed.content
    [run] = answered
    assert run.status_code == 200, run.text
    assert [thread.startswith("datasets-analysis-key") for thread in roots.threads] == [True, False]


def test_a_verification_with_every_analysis_thread_held_refuses_503(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A verification reads no stored answer, so it still waits for an analysis thread first,
    and refuses 503 once its wait ends, shortened to a fifth of a second."""
    monkeypatch.setattr(analysis_routes, "RUN_WAIT_SECONDS", 0.2)
    stores = Stores()
    roots = _ReadBlockingSource(source(stores))
    roots.release.set()
    with _client(
        stores,
        roots,
        monkeypatch,
        analysis_max_concurrency=2,
        verify_principal=_PROBE_PRINCIPAL,
    ) as client:
        pair = _stored_pair(client)
        roots.release.clear()
        roots.entered.clear()
        held = threading.Thread(target=lambda: client.post(_PATH, json={"tree": _OTHER_TREE}))
        held.start()
        assert roots.entered.wait(5)
        refused = client.post(_PATH, json={"tree": pair, "verify": True}, headers=_PROBE)
        roots.release.set()
        held.join(5)

    assert refused.status_code == 503, refused.text
    assert refused.json()["code"] == "service_unavailable"


# Caller shares wider than any stage, for a test whose requests, all of one caller, fill a stage.
_UNSHARED = {"analysis_key_max_per_caller": 100, "analysis_max_per_caller": 100}


def _posting(
    client: TestClient,
    tree: dict[str, Any],
    answers: list[Any],
    *,
    headers: dict[str, str] | None = None,
) -> threading.Thread:
    """A started thread posting `tree`, appending the response and when it came to `answers`."""

    def post() -> None:
        response = client.post(_PATH, json={"tree": tree}, headers=headers)
        answers.append((response, time.monotonic()))

    thread = threading.Thread(target=post)
    thread.start()
    return thread


def test_a_request_waits_for_a_keying_thread_and_answers(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """One keying thread, held by a request resolving its roots: a second request that has
    entered the door waits for it, resolving nothing, and answers once it frees."""
    stores = Stores()
    roots = _GatedSource(source(stores))
    with (
        _client(stores, roots, monkeypatch, analysis_key_max_concurrency=1) as client,
        caplog.at_level(logging.INFO, logger=analysis_door.logger.name),
    ):
        answers: list[Any] = []
        held = _posting(client, _TREE, answers)
        assert roots.started.acquire(timeout=5)
        waiting = _posting(client, _OTHER_TREE, answers)
        _wait_for_calls(caplog, 2)
        assert not roots.started.acquire(timeout=0.2)
        roots.release.set()
        held.join(5)
        waiting.join(5)

    assert sorted(response.status_code for response, _ in answers) == [200, 200]


def test_the_keying_wait_refuses_503_past_its_queue_and_at_its_bound(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """One keying thread held and a queue of one: a third request refuses 503 at once, and the
    queued one refuses 503 when its wait reaches the bound, before the holder ends. The bound is
    shortened to one second, so the test waits that long."""
    monkeypatch.setattr(analysis_routes, "KEY_WAIT_SECONDS", 1.0)
    monkeypatch.setattr(analysis_routes, "KEY_QUEUE_PER_THREAD", 1)
    stores = Stores()
    roots = _GatedSource(source(stores))
    with (
        _client(stores, roots, monkeypatch, analysis_key_max_concurrency=1, **_UNSHARED) as client,
        caplog.at_level(logging.INFO, logger=analysis_door.logger.name),
    ):
        held_answers: list[Any] = []
        held = _posting(client, _TREE, held_answers)
        assert roots.started.acquire(timeout=5)
        queued_answers: list[Any] = []
        queued = _posting(client, _OTHER_TREE, queued_answers)
        _wait_for_calls(caplog, 2)
        over = client.post(_PATH, json={"tree": _UNSTORED_TREE})
        over_at = time.monotonic()
        queued.join(5)
        roots.release.set()
        held.join(5)

    ((waited, waited_at),) = queued_answers
    for refused in (over, waited):
        assert refused.status_code == 503, refused.text
        assert refused.json()["code"] == "service_unavailable"
    assert over_at < waited_at
    assert held_answers[0][0].status_code == 200


def test_a_release_swap_refuses_a_request_waiting_for_a_keying_thread(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A request waiting for the one keying thread refuses 503 soon after a swap replaces the
    release it bound, as a request waiting for a materialise permit does, well inside its
    5-second bound."""
    served = {"now": True}
    monkeypatch.setattr(analysis_routes, "bound_release_served", lambda: lambda: served["now"])
    stores = Stores()
    roots = _GatedSource(source(stores))
    with (
        _client(stores, roots, monkeypatch, analysis_key_max_concurrency=1) as client,
        caplog.at_level(logging.INFO, logger=analysis_door.logger.name),
    ):
        held_answers: list[Any] = []
        held = _posting(client, _TREE, held_answers)
        assert roots.started.acquire(timeout=5)
        answers: list[Any] = []
        waiting = _posting(client, _OTHER_TREE, answers)
        _wait_for_calls(caplog, 2)
        swapped_at = time.monotonic()
        served["now"] = False
        waiting.join(5)
        roots.release.set()
        held.join(5)

    ((refused, refused_at),) = answers
    assert refused.status_code == 503, refused.text
    assert refused.json()["code"] == "service_unavailable"
    assert refused_at - swapped_at < 1.0
    assert held_answers[0][0].status_code == 200


class _ReleaseRecordingSource(FakeRootSource):
    """Records the graph release bound as each root resolves and each frame is read."""

    def __init__(self, base: FakeRootSource) -> None:
        super().__init__(frames=base.frames, newest=base.newest, recipes=base.recipes)
        self.bound: list[object] = []

    def resolve(self, root, *, latest, trace_id, path_words=None):
        self.bound.append(bound_release_or_none())
        return super().resolve(root, latest=latest, trace_id=trace_id, path_words=path_words)

    def read(self, root: LocatedRoot) -> Frame:
        self.bound.append(bound_release_or_none())
        return super().read(root)


def test_keying_and_computing_read_the_release_the_request_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stores = Stores()
    roots = _ReleaseRecordingSource(source(stores))
    with _client(stores, roots, monkeypatch) as client:
        response = client.post(_PATH, json={"tree": _TREE})
        served = get_release_service().snapshot()

    assert response.status_code == 200, response.text
    assert len(roots.bound) == 4
    assert all(bound is served for bound in roots.bound)


def test_an_answer_stored_after_a_run_keyed_answers_without_computing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The keying hop finds no stored answer, as when another request stores it just after, so
    the run reads it again once it holds the key and answers it, reading no root."""
    stores = Stores()
    roots = source(stores)
    with _client(stores, roots, monkeypatch) as client:
        computed = client.post(_PATH, json={"tree": _TREE})
        assert computed.status_code == 200, computed.text
        reads, versions = roots.reads, stores.version_count()
        looks: list[bool] = []

        def first_look_misses(prepared: Any, **kwargs: Any) -> runner_answers.Answered | None:
            looks.append(True)
            if len(looks) == 1:
                return None
            return runner_answers.stored_answered(prepared, **kwargs)

        monkeypatch.setattr(analysis_door, "stored_answered", first_look_misses)
        monkeypatch.setattr(analysis_routes, "stored_answered", first_look_misses)
        again = client.post(_PATH, json={"tree": _TREE})

    assert again.status_code == 200, again.text
    assert again.content == computed.content
    assert len(looks) == 2
    assert (roots.reads, stores.version_count()) == (reads, versions)


def test_a_shutdown_between_the_keying_and_the_run_refuses_503(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The analysis executor shuts down while a request keys: the request then refuses 503 as it
    asks for an analysis thread, computing nothing."""
    stores = Stores()
    roots = _GatedSource(source(stores))
    shared = (DepsCell(), RunningAnalyses())
    with _client(stores, roots, monkeypatch, shared=shared) as client:
        answers: list[Any] = []
        posting = _posting(client, _TREE, answers)
        assert roots.started.acquire(timeout=5)
        shared[0].get().analysis_executor.executor.shutdown(wait=False)
        roots.release.set()
        posting.join(5)

    ((refused, _),) = answers
    assert refused.status_code == 503, refused.text
    assert refused.json()["code"] == "service_unavailable"
    assert roots.reads == 0
    assert stores.version_count() == 0


def test_a_request_whose_key_is_running_joins_it_with_202_reading_no_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stores = Stores()
    roots = _ReadBlockingSource(source(stores))
    with _client(stores, roots, monkeypatch) as client:
        answers: list[Any] = []
        held = threading.Thread(
            target=lambda: answers.append(client.post(_PATH, json={"tree": _TREE}))
        )
        held.start()
        assert roots.entered.wait(5)
        joined = client.post(_PATH, json={"tree": _TREE})
        reads = roots.reads
        roots.release.set()
        held.join(5)
        stored = client.post(_PATH, json={"tree": _TREE})

    assert joined.status_code == 202, joined.text
    assert joined.json() == {"status": "pending", "retry_after_s": 5.0, "operations": []}
    assert joined.headers["retry-after"] == "5"
    assert reads == 0
    assert answers[0].status_code == 200, answers[0].text
    assert stored.json() == answers[0].json()


def test_a_vouched_request_without_a_caller_header_still_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The door spends no allowance, so a vouched request missing `x-dfo-caller` logs its
    caller as unresolved and is served."""
    monkeypatch.setenv("DFO_CALLER_PRINCIPAL", "website-secret")
    stores = Stores()
    with _client(stores, source(stores), monkeypatch) as client:
        response = client.post(
            _PATH, json={"tree": _TREE}, headers={"x-dfo-caller-principal": "website-secret"}
        )

    assert response.status_code == 200, response.text


@pytest.mark.parametrize("first", ["post", "check"])
def test_a_live_check_and_a_post_of_one_key_compute_it_once(
    monkeypatch: pytest.MonkeyPatch, first: str
) -> None:
    """A live share slot check and `POST /api/datasets/analysis` share the app's
    `RunningAnalyses`, so whichever arrives second while the key computes answers pending."""
    stores = Stores()
    roots = _ReadBlockingSource(source(stores))
    roots.release.set()
    shared = (DepsCell(), RunningAnalyses())
    monkeypatch.setattr(newest_frames, "LiveRootSource", lambda **_: roots)
    check = DatasetsNewestFrames(shared[0], running=shared[1], budget_seconds=5)
    with _client(stores, roots, monkeypatch, shared=shared) as client:
        stored = client.post(_PATH, json={"tree": _TREE})
        assert stored.status_code == 200, stored.text
        member = stored.json()["ref"]["members"][0]
        frame = FrameRef(
            spec_id=member["spec"]["spec_id"], content_version=member["content_version"]
        )
        # The request a check makes of the stored frame: its recipe on the newest versions.
        rerun = {
            "tree": {"spec_id": frame.spec_id, "content_version": frame.content_version},
            "latest": True,
        }

        def post() -> Any:
            return client.post(_PATH, json=rerun)

        def newest() -> Any:
            return check.newest(frame, rendering=None)

        held_call, second_call = (post, newest) if first == "post" else (newest, post)
        roots.entered.clear()
        roots.release.clear()
        answers: list[Any] = []
        # The check runs as the share door runs it, under the caller's bound release.
        held = threading.Thread(
            target=contextvars.copy_context().run, args=(lambda: answers.append(held_call()),)
        )
        held.start()
        assert roots.entered.wait(5)
        reads = roots.reads
        second = second_call()
        reads_while_held = roots.reads - reads
        roots.release.set()
        held.join(5)

    if first == "post":
        assert second == NewestPending(retry_after_s=5.0)
        assert answers[0].status_code == 200, answers[0].text
    else:
        assert second.status_code == 202, second.text
        assert second.json() == {"status": "pending", "retry_after_s": 5.0, "operations": []}
        assert isinstance(answers[0], FrameRef)
    assert reads_while_held == 0


class _FailingOnceSource(FakeRootSource):
    """Refuses the first frame read as expired."""

    def __init__(self, base: FakeRootSource) -> None:
        super().__init__(frames=base.frames, newest=base.newest, recipes=base.recipes)
        self.failed = False

    def read(self, root: LocatedRoot) -> Frame:
        if not self.failed:
            self.failed = True
            raise RootExpired(
                spec_id=root.dataset.spec_id,
                content_version=root.dataset.content_version,
                reason="expired",
            )
        return super().read(root)


def test_a_run_that_fails_releases_its_key(monkeypatch: pytest.MonkeyPatch) -> None:
    stores = Stores()
    roots = _FailingOnceSource(source(stores))
    with _client(stores, roots, monkeypatch) as client:
        failed = client.post(_PATH, json={"tree": _TREE})
        retried = client.post(_PATH, json={"tree": _TREE})

    assert failed.json()["code"] == "artifact_expired", failed.text
    assert retried.status_code == 200, retried.text
    assert roots.reads == 2


class _PublishFailingSource(FakeRootSource):
    """Refuses every frame read with a server fault the route renders itself."""

    def __init__(self, base: FakeRootSource) -> None:
        super().__init__(frames=base.frames, newest=base.newest, recipes=base.recipes)

    def read(self, root: LocatedRoot) -> Frame:
        raise PublishRecordMissing(
            spec_id=root.dataset.spec_id, content_version=root.dataset.content_version
        )


def test_a_server_fault_the_route_renders_logs_its_traceback_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    stores = Stores()
    with (
        _client(stores, _PublishFailingSource(source(stores)), monkeypatch) as client,
        caplog.at_level(logging.ERROR),
    ):
        response = client.post(_PATH, json={"tree": _TREE})

    assert response.status_code == 500, response.text
    assert response.json()["code"] == "internal_error"
    logged = [r for r in caplog.records if r.exc_info is not None]
    assert len(logged) == 1, [r.getMessage() for r in caplog.records]
    assert isinstance(logged[0].exc_info[1], PublishRecordMissing)


def _member(spec_id: str, content_version: str) -> dict[str, Any]:
    ref = ref_of((AID, AID_V1))
    ref["members"][0]["spec"]["spec_id"] = spec_id
    ref["members"][0]["content_version"] = content_version
    return {"ref": ref}


@pytest.mark.parametrize(
    "root",
    [
        pytest.param(_member("spec_BAD", AID_V1), id="spec-id-off-grammar"),
        pytest.param(_member(AID, "cv_BAD"), id="version-off-grammar"),
        pytest.param(_member(AID, "ocv_" + "1" * 32), id="spec-id-with-a-derived-version"),
        pytest.param(_member("ops_" + "1" * 32, AID_V1), id="derived-id-with-a-dataset-version"),
    ],
)
def test_a_ref_member_off_the_id_grammar_refuses_the_request(
    monkeypatch: pytest.MonkeyPatch, root: dict[str, Any]
) -> None:
    """As a dataset or derived root off its grammar does, before any root is read."""
    stores = Stores()
    with _client(stores, source(stores), monkeypatch) as client:
        response = client.post(_PATH, json={"tree": step("aggregate", root, aggregation="sum")})

    assert response.status_code == 400, response.text
    assert response.json()["code"] == "request_invalid"


_CONTRADICTING_CUT = {"party_totals": True, "without_party_totals": True}


def _ref_contradicting_the_cut() -> dict[str, Any]:
    ref = ref_of((AID, AID_V1))
    ref["members"][0]["artifact"]["rendering"].update(_CONTRADICTING_CUT)
    return {"ref": ref}


@pytest.mark.parametrize(
    ("root", "pointer_tail"),
    [
        pytest.param(
            {**dataset(AID, AID_V1), "rendering": _CONTRADICTING_CUT},
            "/rendering/party_totals",
            id="dataset-root",
        ),
        pytest.param(
            _ref_contradicting_the_cut(), "/artifact/rendering/party_totals", id="ref-member"
        ),
    ],
)
def test_a_root_whose_party_totals_contradicts_without_party_totals_refuses(
    monkeypatch: pytest.MonkeyPatch, root: dict[str, Any], pointer_tail: str
) -> None:
    stores = Stores()
    with _client(stores, source(stores), monkeypatch) as client:
        response = client.post(_PATH, json={"tree": step("aggregate", root, aggregation="sum")})

    assert response.status_code == 400, response.text
    assert response.json()["code"] == "request_invalid"
    assert response.json()["pointer"].endswith(pointer_tail)


@pytest.mark.parametrize("path", [_PATH, f"{_PATH}/anchor"])
def test_a_wrong_method_on_an_analysis_route_answers_405(
    monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    stores = Stores()
    with _client(stores, source(stores), monkeypatch) as client:
        response = client.get(path)

    assert response.status_code == 405, response.text


_PROBE_PRINCIPAL = "probe-verify-secret"
_PROBE = {"x-dfo-principal": _PROBE_PRINCIPAL}


def _writes(stores: Stores) -> tuple[int, int]:
    """Rows written to the dataset store so far, and objects held in the artifact buckets."""
    objects = sum(len(bucket.objects) for bucket in stores.gcs.buckets.values())
    return stores.store.total_changes, objects


class _ExpiringSource(FakeRootSource):
    """`base`, with each version in `expired` refused `RootExpired` by the step it maps to
    (`locate` or `read`), refused `SnapshotRevoked` as it resolves (`revoked`), or refused
    `Frame1PastDecodeBound` as it is located, a frame1 document past the decode bound
    (`decode`)."""

    def __init__(self, base: FakeRootSource) -> None:
        super().__init__(frames=base.frames, newest=base.newest, recipes=base.recipes)
        self.expired: dict[tuple[str, str], str] = {}

    def resolve(
        self,
        root: SpecRoot | DatasetRoot,
        *,
        latest: bool,
        trace_id: str | None,
        path_words: frozenset[str] | None = None,
    ) -> ResolvedRoot:
        resolved = super().resolve(root, latest=latest, trace_id=trace_id, path_words=path_words)
        pair = (resolved.dataset.spec_id, resolved.dataset.content_version)
        if self.expired.get(pair) == "revoked":
            raise SnapshotRevoked(id=pair[0], content_version=pair[1], reason="taken down")
        return resolved

    def locate(self, root: ResolvedRoot) -> LocatedRoot:
        pair = (root.dataset.spec_id, root.dataset.content_version)
        if self.expired.get(pair) == "locate":
            raise RootExpired(spec_id=pair[0], content_version=pair[1], reason="aged out")
        if self.expired.get(pair) == "decode":
            raise Frame1PastDecodeBound("frame1 too large", ceiling_kind="bytes", count=2, cap=1)
        return super().locate(root)

    def read(self, root: LocatedRoot) -> Frame:
        pair = (root.dataset.spec_id, root.dataset.content_version)
        if self.expired.get(pair) == "read":
            raise RootExpired(spec_id=pair[0], content_version=pair[1], reason="file gone")
        return super().read(root)


class _RenamingSource(FakeRootSource):
    """`base`, naming each root's frame under another pair once `renamed` is set, as an
    earlier derivation of `analysis_roots.frame_ref_for` named it."""

    def __init__(self, base: FakeRootSource) -> None:
        super().__init__(frames=base.frames, newest=base.newest, recipes=base.recipes)
        self.renamed = False

    def resolve(
        self,
        root: SpecRoot | DatasetRoot,
        *,
        latest: bool,
        trace_id: str | None,
        path_words: frozenset[str] | None = None,
    ) -> ResolvedRoot:
        resolved = super().resolve(root, latest=latest, trace_id=trace_id, path_words=path_words)
        if not self.renamed:
            return resolved
        digest = hashlib.sha256(resolved.dataset.content_version.encode()).hexdigest()
        frame = EngineFrameRef(
            spec_id=resolved.dataset.spec_id, content_version=f"cv_{digest[:32]}"
        )
        record = {**resolved.record, "frame": frame.model_dump()}
        return ResolvedRoot(
            frame=frame,
            dataset=resolved.dataset,
            record=record,
            rendering=resolved.rendering,
            rows=resolved.rows,
        )


def _sweep_marked(stores: Stores, pair: dict[str, str]) -> None:
    """Give each root of the recipe stored under `pair` the `read_options` the recipe sweep
    records on a root whose options it rewrites, which no hash reads."""
    recipe = stores.recipe_store.read_recipe(**pair)
    assert recipe is not None
    roots = [
        {**root, "read_options": {**root["options"], "columns": ["kind"]}}
        for root in recipe.body["roots"]
    ]
    with stores.store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.frame_recipe SET recipe = %s "
            "WHERE subject_id = %s AND content_version = %s",
            ({**recipe.body, "roots": roots}, pair["spec_id"], pair["content_version"]),
        )


def _stored_pair(client: TestClient) -> dict[str, str]:
    first = client.post(_PATH, json={"tree": _TREE})
    assert first.status_code == 200, first.text
    member = first.json()["ref"]["members"][0]
    return {"spec_id": member["spec"]["spec_id"], "content_version": member["content_version"]}


def test_verify_computes_a_stored_frame_again_and_writes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A verification reads its roots past the stored answer, names the frame stored under the
    tree's pair, and writes no row and no object."""
    stores = Stores()
    roots = source(stores)
    with _client(stores, roots, monkeypatch, verify_principal=_PROBE_PRINCIPAL) as client:
        stored = _stored_pair(client)
        stored_cv = client.post(_PATH, json={"tree": _TREE}).json()["frame_content_version"]
        reads, writes = roots.reads, _writes(stores)
        response = client.post(_PATH, json={"tree": stored, "verify": True}, headers=_PROBE)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "verified"
    assert body["outcome"] == "same"
    assert body["frame"] == body["stored"] == stored
    assert body["frame_content_version"] == body["stored_frame_content_version"] == stored_cv
    assert body["stored_execution_identity"] == "|".join(body["execution_identity"].values())
    assert body["unavailable_roots"] == []
    assert response.headers["cache-control"] == "no-store"
    assert roots.reads == reads + 2
    assert _writes(stores) == writes


def test_verify_reports_a_frame_the_pinned_roots_no_longer_compute_as_different(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stored answer is skipped: the pinned root now holds other bytes, so the frame
    computed again differs from the stored one."""
    stores = Stores()
    roots = source(stores)
    with _client(stores, roots, monkeypatch, verify_principal=_PROBE_PRINCIPAL) as client:
        stored = _stored_pair(client)
        stored_cv = client.post(_PATH, json={"tree": _TREE}).json()["frame_content_version"]
        roots.frames[(AID, AID_V1)] = aid_frame(scale=3.0)
        writes = _writes(stores)
        response = client.post(_PATH, json={"tree": stored, "verify": True}, headers=_PROBE)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["outcome"] == "different"
    assert body["stored_frame_content_version"] == stored_cv
    assert body["frame_content_version"] != stored_cv
    assert _writes(stores) == writes


_CODES = {"locate": "artifact_expired", "read": "artifact_expired", "revoked": "snapshot_revoked"}


@pytest.mark.parametrize(
    ("aid_at", "population_at"),
    [
        ("locate", "locate"),
        ("read", "read"),
        ("revoked", "revoked"),
        ("revoked", "read"),
        ("locate", "read"),
    ],
)
def test_verify_names_every_root_whose_pinned_version_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch, aid_at: str, population_at: str
) -> None:
    """Every root that cannot be read is named, whether its frame aged out before it is read,
    its file went as it is read, or its version was taken down, and a root that fails as it
    resolves leaves the others still read."""
    stores = Stores()
    roots = _ExpiringSource(source(stores))
    with _client(stores, roots, monkeypatch, verify_principal=_PROBE_PRINCIPAL) as client:
        stored = _stored_pair(client)
        roots.expired = {(AID, AID_V1): aid_at, (POPULATION, POPULATION_V1): population_at}
        writes = _writes(stores)
        response = client.post(_PATH, json={"tree": stored, "verify": True}, headers=_PROBE)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["outcome"] == "roots_unavailable"
    assert body["frame"] is None and body["frame_content_version"] is None
    assert body["stored"] == stored and body["stored_frame_content_version"] is not None
    assert sorted(
        (root["spec_id"], root["content_version"], root["code"])
        for root in body["unavailable_roots"]
    ) == [(AID, AID_V1, _CODES[aid_at]), (POPULATION, POPULATION_V1, _CODES[population_at])]
    assert _writes(stores) == writes


@pytest.mark.parametrize("aid_at", [None, "revoked"])
def test_verify_refuses_a_root_past_the_decode_bound_422_with_no_outcome(
    monkeypatch: pytest.MonkeyPatch, aid_at: str | None
) -> None:
    """A root refused as located for a frame1 document past the decode bound refuses the
    verification 422 `over_ceiling` (`bytes`) with no outcome, a root found unreadable before
    it or not: the bound is the instance's, derived from its flat charge, so the refusal is
    for capacity and says nothing about the computation."""
    stores = Stores()
    roots = _ExpiringSource(source(stores))
    with _client(stores, roots, monkeypatch, verify_principal=_PROBE_PRINCIPAL) as client:
        stored = _stored_pair(client)
        roots.expired = {(POPULATION, POPULATION_V1): "decode"}
        if aid_at is not None:
            roots.expired[(AID, AID_V1)] = aid_at
        response = client.post(_PATH, json={"tree": stored, "verify": True}, headers=_PROBE)

    assert response.status_code == 422, response.text
    body = response.json()
    assert (body["code"], body["ceiling_kind"]) == ("over_ceiling", "bytes")
    assert "outcome" not in body


@pytest.mark.parametrize("swept", [False, True], ids=["as-recorded", "swept"])
def test_verify_reports_a_stored_frame_whose_roots_it_named_under_older_pairs_as_the_same(
    monkeypatch: pytest.MonkeyPatch, swept: bool
) -> None:
    """A stored run named its roots' frames under pairs this runner no longer derives, so the
    `quotient_of` step's rows carry another `ops_` id and the frame `cv_`s differ. The output
    digest names that variable by what was computed, so the answer reproduces. A root the
    recipe sweep rewrote records the options it found in `read_options`, which name the file
    the stored frame was read from and play no part in matching it to the root computed."""
    stores = Stores()
    roots = _RenamingSource(source(stores))
    with _client(stores, roots, monkeypatch, verify_principal=_PROBE_PRINCIPAL) as client:
        stored = _stored_pair(client)
        if swept:
            _sweep_marked(stores, stored)
        roots.renamed = True
        response = client.post(_PATH, json={"tree": stored, "verify": True}, headers=_PROBE)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["frame_content_version"] != body["stored_frame_content_version"]
    assert body["outcome"] == "same"
    assert body["stored_output_digest"] == body["output_digest"]


def test_verify_answers_a_failed_read_of_the_stored_frame_as_its_error_not_a_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The computation succeeds and reading the stored frame to compare it fails: the
    verification answers that failure's code, and records no refused computation."""
    stores = Stores()
    roots = _RenamingSource(source(stores))

    def refused(*_: Any, **__: Any) -> Any:
        raise OverCeilingError("frame1 too large", ceiling_kind="bytes", count=2, cap=1)

    with _client(stores, roots, monkeypatch, verify_principal=_PROBE_PRINCIPAL) as client:
        stored = _stored_pair(client)
        roots.renamed = True
        monkeypatch.setattr(runner_recording, "linked_stored_frame", refused)
        response = client.post(_PATH, json={"tree": stored, "verify": True}, headers=_PROBE)

    assert response.status_code == 422, response.text
    assert response.json()["code"] == "over_ceiling"


def _planning_refused(*_: Any, **__: Any) -> Any:
    def usd(basis: str) -> UnitRequest:
        return UnitRequest(
            currency="USD", prices="constant", base_year=2024, recipe=None, deflation_basis=basis
        )

    raise AnalysisRefused(
        Refusal.cross_frame_unit_mismatch(
            left_label="aid",
            left_unit=usd("donor"),
            right_label="debt",
            right_unit=usd("recipient"),
        )
    )


@pytest.mark.parametrize(
    ("hashed", "held", "status"),
    [(False, True, 503), (True, True, 200), (False, False, 200)],
    ids=["frame-read-cap-full", "no-read-cap-full", "frame-read-cap-free"],
)
def test_a_verification_whose_planning_refuses_reserves_only_to_read_the_stored_frame(
    monkeypatch: pytest.MonkeyPatch, hashed: bool, held: bool, status: int
) -> None:
    """A verification whose planning refuses computes nothing. It reads the stored frame only
    when the pair records no frame hash, and only under a reservation: with the outside cap
    full it refuses retryable 503, as any verification that cannot reserve at once does, and a
    pair recording its hash answers `different` taking no reservation. Verification reserves as
    the outside class, so the test fills that class's cap."""
    stores = Stores()
    roots = source(stores)
    shared = (DepsCell(), RunningAnalyses())
    with _client(
        stores,
        roots,
        monkeypatch,
        shared=shared,
        materialise_builds=2,
        verify_principal=_PROBE_PRINCIPAL,
    ) as client:
        stored = _stored_pair(client)
        monkeypatch.setattr(computing, "planned_request", _planning_refused)
        monkeypatch.setattr(verification, "planned_request", _planning_refused)
        if not hashed:
            held_file = runner_recording.held_file
            monkeypatch.setattr(
                runner_recording,
                "held_file",
                lambda *args: replace(held_file(*args), recorded_frame_sha256=None),
            )
            monkeypatch.setattr(
                runner_answers,
                "held_file",
                lambda *args: replace(held_file(*args), recorded_frame_sha256=None),
            )
            monkeypatch.setattr(
                verification,
                "held_file",
                lambda *args: replace(held_file(*args), recorded_frame_sha256=None),
            )
        permits = shared[0].get().materialise_ledger
        outside = (
            permits.try_reserve(permits.cap(CallerClass.outside), caller=CallerClass.outside)
            if held
            else None
        )
        assert (outside is not None) == held
        try:
            response = client.post(_PATH, json={"tree": stored, "verify": True}, headers=_PROBE)
        finally:
            if outside is not None:
                outside.release()

    assert response.status_code == status, response.text
    if status == 503:
        assert response.json()["code"] == "service_unavailable"
    else:
        body = response.json()
        assert body["outcome"] == "different"
        assert body["refusal_code"] == "cross_frame_unit_mismatch"
        assert body["stored_frame_content_version"] is not None


def test_a_verification_over_roots_past_the_root_row_bound_answers_with_no_reservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Roots whose recorded rows pass the root-row bound refuse before any frame is read, so
    the verification answers `different` with `over_ceiling` while the outside cap, the
    class it reserves as, is full, taking no reservation."""
    stores = Stores()
    roots = source(stores)
    shared = (DepsCell(), RunningAnalyses())
    with _client(
        stores,
        roots,
        monkeypatch,
        shared=shared,
        materialise_builds=2,
        verify_principal=_PROBE_PRINCIPAL,
    ) as client:
        stored = _stored_pair(client)
        bounds = analysis_door.analysis_bounds
        monkeypatch.setattr(
            analysis_door,
            "analysis_bounds",
            lambda current: replace(bounds(current), max_root_rows=1),
        )
        monkeypatch.setattr(
            record_verification,
            "analysis_bounds",
            lambda current: replace(bounds(current), max_root_rows=1),
        )
        permits = shared[0].get().materialise_ledger
        outside = permits.try_reserve(permits.cap(CallerClass.outside), caller=CallerClass.outside)
        assert outside is not None
        try:
            response = client.post(_PATH, json={"tree": stored, "verify": True}, headers=_PROBE)
        finally:
            outside.release()

    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["outcome"], body["refusal_code"]) == ("different", "over_ceiling")
    assert body["refusal_reason"].startswith("analysis_root_rows: ")


def test_a_verification_frees_its_computed_frame_before_it_gives_its_bytes_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The computed frame a verification compares with the stored one is unreachable when the
    reservation that prices it is given back, before the stored frame is read under a
    reservation of its own."""
    stores = Stores()
    roots = _RenamingSource(source(stores))
    computed: list[weakref.ref[object]] = []
    alive_at_release: list[int] = []

    class Tracked(computing.Computed):
        def __init__(self, **fields: Any) -> None:
            super().__init__(**fields)
            computed.append(weakref.ref(self))

    release = Reservation.release

    def recorded(reservation: Reservation) -> None:
        gc.collect()
        alive_at_release.append(sum(ref() is not None for ref in computed))
        release(reservation)

    with _client(stores, roots, monkeypatch, verify_principal=_PROBE_PRINCIPAL) as client:
        stored = _stored_pair(client)
        roots.renamed = True
        monkeypatch.setattr(computing, "Computed", Tracked)
        monkeypatch.setattr(runner_recording, "Computed", Tracked)
        monkeypatch.setattr(Reservation, "release", recorded)
        response = client.post(_PATH, json={"tree": stored, "verify": True}, headers=_PROBE)

    assert response.status_code == 200, response.text
    assert response.json()["outcome"] == "same"
    assert computed
    # The computation's reservation, then the stored frame's read.
    assert alive_at_release == [0, 0]


@pytest.mark.parametrize(
    ("computed", "hashed"),
    [(True, True), (True, False), (False, False)],
    ids=["computed", "computed-hashless", "refused"],
)
def test_verify_reads_the_stored_frame_inside_a_ledger_reservation(
    monkeypatch: pytest.MonkeyPatch, computed: bool, hashed: bool
) -> None:
    """Every read of the stored frame a verification compares with is made under a ledger
    reservation of its own, once the computation's has ended, priced on the pair's links
    before any is read (`pricing.stored_frame_compare`), and nothing else is held then. A pair
    recording no frame hash is decoded once, its frame hash and its output digest taken from
    that one read, and so is the pair a refused computation compares with, with no computed
    frame."""
    stores = Stores()
    roots = _RenamingSource(source(stores))
    shared = (DepsCell(), RunningAnalyses())
    # Per stored frame read: the bytes held when it starts, the copy it decodes, its rows, and
    # the bytes held once that copy is decoded.
    reads: list[list[Any]] = []
    linked = runner_recording.linked_stored_frame
    decode = renditions.read_stored_frame

    def held() -> int:
        return sum(shared[0].get().materialise_ledger.held_by_class().values())

    def recorded(*args: Any, **kwargs: Any) -> Any:
        reads.append([held()])
        return linked(*args, **kwargs)

    decodes: list[str] = []

    def decoded(data: bytes, *, media_type: str, digest: str) -> Frame:
        frame = decode(data, media_type=media_type, digest=digest)
        decodes.append(digest)
        reads[-1].extend([digest, frame.num_rows, held()])
        return frame

    with _client(
        stores, roots, monkeypatch, shared=shared, verify_principal=_PROBE_PRINCIPAL
    ) as client:
        stored = _stored_pair(client)
        if computed:
            roots.renamed = True
        else:
            roots.frames[(POPULATION, POPULATION_V1)] = aid_frame()
        if not hashed:
            held_file = runner_recording.held_file
            monkeypatch.setattr(
                runner_recording,
                "held_file",
                lambda *args: replace(held_file(*args), recorded_frame_sha256=None),
            )
            monkeypatch.setattr(
                runner_answers,
                "held_file",
                lambda *args: replace(held_file(*args), recorded_frame_sha256=None),
            )
            monkeypatch.setattr(
                verification,
                "held_file",
                lambda *args: replace(held_file(*args), recorded_frame_sha256=None),
            )
        monkeypatch.setattr(runner_recording, "linked_stored_frame", recorded)
        monkeypatch.setattr(renditions, "read_stored_frame", decoded)
        response = client.post(_PATH, json={"tree": stored, "verify": True}, headers=_PROBE)
        locations = {
            location.artifact_digest: location
            for location in stores.snapshot_reader.read_artifact_locations(
                stored["spec_id"], stored["content_version"]
            )
        }

    assert response.status_code == 200, response.text
    assert response.json()["outcome"] == ("same" if computed else "different")
    assert len(reads) == 1
    assert len(decodes) == 1
    for at_start, digest, _rows, at_decode in reads:
        assert digest in locations
        assert at_start == at_decode == _compare_price(list(locations.values())).bytes


def _compare_price(locations: list[StoredArtifactLocation]) -> Price:
    """What a comparison's read of a pair's stored frame over `locations` reserves."""
    return pricing.stored_frame_compare(
        comparable_frame_copies(
            locations,
            frame1_max_bytes=Frame1DecodeSettings.from_env().frame1_decode_max_bytes,
        ),
        rows=PUBLISH_MAX_ROWS,
        ledger=None,
    )


class _CopyingSource(_RenamingSource):
    """`_RenamingSource` that reads each root as a frame of its own, which `alive` watches."""

    def __init__(self, base: FakeRootSource, alive: list[weakref.ref[object]]) -> None:
        super().__init__(base)
        self._alive = alive

    def read(self, root: LocatedRoot) -> Frame:
        frame = copy.copy(super().read(root))
        self._alive.append(weakref.ref(frame))
        return frame


@pytest.mark.parametrize("call", ["run", "anchor", "verify"])
def test_a_door_frees_every_frame_it_read_or_computed_before_it_gives_its_bytes_back(
    monkeypatch: pytest.MonkeyPatch, call: str
) -> None:
    """The root frames a run, an anchor or a verification reads, and the frame it computes,
    are unreachable when the reservation that prices them is given back."""
    stores = Stores()
    alive: list[weakref.ref[object]] = []
    roots = _CopyingSource(source(stores), alive)
    alive_at_release: list[int] = []

    class Tracked(computing.Computed):
        def __init__(self, **fields: Any) -> None:
            super().__init__(**fields)
            alive.append(weakref.ref(self))

    release = Reservation.release

    def recorded(reservation: Reservation) -> None:
        gc.collect()
        alive_at_release.append(sum(ref() is not None for ref in alive))
        release(reservation)

    with _client(stores, roots, monkeypatch, verify_principal=_PROBE_PRINCIPAL) as client:
        stored = _stored_pair(client) if call == "verify" else None
        roots.renamed = call == "verify"
        alive.clear()
        monkeypatch.setattr(computing, "Computed", Tracked)
        monkeypatch.setattr(runner_recording, "Computed", Tracked)
        monkeypatch.setattr(Reservation, "release", recorded)
        if call == "verify":
            response = client.post(_PATH, json={"tree": stored, "verify": True}, headers=_PROBE)
        elif call == "anchor":
            body = {
                "roots": [dataset(AID, AID_V1)],
                "populations": [{"spec_id": AID, "bindings": {}}],
            }
            response = client.post(f"{_PATH}/anchor", json=body)
        else:
            response = client.post(_PATH, json={"tree": _TREE})

    assert response.status_code == 200, response.text
    assert alive
    # A verification's stored frame is read, compared by its output digest, under a reservation
    # of its own once the computation's has ended.
    assert alive_at_release == ([0, 0] if call == "verify" else [0])


@pytest.mark.parametrize("refusal", ["output-cap", "engine"])
def test_verify_reports_a_refused_computation_as_different(
    monkeypatch: pytest.MonkeyPatch, refusal: str
) -> None:
    """The computation is refused, its output past the rows the publish door stores or the
    engine declining a pinned root that now holds other data: the answer does not reproduce,
    and the refusal is recorded, so the probe reads a result. The stored pair's records are
    read once the verification's reservation has ended (`pricing`, rules 2 and 3)."""
    stores = Stores()
    roots = source(stores)
    with _client(stores, roots, monkeypatch, verify_principal=_PROBE_PRINCIPAL) as client:
        stored = _stored_pair(client)
        if refusal == "output-cap":
            monkeypatch.setattr(computing, "PUBLISH_MAX_ROWS", 1)
            monkeypatch.setattr(runner_recording, "PUBLISH_MAX_ROWS", 1)
        else:
            roots.frames[(POPULATION, POPULATION_V1)] = aid_frame()
        writes = _writes(stores)
        held_file = runner_recording.held_file
        held_at_read: list[bool] = []

        def recorded(*args: Any, **kwargs: Any) -> Any:
            held_at_read.append(holding())
            return held_file(*args, **kwargs)

        monkeypatch.setattr(runner_recording, "held_file", recorded)
        monkeypatch.setattr(runner_answers, "held_file", recorded)
        monkeypatch.setattr(verification, "held_file", recorded)
        response = client.post(_PATH, json={"tree": stored, "verify": True}, headers=_PROBE)

    assert held_at_read == [False]
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["outcome"] == "different"
    assert body["frame"] is None
    assert body["stored_frame_content_version"] is not None
    assert body["refusal_code"] == ("over_ceiling" if refusal == "output-cap" else "role_ambiguous")
    assert body["refusal_reason"]
    assert _writes(stores) == writes


@pytest.mark.parametrize(
    "headers",
    [{}, {"x-dfo-principal": "someone-else"}, {"x-dfo-principal": "refresh-secret"}],
    ids=["no-principal", "another-principal", "refresh-principal"],
)
def test_verify_from_a_caller_without_the_verify_grant_refuses_403(
    monkeypatch: pytest.MonkeyPatch, headers: dict[str, str]
) -> None:
    stores = Stores()
    roots = source(stores)
    with _client(
        stores,
        roots,
        monkeypatch,
        verify_principal=_PROBE_PRINCIPAL,
        live_refresh_principal="refresh-secret",
    ) as client:
        stored = _stored_pair(client)
        reads = roots.reads
        response = client.post(_PATH, json={"tree": stored, "verify": True}, headers=headers)

    assert response.status_code == 403, response.text
    assert response.json()["code"] == "verify_not_permitted"
    assert roots.reads == reads


@pytest.mark.parametrize(
    "request_body",
    [
        {"tree": _TREE, "verify": True, "latest": True},
        {"tree": step("aggregate", {"spec_id": AID}, aggregation="sum"), "verify": True},
    ],
    ids=["latest", "spec-root"],
)
def test_verify_of_a_tree_naming_no_version_refuses_400(
    monkeypatch: pytest.MonkeyPatch, request_body: dict[str, Any]
) -> None:
    stores = Stores()
    with _client(stores, source(stores), monkeypatch, verify_principal=_PROBE_PRINCIPAL) as client:
        response = client.post(_PATH, json=request_body, headers=_PROBE)

    assert response.status_code == 400, response.text
    assert response.json()["code"] == "request_invalid"


_STORED_TREE = step(
    "quotient_of", {"spec_id": AID}, {"spec_id": POPULATION}, on={"destination": "place"}
)
_PINNED_NEWEST = step(
    "quotient_of",
    dataset(AID, AID_V2),
    dataset(POPULATION, POPULATION_V1),
    on={"destination": "place"},
)
# The members of every 200 to a request without `include` or `latest: "stored"`, in order.
_LEGACY_MEMBERS = [
    "status",
    "ref",
    "frame_content_version",
    "output_digest",
    "summary",
    "rows",
    "role_keys",
    "stat_var_count",
    "exclusions",
    "time",
    "execution_identity",
    "resolved_periods",
    "derived_roots",
    "stat_vars_summed",
    "warnings",
]


def test_a_stored_request_answers_the_pinned_requests_frame_with_its_roots_heads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`latest: "stored"` keys over the versions its roots resolved to as a pinned request
    naming them does, so it answers the frame that request stored, reading no root, and adds
    each dataset's head version and freshness once."""
    stores = Stores()
    roots = source(stores, freshness={POPULATION: "pending"})
    with _client(stores, roots, monkeypatch) as client:
        pinned = client.post(_PATH, json={"tree": _PINNED_NEWEST})
        reads = roots.reads
        stored = client.post(_PATH, json={"tree": _STORED_TREE, "latest": "stored"})

    assert pinned.status_code == 200, pinned.text
    assert stored.status_code == 200, stored.text
    body = stored.json()
    assert body.pop("resolved_roots") == [
        {"spec_id": AID, "content_version": AID_V2, "freshness": "current"},
        {"spec_id": POPULATION, "content_version": POPULATION_V1, "freshness": "pending"},
    ]
    assert body == pinned.json()
    assert roots.reads == reads
    assert "stored" in {latest for _, _, latest in roots.resolved}


def test_a_request_without_include_answers_the_legacy_members_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stores = Stores()
    with _client(stores, source(stores), monkeypatch) as client:
        computed = client.post(_PATH, json={"tree": _TREE})
        stored = client.post(_PATH, json={"tree": _TREE})

    assert list(computed.json()) == _LEGACY_MEMBERS
    assert stored.content == computed.content


@pytest.mark.parametrize(
    ("include", "summary"),
    [
        pytest.param(["manifest"], False, id="manifest"),
        pytest.param(["manifest", "summary"], True, id="manifest-and-summary"),
    ],
)
def test_include_manifest_embeds_the_manifest_the_derived_route_answers(
    monkeypatch: pytest.MonkeyPatch, include: list[str], summary: bool
) -> None:
    """On a computed answer and on a stored one, the embedded manifest is the derived route's
    body, and `summary` comes only when `include` names it."""
    stores = Stores()
    with _client(stores, source(stores), monkeypatch) as client:
        computed = client.post(_PATH, json={"tree": _TREE, "include": include})
        stored = client.post(_PATH, json={"tree": _TREE, "include": include})
        member = computed.json()["ref"]["members"][0]
        manifest = client.get(
            f"/api/datasets/derived/{member['spec']['spec_id']}/{member['content_version']}"
        )

    assert manifest.status_code == 200, manifest.text
    for response in (computed, stored):
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["manifest"] == manifest.json()
        assert ("summary" in body) is summary
        assert "resolved_roots" not in body


def _carrying(stores: Stores) -> CarryingRootSource:
    """`source(stores)` whose roots carry no facts until a test sets `carried`."""
    held = source(stores)
    return CarryingRootSource(frames=held.frames, newest=held.newest, recipes=held.recipes)


# Aid summed per year: additive across entities exactly where its root is.
_SUMMED = step("aggregate", dataset(AID, AID_V1), aggregation="sum", group_by=["time_period"])


@pytest.mark.parametrize("include", [[], ["manifest"]], ids=["empty", "manifest"])
def test_a_stored_answer_whose_roots_move_its_complete_through_is_a_miss_without_its_summary(
    monkeypatch: pytest.MonkeyPatch, include: list[str]
) -> None:
    """A request that leaves `summary` out still checks the record of the frame's facts against
    its roots' facts now: a root complete through 2022 moves the result's `complete_through`
    from null, so the stored body is a miss and the run reads its roots again, and the embedded
    manifest states the recomputed record."""
    stores = Stores()
    roots = _carrying(stores)
    with _client(stores, roots, monkeypatch) as client:
        first = client.post(_PATH, json={"tree": _TREE, "include": include})
        reads = roots.reads
        roots.carried = CarriedFacts(complete_through="2022")
        again = client.post(_PATH, json={"tree": _TREE, "include": include})

    assert first.status_code == again.status_code == 200, again.text
    assert roots.reads > reads
    if "manifest" in include:
        assert first.json()["manifest"]["move_facts"]["periods"]["complete_through"] is None
        assert again.json()["manifest"]["move_facts"]["periods"]["complete_through"] == "2022"


def _frame_record(stores: Stores) -> dict[str, Any]:
    """The one derived frame's move facts record row (`datasets.move_facts`)."""
    with stores.store.transaction() as tx:
        (row,) = tx.fetch_all("SELECT * FROM datasets.move_facts WHERE subject_id LIKE 'ops_%'", ())
    return dict(row)


@pytest.mark.parametrize(
    "include", [[], ["summary"], ["summary", "manifest"]], ids=["lean", "summary", "manifest"]
)
def test_a_stored_answer_whose_record_lost_a_member_since_is_a_miss_once(
    monkeypatch: pytest.MonkeyPatch, include: list[str]
) -> None:
    """A record of the frame file whose facts lost `sum_all` since its run read it back,
    which a default would read as a passing check, is one this build cannot read. The stored
    answer does not stand over it: the run computes the answer again, rewrites the record and
    states whole facts, and the request after it reads no root."""
    stores = Stores()
    roots = _carrying(stores)
    with _client(stores, roots, monkeypatch) as client:
        assert client.post(_PATH, json={"tree": _SUMMED}).status_code == 200
        row = _frame_record(stores)
        record = cast("dict[str, Any]", row["move_facts"])
        facts = {k: v for k, v in record["facts"].items() if k != "sum_all"}
        with stores.store.transaction() as tx:
            tx.execute(
                "UPDATE datasets.move_facts SET move_facts = %s "
                "WHERE subject_id = %s AND content_version = %s AND stamp = %s",
                (
                    {**record, "facts": facts},
                    row["subject_id"],
                    row["content_version"],
                    row["stamp"],
                ),
            )
        reads = roots.reads
        again = client.post(_PATH, json={"tree": _SUMMED, "include": include})
        recomputed = roots.reads
        client.post(_PATH, json={"tree": _SUMMED, "include": include})

    assert again.status_code == 200, again.text
    assert recomputed > reads
    assert roots.reads == recomputed
    assert _frame_record(stores)["move_facts"] == record
    if "summary" in include:
        assert "sum_all" in again.json()["summary"]["move_facts"]
    if "manifest" in include:
        assert again.json()["manifest"]["move_facts"] == again.json()["summary"]["move_facts"]


@pytest.mark.parametrize(
    "include", [["summary", "manifest"], ["manifest"]], ids=["with-summary", "manifest-only"]
)
def test_a_root_gaining_facts_recomputes_and_the_response_states_one_set(
    monkeypatch: pytest.MonkeyPatch, include: list[str]
) -> None:
    """Once a root's link gains facts that move the result's additivity, the stored record no
    longer stands, so a repeat computes the answer again and rewrites the record; its summary,
    its embedded manifest and the derived GET state that record, with or without the
    summary."""
    stores = Stores()
    roots = _carrying(stores)
    with _client(stores, roots, monkeypatch) as client:
        first = client.post(_PATH, json={"tree": _SUMMED, "include": ["summary"]})
        assert first.status_code == 200, first.text
        assert first.json()["summary"]["move_facts"]["additive_across_entities"] is None
        reads = roots.reads
        roots.carried = CarriedFacts(additive_across_entities=True)
        response = client.post(_PATH, json={"tree": _SUMMED, "include": include})
        member = response.json()["ref"]["members"][0]
        derived = client.get(
            f"/api/datasets/derived/{member['spec']['spec_id']}/{member['content_version']}"
        )

    assert response.status_code == derived.status_code == 200, response.text
    assert roots.reads > reads
    facts = response.json()["manifest"]["move_facts"]
    assert facts["additive_across_entities"] is True
    assert derived.json()["move_facts"] == facts
    if "summary" in include:
        assert response.json()["summary"]["move_facts"] == facts


@pytest.mark.parametrize("include", [[], ["summary"]], ids=["empty", "summary"])
def test_include_without_manifest_embeds_none(
    monkeypatch: pytest.MonkeyPatch, include: list[str]
) -> None:
    stores = Stores()
    with _client(stores, source(stores), monkeypatch) as client:
        legacy = client.post(_PATH, json={"tree": _TREE}).json()
        response = client.post(_PATH, json={"tree": _TREE, "include": include})

    assert response.status_code == 200, response.text
    expected = {**legacy}
    if "summary" not in include:
        del expected["summary"]
    assert response.json() == expected


def test_a_lean_stored_hit_reads_the_answer_without_its_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stored hit whose request leaves `summary` out asks the store for the body without it,
    so the store neither sends nor parses it."""
    stores = Stores()
    asked: list[bool] = []
    read_answer = stores.recipe_store.read_answer

    def spying(*, request_key: str, summary: bool = True) -> Any:
        asked.append(summary)
        return read_answer(request_key=request_key, summary=summary)

    monkeypatch.setattr(stores.recipe_store, "read_answer", spying)
    with _client(stores, source(stores), monkeypatch) as client:
        assert client.post(_PATH, json={"tree": _TREE}).status_code == 200
        asked.clear()
        lean = client.post(_PATH, json={"tree": _TREE, "include": []})

    assert lean.status_code == 200, lean.text
    assert "summary" not in lean.json()
    assert asked == [False]


def test_the_answer_store_reads_a_body_without_its_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stores = Stores()
    with _client(stores, source(stores), monkeypatch) as client:
        body = client.post(_PATH, json={"tree": _TREE}).json()
    with stores.store.transaction() as tx:
        row = tx.fetch_one("SELECT request_key FROM datasets.analysis_answer", ())
    assert row is not None
    key = str(row["request_key"])

    full = stores.recipe_store.read_answer(request_key=key)
    lean = stores.recipe_store.read_answer(request_key=key, summary=False)

    assert full is not None and lean is not None
    assert dict(full.body) == body
    assert dict(lean.body) == {k: v for k, v in body.items() if k != "summary"}


def _wide_aid_frame(recipients: int, years: tuple[str, ...]) -> Frame:
    """ODA from one donor to `recipients` recipients over `years`, each a party."""
    return build_frame(
        role_keys=["financingRecipient", "financingRecipient_party_kind", "origin"],
        rows=[
            {
                "stat_var": "dcid:Amount_ODA",
                "financingRecipient": f"country/R{index:05d}",
                "financingRecipient_party_kind": "party",
                "origin": "country/DEU",
                "time_period": year,
                "value": float((index * 7 + offset) % 50),
                "unit": "USDollar",
            }
            for index in range(recipients)
            for offset, year in enumerate(years)
        ],
    )


def test_a_large_answer_sends_and_stores_its_summary_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rank per period over 3,000 recipients in 3 years answers and stores a summary that
    holds the head of each year's ranking beside the count of all 9,000 ranks, and a stored
    hit sets the facts of the frame's record into the same summary (`analysis._with_record`)."""
    stores = Stores()
    stated: list[dict[str, Any]] = []
    with_record = runner_answers.with_record

    def recording(*args: Any) -> dict[str, Any]:
        stated.append(with_record(*args))
        return stated[-1]

    monkeypatch.setattr(runner_answers, "with_record", recording)
    roots = source(
        stores,
        frames={(AID, AID_V1): _wide_aid_frame(3000, ("2020", "2021", "2022"))},
        newest={AID: AID_V1},
    )
    tree = step(
        "rank",
        dataset(AID, AID_V1),
        rank_by=["financingRecipient"],
        aggregation="sum",
        per_period=True,
    )
    with _client(stores, roots, monkeypatch) as client:
        computed = client.post(_PATH, json={"tree": tree})
        stored = client.post(_PATH, json={"tree": tree})
    with stores.store.transaction() as tx:
        row = tx.fetch_one("SELECT request_key FROM datasets.analysis_answer", ())
    assert row is not None
    record = stores.recipe_store.read_answer(request_key=str(row["request_key"]))

    assert computed.status_code == 200, computed.text
    summary = computed.json()["summary"]
    result = summary["bounded"]
    assert "result" not in summary
    assert (summary["list_cap"], summary["named_cap"], summary["period_cap"]) == (20, 5, 100)
    assert summary["rows"] == result["kept_rank_count"] == result["entity_rank_count"] == 9000
    assert result["rank_block_count"] == 3
    assert [(block["time_period"], block["count"]) for block in result["rank_blocks"]] == [
        ("2020", 3000),
        ("2021", 3000),
        ("2022", 3000),
    ]
    assert len(result["entity_ranks"]) == 60
    assert [rank["rank"] for rank in result["entity_ranks"][:20]] == sorted(
        rank["rank"] for rank in result["entity_ranks"][:20]
    )
    assert "move_facts" in summary
    assert stated[-1] == summary
    assert len(stated) == 2
    assert stored.content == computed.content
    assert record is not None and record.body["summary"] == summary


def test_an_answer_stored_with_its_full_summary_is_not_served(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An answer stored under format 6 states its engine result whole under `result`; the
    request keys of format 8 (`analysis.ANSWER_FORMAT`) never name it, so the same tree is
    computed again and answers its bounded summary."""
    stores = Stores()
    roots = source(stores)
    with monkeypatch.context() as earlier:
        earlier.setattr(computing, "ANSWER_FORMAT", "analysis_answer/6")
        earlier.setattr(runner_answers, "ANSWER_FORMAT", "analysis_answer/6")
        earlier.setattr(
            engine_calls,
            "bounded_summary",
            lambda header, result, **_: {**header, "result": facts_json(result, top=True)},
        )
        earlier.setattr(analysis, "wire_summary", lambda summary, **_: dict(summary))
        earlier.setattr(runner_answers, "wire_summary", lambda summary, **_: dict(summary))
        with _client(stores, roots, monkeypatch) as client:
            full = client.post(_PATH, json={"tree": _TREE})
    with _client(stores, roots, monkeypatch) as client:
        bounded = client.post(_PATH, json={"tree": _TREE})
    with stores.store.transaction() as tx:
        answers = tx.fetch_all("SELECT body FROM datasets.analysis_answer", ())

    assert full.status_code == bounded.status_code == 200, bounded.text
    assert "result" in full.json()["summary"]
    assert "bounded" in bounded.json()["summary"]
    assert "result" not in bounded.json()["summary"]
    assert len(answers) == 2


@pytest.mark.parametrize(
    ("request_body", "pointer"),
    [
        pytest.param({"tree": _TREE, "verify": True, "latest": "stored"}, "/latest", id="stored"),
        pytest.param({"tree": _TREE, "verify": True, "include": []}, "/include", id="include"),
        pytest.param({"tree": _TREE, "include": ["summary", "summary"]}, "/include", id="twice"),
    ],
)
def test_verify_refuses_latest_stored_and_include_at_their_pointers(
    monkeypatch: pytest.MonkeyPatch, request_body: dict[str, Any], pointer: str
) -> None:
    stores = Stores()
    with _client(stores, source(stores), monkeypatch, verify_principal=_PROBE_PRINCIPAL) as client:
        response = client.post(_PATH, json=request_body, headers=_PROBE)

    assert response.status_code == 400, response.text
    assert response.json()["code"] == "request_invalid"
    assert response.json()["pointer"] == pointer


def test_a_stored_request_whose_dataset_has_no_head_answers_202_naming_its_rebuild(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stores = Stores()
    roots = source(stores, pending={AID: "op_aid"})
    with _client(stores, roots, monkeypatch) as client:
        response = client.post(_PATH, json={"tree": _STORED_TREE, "latest": "stored"})

    assert response.status_code == 202, response.text
    assert response.json()["operations"] == ["op_aid"]


def test_a_run_waits_for_an_analysis_thread_and_answers(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """One analysis thread, held by a run reading its roots: a second run with no stored
    answer waits for it, and computes once it frees."""
    stores = Stores()
    roots = _ReadBlockingSource(source(stores))
    with (
        _client(stores, roots, monkeypatch, analysis_max_concurrency=1) as client,
        caplog.at_level(logging.INFO, logger=analysis_door.logger.name),
    ):
        answers: list[Any] = []
        held = _posting(client, _TREE, answers)
        assert roots.entered.wait(5)
        waiting = _posting(client, _UNSTORED_TREE, answers)
        _wait_for_calls(caplog, 2)
        time.sleep(0.2)
        roots.release.set()
        held.join(10)
        waiting.join(10)

    assert sorted(response.status_code for response, _ in answers) == [200, 200]


def test_the_run_wait_refuses_503_past_its_queue_and_at_its_bound(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """One analysis thread held and a queue of one: a third run refuses 503 at once, and the
    queued one refuses 503 when its wait reaches the bound, shortened to one second."""
    monkeypatch.setattr(analysis_routes, "RUN_WAIT_SECONDS", 1.0)
    monkeypatch.setattr(analysis_routes, "RUN_QUEUE_PER_THREAD", 1)
    stores = Stores()
    roots = _ReadBlockingSource(source(stores))
    with (
        _client(stores, roots, monkeypatch, analysis_max_concurrency=1, **_UNSHARED) as client,
        caplog.at_level(logging.INFO, logger=analysis_door.logger.name),
    ):
        held_answers: list[Any] = []
        held = _posting(client, _TREE, held_answers)
        assert roots.entered.wait(5)
        queued_answers: list[Any] = []
        queued = _posting(client, _OTHER_TREE, queued_answers)
        _wait_for_calls(caplog, 2)
        time.sleep(0.2)
        over = client.post(_PATH, json={"tree": _UNSTORED_TREE})
        over_at = time.monotonic()
        queued.join(5)
        roots.release.set()
        held.join(5)

    ((waited, waited_at),) = queued_answers
    for refused in (over, waited):
        assert refused.status_code == 503, refused.text
        assert refused.json()["code"] == "service_unavailable"
    assert over_at < waited_at
    assert held_answers[0][0].status_code == 200


def test_a_release_swap_refuses_a_run_waiting_for_an_analysis_thread(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    served = {"now": True}
    monkeypatch.setattr(analysis_routes, "bound_release_served", lambda: lambda: served["now"])
    stores = Stores()
    roots = _ReadBlockingSource(source(stores))
    with (
        _client(stores, roots, monkeypatch, analysis_max_concurrency=1) as client,
        caplog.at_level(logging.INFO, logger=analysis_door.logger.name),
    ):
        held_answers: list[Any] = []
        held = _posting(client, _TREE, held_answers)
        assert roots.entered.wait(5)
        answers: list[Any] = []
        waiting = _posting(client, _UNSTORED_TREE, answers)
        _wait_for_calls(caplog, 2)
        time.sleep(0.2)
        swapped_at = time.monotonic()
        served["now"] = False
        waiting.join(5)
        roots.release.set()
        held.join(5)

    ((refused, refused_at),) = answers
    assert refused.status_code == 503, refused.text
    assert refused.json()["code"] == "service_unavailable"
    assert refused_at - swapped_at < 1.0
    assert held_answers[0][0].status_code == 200


def test_the_anchor_route_takes_latest_stored(monkeypatch: pytest.MonkeyPatch) -> None:
    stores = Stores()
    roots = source(stores)
    body = {
        "roots": [{"spec_id": AID}],
        "populations": [{"spec_id": AID, "bindings": {}}],
        "latest": "stored",
    }
    with _client(stores, roots, monkeypatch) as client:
        response = client.post(f"{_PATH}/anchor", json=body)

    assert response.status_code == 200, response.text
    assert response.json()["roots"] == [{"spec_id": AID, "content_version": AID_V2}]
    assert [latest for _, _, latest in roots.resolved] == ["stored"]


def test_an_anchor_and_a_verification_take_threads_before_queued_runs(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Two analysis threads held by runs reading their roots and two more runs queued: an
    anchor and a verification posted after them each take a thread within the wait, before
    either queued run, so runs queued for every thread never starve them."""
    started: list[str] = []

    def starting(name: str, job: Any) -> Any:
        def run(**kwargs: Any) -> Any:
            started.append(name)
            return job(**kwargs)

        return run

    for name, attribute in [("run", "analysis_job"), ("anchor", "anchor_job")]:
        monkeypatch.setattr(
            analysis_routes, attribute, starting(name, getattr(analysis_routes, attribute))
        )
    monkeypatch.setattr(
        analysis_routes, "verify_job", starting("verify", analysis_routes.verify_job)
    )
    stores = Stores()
    roots = _ReadBlockingSource(source(stores))
    roots.release.set()
    with (
        _client(
            stores,
            roots,
            monkeypatch,
            analysis_max_concurrency=2,
            materialise_builds=4,
            verify_principal=_PROBE_PRINCIPAL,
            **_UNSHARED,
        ) as client,
        caplog.at_level(logging.INFO, logger=analysis_door.logger.name),
    ):
        stored = _stored_pair(client)
        roots.release.clear()
        started.clear()
        answers: list[Any] = []
        held = [_posting(client, tree, answers) for tree in (_OTHER_TREE, _UNSTORED_TREE)]
        ends = time.monotonic() + 5
        while len(started) < 2:
            assert time.monotonic() < ends, "the held runs never started"
            time.sleep(0.01)
        queued = [
            _posting(client, step("quotient_of", *pair, on={"destination": "place"}), answers)
            for pair in [
                (dataset(POPULATION, POPULATION_V1), dataset(AID, AID_V1)),
                (dataset(AID, AID_V1), dataset(AID, AID_V1)),
            ]
        ]
        _wait_for_calls(caplog, 5)
        others: dict[str, Any] = {}
        anchoring = threading.Thread(
            target=lambda: others.update(
                anchor=client.post(
                    f"{_PATH}/anchor",
                    json={
                        "roots": [dataset(AID, AID_V1)],
                        "populations": [{"spec_id": AID, "bindings": {}}],
                    },
                )
            )
        )
        verifying = threading.Thread(
            target=lambda: others.update(
                verify=client.post(_PATH, json={"tree": stored, "verify": True}, headers=_PROBE)
            )
        )
        anchoring.start()
        verifying.start()
        _wait_for_calls(caplog, 7)
        time.sleep(0.2)
        roots.release.set()
        for thread in [*held, *queued, anchoring, verifying]:
            thread.join(10)

    assert others["anchor"].status_code == 200, others["anchor"].text
    assert others["verify"].status_code == 200, others["verify"].text
    assert sorted(started[2:4]) == ["anchor", "verify"]
    assert started[4:] == ["run", "run"]
    # The queued trees name a grain the doubles' frames lack, so the engine refuses them 422
    # (`role_ambiguous`) once they hold a thread.
    assert sorted(response.status_code for response, _ in answers) == [200, 200, 422, 422]


def test_a_stored_request_reads_a_derived_roots_recipe_roots_and_anchor_roots_at_their_heads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A derived root computed from the aid data's first version expands into its recipe's
    root, and under `latest: "stored"` that root and every anchor root read their dataset's
    head, so the answer is the chain's at the head versions."""
    stores = Stores()
    roots = source(stores)
    summed = step("aggregate", dataset(AID, AID_V1), aggregation="sum", group_by=["destination"])
    with _client(stores, roots, monkeypatch) as client:
        member = client.post(_PATH, json={"tree": summed}).json()["ref"]["members"][0]
        derived = {
            "spec_id": member["spec"]["spec_id"],
            "content_version": member["content_version"],
        }
        roots.resolved.clear()
        stored = client.post(
            _PATH,
            json={
                "tree": step("rank", derived, rank_by=["destination"], limit=1),
                "anchor_roots": [{"spec_id": POPULATION}],
                "latest": "stored",
            },
        )
        resolved = list(roots.resolved)
        at_heads = client.post(
            _PATH,
            json={
                "tree": step(
                    "rank",
                    step(
                        "aggregate",
                        dataset(AID, AID_V2),
                        aggregation="sum",
                        group_by=["destination"],
                    ),
                    rank_by=["destination"],
                    limit=1,
                ),
                "anchor_roots": [dataset(POPULATION, POPULATION_V1)],
            },
        )

    assert stored.status_code == 200, stored.text
    assert at_heads.status_code == 200, at_heads.text
    assert sorted(resolved) == [(AID, AID_V1, "stored"), (POPULATION, None, "stored")]
    body = stored.json()
    assert body.pop("resolved_roots") == [
        {"spec_id": AID, "content_version": AID_V2, "freshness": "current"},
        {"spec_id": POPULATION, "content_version": POPULATION_V1, "freshness": "current"},
    ]
    assert body["ref"]["members"][0]["roots"] == at_heads.json()["ref"]["members"][0]["roots"]


# The phases that partition a stored hit's `total`, and those recorded inside one of them.
_STORED_HIT_PHASES = {
    "queue",
    "resolve_roots",
    "request_key",
    "stored_answer",
    "derived_manifest",
    "body",
    "handoff",
    "serialise",
}
_NESTED_PHASES = {
    "snapshot_state",
    "head_read",
    "coverage",
    "head_check",
    "db_pool_wait",
    "db_connect",
    "db_ping",
}
_STAGE_DELAY_SECONDS = 0.05
_UNTIMED_TOLERANCE_MS = 25.0


def _phase_ms(response: Any) -> dict[str, float]:
    """The `name;dur=ms` metrics of `response`'s `Server-Timing` header, `total` included."""
    metrics: dict[str, float] = {}
    for part in response.headers["server-timing"].split(", "):
        name, _, ms = part.partition(";dur=")
        if ms:
            metrics[name] = float(ms)
    return metrics


class _SlowResolveSource(FakeRootSource):
    """Sleeps `delay` seconds before each root it resolves, once `delay` is set."""

    delay = 0.0

    def resolve(self, root, *, latest, trace_id, path_words=None):
        time.sleep(self.delay)
        return super().resolve(root, latest=latest, trace_id=trace_id, path_words=path_words)


def test_a_stored_hit_times_every_stage_under_a_named_phase(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A `latest: "stored"` hit with its manifest names each stage of its path, and its phases
    sum to `total`: root resolution, the answer read and the manifest read each sleep 50 ms, so
    any of them outside every phase leaves at least 50 ms of `total` unaccounted for."""
    stores = Stores()
    base = source(stores)
    roots = _SlowResolveSource(frames=base.frames, newest=base.newest, recipes=base.recipes)
    read_answer = stores.recipe_store.read_answer
    real_derived_manifest = analysis_door.derived_manifest_model

    def slow_read_answer(**kwargs: Any) -> Any:
        time.sleep(roots.delay)
        return read_answer(**kwargs)

    def slow_derived_manifest(**kwargs: Any) -> Any:
        time.sleep(roots.delay)
        return real_derived_manifest(**kwargs)

    monkeypatch.setattr(stores.recipe_store, "read_answer", slow_read_answer)
    monkeypatch.setattr(analysis_door, "derived_manifest_model", slow_derived_manifest)
    with _client(stores, roots, monkeypatch) as client:
        pinned = client.post(_PATH, json={"tree": _PINNED_NEWEST})
        roots.delay = _STAGE_DELAY_SECONDS
        stored = client.post(
            _PATH, json={"tree": _STORED_TREE, "latest": "stored", "include": ["manifest"]}
        )

    assert pinned.status_code == 200, pinned.text
    assert stored.status_code == 200, stored.text
    metrics = _phase_ms(stored)
    total = metrics.pop("total")
    assert set(metrics) - _NESTED_PHASES == _STORED_HIT_PHASES, stored.headers["server-timing"]
    untimed = total - sum(ms for name, ms in metrics.items() if name not in _NESTED_PHASES)
    assert abs(untimed) < _UNTIMED_TOLERANCE_MS, stored.headers["server-timing"]


def test_a_computed_run_times_its_evaluation_under_a_named_phase(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cache miss evaluates the tree under the `evaluate` phase, and its phases sum to `total`:
    the evaluation sleeps 50 ms, so evaluating outside every phase leaves at least 50 ms of
    `total` unaccounted for."""
    stores = Stores()
    roots = source(stores)
    real_evaluate = computing.evaluate

    def slow_evaluate(*args: Any, **kwargs: Any) -> Any:
        time.sleep(_STAGE_DELAY_SECONDS)
        return real_evaluate(*args, **kwargs)

    monkeypatch.setattr(computing, "evaluate", slow_evaluate)
    with _client(stores, roots, monkeypatch) as client:
        computed = client.post(_PATH, json={"tree": _TREE})

    assert computed.status_code == 200, computed.text
    metrics = _phase_ms(computed)
    total = metrics.pop("total")
    assert metrics["evaluate"] >= _STAGE_DELAY_SECONDS * 1000, computed.headers["server-timing"]
    untimed = total - sum(ms for name, ms in metrics.items() if name not in _NESTED_PHASES)
    assert abs(untimed) < _UNTIMED_TOLERANCE_MS, computed.headers["server-timing"]


_HMAC_KEY = "caller-share-test-key"


def _from(address: str) -> dict[str, str]:
    """The headers of a direct caller at `address`, named by its address key."""
    return {"x-forwarded-for": address}


def _assert_over_share(response: Any) -> None:
    """`response` refuses its caller retryable 429 `caller_over_share`, with `Retry-After` and
    the refusal counted in `Server-Timing`."""
    assert response.status_code == 429, response.text
    problem = response.json()
    assert (problem["code"], problem["retryable"]) == ("caller_over_share", True)
    assert response.headers["retry-after"] == "2"
    assert "caller_over_share" in _timing_names(response)


def test_a_caller_at_its_keying_share_refuses_429_while_another_caller_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A keying share of one, held by caller A resolving its roots: A's next request refuses
    429, and caller B's request keys beside it and answers."""
    monkeypatch.setenv("DFO_CALLER_HMAC_KEY", _HMAC_KEY)
    stores = Stores()
    roots = _GatedSource(source(stores))
    with _client(stores, roots, monkeypatch, analysis_key_max_per_caller=1) as client:
        answers: list[Any] = []
        held = _posting(client, _TREE, answers, headers=_from("198.51.100.1"))
        assert roots.started.acquire(timeout=5)
        over = client.post(_PATH, json={"tree": _OTHER_TREE}, headers=_from("198.51.100.1"))
        other = _posting(client, _OTHER_TREE, answers, headers=_from("198.51.100.2"))
        other_keyed = roots.started.acquire(timeout=5)
        roots.release.set()
        held.join(5)
        other.join(5)

    _assert_over_share(over)
    assert other_keyed
    assert [response.status_code for response, _ in answers] == [200, 200]


class _SwitchingSource(FakeRootSource):
    """Reads frames, refuses each read with a server fault, or holds each read until
    `release` is set, as `mode` says. `entered` counts the reads held."""

    def __init__(self, base: FakeRootSource) -> None:
        super().__init__(frames=base.frames, newest=base.newest, recipes=base.recipes)
        self.mode: Literal["read", "fail", "hold"] = "read"
        self.entered = threading.Semaphore(0)
        self.release = threading.Event()

    def read(self, root: LocatedRoot) -> Frame:
        if self.mode == "fail":
            raise PublishRecordMissing(
                spec_id=root.dataset.spec_id, content_version=root.dataset.content_version
            )
        if self.mode == "hold":
            self.entered.release()
            assert self.release.wait(5)
        return super().read(root)


def test_a_caller_at_its_compute_share_refuses_429_while_another_caller_computes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A compute share of one, held by caller A reading its roots on one of two analysis
    threads: A's next run refuses 429 after keying, and caller B's run reads its roots on the
    other thread meanwhile."""
    monkeypatch.setenv("DFO_CALLER_HMAC_KEY", _HMAC_KEY)
    stores = Stores()
    roots = _SwitchingSource(source(stores))
    roots.mode = "hold"
    with _client(stores, roots, monkeypatch, analysis_max_per_caller=1) as client:
        answers: list[Any] = []
        held = _posting(client, _TREE, answers, headers=_from("198.51.100.1"))
        assert roots.entered.acquire(timeout=5)
        over = client.post(_PATH, json={"tree": _OTHER_TREE}, headers=_from("198.51.100.1"))
        other = _posting(client, _UNSTORED_TREE, answers, headers=_from("198.51.100.2"))
        other_reads = roots.entered.acquire(timeout=5)
        roots.release.set()
        held.join(5)
        other.join(5)

    _assert_over_share(over)
    assert "resolve_roots" in _timing_names(over)
    assert other_reads
    assert [response.status_code for response, _ in answers] == [200, 200]


def test_a_callers_shares_free_after_answers_refusals_faults_and_timeouts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shares of one at both stages: after stored answers, an engine refusal, a server fault, a
    refusal over the share and a run that times out while it computes, the caller's next run
    still computes, so no outcome keeps a count. Only the run meant to time out is given a
    short deadline, which the door reads as the request starts, and the test waits that long;
    every other request keeps the default, so a slow runner times none of them out. The run
    must reach its root read, and the refusal over the share must reach the share check, before
    that deadline frees the run's share, so it allows for a CI worker pausing about a second in
    a full garbage collection of its heap."""
    stores = Stores()
    roots = _SwitchingSource(source(stores))
    cell = DepsCell()
    with _client(
        stores,
        roots,
        monkeypatch,
        shared=(cell, RunningAnalyses()),
        analysis_key_max_per_caller=1,
        analysis_max_per_caller=1,
    ) as client:
        answered = [client.post(_PATH, json={"tree": _TREE}).status_code for _ in range(5)]
        refused = client.post(
            _PATH,
            json={"tree": step("aggregate", dataset(AID, AID_V1), aggregation="median_of_means")},
        )
        roots.mode = "fail"
        faulted = client.post(_PATH, json={"tree": _OTHER_TREE})
        roots.mode = "hold"
        timing_out: list[Any] = []
        unhurried = cell.get()
        cell.set(
            dataclasses.replace(
                unhurried,
                settings=unhurried.settings.model_copy(
                    update={"analysis_timeout_seconds": 3.0, "definition_timeout_seconds": 3.0}
                ),
            )
        )
        held = _posting(client, _UNSTORED_TREE, timing_out)
        assert roots.entered.acquire(timeout=5)
        cell.set(unhurried)
        over = client.post(_PATH, json={"tree": _OTHER_TREE})
        held.join(5)
        roots.release.set()
        roots.mode = "read"
        after = client.post(_PATH, json={"tree": _OTHER_TREE})

    assert answered == [200] * 5
    assert refused.status_code == 422, refused.text
    assert faulted.status_code == 500, faulted.text
    _assert_over_share(over)
    ((timed_out, _),) = timing_out
    assert timed_out.status_code == 504, timed_out.text
    assert after.status_code == 200, after.text


def test_a_stored_answer_answers_while_its_caller_holds_its_compute_share(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A compute share of one, held by the caller's run reading its roots: the caller's stored
    answer still answers, since a stored answer takes no analysis thread."""
    stores = Stores()
    roots = _ReadBlockingSource(source(stores))
    roots.release.set()
    with _client(stores, roots, monkeypatch, analysis_max_per_caller=1) as client:
        computed = client.post(_PATH, json={"tree": _TREE})
        roots.release.clear()
        roots.entered.clear()
        answers: list[Any] = []
        held = _posting(client, _OTHER_TREE, answers)
        assert roots.entered.wait(5)
        stored = client.post(_PATH, json={"tree": _TREE})
        roots.release.set()
        held.join(5)

    assert computed.status_code == 200, computed.text
    assert stored.status_code == 200, stored.text
    assert stored.content == computed.content


def test_callers_the_service_cannot_name_share_one_share(monkeypatch: pytest.MonkeyPatch) -> None:
    """A keying share of one, with no HMAC key: a direct caller at one address holds it, and a
    direct caller at another and a vouched request with no `x-dfo-caller` both refuse 429."""
    monkeypatch.delenv("DFO_CALLER_HMAC_KEY", raising=False)
    monkeypatch.setenv("DFO_CALLER_PRINCIPAL", "website-secret")
    stores = Stores()
    roots = _GatedSource(source(stores))
    with _client(stores, roots, monkeypatch, analysis_key_max_per_caller=1) as client:
        answers: list[Any] = []
        held = _posting(client, _TREE, answers, headers=_from("198.51.100.1"))
        assert roots.started.acquire(timeout=5)
        elsewhere = client.post(_PATH, json={"tree": _OTHER_TREE}, headers=_from("198.51.100.2"))
        vouched = client.post(
            _PATH,
            json={"tree": _OTHER_TREE},
            headers={"x-dfo-caller-principal": "website-secret"},
        )
        roots.release.set()
        held.join(5)

    _assert_over_share(elsewhere)
    _assert_over_share(vouched)
    assert answers[0][0].status_code == 200


def test_the_default_shares_admit_two_runs_of_one_caller_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At the default settings one caller's two runs, as a browser sends them, key and both
    read their roots on the two analysis threads at once."""
    stores = Stores()
    roots = _SwitchingSource(source(stores))
    roots.mode = "hold"
    with _client(stores, roots, monkeypatch) as client:
        answers: list[Any] = []
        runs = [_posting(client, tree, answers) for tree in (_TREE, _UNSTORED_TREE)]
        both_read = roots.entered.acquire(timeout=5) and roots.entered.acquire(timeout=5)
        roots.release.set()
        for run in runs:
            run.join(5)

    assert both_read
    assert [response.status_code for response, _ in answers] == [200, 200]
