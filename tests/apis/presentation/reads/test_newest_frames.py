"""Checks `DatasetsNewestFrames` sends a dataset frame through the frame refresh under the
rendering its card recorded, and a derived frame through the analysis door's keyed path as a
bare derived root with `latest=true`: a stored answer computes nothing, and a key another check
is computing joins it. Both pending answers read as `NewestPending`. A bare dataset id reads the
dataset version the runner's Spec root of it reads."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest

import dfo_apis.presentation.reads.newest_frames as newest_frames
from dfo_apis.datasets.admission.admission import within_sync_budget
from dfo_apis.datasets.analysis.recipes.replay_verdict import Frozen, FrozenReason
from dfo_apis.datasets.analysis.roots import source as analysis_roots
from dfo_apis.datasets.analysis.runner.requests import (
    AnalysisBounds,
    AnalysisPending,
    AnalysisRequest,
    DerivedRoot,
    RecipeFrozen,
    RecipeNotMigrated,
    SpecRoot,
)
from dfo_apis.datasets.doors.computed.analysis import RunningAnalyses
from dfo_apis.datasets.doors.minting import definition as definition_door
from dfo_apis.datasets.doors.minting.refresh import (
    FrameMoved,
    FramePair,
    FramePending,
    RenderingNotRecorded,
    StoredRendering,
)
from dfo_apis.datasets.execution.deps import DepsCell
from dfo_apis.datasets.render.recorded_rendering import MintingOptions
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.operations import renewal
from dfo_apis.presentation.reads.newest_frames import (
    DatasetsNewestFrames,
    NewestPending,
    NewestUnreplayable,
)
from dfo_apis.presentation.shares import slots as share_slots
from dfo_data_tools.assembler.core.ports import FrameRef
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from tests.apis.datasets._analysis_doubles import Stores, source
from tests.apis.datasets._verdict_cases import CASES, VerdictCase, hold, routed, stored_code

_DATASET = FrameRef(spec_id="spec_" + "a" * 32, content_version="cv_" + "b" * 32)
_DATASET_NOW = FrameRef(spec_id="spec_" + "a" * 32, content_version="cv_" + "c" * 32)
_DERIVED = FrameRef(spec_id="ops_" + "d" * 32, content_version="ocv_" + "e" * 32)
_DERIVED_NOW = FrameRef(spec_id="ops_" + "d" * 32, content_version="ocv_" + "f" * 32)


def _answer_body(frame: FrameRef) -> dict[str, Any]:
    """The part of an analysis answer body naming its stored frame."""
    return {
        "ref": {
            "members": [
                {"spec": {"spec_id": frame.spec_id}, "content_version": frame.content_version}
            ]
        }
    }


class _Calls:
    """What the replaced Datasets functions answer, and the arguments they were called with."""

    def __init__(self) -> None:
        self.answers: dict[str, Any] = {}
        self.refresh: list[tuple[str, str, StoredRendering | None]] = []
        self.prepared: list[AnalysisRequest] = []
        self.run: int = 0
        self.inline_seconds: list[float] = []
        # Called inside a run, as another check arriving while it computes.
        self.during_run: Any = None
        # The `on_hit` a stored answer was read with.
        self.on_hit: Any = None


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> _Calls:
    """Replace the Datasets functions the class calls, recording their arguments."""
    seen = _Calls()

    def refresh(
        *, spec_id: str, content_version: str, deps: object, trace_id: object, recorded: object
    ):
        seen.refresh.append((spec_id, content_version, recorded))
        return seen.answers["refresh"]

    def prepare(request: AnalysisRequest, **_: object):
        seen.prepared.append(request)
        answer = seen.answers.get("prepare")
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(key="key_1")

    def stored(prepared: object, *, on_hit: Any = None, **_: object):
        frame = seen.answers.get("stored")
        if frame is None:
            return None
        seen.on_hit = on_hit
        return _answer_body(frame)

    def run(prepared: object, **_: object):
        seen.run += 1
        if (during := seen.during_run) is not None:
            seen.during_run = None
            during()
        return _answer_body(seen.answers["run"])

    def inline(current: object, *, seconds: float):
        seen.inline_seconds.append(seconds)
        return current

    monkeypatch.setattr(newest_frames, "definition_deps", lambda current, deadline: current)
    monkeypatch.setattr(newest_frames, "inline_definition_deps", inline)
    monkeypatch.setattr(newest_frames, "answer_frame_refresh", refresh)
    monkeypatch.setattr(newest_frames, "prepare_analysis", prepare)
    monkeypatch.setattr(newest_frames, "stored_answer", stored)
    monkeypatch.setattr(newest_frames, "answer_prepared", run)
    monkeypatch.setattr(newest_frames, "LiveRootSource", lambda **_: None)
    for helper in ("analysis_stores", "analysis_bounds", "analysis_permit"):
        monkeypatch.setattr(newest_frames, helper, lambda *_: None)
    return seen


def _deps(**fields: Any) -> Any:
    """A stand-in for the Datasets `Deps` holding `fields`, which serves as itself
    (`Deps.serving`)."""
    deps = SimpleNamespace(**fields)
    deps.serving = lambda: deps
    return deps


def _newest() -> DatasetsNewestFrames:
    return DatasetsNewestFrames(
        DepsCell(_deps(recipe_store=None)), running=RunningAnalyses(), budget_seconds=5
    )


_CUT = StoredRendering(
    base_content_version=_DATASET.content_version,
    mintings=(MintingOptions(without_party_totals=True),),
)


@pytest.mark.parametrize(
    "recorded", [pytest.param(_CUT, id="recorded"), pytest.param(None, id="unrecorded")]
)
def test_a_dataset_frame_moves_as_the_frame_refresh_answers_under_its_recorded_rendering(
    calls: _Calls, recorded: StoredRendering | None
):
    calls.answers["refresh"] = FrameMoved(
        frame=FramePair(spec_id=_DATASET_NOW.spec_id, content_version=_DATASET_NOW.content_version)
    )
    rendering = recorded.to_record() if recorded is not None else None

    assert _newest().newest(_DATASET, rendering=rendering) == _DATASET_NOW
    assert calls.refresh == [(_DATASET.spec_id, _DATASET.content_version, recorded)]
    assert calls.prepared == []


def test_a_card_record_naming_no_rendering_refuses_as_the_records_do(calls: _Calls):
    """A dataset card whose recorded rendering names none refuses `rendering_not_recorded`, as
    the render routes refuse every other frame for it, and asks the refresh nothing."""
    record = {**StoredRendering(base_content_version=_DATASET.content_version).to_record()}
    record["plain"] = False

    with pytest.raises(RenderingNotRecorded):
        _newest().newest(_DATASET, rendering=record)
    assert calls.refresh == []


def test_a_derived_frame_reruns_its_recipe_on_the_newest_data(calls: _Calls):
    calls.answers["run"] = _DERIVED_NOW

    assert _newest().newest(_DERIVED, rendering=None) == _DERIVED_NOW
    assert calls.prepared == [
        AnalysisRequest(
            tree=DerivedRoot(spec_id=_DERIVED.spec_id, content_version=_DERIVED.content_version),
            latest=True,
        )
    ]
    assert calls.run == 1
    assert calls.refresh == []


def test_a_derived_frame_whose_key_holds_a_stored_answer_computes_nothing(calls: _Calls):
    calls.answers["stored"] = _DERIVED_NOW

    assert _newest().newest(_DERIVED, rendering=None) == _DERIVED_NOW
    assert calls.run == 0


def test_a_stored_answer_hit_queues_the_renewal_of_its_frame_file(
    calls: _Calls, monkeypatch: pytest.MonkeyPatch
):
    """The hit hands its frame file to `renew_if_expiring` under the surface's deps."""
    queued: list[tuple[object, object, str, str]] = []
    monkeypatch.setattr(
        renewal,
        "renew_if_expiring",
        lambda deps, location, *, subject_id, content_version: queued.append(
            (deps, location, subject_id, content_version)
        ),
    )
    calls.answers["stored"] = _DERIVED_NOW
    newest = _newest()

    newest.newest(_DERIVED, rendering=None)
    calls.on_hit(_DERIVED_NOW.spec_id, _DERIVED_NOW.content_version, "location")

    ((deps, location, spec_id, content_version),) = queued
    assert deps is newest._cell.get()
    assert (location, spec_id, content_version) == (
        "location",
        _DERIVED_NOW.spec_id,
        _DERIVED_NOW.content_version,
    )


def test_a_check_of_a_key_another_check_computes_joins_it_as_pending(calls: _Calls):
    calls.answers["run"] = _DERIVED_NOW
    newest = _newest()
    joined: list[object] = []
    calls.during_run = lambda: joined.append(newest.newest(_DERIVED, rendering=None))

    assert newest.newest(_DERIVED, rendering=None) == _DERIVED_NOW
    assert joined == [NewestPending(retry_after_s=5.0)]
    assert calls.run == 1


def test_a_rebuild_over_budget_is_pending_with_its_retry_time_on_either_path(calls: _Calls):
    calls.answers["refresh"] = FramePending(operation_id="op_1", retry_after_s=2.0)
    calls.answers["prepare"] = AnalysisPending(operations=["op_2"], retry_after_s=3.5)

    newest = _newest()

    assert newest.newest(_DATASET, rendering=None) == NewestPending(retry_after_s=2.0)
    assert newest.newest(_DERIVED, rendering=None) == NewestPending(retry_after_s=3.5)


@pytest.mark.parametrize(
    ("refused", "code"),
    [
        (
            RecipeNotMigrated(spec_id="ops_a", content_version="ocv_a", schema_version=1),
            "recipe_not_migrated",
        ),
        (
            RecipeFrozen(
                spec_id="ops_a",
                content_version="ocv_a",
                verdict=Frozen(FrozenReason.ACCEPTED, accepted="unreproducible"),
            ),
            "recipe_frozen",
        ),
    ],
    ids=["unmigrated", "frozen"],
)
def test_a_derived_frame_whose_recipe_no_run_replays_answers_its_code(
    calls: _Calls, refused: Exception, code: str
):
    calls.answers["prepare"] = refused

    assert _newest().newest(_DERIVED, rendering=None) == NewestUnreplayable(code=code)
    assert calls.run == 0


class _SpecRoots:
    """`LiveRootSource` resolving every root to `answer`'s dataset, or raising `answer`."""

    def __init__(self, answer: FrameRef | Exception) -> None:
        self.answer = answer
        self.resolved: list[tuple[object, bool]] = []

    def resolve(self, root: object, *, latest: bool, trace_id: object) -> Any:
        self.resolved.append((root, latest))
        if isinstance(self.answer, Exception):
            raise self.answer
        return SimpleNamespace(dataset=self.answer)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        pytest.param(_DATASET_NOW, _DATASET_NOW, id="served"),
        pytest.param(
            AnalysisPending(operations=["op_3"], retry_after_s=2.0),
            NewestPending(retry_after_s=2.0),
            id="building",
        ),
    ],
)
def test_a_bare_spec_id_reads_the_dataset_the_runner_reads_for_its_spec_root(
    calls: _Calls,
    monkeypatch: pytest.MonkeyPatch,
    answer: FrameRef | Exception,
    expected: FrameRef | NewestPending,
):
    """The runner's Spec root of the id in its default rendering, its dataset version named."""
    roots = _SpecRoots(answer)
    monkeypatch.setattr(analysis_roots, "LiveRootSource", lambda **_: roots)

    assert _newest().newest_of_spec(_DATASET.spec_id) == expected
    assert roots.resolved == [(SpecRoot(spec_id=_DATASET.spec_id), False)]
    assert calls.inline_seconds == [5]


@dataclass
class _DefinitionView:
    settings: DatasetsBuildSettings


@pytest.mark.parametrize(
    ("seconds", "requests", "inline"),
    [
        pytest.param(15, 5, True, id="fits-the-wait"),
        pytest.param(15, 6, False, id="fits-the-door-budget-alone"),
        pytest.param(120, 40, True, id="the-door-budget-itself"),
        pytest.param(600, 41, False, id="a-longer-wait-keeps-the-door-budget"),
    ],
)
def test_a_rebuild_too_large_for_the_callers_wait_goes_to_an_operation(
    monkeypatch: pytest.MonkeyPatch, seconds: float, requests: int, inline: bool
):
    """An inline rebuild past the wait reaches the deadline and records nothing, so every retry
    would start it again. Sized to the wait, it is submitted, and a retry finds it."""
    settings = DatasetsBuildSettings(
        definition_timeout_seconds=120, sync_budget_rows=100_000, sync_budget_requests=40
    )
    monkeypatch.setattr(
        definition_door, "definition_deps", lambda deps, deadline: _DefinitionView(settings)
    )

    view = definition_door.inline_definition_deps(
        SimpleNamespace(settings=settings), seconds=seconds
    )

    assert (
        within_sync_budget(
            Estimate(rows=1, requests=requests),
            sync_budget_rows=view.settings.sync_budget_rows,
            sync_budget_requests=view.settings.sync_budget_requests,
        )
        is inline
    )


@pytest.mark.parametrize(
    ("case", "refuse"),
    [
        (case, refuse)
        for refuse in (True, False)
        for case in CASES
        # A body whose recipe diverges is no refusal: the run fails storing (`diverges`).
        if stored_code(case, refuse=refuse) not in (None, "internal_error")
    ],
    ids=lambda value: (
        value.id if isinstance(value, VerdictCase) else ("strict", "lenient")[not value]
    ),
)
def test_a_live_check_of_a_card_whose_recipe_no_run_replays_keeps_its_frame_quietly(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case: VerdictCase,
    refuse: bool,
):
    """The live share check runs a derived card's recipe as the analysis route runs it, so each
    recipe of the shared verdict table that the route refuses, with
    `analysis_refuse_unmigrated_recipes` on or off, keeps the slot `stale` on its last frame. A
    `Settleable` row is checked again after the slot's wait, once an operator may have settled
    it, and a `Frozen` row after the longest, `FRESHNESS_WINDOW`, which is that wait too.
    Neither logs a traceback, only the code the analysis route refuses it with."""
    stores = Stores()
    roots = source(stores)
    frame, body = routed(stores, roots, case.tree)
    hold(stores, frame, case.change(body))
    monkeypatch.setattr(newest_frames, "definition_deps", lambda current, deadline: current)
    monkeypatch.setattr(newest_frames, "LiveRootSource", lambda **_: roots)
    monkeypatch.setattr(newest_frames, "analysis_stores", lambda current: stores.analysis())
    monkeypatch.setattr(
        newest_frames,
        "analysis_bounds",
        lambda current: AnalysisBounds(refuse_unmigrated_recipes=refuse),
    )
    newest = DatasetsNewestFrames(
        DepsCell(_deps(recipe_store=stores.recipe_store)),
        running=RunningAnalyses(),
        budget_seconds=5,
    )
    card = FrameRef(spec_id=frame.spec_id, content_version=frame.content_version)
    now = datetime(2026, 11, 29, tzinfo=UTC)

    with caplog.at_level(logging.INFO, logger="dfo_apis.presentation.shares.slots"):
        check = share_slots.ask_newest_frame(
            card,
            rendering=None,
            last=card,
            now=now,
            deps=SimpleNamespace(newest=newest),
            label="share slot 1",
        )

    assert (check.frame, check.freshness, check.next_check_at) == (
        card,
        "stale",
        now + newest_frames.FRESHNESS_WINDOW,
    )
    records = [one for one in caplog.records if one.name == "dfo_apis.presentation.shares.slots"]
    assert [(one.levelno, one.exc_info) for one in records] == [(logging.INFO, None)]
    assert getattr(records[0], JSON_FIELDS_ATTR) == {"code": stored_code(case, refuse=refuse)}
