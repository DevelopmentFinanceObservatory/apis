"""Tests the move facts sweep (`operations.move_facts_sweep`, `worker.sweep_move_facts`): one
row per stamp, the files it reads, where it resumes, how it hands its slot back, and how it
fails and recovers. The operation store is the real `LiveOperationStore` over SQLite, on a
clock the test moves; the file selection and the refill of one file are doubles.
`test_move_facts_sweep_live.py` runs the selection and the store's statements against
Postgres."""

from __future__ import annotations

import logging
import threading
import time
from collections import Counter
from collections.abc import Callable
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any, cast

import pytest
from google.api_core.exceptions import Forbidden, ServiceUnavailable
from google.auth.exceptions import TransportError

from dfo_apis.datasets.doors.worker import runner as worker
from dfo_apis.datasets.doors.worker.runner import (
    OperationRequeued,
    OperationSuperseded,
    SweptFileClass,
    run_operation,
    swept_file_class,
)
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.operations import move_facts_sweep
from dfo_apis.datasets.serving.operations.dispatch import ENQUEUE_RECOVERY_SECONDS
from dfo_apis.datasets.serving.operations.move_facts_sweep import (
    SWEEP_DEFERRED_MAX,
    SWEEP_HELD_TRIES,
    SWEEP_INDEX_WAIT,
    SWEEP_MAX_RESTARTS,
    SWEEP_REFUSED_RETRY_SECONDS,
    SWEEP_RESET_INTERVAL_SECONDS,
    SWEEP_RETRY_SECONDS,
    SWEEP_YIELD_BUDGET,
    SweepCursor,
    SweptFile,
    ensure_sweep,
    follow_stamp_moves,
    forget_ensured_stamps,
    recover_sweep,
    sweep_operation_id,
)
from dfo_apis.datasets.serving.operations.store import LiveOperationStore, Operation
from dfo_apis.datasets.serving.operations.task_client import FakeTaskClient
from dfo_apis.datasets.serving.reads.move_facts_refill import (
    REFILL_MARKER,
    FactsNamesUnread,
    FactsPastBudget,
    FactsUnreadable,
    RefillOutcome,
)
from dfo_apis.datasets.versions.storage.version_lister import LiveVersionLister
from dfo_apis.datasets.wire.refusals.mint import MintBackgroundDeclined
from dfo_apis.datasets.wire.refusals.store_errors import DatasetsStoreUnavailable
from dfo_apis.stores.database.pool import PoolTimeoutError
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from tests.apis.datasets._operation_store import FakeOperationDatasetStore

_STAMP = "index+coverage+move_facts.6"
_START = datetime(2026, 12, 8, 9, tzinfo=UTC)


class _Rig:
    """A `LiveOperationStore` over SQLite on a clock the test moves, a task client, and the
    deps a sweep is ensured and run with."""

    def __init__(self) -> None:
        self.now = _START
        self.database = FakeOperationDatasetStore(clock=lambda: self.now)
        self.store = LiveOperationStore(store=self.database, backlog_max=20)
        self.tasks = FakeTaskClient()
        self.refills: list[tuple[str, str, str]] = []
        self.files: list[SweptFile] = []
        self.links: dict[tuple[str, str], list[SimpleNamespace]] = {}
        # What the refill of a file's digest raises, or a list of what each try raises, `None`
        # for a try that stores; else it stores the facts. A digest in `nothing` reads none.
        self.raises: dict[str, Exception | list[Exception | None]] = {}
        self.nothing: set[str] = set()
        self.limits: list[int] = []

    def queue(self, stamp: str = _STAMP) -> SimpleNamespace:
        return SimpleNamespace(
            settings=DatasetsBuildSettings(),
            operation_store=self.store,
            task_client=self.tasks,
            facts_stamp=stamp,
        )

    def sweep(self) -> Operation:
        operation = self.store.get(sweep_operation_id(_STAMP))
        assert operation is not None
        return operation

    def fail(self) -> None:
        """Claim the sweep and fail it retryable, as a run that failed."""
        claimed = self.claim()
        self.store.fail(
            claimed.id, attempt=claimed.attempt_count, refusal_code="internal_error", retryable=True
        )

    def claim(self) -> Operation:
        pending = self.sweep()
        claimed = self.store.claim(
            pending.id,
            submission_count=pending.submission_count,
            lease_seconds=60,
            final_delivery=False,
        )
        assert claimed is not None
        return claimed

    def run(
        self,
        *,
        serving: str = _STAMP,
        work_deadline: float | None = None,
        is_final_attempt: bool = False,
    ) -> None:
        """Claim the sweep and run it on a worker serving `serving`."""
        operation = self.claim()
        deps = SimpleNamespace(
            facts_stamp=serving,
            now=lambda: self.now,
            snapshot_reader=SimpleNamespace(
                read_artifact_locations=lambda subject_id, content_version: self.links.get(
                    (subject_id, content_version), []
                )
            ),
            swept_files=SimpleNamespace(select=self._select),
            work_deadline=work_deadline,
        )
        run_operation(
            operation=operation,
            deps=deps,
            operation_store=self.store,
            is_final_attempt=is_final_attempt,
        )

    def _select(
        self, *, stamp: str, since: datetime, after: SweepCursor | None, limit: int
    ) -> list[SweptFile]:
        """The files in the order they were added, the selection's order, after `after`."""
        assert (stamp, since) == (_STAMP, self.now - move_facts_sweep.SWEEP_WINDOW)
        self.limits.append(limit)
        keys = [(f.subject_id, f.content_version, f.artifact_digest) for f in self.files]
        start = (
            0
            if after is None
            else keys.index((after.subject_id, after.content_version, after.artifact_digest)) + 1
        )
        return self.files[start : start + limit]

    def add_file(self, subject_id: str, digest: str, *rendering_keys: str) -> None:
        read_at = _START - timedelta(minutes=len(self.files))
        self.files.append(SweptFile(subject_id, "cv_1", digest, read_at))
        self.links[(subject_id, "cv_1")] = [
            *self.links.get((subject_id, "cv_1"), []),
            *(SimpleNamespace(rendering_key=key, artifact_digest=digest) for key in rendering_keys),
            SimpleNamespace(rendering_key="rk_other", artifact_digest="sha256:other"),
        ]

    def pending(self, identity: dict[str, object]) -> Operation:
        return self.store.create_or_get(
            request_identity=identity,
            options={"format": "csv"},
            coverage_stamp="",
            origin_catalogue_build_id="build",
            estimate=Estimate(rows=1, requests=1),
        )


@pytest.fixture
def rig(monkeypatch: pytest.MonkeyPatch) -> _Rig:
    forget_ensured_stamps()
    made = _Rig()

    def refill(*, subject_id: str, content_version: str, target: Any, deps: Any) -> RefillOutcome:
        assert (target.stamp, deps.facts_stamp) == (_STAMP, _STAMP)
        digest = target.artifact_digest
        made.refills.append((subject_id, digest, target.rendering_key))
        raised = made.raises.get(digest)
        if isinstance(raised, list):
            raised = raised.pop(0) if raised else None
        if raised is not None:
            raise raised
        return RefillOutcome.NOTHING if digest in made.nothing else RefillOutcome.STORED

    monkeypatch.setattr(worker, "refill_move_facts", refill)
    return made


def test_two_ensures_of_one_stamp_leave_one_row_and_one_task(rig: _Rig) -> None:
    ensure_sweep(rig.queue())
    ensure_sweep(rig.queue())
    ensure_sweep(rig.queue("another+stamp+move_facts.6"))

    assert rig.tasks.enqueued == [
        (sweep_operation_id(_STAMP), 0),
        (sweep_operation_id("another+stamp+move_facts.6"), 0),
    ]
    assert rig.sweep().request_identity == {"sweep_move_facts": _STAMP}


def test_a_sweep_reads_each_selected_file_and_finishes_for_good(rig: _Rig) -> None:
    rig.add_file("spec_a", "sha256:a", "rk_a1", "rk_a2")
    rig.add_file("spec_b", "sha256:b", "rk_b")
    ensure_sweep(rig.queue())

    rig.run()
    ensure_sweep(rig.queue())

    assert rig.refills == [
        ("spec_a", "sha256:a", "rk_a1"),
        ("spec_a", "sha256:a", "rk_a2"),
        ("spec_b", "sha256:b", "rk_b"),
    ]
    finished = rig.sweep()
    assert (finished.state, finished.subject_id, finished.content_version) == ("done", None, None)
    assert _ending(finished) == ("complete", 2, 2)
    assert rig.tasks.enqueued == [(finished.id, 0)]


def _ending(operation: Operation) -> tuple[object, object, object]:
    """How a finished sweep's row records it ended, with the files its last pass passed and
    stored."""
    progress = operation.resume_state or {}
    return progress.get("ending"), progress.get("files"), progress.get("stored")


def test_a_sweep_short_of_its_deadline_requeues_at_once_and_reads_nothing(rig: _Rig) -> None:
    rig.add_file("spec_a", "sha256:a", "rk_a")
    ensure_sweep(rig.queue())

    with pytest.raises(OperationRequeued) as requeued:
        rig.run(work_deadline=time.monotonic() + worker.SWEEP_FILE_RESERVE_S - 1)

    assert (requeued.value.submission_count, requeued.value.delay_seconds) == (1, 0)
    assert rig.refills == []
    assert (rig.sweep().state, rig.sweep().submission_count) == ("pending", 1)


@pytest.mark.parametrize(
    ("waiting", "yields"),
    [
        pytest.param({"subject_id": "spec_mint", "member_dcids": []}, True, id="mint"),
        pytest.param({"subject_id": "spec_a", REFILL_MARKER: "rk_a"}, False, id="refill"),
    ],
)
def test_a_sweep_yields_its_slot_to_a_waiting_mint_alone(
    rig: _Rig, waiting: dict[str, object], yields: bool
) -> None:
    rig.add_file("spec_a", "sha256:a", "rk_a")
    ensure_sweep(rig.queue())
    rig.pending(waiting)

    if yields:
        with pytest.raises(OperationRequeued) as requeued:
            rig.run()
        assert requeued.value.delay_seconds == SWEEP_RETRY_SECONDS
        assert rig.refills == []
        assert rig.sweep().state == "pending"
    else:
        rig.run()
        assert rig.refills == [("spec_a", "sha256:a", "rk_a")]
        assert rig.sweep().state == "done"


def test_a_worker_on_another_index_hands_the_sweep_back_then_fails_it_retryable(rig: _Rig) -> None:
    rig.add_file("spec_a", "sha256:a", "rk_a")
    ensure_sweep(rig.queue())

    with pytest.raises(OperationRequeued) as requeued:
        rig.run(serving="old+stamp+move_facts.6")

    assert requeued.value.delay_seconds == SWEEP_RETRY_SECONDS
    assert (rig.sweep().state, rig.sweep().refusal_code) == ("pending", None)

    rig.now += SWEEP_INDEX_WAIT + timedelta(seconds=1)
    rig.run(serving="old+stamp+move_facts.6")
    unserved = rig.sweep()
    # A listing under the stamp resets it, and the worker that serves it lands.
    move_facts_sweep.row_reset_at.clear()
    recover_sweep(rig.queue())
    rig.run()

    assert (unserved.state, unserved.retryable) == ("failed", True)
    assert rig.refills == [("spec_a", "sha256:a", "rk_a")]
    assert rig.sweep().state == "done"


def test_a_file_at_fault_costs_the_sweep_one_try_across_requeues(
    rig: _Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig.add_file("spec_a", "sha256:a", "rk_a")
    rig.add_file("spec_b", "sha256:b", "rk_b")
    rig.raises["sha256:a"] = FactsUnreadable("gone")
    ensure_sweep(rig.queue())
    # A mint waits once the first file is read.
    waits = iter([False, True])
    monkeypatch.setattr(rig.store, "foreground_waiting", lambda **_: next(waits, False))

    with pytest.raises(OperationRequeued):
        rig.run()
    rig.run()

    assert rig.refills == [("spec_a", "sha256:a", "rk_a"), ("spec_b", "sha256:b", "rk_b")]
    assert rig.sweep().state == "done"


_STORE_OUT = DatasetsStoreUnavailable("the store failed over")
_GRAPH_OUT = FactsNamesUnread("reading the names failed")
_LEDGER_FULL = MintBackgroundDeclined()
_SLOW = FactsPastBudget("the facts' deadline passed before the file's fetch")


class _NotAFrame(ValueError):
    """An exception the taxonomy names nowhere, as a decode of a file of an older format."""


@pytest.mark.parametrize(
    ("failure", "stored", "verdict"),
    [
        pytest.param(None, True, SweptFileClass.STORED, id="stored"),
        pytest.param(None, False, SweptFileClass.OWN, id="nothing"),
        pytest.param(FactsUnreadable("gone"), True, SweptFileClass.OWN, id="gone"),
        pytest.param(FactsUnreadable("over_ledger"), True, SweptFileClass.OWN, id="over-ledger"),
        pytest.param(FactsUnreadable("fold_ceiling"), True, SweptFileClass.OWN, id="fold-ceiling"),
        pytest.param(_NotAFrame("not a frame"), True, SweptFileClass.HELD, id="unclassified"),
        pytest.param(_SLOW, True, SweptFileClass.HELD, id="budget"),
        pytest.param(Forbidden("storage.objects.get"), True, SweptFileClass.HELD, id="gcs-403"),
        pytest.param(ServiceUnavailable("backend"), True, SweptFileClass.HELD, id="gcs-503"),
        pytest.param(TransportError("reset"), True, SweptFileClass.HELD, id="transport"),
        pytest.param(PoolTimeoutError("no connection"), True, SweptFileClass.HELD, id="pool"),
        pytest.param(_STORE_OUT, True, SweptFileClass.ENVIRONMENT, id="store"),
        pytest.param(_GRAPH_OUT, True, SweptFileClass.ENVIRONMENT, id="graph"),
        pytest.param(_LEDGER_FULL, True, SweptFileClass.ENVIRONMENT, id="ledger"),
    ],
)
def test_each_way_a_file_s_read_ends_has_one_class(
    failure: Exception | None, stored: bool, verdict: SweptFileClass
) -> None:
    assert swept_file_class(failure, stored=stored) is verdict


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(None, id="nothing"),
        pytest.param(FactsUnreadable("gone"), id="gone"),
        pytest.param(FactsUnreadable("over_ledger"), id="over-ledger"),
        pytest.param(FactsUnreadable("fold_ceiling"), id="fold-ceiling"),
    ],
)
def test_files_at_fault_are_passed_after_one_try_each(
    rig: _Rig, failure: Exception | None, caplog: pytest.LogCaptureFixture
) -> None:
    """However many in a row, and at the tail: each costs one try, and the sweep finishes,
    though it stored nothing, since it held none of the files it passed."""
    for index in range(6):
        rig.add_file(f"spec_{index}", f"sha256:{index}", f"rk_{index}")
        if failure is None:
            rig.nothing.add(f"sha256:{index}")
        else:
            rig.raises[f"sha256:{index}"] = failure
    ensure_sweep(rig.queue())

    rig.run(is_final_attempt=True)

    assert [refill[0] for refill in rig.refills] == [f"spec_{index}" for index in range(6)]
    assert rig.sweep().state == "done"
    if failure is not None:
        named = failure.reason if isinstance(failure, FactsUnreadable) else type(failure).__name__
        assert sum(f"({named})" in record.getMessage() for record in caplog.records) == 6


@pytest.mark.parametrize(
    "raised",
    [
        pytest.param(_STORE_OUT, id="store"),
        pytest.param(_GRAPH_OUT, id="graph"),
        pytest.param(_LEDGER_FULL, id="ledger"),
    ],
)
def test_an_outage_backs_off_before_the_file_and_spends_no_attempt(
    rig: _Rig, raised: Exception
) -> None:
    rig.add_file("spec_a", "sha256:a", "rk_a")
    rig.add_file("spec_b", "sha256:b", "rk_b")
    rig.add_file("spec_c", "sha256:c", "rk_c")
    rig.raises["sha256:b"] = raised
    ensure_sweep(rig.queue())

    with pytest.raises(OperationRequeued) as requeued:
        rig.run(is_final_attempt=True)
    backed_off = rig.sweep()
    del rig.raises["sha256:b"]
    rig.now += timedelta(seconds=SWEEP_RETRY_SECONDS)
    rig.run()

    assert requeued.value.delay_seconds == SWEEP_RETRY_SECONDS
    assert (backed_off.state, backed_off.submission_count, backed_off.submission_attempts) == (
        "pending",
        1,
        0,
    )
    assert rig.refills == [
        ("spec_a", "sha256:a", "rk_a"),
        ("spec_b", "sha256:b", "rk_b"),
        ("spec_b", "sha256:b", "rk_b"),
        ("spec_c", "sha256:c", "rk_c"),
    ]
    assert rig.sweep().state == "done"


def test_a_store_failing_the_selection_backs_off(
    rig: _Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig.add_file("spec_a", "sha256:a", "rk_a")
    ensure_sweep(rig.queue())
    monkeypatch.setattr(rig, "_select", lambda **_: (_ for _ in ()).throw(_STORE_OUT))

    with pytest.raises(OperationRequeued):
        rig.run(is_final_attempt=True)

    assert (rig.sweep().state, rig.sweep().submission_attempts) == ("pending", 0)


def test_an_outage_past_the_wait_budget_fails_the_sweep_retryable(rig: _Rig) -> None:
    rig.add_file("spec_a", "sha256:a", "rk_a")
    rig.raises["sha256:a"] = _STORE_OUT
    ensure_sweep(rig.queue())

    with pytest.raises(OperationRequeued):
        rig.run()
    rig.now += SWEEP_YIELD_BUDGET - timedelta(seconds=1)
    with pytest.raises(OperationRequeued):
        rig.run()
    rig.now += timedelta(seconds=2)
    rig.run()

    swept = rig.sweep()
    assert (swept.state, swept.retryable) == ("failed", True)
    assert len(rig.refills) == 3


def test_a_file_slow_on_its_own_is_tried_again_at_the_end_and_then_passed(rig: _Rig) -> None:
    rig.add_file("spec_large", "sha256:large", "rk_large")
    rig.add_file("spec_a", "sha256:a", "rk_a")
    rig.add_file("spec_b", "sha256:b", "rk_b")
    rig.raises["sha256:large"] = _SLOW
    ensure_sweep(rig.queue())

    rig.run()

    assert [refill[0] for refill in rig.refills] == ["spec_large", "spec_a", "spec_b", "spec_large"]
    swept = rig.sweep()
    assert swept.state == "done"
    assert (swept.resume_state or {}).get("deferred") == []


def test_a_held_file_that_stores_on_its_second_try_is_refilled(rig: _Rig) -> None:
    rig.add_file("spec_a", "sha256:a", "rk_a")
    rig.add_file("spec_b", "sha256:b", "rk_b")
    rig.raises["sha256:a"] = [_SLOW, None]
    ensure_sweep(rig.queue())

    rig.run()

    assert [refill[0] for refill in rig.refills] == ["spec_a", "spec_b", "spec_a"]
    assert (rig.sweep().state, (rig.sweep().resume_state or {}).get("stored")) == ("done", 2)


def test_a_slow_store_backs_off_and_never_finishes_a_sweep_that_stored_nothing(
    rig: _Rig,
) -> None:
    files = SWEEP_DEFERRED_MAX + 2
    for index in range(files):
        rig.add_file(f"spec_{index}", f"sha256:{index}", f"rk_{index}")
        rig.raises[f"sha256:{index}"] = _SLOW
    ensure_sweep(rig.queue())

    with pytest.raises(OperationRequeued):
        rig.run()
    held = rig.sweep()
    # The store answers again.
    rig.raises.clear()
    rig.refills.clear()
    rig.now += timedelta(seconds=SWEEP_RETRY_SECONDS)
    rig.run()

    assert (held.state, held.submission_attempts) == ("pending", 0)
    assert len(cast(list, (held.resume_state or {}).get("deferred"))) == SWEEP_DEFERRED_MAX
    # The file that found the list full, then each held file, then the rest.
    assert sorted(refill[0] for refill in rig.refills) == sorted(
        f"spec_{index}" for index in range(files)
    )
    assert (rig.sweep().state, (rig.sweep().resume_state or {}).get("stored")) == ("done", files)


def _run_until_settled(rig: _Rig, *, runs: int = 60) -> int:
    """Run the sweep, each requeue `SWEEP_RETRY_SECONDS` later, until a run ends it, and
    return how many runs it took."""
    for count in range(1, runs + 1):
        try:
            rig.run()
        except OperationRequeued:
            rig.now += timedelta(seconds=SWEEP_RETRY_SECONDS)
            continue
        return count
    raise AssertionError(f"the sweep still ran after {runs} runs")


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(Forbidden("storage.objects.get denied"), id="gcs-403"),
        pytest.param(ServiceUnavailable("backend error"), id="gcs-503"),
        pytest.param(TransportError("connection reset"), id="transport"),
    ],
)
def test_a_failure_nobody_listed_on_every_file_never_finishes_the_sweep(
    rig: _Rig, failure: Exception
) -> None:
    """Each file is held and tried `SWEEP_HELD_TRIES` times; the sweep reaches the end having
    stored nothing, so it fails retryable with its cursor back at the start."""
    for index in range(3):
        rig.add_file(f"spec_{index}", f"sha256:{index}", f"rk_{index}")
        rig.raises[f"sha256:{index}"] = failure
    ensure_sweep(rig.queue())

    _run_until_settled(rig)

    swept = rig.sweep()
    assert (swept.state, swept.retryable) == ("failed", True)
    progress = swept.resume_state or {}
    assert (progress.get("cursor"), progress.get("files"), progress.get("deferred")) == (
        None,
        0,
        [],
    )
    assert Counter(refill[0] for refill in rig.refills) == {
        f"spec_{index}": SWEEP_HELD_TRIES for index in range(3)
    }


def test_a_sweep_that_stores_nothing_starts_over_at_most_twice_then_finishes(
    rig: _Rig, caplog: pytest.LogCaptureFixture
) -> None:
    """Lazy refills stored every ordinary file, so each pass reads only a file that always
    ends held. Each pass ends `UNPROVEN`; after `SWEEP_MAX_RESTARTS` restarts, an hour apart,
    the next pass finishes and names the file it leaves to the lazy refill."""
    rig.add_file("spec_large", "sha256:large", "rk_large")
    rig.raises["sha256:large"] = _SLOW
    ensure_sweep(rig.queue())

    states = []
    for _pass in range(SWEEP_MAX_RESTARTS + 1):
        _run_until_settled(rig)
        states.append(rig.sweep().state)
        rig.now += timedelta(hours=1)
        ensure_sweep(rig.queue())

    assert states == ["failed"] * SWEEP_MAX_RESTARTS + ["done"]
    assert _ending(rig.sweep()) == ("restarts_exhausted", 1, 0)
    assert len(rig.refills) == SWEEP_HELD_TRIES * (SWEEP_MAX_RESTARTS + 1)
    (warning,) = [
        record.getMessage() for record in caplog.records if "stored nothing" in record.getMessage()
    ]
    assert "spec_large cv_1 sha256:large" in warning


def test_nine_large_files_are_tried_at_most_three_times_each_and_the_sweep_ends(
    rig: _Rig,
) -> None:
    rig.add_file("spec_small", "sha256:small", "rk_small")
    for index in range(SWEEP_DEFERRED_MAX + 1):
        rig.add_file(f"spec_{index}", f"sha256:{index}", f"rk_{index}")
        rig.raises[f"sha256:{index}"] = _SLOW
    ensure_sweep(rig.queue())

    _run_until_settled(rig)

    tries = Counter(refill[0] for refill in rig.refills)
    assert tries.pop("spec_small") == 1
    assert set(tries) == {f"spec_{index}" for index in range(SWEEP_DEFERRED_MAX + 1)}
    assert max(tries.values()) <= SWEEP_HELD_TRIES
    assert rig.sweep().state == "done"


def test_a_file_always_past_its_budget_after_the_files_that_stored_is_passed(
    rig: _Rig,
) -> None:
    rig.add_file("spec_a", "sha256:a", "rk_a")
    rig.add_file("spec_b", "sha256:b", "rk_b")
    rig.add_file("spec_large", "sha256:large", "rk_large")
    rig.raises["sha256:large"] = _SLOW
    ensure_sweep(rig.queue())

    _run_until_settled(rig)

    assert Counter(refill[0] for refill in rig.refills) == {
        "spec_a": 1,
        "spec_b": 1,
        "spec_large": SWEEP_HELD_TRIES,
    }
    assert rig.sweep().state == "done"


def test_a_store_failure_checking_for_waiting_work_backs_off(
    rig: _Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig.add_file("spec_a", "sha256:a", "rk_a")
    ensure_sweep(rig.queue())

    def out(**_: object) -> bool:
        raise _STORE_OUT

    monkeypatch.setattr(rig.store, "foreground_waiting", out)

    with pytest.raises(OperationRequeued):
        rig.run(is_final_attempt=True)

    assert (rig.sweep().state, rig.sweep().submission_attempts) == ("pending", 0)
    assert rig.refills == []


@pytest.mark.parametrize(("files", "ending"), [(6, "file_cap"), (5, "complete")])
def test_a_sweep_pages_its_selection_and_finishes_at_the_file_cap(
    rig: _Rig,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    files: int,
    ending: str,
) -> None:
    """A pass that reaches the cap selects one more file: one left over ends it `file_cap`,
    none ends it `complete`."""
    caplog.set_level(logging.INFO, logger=worker.__name__)
    monkeypatch.setattr(worker, "SWEEP_PAGE_FILES", 2)
    monkeypatch.setattr(worker, "SWEEP_MAX_FILES", 5)
    for index in range(files):
        rig.add_file(f"spec_{index}", f"sha256:{index}", f"rk_{index}")
    ensure_sweep(rig.queue())

    rig.run()

    assert rig.limits == [2, 2, 1, 1]
    assert [refill[0] for refill in rig.refills] == [f"spec_{index}" for index in range(5)]
    assert rig.sweep().state == "done"
    assert _ending(rig.sweep()) == (ending, 5, 5)
    (finished,) = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("datasets_move_facts_sweep_finished")
    ]
    assert f"ending={ending}" in finished


def test_a_yield_whose_resubmit_is_lost_records_no_wait(
    rig: _Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The progress and the new submission commit together, so a lost resubmit leaves no
    `yielding` that the next claim would count from the old submission."""
    rig.add_file("spec_a", "sha256:a", "rk_a")
    ensure_sweep(rig.queue())
    rig.pending({"subject_id": "spec_mint", "member_dcids": []})
    monkeypatch.setattr(rig.store, "resubmit", lambda *_, **__: None)

    with pytest.raises(OperationSuperseded):
        rig.run()

    assert not (rig.sweep().resume_state or {}).get("yielding")


def test_a_mint_waiting_on_its_retry_or_a_lost_create_takes_no_slot(rig: _Rig) -> None:
    rig.add_file("spec_a", "sha256:a", "rk_a")
    ensure_sweep(rig.queue())
    lost = rig.pending({"subject_id": "spec_lost", "member_dcids": []})
    released = rig.pending({"subject_id": "spec_retry", "member_dcids": []})
    rig.store.mark_dispatched(released.id, submission_count=0)
    claimed = rig.store.claim(
        released.id, submission_count=0, lease_seconds=60, final_delivery=False
    )
    assert claimed is not None
    rig.store.release(released.id, attempt=claimed.attempt_count)
    assert rig.store.foreground_waiting(background_markers=worker.BACKGROUND_MARKERS)

    rig.now += timedelta(seconds=ENQUEUE_RECOVERY_SECONDS + 1)
    rig.run()

    assert (still := rig.store.get(lost.id)) is not None
    assert still.dispatched_at is None
    assert rig.refills == [("spec_a", "sha256:a", "rk_a")]
    assert rig.sweep().state == "done"


def test_a_sweep_stops_yielding_once_its_yield_budget_is_spent(rig: _Rig) -> None:
    rig.add_file("spec_a", "sha256:a", "rk_a")
    ensure_sweep(rig.queue())
    mint = rig.pending({"subject_id": "spec_mint", "member_dcids": []})
    rig.store.mark_dispatched(mint.id, submission_count=0)

    with pytest.raises(OperationRequeued):
        rig.run()
    rig.now += SWEEP_YIELD_BUDGET - timedelta(seconds=1)
    with pytest.raises(OperationRequeued):
        rig.run()
    rig.now += timedelta(seconds=2)
    rig.run()

    assert rig.refills == [("spec_a", "sha256:a", "rk_a")]
    assert rig.sweep().state == "done"


def test_a_due_listing_resets_a_failed_sweep_once_an_hour_and_leaves_a_done_one_unread(
    rig: _Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The row's creation counts as its first reset, so the first restart waits the hour
    too."""
    clock = [0.0]
    monkeypatch.setattr(move_facts_sweep, "monotonic", lambda: clock[0])

    def wait(seconds: float) -> None:
        clock[0] += seconds
        rig.now += timedelta(seconds=seconds)

    ensure_sweep(rig.queue())
    rig.fail()
    wait(SWEEP_RESET_INTERVAL_SECONDS - 1)
    recover_sweep(rig.queue())
    created = rig.sweep()
    wait(1)
    recover_sweep(rig.queue())
    reset = rig.sweep()
    rig.fail()
    wait(SWEEP_RESET_INTERVAL_SECONDS - 1)
    recover_sweep(rig.queue())
    within = rig.sweep()
    wait(1)
    recover_sweep(rig.queue())
    rig.run()
    finished = rig.sweep()
    reads: list[str] = []
    get = rig.store.get
    monkeypatch.setattr(rig.store, "get", lambda id: reads.append(id) or get(id))
    recover_sweep(rig.queue())
    recover_sweep(rig.queue())

    assert (created.state, created.submission_count) == ("failed", 0)
    assert (reset.state, reset.submission_count) == ("pending", 1)
    assert (within.state, within.submission_count) == ("failed", 1)
    assert rig.tasks.enqueued == [(reset.id, 0), (reset.id, 1), (reset.id, 2)]
    assert finished.state == "done"
    # The first listing reads the row done, and the process reads it no more.
    assert reads == [reset.id]


def test_a_second_process_resets_a_failed_sweep_only_an_hour_after_the_last_reset(
    rig: _Rig,
) -> None:
    """Each process remembers only its own resets, so the spacing between two resets of one
    stamp's row is the row's: a second process, with a store of its own and none of the first
    one's memory, that reads the row failed again 115 seconds after the first process reset
    it leaves it failed until an hour has passed since that reset."""
    ensure_sweep(rig.queue())
    rig.fail()
    rig.now += timedelta(seconds=SWEEP_RESET_INTERVAL_SECONDS)
    recover_sweep(rig.queue())
    reset = rig.sweep()
    rig.fail()

    forget_ensured_stamps()
    second = SimpleNamespace(
        **{
            **vars(rig.queue()),
            "operation_store": LiveOperationStore(store=rig.database, backlog_max=20),
        }
    )
    rig.now += timedelta(seconds=115)
    recover_sweep(second)
    within = rig.sweep()
    forget_ensured_stamps()
    rig.now = reset.submitted_at + timedelta(seconds=SWEEP_RESET_INTERVAL_SECONDS)
    recover_sweep(second)
    after = rig.sweep()

    assert (reset.state, reset.submission_count) == ("pending", 1)
    assert (within.state, within.submission_count) == ("failed", 1)
    assert (after.state, after.submission_count) == ("pending", 2)


def test_a_due_listing_leaves_a_row_the_spacing_holds_and_creates_it_no_task(rig: _Rig) -> None:
    """A sweep row whose task create was lost, past the operation deadline but inside the hour
    since its creation, is left as it is: no reset, and no task a worker could not claim. Once
    the hour has passed it is reset and dispatched."""
    deadline = 600
    store = LiveOperationStore(store=rig.database, backlog_max=20, deadline_seconds=deadline)
    queue = SimpleNamespace(
        settings=DatasetsBuildSettings(operation_deadline_seconds=deadline),
        operation_store=store,
        task_client=rig.tasks,
        facts_stamp=_STAMP,
    )
    ensure_sweep(
        SimpleNamespace(**{**vars(queue), "task_client": FakeTaskClient(on_enqueue=_raise)})
    )
    rig.now += timedelta(seconds=deadline + 1)
    recover_sweep(queue)
    left = rig.sweep()
    rig.now = left.created_at + timedelta(seconds=SWEEP_RESET_INTERVAL_SECONDS)
    recover_sweep(queue)
    after = rig.sweep()

    assert (left.state, left.submission_count, left.dispatched_at) == ("pending", 0, None)
    assert (after.state, after.submission_count) == ("pending", 1)
    assert rig.tasks.enqueued == [(left.id, 1)]


def test_a_due_listing_recovers_a_lost_sweep_create(rig: _Rig) -> None:
    lost = FakeTaskClient(on_enqueue=_raise)
    ensure_sweep(SimpleNamespace(**{**vars(rig.queue()), "task_client": lost}))
    recover_sweep(rig.queue())
    assert rig.tasks.enqueued == []

    rig.now += timedelta(seconds=ENQUEUE_RECOVERY_SECONDS + 1)
    recover_sweep(rig.queue())

    assert rig.tasks.enqueued == [(sweep_operation_id(_STAMP), 0)]
    assert rig.sweep().dispatched_at is not None


def test_a_listing_creates_the_sweep_a_full_backlog_refused_at_startup_once(
    rig: _Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    for filler in range(10):
        rig.pending({"subject_id": f"spec_filler_{filler}"})
    ensure_sweep(rig.queue())
    assert rig.store.get(sweep_operation_id(_STAMP)) is None
    for filler in range(10):
        filled = rig.store.get(_filler_id(rig, filler))
        assert filled is not None
        claimed = rig.store.claim(
            filled.id, submission_count=0, lease_seconds=60, final_delivery=True
        )
        assert claimed is not None
        rig.store.fail(filled.id, attempt=claimed.attempt_count, refusal_code="x", retryable=False)
    creates: list[object] = []
    create_or_join = rig.store.create_or_join
    monkeypatch.setattr(
        rig.store,
        "create_or_join",
        lambda **kwargs: creates.append(kwargs) or create_or_join(**kwargs),
    )

    clock = iter([0.0, SWEEP_REFUSED_RETRY_SECONDS - 1, SWEEP_REFUSED_RETRY_SECONDS + 1])
    monkeypatch.setattr(move_facts_sweep, "monotonic", lambda: next(clock))
    move_facts_sweep.create_refused_at[_STAMP] = 0.0

    recover_sweep(rig.queue())
    recover_sweep(rig.queue())
    recover_sweep(rig.queue())

    assert len(creates) == 1
    assert rig.tasks.enqueued == [(sweep_operation_id(_STAMP), 0)]
    assert rig.sweep().state == "pending"


def _filler_id(rig: _Rig, filler: int) -> str:
    return rig.store.create_or_get(
        request_identity={"subject_id": f"spec_filler_{filler}"},
        options={"format": "csv"},
        coverage_stamp="",
        origin_catalogue_build_id="build",
        estimate=Estimate(rows=1, requests=1),
    ).id


def test_a_process_ensures_the_sweep_of_each_stamp_its_releases_serve(
    rig: _Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    swaps: list[Callable[[object], None]] = []
    served = iter([_STAMP, "swapped+stamp+move_facts.6"])
    release = SimpleNamespace(
        on_swap=lambda callback: swaps.append(callback) or (lambda: swaps.remove(callback))
    )
    monkeypatch.setattr(move_facts_sweep, "bound_served_release", lambda _service: nullcontext())

    stop = follow_stamp_moves(
        cast(Any, release), lambda: rig.queue(next(served)), start=lambda run: run()
    )
    (swapped,) = swaps
    swapped(object())
    stop()

    # A swap forgets the stamps ensured before it, so a listing under the new one ensures it.
    assert move_facts_sweep.ensured_stamps == {"swapped+stamp+move_facts.6"}

    assert rig.tasks.enqueued == [
        (sweep_operation_id(_STAMP), 0),
        (sweep_operation_id("swapped+stamp+move_facts.6"), 0),
    ]
    assert swaps == []


def _raise(_operation_id: str, _submission_count: int) -> None:
    raise TimeoutError("the create never returned")


def test_startup_s_ensure_runs_on_a_daemon_thread_and_holds_up_nothing(
    rig: _Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    store_answers = threading.Event()
    ensured = threading.Event()
    monkeypatch.setattr(move_facts_sweep, "bound_served_release", lambda _service: nullcontext())

    def slow_queue() -> SimpleNamespace:
        store_answers.wait(timeout=5)
        return rig.queue()

    def ensure(deps: Any) -> bool:
        ensured.set()
        return True

    monkeypatch.setattr(move_facts_sweep, "ensure_sweep", ensure)
    release = SimpleNamespace(on_swap=lambda _callback: lambda: None)

    follow_stamp_moves(cast(Any, release), slow_queue)
    returned_first = not ensured.is_set()
    store_answers.set()

    assert returned_first
    assert ensured.wait(timeout=5)


def test_a_create_a_store_failure_refused_is_tried_again_after_the_backoff(
    rig: _Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [0.0]
    monkeypatch.setattr(move_facts_sweep, "monotonic", lambda: clock[0])
    creates: list[object] = []
    browned_out = [True]
    create_or_join = rig.store.create_or_join

    def create(**kwargs: Any) -> Any:
        creates.append(kwargs)
        if browned_out[0]:
            raise DatasetsStoreUnavailable("the store browned out")
        return create_or_join(**kwargs)

    monkeypatch.setattr(rig.store, "create_or_join", create)

    ensure_sweep(rig.queue())
    recover_sweep(rig.queue())
    clock[0] += SWEEP_REFUSED_RETRY_SECONDS - 1
    recover_sweep(rig.queue())
    browned_out[0] = False
    clock[0] += 1
    recover_sweep(rig.queue())

    assert len(creates) == 2
    assert rig.sweep().state == "pending"


class _Rows:
    """A dataset store whose one transaction records each statement's parameters."""

    def __init__(self) -> None:
        self.params: list[tuple[object, ...]] = []

    def transaction(self, *, deadline: float | None = None) -> Any:
        rows = self

        class _Tx:
            def __enter__(self) -> _Tx:
                return self

            def __exit__(self, *_: object) -> None:
                return None

            def execute(self, _sql: str, params: tuple[object, ...]) -> None:
                rows.params.append(params)

        return _Tx()


def test_a_read_mark_writes_its_rows_in_digest_order() -> None:
    """Two listings of one version lock the rows in one order, so neither deadlocks."""
    rows = _Rows()

    LiveVersionLister(store=cast(Any, rows)).mark_files_read(
        "spec_a",
        content_version="cv_1",
        artifact_digests=["sha256:c", "sha256:a", "sha256:b", "sha256:a"],
        read_at=_START,
        unless_read_since=_START - timedelta(hours=1),
    )

    ((*values, _since),) = rows.params
    assert values[2::4] == ["sha256:a", "sha256:b", "sha256:c"]
