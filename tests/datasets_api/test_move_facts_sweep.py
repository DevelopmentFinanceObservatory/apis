"""Tests the move facts sweep (`operations.move_facts_sweep`, `worker.sweep_move_facts`): one
row per stamp, the files it reads, and how it hands its slot back. The operation store is the
real `LiveOperationStore` over SQLite, on a clock the test moves; the file selection and the
refill of one file are doubles. `test_move_facts_sweep_live.py` runs the selection and the
store's statements against Postgres."""

from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest

from datasets_api.config import DatasetsBuildSettings
from datasets_api.operation_store import LiveOperationStore, Operation
from datasets_api.operations import move_facts_sweep, worker
from datasets_api.operations.dispatch import ENQUEUE_RECOVERY_SECONDS
from datasets_api.operations.move_facts_refill import REFILL_MARKER, RefillOutcome
from datasets_api.operations.move_facts_sweep import (
    SWEEP_INDEX_WAIT,
    SWEEP_RETRY_SECONDS,
    SweptFile,
    ensure_sweep,
    follow_stamp_moves,
    forget_ensured_stamps,
    recover_sweep,
    sweep_operation_id,
)
from datasets_api.operations.task_client import FakeTaskClient
from datasets_api.operations.worker import OperationRequeued, run_operation
from series_coverage.index import Estimate

from ._operation_store import FakeOperationDatasetStore

_STAMP = "index+coverage+move_facts.6"
_START = datetime(2026, 12, 8, 9, tzinfo=UTC)


class _Rig:
    """A `LiveOperationStore` over SQLite on a clock the test moves, a task client, and the
    deps a sweep is ensured and run with."""

    def __init__(self) -> None:
        self.now = _START
        self.store = LiveOperationStore(
            store=FakeOperationDatasetStore(clock=lambda: self.now), backlog_max=20
        )
        self.tasks = FakeTaskClient()
        self.refills: list[tuple[str, str, str]] = []
        self.files: list[SweptFile] = []
        self.links: dict[tuple[str, str], list[SimpleNamespace]] = {}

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

    def run(self, *, serving: str = _STAMP, work_deadline: float | None = None) -> None:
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
        run_operation(operation=operation, deps=deps, operation_store=self.store)

    def _select(self, *, stamp: str, since: datetime, limit: int) -> list[SweptFile]:
        assert (stamp, since) == (_STAMP, self.now - move_facts_sweep.SWEEP_WINDOW)
        return self.files[:limit]

    def add_file(self, subject_id: str, digest: str, *rendering_keys: str) -> None:
        self.files.append(SweptFile(subject_id, "cv_1", digest))
        self.links[(subject_id, "cv_1")] = [
            *self.links.get((subject_id, "cv_1"), []),
            *(SimpleNamespace(rendering_key=key, artifact_digest=digest) for key in rendering_keys),
            SimpleNamespace(rendering_key="rk_other", artifact_digest="sha256:other"),
        ]

    def pending(self, identity: dict[str, object]) -> None:
        self.store.create_or_get(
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
        made.refills.append((subject_id, target.artifact_digest, target.rendering_key))
        return RefillOutcome.STORED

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
    assert rig.tasks.enqueued == [(finished.id, 0)]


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


def test_a_worker_on_another_index_hands_the_sweep_back_until_it_expires(rig: _Rig) -> None:
    rig.add_file("spec_a", "sha256:a", "rk_a")
    ensure_sweep(rig.queue())

    with pytest.raises(OperationRequeued) as requeued:
        rig.run(serving="old+stamp+move_facts.6")

    assert requeued.value.delay_seconds == SWEEP_RETRY_SECONDS
    assert (rig.sweep().state, rig.sweep().refusal_code) == ("pending", None)

    rig.now += SWEEP_INDEX_WAIT + timedelta(seconds=1)
    rig.run(serving="old+stamp+move_facts.6")

    assert rig.sweep().state == "done"
    assert rig.refills == []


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

    stop = follow_stamp_moves(release, lambda: rig.queue(next(served)))
    (swapped,) = swaps
    swapped(object())
    stop()

    # A swap forgets the stamps ensured before it, so a listing under the new one ensures it.
    assert move_facts_sweep._ensured == {"swapped+stamp+move_facts.6"}

    assert rig.tasks.enqueued == [
        (sweep_operation_id(_STAMP), 0),
        (sweep_operation_id("swapped+stamp+move_facts.6"), 0),
    ]
    assert swaps == []


def _raise(_operation_id: str, _submission_count: int) -> None:
    raise TimeoutError("the create never returned")
