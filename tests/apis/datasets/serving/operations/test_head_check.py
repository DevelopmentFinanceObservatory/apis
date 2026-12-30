"""Tests `submit_head_check`, the freshness check a GET past the recheck window submits as an
ordinary operation, and the `x-dfo-freshness` it answers, and the `TaskCreatePool` that creates
its task off the request path. The operation store is the real `LiveOperationStore` over SQLite,
on a clock the test moves.
"""

from __future__ import annotations

import dataclasses
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from typing import Any, override

import pytest

from dfo_apis.datasets.models.options import MintOptions
from dfo_apis.datasets.runtime.shutdown import ShutdownBudget
from dfo_apis.datasets.serving.operations.dispatch import ENQUEUE_RECOVERY_SECONDS
from dfo_apis.datasets.serving.operations.head_check import (
    HEAD_CHECK_ENQUEUE_TIMEOUT_SECONDS,
    HEAD_CHECK_OPTIONS,
    HeadCheckState,
    head_check_identity,
    head_check_state,
    submit_head_check,
)
from dfo_apis.datasets.serving.operations.store import (
    LiveOperationStore,
    NullOperationStore,
    Operation,
    OperationStore,
    compute_operation_id,
)
from dfo_apis.datasets.serving.operations.task_client import (
    ENQUEUE_TIMEOUT_SECONDS,
    FakeTaskClient,
    TaskClient,
)
from dfo_apis.datasets.serving.operations.task_create_pool import (
    TASK_CREATE_DRAIN_RESERVE_SECONDS,
    InlineTaskCreates,
    TaskCreatePool,
    TaskCreates,
    offering_creates,
)
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.datasets.versions.manifests.origin import catalogue_build_id
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.materialise.vocabulary.trace import UNKNOWN_FAMILY
from tests.apis.datasets._operation_store import CutInOperationStore, FakeOperationDatasetStore
from tests.apis.datasets._version_record_store import TEST_BASIS

_SPEC = "spec_head_check"
_BACKLOG_MAX = 20
_START = datetime(2026, 11, 20, 9, tzinfo=UTC)


class _Clock:
    def __init__(self) -> None:
        self.t = _START

    def __call__(self) -> datetime:
        return self.t


class _RaisingTaskClient:
    """Fails every create once its timeout runs out, recording each timeout it was given."""

    def __init__(self) -> None:
        self.timeouts: list[float] = []

    def enqueue(
        self,
        *,
        operation_id: str,
        submission_count: int,
        timeout: float = ENQUEUE_TIMEOUT_SECONDS,
    ) -> None:
        self.timeouts.append(timeout)
        raise TimeoutError("create_task deadline exceeded")


class _UnavailableOperationStore(NullOperationStore):
    @override
    def create_or_join(
        self,
        *,
        request_identity: Mapping[str, object],
        options: Mapping[str, object],
        coverage_stamp: str,
        origin_catalogue_build_id: str,
        estimate: Estimate,
        headroom: int = 0,
        reset_done: bool = True,
        reset_spacing: timedelta | None = None,
    ) -> tuple[Operation, bool]:
        raise DatasetsStoreUnavailable("creating operation failed: connection refused")


class _BrokenOperationStore(NullOperationStore):
    @override
    def create_or_join(
        self,
        *,
        request_identity: Mapping[str, object],
        options: Mapping[str, object],
        coverage_stamp: str,
        origin_catalogue_build_id: str,
        estimate: Estimate,
        headroom: int = 0,
        reset_done: bool = True,
        reset_spacing: timedelta | None = None,
    ) -> tuple[Operation, bool]:
        raise TypeError("create_or_join() got an unexpected keyword argument")


class _LostMarkOperationStore(LiveOperationStore):
    """Records the dispatch of every create as another instance would, just before this
    instance's own record, which then finds it marked."""

    @override
    def mark_dispatched(self, id: str, *, submission_count: int) -> Operation | None:
        super().mark_dispatched(id, submission_count=submission_count)
        return super().mark_dispatched(id, submission_count=submission_count)


class _HeldCreates:
    """Accepts every create and runs none until `run` is called, as a pool whose threads have
    not reached them yet."""

    def __init__(self) -> None:
        self.held: list[tuple[Callable[[], Any], Future[Any]]] = []

    def offer[T](self, create: Callable[[], T]) -> Future[T]:
        future: Future[T] = Future()
        self.held.append((create, future))
        return future

    def run(self) -> None:
        held, self.held = self.held, []
        for create, future in held:
            future.set_result(create())


def _check(
    operation_store: OperationStore,
    task_client: TaskClient,
    *,
    backlog_max: int = _BACKLOG_MAX,
    task_creates: TaskCreates | None = None,
    joined: bool = True,
    reset_spacing: timedelta = timedelta(0),
) -> HeadCheckState:
    """`submit_head_check` as a door that joins its creates calls it, or with no such door
    when not `joined`."""
    with offering_creates() if joined else nullcontext():
        return submit_head_check(
            subject_id=_SPEC,
            coverage_stamp="cov_stamp_1",
            operation_store=operation_store,
            task_client=task_client,
            backlog_max=backlog_max,
            task_creates=task_creates if task_creates is not None else InlineTaskCreates(),
            reset_spacing=reset_spacing,
        )


def _store(*, backlog_max: int = _BACKLOG_MAX, clock: _Clock | None = None) -> LiveOperationStore:
    return LiveOperationStore(
        store=FakeOperationDatasetStore(),
        backlog_max=backlog_max,
        now=clock if clock is not None else _Clock(),
    )


def _other_operation(operation_store: LiveOperationStore, n: int) -> None:
    operation_store.create_or_get(
        request_identity={"subject_id": f"spec_other_{n}", "member_dcids": ["sv_a"]},
        options=MintOptions().model_dump(mode="json"),
        coverage_stamp="cov_stamp_1",
        origin_catalogue_build_id="fake-catalogue",
        estimate=Estimate(rows=10, requests=1),
    )


def test_stale_reads_share_one_check_with_one_task() -> None:
    operation_store = _store()
    task_client = FakeTaskClient()

    answers = [_check(operation_store, task_client), _check(operation_store, task_client)]

    assert answers == ["pending", "pending"]
    ((operation_id, submission),) = task_client.enqueued
    assert submission == 0
    assert task_client.timeouts == [HEAD_CHECK_ENQUEUE_TIMEOUT_SECONDS]
    stored = operation_store.get(operation_id)
    assert stored is not None
    # The marker keeps the check apart from an over-budget submission, and with no members the
    # worker has none to compare. Every check carries one rendering, whatever the read asked.
    assert stored.request_identity == {"subject_id": _SPEC, "head_check": True}
    assert stored.options == HEAD_CHECK_OPTIONS.model_dump(mode="json")
    assert (stored.estimate.rows, stored.estimate.requests) == (0, 0)
    assert stored.dispatched_at is not None


def test_a_check_done_runs_again_under_a_new_submission() -> None:
    """A check that confirmed the head leaves its row done, and the next stale read resets it
    under a new submission count, so its task takes a new name."""
    operation_store = _store()
    task_client = FakeTaskClient()
    _check(operation_store, task_client)
    ((operation_id, _),) = task_client.enqueued
    operation_store.claim(operation_id, submission_count=0, lease_seconds=60, final_delivery=False)
    operation_store.complete(
        operation_id,
        attempt=1,
        subject_id=_SPEC,
        content_version="cv_1",
        confirmed_at=_START,
        family=UNKNOWN_FAMILY,
        basis=TEST_BASIS,
    )

    assert _check(operation_store, task_client) == "pending"
    assert task_client.enqueued == [(operation_id, 0), (operation_id, 1)]


@pytest.mark.parametrize(
    ("task_creates", "joined"),
    [
        pytest.param(InlineTaskCreates, True, id="inline"),
        # With no door to join the create, the pool is bypassed and the read creates the task.
        pytest.param(TaskCreatePool, False, id="no_join_point"),
    ],
)
def test_reads_against_a_failing_task_queue_retry_the_create_once_per_recovery_interval(
    task_creates: Callable[[], TaskCreates], joined: bool
) -> None:
    """The read that wrote the row makes the first create in the request, under the short
    timeout. Every read inside the recovery interval answers `pending` with no further create,
    since the submission is younger than the time its create is given. Past it every read
    answers `stale` and one claims the retry, and the read that claims a retry that succeeds
    still states the row it claimed, `stale`; the next read answers `pending`."""
    clock = _Clock()
    operation_store = _store(clock=clock)
    raising = _RaisingTaskClient()
    creates = task_creates()

    def check() -> HeadCheckState:
        return _check(operation_store, raising, task_creates=creates, joined=joined)

    first = [check() for _ in range(10)]
    clock.t += timedelta(seconds=ENQUEUE_RECOVERY_SECONDS - 1)
    inside = [check() for _ in range(10)]
    assert raising.timeouts == [HEAD_CHECK_ENQUEUE_TIMEOUT_SECONDS]
    clock.t += timedelta(seconds=2)
    past = [check() for _ in range(10)]

    assert first == ["pending"] * 10
    assert inside == ["pending"] * 10
    assert past == ["stale"] * 10
    assert raising.timeouts == [HEAD_CHECK_ENQUEUE_TIMEOUT_SECONDS] * 2
    # The claim restarts the interval, so the next retry waits a full one again.
    clock.t += timedelta(seconds=ENQUEUE_RECOVERY_SECONDS - 1)
    _check(operation_store, raising)
    assert len(raising.timeouts) == 2

    task_client = FakeTaskClient()
    clock.t += timedelta(seconds=2)
    assert _check(operation_store, task_client) == "stale"
    ((operation_id, submission),) = task_client.enqueued
    assert submission == 0
    stored = operation_store.get(operation_id)
    assert stored is not None and stored.dispatched_at is not None
    assert _check(operation_store, task_client) == "pending"


def test_a_create_another_instance_recorded_first_answers_pending() -> None:
    """The create returned but this read's record of it found the row already marked, so the
    read judges the row as it now stands."""
    operation_store = _LostMarkOperationStore(
        store=FakeOperationDatasetStore(), backlog_max=_BACKLOG_MAX, now=_Clock()
    )
    task_client = FakeTaskClient()

    assert _check(operation_store, task_client) == "pending"
    assert len(task_client.enqueued) == 1


def test_a_check_leaves_half_the_backlog_to_callers_who_wait() -> None:
    """With half the backlog live a check is refused and the read answers `stale`, while an
    over-budget submission still finds a place."""
    operation_store = _store(backlog_max=4)
    for n in range(2):
        _other_operation(operation_store, n)
    task_client = FakeTaskClient()

    assert _check(operation_store, task_client, backlog_max=4) == "stale"
    assert task_client.enqueued == []
    _other_operation(operation_store, 2)


def test_a_store_that_cannot_record_the_check_answers_stale() -> None:
    task_client = FakeTaskClient()

    assert _check(_UnavailableOperationStore(), task_client) == "stale"
    assert task_client.enqueued == []


def test_a_check_that_failed_for_good_answers_failed() -> None:
    """The read hands such a check's call to the work executor (`serve_stored_head`)."""
    operation_store = _store()
    task_client = FakeTaskClient()
    _check(operation_store, task_client)
    ((operation_id, _),) = task_client.enqueued
    operation_store.claim(operation_id, submission_count=0, lease_seconds=60, final_delivery=False)
    operation_store.fail(operation_id, attempt=1, refusal_code="over_ceiling", retryable=False)

    assert _check(operation_store, task_client) == "failed"
    assert len(task_client.enqueued) == 1


def test_a_check_that_keeps_failing_is_queued_once_a_window_and_answers_stale_between() -> None:
    window = timedelta(minutes=15)
    clock = _Clock()
    operation_store = _store(clock=clock)
    task_client = FakeTaskClient()

    states = []
    for minute in range(31):
        clock.t = _START + timedelta(minutes=minute)
        states.append(_check(operation_store, task_client, reset_spacing=window))
        operation = operation_store.get(_check_id())
        assert operation is not None
        if operation.state != "pending":
            continue
        claimed = operation_store.claim(
            operation.id,
            submission_count=operation.submission_count,
            lease_seconds=60,
            final_delivery=True,
        )
        assert claimed is not None
        operation_store.fail(
            operation.id,
            attempt=claimed.attempt_count,
            refusal_code="internal_error",
            retryable=True,
        )

    assert states == ["pending", *["stale"] * 14] * 2 + ["pending"]
    assert [submission for _, submission in task_client.enqueued] == [0, 1, 2]


def test_a_programming_error_in_the_check_fails_the_read() -> None:
    """Only the store's and the queue's own errors answer `stale`; anything else surfaces."""
    with pytest.raises(TypeError):
        _check(_BrokenOperationStore(), FakeTaskClient())


def test_a_read_answers_pending_before_its_checks_task_is_created() -> None:
    """The read records the row and hands the create off: it answers `pending` with no call to
    the task client, and the create runs once afterwards."""
    operation_store = _store()
    task_client = FakeTaskClient()
    creates = _HeldCreates()

    assert _check(operation_store, task_client, task_creates=creates) == "pending"
    assert task_client.enqueued == []
    assert len(creates.held) == 1

    creates.run()

    ((operation_id, submission),) = task_client.enqueued
    assert submission == 0
    assert task_client.timeouts == [HEAD_CHECK_ENQUEUE_TIMEOUT_SECONDS]
    stored = operation_store.get(operation_id)
    assert stored is not None and stored.dispatched_at is not None


def test_a_read_after_its_door_s_join_started_creates_the_task_itself() -> None:
    """A read an executor job makes after its door's join started, as a job outliving a
    timeout or a disconnect does, creates its check's task in the read, as a read with no door
    does: no join would wait for a create it handed off."""
    operation_store = _store()
    task_client = FakeTaskClient()
    creates = _HeldCreates()

    with offering_creates() as offered:
        offered.close()
        state = _read(operation_store, task_client, creates)

    assert creates.held == []
    assert len(task_client.enqueued) == 1
    assert state == "pending"


def test_reads_racing_the_create_hand_off_one() -> None:
    """A second request's read while the first request's create is still queued joins the row
    and offers nothing, so the check is submitted once. Both state `pending`, since the row's
    submission is younger than the time its create is given."""
    operation_store = _store()
    task_client = FakeTaskClient()
    creates = _HeldCreates()

    answers = [
        _check(operation_store, task_client, task_creates=creates),
        _check(operation_store, task_client, task_creates=creates),
    ]
    creates.run()

    assert answers == ["pending", "pending"]
    assert len(task_client.enqueued) == 1
    assert _check(operation_store, task_client, task_creates=creates) == "pending"
    assert creates.held == []


def _read(
    operation_store: OperationStore,
    task_client: TaskClient,
    creates: TaskCreates,
) -> HeadCheckState:
    """`submit_head_check` inside the request whose `offering_creates` the caller holds."""
    return submit_head_check(
        subject_id=_SPEC,
        coverage_stamp="cov_stamp_1",
        operation_store=operation_store,
        task_client=task_client,
        backlog_max=_BACKLOG_MAX,
        task_creates=creates,
        reset_spacing=timedelta(0),
    )


def _check_id() -> str:
    """The id of `_SPEC`'s head check row."""
    return compute_operation_id(
        request_identity=head_check_identity(_SPEC),
        origin_catalogue_build_id=catalogue_build_id(),
        options=HEAD_CHECK_OPTIONS.model_dump(mode="json"),
    )


def _complete(operation_store: OperationStore, operation_id: str, *, submission: int) -> None:
    claimed = operation_store.claim(
        operation_id, submission_count=submission, lease_seconds=60, final_delivery=False
    )
    assert claimed is not None
    operation_store.complete(
        operation_id,
        attempt=claimed.attempt_count,
        subject_id=_SPEC,
        content_version="cv_1",
        confirmed_at=_START,
        family=UNKNOWN_FAMILY,
        basis=TEST_BASIS,
    )


_JUST_PAST_RECOVERY = timedelta(seconds=ENQUEUE_RECOVERY_SECONDS, microseconds=1)


@pytest.mark.parametrize(
    ("state", "dispatched", "age", "expected"),
    [
        pytest.param("failed", False, timedelta(0), "failed", id="failed"),
        pytest.param("running", True, timedelta(hours=1), "pending", id="running"),
        pytest.param("done", True, timedelta(hours=1), "pending", id="done"),
        pytest.param("pending", True, timedelta(hours=1), "pending", id="dispatched"),
        pytest.param("pending", False, timedelta(0), "pending", id="undispatched_new"),
        pytest.param(
            "pending",
            False,
            timedelta(seconds=ENQUEUE_RECOVERY_SECONDS),
            "pending",
            id="undispatched_at_recovery",
        ),
        pytest.param(
            "pending", False, _JUST_PAST_RECOVERY, "stale", id="undispatched_past_recovery"
        ),
    ],
)
def test_the_state_is_a_function_of_the_row_and_the_clock(
    state: str, dispatched: bool, age: timedelta, expected: HeadCheckState
) -> None:
    """An undispatched submission reads `pending` while its create may still be running, up to
    the instant its first retry becomes claimable, and `stale` after."""
    row = dataclasses.replace(
        _store().create_or_get(
            request_identity=head_check_identity(_SPEC),
            options=HEAD_CHECK_OPTIONS.model_dump(mode="json"),
            coverage_stamp="cov_stamp_1",
            origin_catalogue_build_id="fake-catalogue",
            estimate=Estimate(rows=0, requests=0),
        ),
        state=state,
        dispatched_at=_START if dispatched else None,
        submitted_at=_START,
    )

    assert head_check_state(row, _START + age) == expected


@pytest.mark.parametrize("create", ["held", "run_between"])
def test_two_reads_of_one_request_state_pending_whether_the_create_ran_between(
    create: str,
) -> None:
    """The keying read and the run's read of one request meet the submission the first read
    inserted, undispatched while its create is held, or dispatched once it ran: both state
    `pending`, and the request offers one create."""
    operation_store = _store()
    task_client = FakeTaskClient()
    creates = _HeldCreates()

    with offering_creates():
        first = _read(operation_store, task_client, creates)
        if create == "run_between":
            creates.run()
        second = _read(operation_store, task_client, creates)
    creates.run()

    assert (first, second) == ("pending", "pending")
    assert len(task_client.enqueued) == 1


def test_a_create_that_failed_reads_pending_until_its_retry_is_due() -> None:
    """A create that failed leaves its submission undispatched. Reads inside the recovery
    interval state `pending` and offer nothing; the read past it claims the retry, offers it,
    and states `stale` while it runs; the read after a successful retry states `pending`."""
    clock = _Clock()
    operation_store = _store(clock=clock)
    creates = _HeldCreates()
    with offering_creates():
        assert _read(operation_store, _RaisingTaskClient(), creates) == "pending"
    creates.run()

    task_client = FakeTaskClient()
    clock.t += timedelta(seconds=ENQUEUE_RECOVERY_SECONDS - 1)
    with offering_creates():
        inside = _read(operation_store, task_client, creates)
    assert (inside, creates.held) == ("pending", [])
    clock.t += timedelta(seconds=2)
    with offering_creates():
        past = _read(operation_store, task_client, creates)
    assert (past, len(creates.held)) == ("stale", 1)
    creates.run()
    with offering_creates():
        after = _read(operation_store, task_client, creates)

    assert after == "pending"
    assert creates.held == []
    ((_operation_id, submission),) = task_client.enqueued
    assert submission == 0


def test_a_check_failed_between_two_reads_of_one_request_reads_failed() -> None:
    """The row the request's first read inserted fails before its create has run: the
    request's later read states the stored row, `failed`."""
    operation_store = _store()
    task_client = FakeTaskClient()
    creates = _HeldCreates()

    with offering_creates():
        first = _read(operation_store, task_client, creates)
        operation_id = _check_id()
        operation_store.claim(
            operation_id, submission_count=0, lease_seconds=60, final_delivery=False
        )
        operation_store.fail(operation_id, attempt=1, refusal_code="over_ceiling", retryable=False)
        second = _read(operation_store, task_client, creates)

    assert (first, second) == ("pending", "failed")


def test_a_submission_another_request_reset_reads_pending_in_the_first() -> None:
    """The first request's check runs and finishes, and another request resets the row under
    a new submission whose create is still held: the first request's later read states that
    submission `pending`, as the other request did, and offers nothing."""
    operation_store = _store()
    task_client = FakeTaskClient()
    creates = _HeldCreates()

    with offering_creates():
        first = _read(operation_store, task_client, creates)
        creates.run()
        operation_id = _check_id()
        _complete(operation_store, operation_id, submission=0)
        with offering_creates():
            other = _read(operation_store, task_client, creates)
        later = _read(operation_store, task_client, creates)

    assert (first, other, later) == ("pending", "pending", "pending")
    assert len(creates.held) == 1
    stored = operation_store.get(operation_id)
    assert stored is not None and stored.submission_count == 1


@pytest.mark.parametrize("row", ["new", "done"])
def test_a_read_cutting_in_before_anothers_create_leaves_one_create(row: str) -> None:
    """Request A's whole read runs after request B's read started and before B's create call,
    on a new row or a done one. A inserts or resets the row and offers its create; B joins the
    row A wrote, so B offers nothing and the submission is created once."""
    operation_store = CutInOperationStore(backlog_max=_BACKLOG_MAX, now=_Clock())
    task_client = FakeTaskClient()
    creates = _HeldCreates()
    submission = 0
    if row == "done":
        with offering_creates():
            _read(operation_store, task_client, creates)
        creates.run()
        _complete(operation_store, _check_id(), submission=0)
        task_client.enqueued.clear()
        submission = 1

    answers: list[HeadCheckState] = []

    def request_a() -> None:
        with offering_creates():
            answers.append(_read(operation_store, task_client, creates))

    operation_store.cut_in = request_a
    with offering_creates():
        answers.append(_read(operation_store, task_client, creates))

    assert answers == ["pending", "pending"]
    assert len(creates.held) == 1
    creates.run()
    ((_operation_id, enqueued_submission),) = task_client.enqueued
    assert enqueued_submission == submission


def test_a_full_pool_skips_the_create_and_a_later_read_submits_it() -> None:
    """With the pool's one place taken, the read records the row, offers the create, is refused
    and answers `pending` with no call to the task client, as every read of a submission
    younger than the recovery interval does. Past it, the read that claims the retry states
    `stale` and submits it, with the pool free, and the next read states `pending`."""
    clock = _Clock()
    operation_store = _store(clock=clock)
    task_client = FakeTaskClient()
    pool = TaskCreatePool(workers=1, capacity=1)
    release = threading.Event()
    assert pool.offer(lambda: release.wait(5))

    assert _check(operation_store, task_client, task_creates=pool) == "pending"
    release.set()
    assert pool.wait_idle(5)
    assert task_client.enqueued == []

    clock.t += timedelta(seconds=ENQUEUE_RECOVERY_SECONDS + 1)
    assert _check(operation_store, task_client, task_creates=pool) == "stale"
    assert pool.wait_idle(5)
    assert len(task_client.enqueued) == 1
    assert _check(operation_store, task_client, task_creates=pool) == "pending"
    assert len(task_client.enqueued) == 1


def test_the_pool_holds_at_most_its_capacity_and_frees_a_place_per_create() -> None:
    """Creates queued or running count against the capacity, a create that raises frees its
    place, and a shut-down pool refuses."""
    pool = TaskCreatePool(workers=1, capacity=2)
    release = threading.Event()
    ran: list[str] = []

    def failing() -> None:
        release.wait(5)
        ran.append("failing")
        raise RuntimeError("create failed")

    assert pool.offer(failing)
    assert pool.offer(lambda: ran.append("queued"))
    assert not pool.offer(lambda: ran.append("refused"))
    release.set()
    assert pool.wait_idle(5)
    assert ran == ["failing", "queued"]

    assert pool.offer(lambda: ran.append("after"))
    assert pool.wait_idle(5)
    pool.shutdown(ShutdownBudget(total_seconds=1))
    assert not pool.offer(lambda: ran.append("after shutdown"))
    assert ran == ["failing", "queued", "after"]


def test_a_create_whose_thread_cannot_start_is_refused_and_never_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Its place is freed, and the pool's running thread does not take it up."""
    pool = TaskCreatePool(workers=2, capacity=2)
    release = threading.Event()
    ran: list[str] = []

    def no_thread(_thread: threading.Thread) -> None:
        raise RuntimeError("can't start new thread")

    assert pool.offer(lambda: release.wait(5))
    with monkeypatch.context() as patched:
        patched.setattr(threading.Thread, "start", no_thread)
        assert pool.offer(lambda: ran.append("refused")) is None
    release.set()
    assert pool.wait_idle(5)
    after = pool.offer(lambda: ran.append("after"))
    assert after is not None
    after.result(timeout=5)
    pool.shutdown(ShutdownBudget(total_seconds=1))
    assert ran == ["after"]


def test_shutdown_drops_queued_creates_and_frees_their_places() -> None:
    """A create still queued at shutdown never runs, so its row waits for the recovery, and the
    drain does not wait on it."""
    pool = TaskCreatePool(workers=1, capacity=2)
    started, release = threading.Event(), threading.Event()
    ran: list[str] = []

    def running() -> None:
        started.set()
        release.wait(5)
        ran.append("running")

    assert pool.offer(running)
    assert pool.offer(lambda: ran.append("queued"))
    assert started.wait(5)

    threading.Timer(0.05, release.set).start()
    pool.shutdown(ShutdownBudget(total_seconds=5))

    assert ran == ["running"]
    assert pool.wait_idle(0)


def test_shutdown_waits_its_reserve_for_a_running_create_when_the_budget_is_spent() -> None:
    """The executors' drains spent the shared budget, and the pool still waits for its running
    create, so the task client and the store close after it."""
    pool = TaskCreatePool(workers=1, capacity=1)
    started = threading.Event()
    ran: list[str] = []

    def running() -> None:
        started.set()
        time.sleep(0.2)
        ran.append("running")

    assert pool.offer(running)
    assert started.wait(5)
    spent = ShutdownBudget(total_seconds=0)
    assert spent.remaining() == 0

    pool.shutdown(spent)

    assert ran == ["running"]
    assert pool.wait_idle(0)
    assert TASK_CREATE_DRAIN_RESERVE_SECONDS > 0.2
