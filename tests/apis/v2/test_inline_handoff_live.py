"""Route 8's inline builds run only while their request waits (`builds.end_inline`): a build
still running as the wait ends goes to the worker, on every exit of the route, and the
stopped thread has ended and returned its slot before the response goes out. Over a migrated
Postgres clone, with the rig of `test_versions_live`."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import logging
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import replace

import httpx
import pytest

from dfo_apis.datasets.admission.classes import ClassAdmission
from dfo_apis.datasets.admission.ledger import ByteLedger, CallerClass
from dfo_apis.datasets.execution import v2_jobs
from dfo_apis.datasets.serving.operations.dispatch import ENQUEUE_RECOVERY_SECONDS
from dfo_apis.datasets.serving.operations.jobs import CALLER_QUEUED_MAX, LiveJobStore
from dfo_apis.search.runtime.errors import EngineInfraError
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.v2 import builds
from dfo_apis.v2 import datasets as datasets_routes
from dfo_apis.v2 import jobs as jobs_routes
from dfo_apis.v2.runtime import InlineSlots
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.datacommons.sdmx.errors import SdmxQueryError
from dfo_data_tools.materialise.vocabulary.errors import (
    FacetNotAvailableError,
    UpstreamVersionChangedError,
)
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from tests.apis.datasets.serving.builds._support import register_definition
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    live_database,  # noqa: F401 (fixture)
)
from tests.apis.v2.test_versions_live import (
    _JSON,
    _RUNTIME,
    _SIGNED_IN,
    _Rig,
    _rig,
    _sql,
    inline_builds_left,
)

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

_WAIT_ONE = {"Prefer": "wait=1"}


@pytest.fixture
def store() -> Iterator[LiveDatasetStore]:
    """The store of `test_versions_live`'s rig, which names any inline build left running."""
    pool = ConnectionPool(connect=connect_live_as(_RUNTIME) if _RUNTIME else connect_live, size=6)
    try:
        yield LiveDatasetStore(connections=pool)
        left = inline_builds_left()
    finally:
        pool.close_all()
    assert not left, f"inline builds still running after the test: {left}"


def _build_threads() -> list[str]:
    return [t.name for t in threading.enumerate() if t.name.startswith("build-") and t.is_alive()]


def _job_row(job_id: str) -> tuple:
    [row] = _sql(
        "SELECT state, attempt_count, submission_count, dispatched_at IS NOT NULL, priority, "
        "rows_written FROM datasets.operation WHERE id = %s",
        job_id,
    )
    return row


def _running_until_stopped(monkeypatch: pytest.MonkeyPatch) -> threading.Event:
    """Replace the build with one that keeps adding rows until its progress cancels it, for at
    most 10 s. Returns an event set once the build has started."""
    started = threading.Event()

    def build(**kwargs):
        progress = kwargs["progress"]
        started.set()
        give_up = time.monotonic() + 10
        while time.monotonic() < give_up:
            progress.add(0)
            time.sleep(0.02)
        raise AssertionError("the inline build was never stopped")

    monkeypatch.setattr(v2_jobs, "build_and_publish", build)
    return started


def test_a_build_that_ends_inside_the_wait_answers_201_with_its_thread_ended(
    store, tmp_path, monkeypatch
):
    """The build's thread outlives its job's completion by half a second; the route answers
    only once the thread has ended, and dispatched nothing."""
    rig = _rig(store, tmp_path)
    dispatch_waiters = v2_jobs._dispatch_waiters

    def slow_tail(*args, **kwargs):
        time.sleep(0.5)
        return dispatch_waiters(*args, **kwargs)

    monkeypatch.setattr(v2_jobs, "_dispatch_waiters", slow_tail)

    created = rig.post(headers=_SIGNED_IN)
    left = _build_threads()

    assert created.status_code == 201, created.text
    assert left == []
    assert rig.runtime.slots.busy == 0
    assert rig.tasks.enqueued == []


@pytest.mark.parametrize(
    ("headers", "queue"),
    [(_SIGNED_IN, "default"), ({}, "background")],
    ids=["signed_in", "anonymous"],
)
def test_a_build_running_at_the_wait_deadline_is_handed_to_the_worker(
    store, tmp_path, monkeypatch, headers, queue
):
    rig = _rig(store, tmp_path)
    _running_until_stopped(monkeypatch)

    accepted = rig.post(headers={**headers, **_WAIT_ONE})
    left = _build_threads()
    busy = rig.runtime.slots.busy

    assert accepted.status_code == 202, accepted.text
    job = accepted.json()
    assert job["status"] == "queued"
    assert accepted.headers["location"] == f"/v2/jobs/{job['id']}"
    assert accepted.headers["preference-applied"] == "wait=1"
    assert int(accepted.headers["retry-after"]) > 0
    assert (left, busy) == ([], 0)
    state, attempt, submission, dispatched, priority, _rows = _job_row(job["id"])
    assert (state, attempt, submission, dispatched) == ("pending", 1, 1, True)
    assert priority == ("background" if queue == "background" else "foreground")
    assert (rig.tasks.enqueued, rig.tasks.queues) == ([(job["id"], 1)], [queue])


def test_an_inline_build_that_outlives_its_answer_is_fenced_once_another_writer_takes_the_job(
    store, tmp_path, monkeypatch
):
    """A build blocked past the route's answer still holds its job: the route makes no
    hand-off of its own. Once another writer takes the job (a recovery's settle, played by a
    hand-off here), the late build's publication and completion are refused."""
    rig = _rig(store, tmp_path)
    started, release = threading.Event(), threading.Event()
    build_and_publish = v2_jobs.build_and_publish

    def late(**kwargs):
        started.set()
        assert release.wait(30)
        # No progress counter, so the publication's fence is what stops it.
        return build_and_publish(**{**kwargs, "progress": None})

    monkeypatch.setattr(v2_jobs, "build_and_publish", late)
    try:
        accepted = rig.post(headers={**_SIGNED_IN, **_WAIT_ONE})
        assert started.is_set()
        answered = _job_row(accepted.json()["id"])
        assert _build_threads(), "the late build ended before the route answered"
        assert rig.runtime.job_store.hand_off(accepted.json()["id"], attempt=1) is not None
        taken = _job_row(accepted.json()["id"])
    finally:
        release.set()
    deadline = time.monotonic() + 30
    while _build_threads() and time.monotonic() < deadline:
        time.sleep(0.05)

    assert accepted.status_code == 202, accepted.text
    assert answered[:3] == ("running", 1, 0)
    assert taken[:3] == ("pending", 1, 1)
    assert _job_row(accepted.json()["id"]) == taken
    assert _sql("SELECT count(*) FROM datasets.v2_version") == [(0,)]
    assert rig.runtime.slots.busy == 0


def test_a_request_cancelled_before_its_build_starts_leaves_a_build_that_hands_itself_off(
    store, tmp_path, monkeypatch
):
    """The route is gone before the job exists, so nothing but the build ends it: it stops
    at the wait deadline and hands its job to the worker, spending no attempt."""
    rig = _rig(store, tmp_path)
    _running_until_stopped(monkeypatch)
    entered, go = threading.Event(), threading.Event()
    create_or_join = LiveJobStore.create_or_join

    def blocked(self, **kwargs):
        entered.set()
        assert go.wait(30)
        return create_or_join(self, **kwargs)

    monkeypatch.setattr(LiveJobStore, "create_or_join", blocked)

    async def cancelled() -> None:
        transport = httpx.ASGITransport(app=rig.client.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            request = asyncio.create_task(
                client.post(
                    f"/v2/datasets/{rig.dataset}/versions",
                    content="{}",
                    headers={**_JSON, **_SIGNED_IN, **_WAIT_ONE},
                )
            )
            while not entered.is_set():
                await asyncio.sleep(0.02)
            request.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await request
            go.set()

    asyncio.run(cancelled())
    give_up = time.monotonic() + 15
    while time.monotonic() < give_up and (
        _sql("SELECT count(*) FROM datasets.operation WHERE state = 'pending'") != [(1,)]
        or _build_threads()
    ):
        time.sleep(0.05)

    [(job_id, deferrals)] = _sql("SELECT id, deferrals FROM datasets.operation")
    assert _job_row(job_id)[:4] == ("pending", 1, 1, True)
    assert deferrals == 1
    assert rig.tasks.enqueued == [(job_id, 1)]
    assert (_build_threads(), rig.runtime.slots.busy) == ([], 0)


def test_a_route_that_ends_its_inline_run_late_finds_the_job_handed_off_not_failed(
    store, tmp_path, monkeypatch
):
    """The build is blocked in a read that ends at its own deadline, two seconds past the
    wait, and the route reaches `end_inline` three seconds late: the build hands its job off
    when the read fails, before the route could."""
    rig = _rig(store, tmp_path)
    release = threading.Event()

    def stalled(request: httpx.Request) -> httpx.Response:
        release.wait(request.extensions["timeout"]["read"])
        raise httpx.ReadTimeout("no answer", request=request)

    rig.deps.sdmx = SdmxClient(
        base_url="https://datacommons.one.org/core/api", transport=httpx.MockTransport(stalled)
    )
    end_inline = datasets_routes.end_inline

    def late(*args, **kwargs):
        time.sleep(3)
        return end_inline(*args, **kwargs)

    monkeypatch.setattr(datasets_routes, "end_inline", late)
    try:
        accepted = rig.post(headers={**_SIGNED_IN, **_WAIT_ONE})
    finally:
        release.set()

    assert accepted.status_code == 202, accepted.text
    assert accepted.json()["status"] == "queued"
    job_id = accepted.json()["id"]
    assert _job_row(job_id)[:4] == ("pending", 1, 1, True)
    assert rig.tasks.enqueued == [(job_id, 1)]


@pytest.mark.parametrize(
    ("error", "state", "code"),
    [
        pytest.param(
            FacetNotAvailableError("no facet"), "failed", "facet_not_available", id="refusal"
        ),
        pytest.param(
            SdmxQueryError("bad query"), "failed", "request_invalid", id="failure_not_retryable"
        ),
        pytest.param(UpstreamVersionChangedError("moved"), "pending", None, id="refusal_retryable"),
        pytest.param(TimeoutError(), "pending", None, id="timeout"),
        pytest.param(EngineInfraError("graph down"), "pending", None, id="engine_infra"),
        pytest.param(RuntimeError("a fault"), "pending", None, id="fault"),
    ],
)
def test_an_inline_build_that_raises_after_its_wait_fails_only_for_a_final_problem(
    store, tmp_path, monkeypatch, error, state, code
):
    """The build raises once its request's wait has stopped it: a problem a retry cannot clear
    fails the job as it would inside the wait, and any other error, a retryable problem or an
    unclassified one, hands the job to the worker."""
    rig = _rig(store, tmp_path)

    def build(**kwargs):
        give_up = time.monotonic() + 10
        while not kwargs["progress"].cancelled and time.monotonic() < give_up:
            time.sleep(0.02)
        raise error

    monkeypatch.setattr(v2_jobs, "build_and_publish", build)

    rig.post(headers={**_SIGNED_IN, **_WAIT_ONE})

    [(stored_state, problem)] = _sql(
        "SELECT state, problem ->> 'code' FROM datasets.operation WHERE kind = 'build'"
    )
    assert (stored_state, problem) == (state, code)
    assert (_build_threads(), rig.runtime.slots.busy) == ([], 0)


@pytest.mark.parametrize("cause", ["release-swap", "full-ledger"])
def test_an_inline_build_the_ledger_refuses_goes_to_the_worker_while_its_request_waits(
    store, tmp_path, monkeypatch, caplog, cause
):
    """Another holder has the ledger throughout. The refusal ends a short wait of the build's
    own, long before the request's, so the worker, played on the enqueue with room in its
    ledger, finishes in time for the request to answer `201`."""
    caplog.set_level(logging.INFO)
    rig = _rig(store, tmp_path)
    ledger = ByteLedger.single(rig.deps.settings.materialise_build_charge_bytes)
    monkeypatch.setattr(rig.deps, "materialise_ledger", ledger)
    holding, done = threading.Event(), threading.Event()
    handed_off_at: list[float] = []

    def hold() -> None:
        if cause == "release-swap":
            held = ledger.exclusive()
        else:
            held = ledger.try_reserve(ledger.budget, caller=CallerClass.outside)
            assert held is not None
        with held:
            holding.set()
            done.wait(60)

    def work(job_id: str, submission_count: int) -> None:
        handed_off_at.append(time.monotonic())
        done.set()
        holder.join()
        claimed = rig.runtime.job_store.claim(job_id, submission_count=submission_count)
        assert claimed is not None
        v2_jobs.run_build_job(
            job=claimed,
            job_store=rig.runtime.job_store,
            deps=rig.deps,
            services=rig.runtime.build_services,
        )

    rig.tasks._on_enqueue = work
    holder = threading.Thread(target=hold)
    holder.start()
    try:
        assert holding.wait(30)
        started = time.monotonic()
        created = rig.post(headers={**_SIGNED_IN, "Prefer": "wait=25"})
    finally:
        done.set()
        holder.join()

    assert created.status_code == 201, created.text
    [(job_id, deferrals, attempts, oom_attempts)] = _sql(
        "SELECT id, deferrals, attempt_count, oom_attempts FROM datasets.operation "
        "WHERE kind = 'build'"
    )
    assert (deferrals, attempts, oom_attempts) == (1, 2, 0)
    # The bound is 2 s. The stop at the request's own wait would come 27 s in.
    assert handed_off_at[0] - started < 15
    events = [getattr(record, JSON_FIELDS_ATTR, {}) for record in caplog.records]
    assert [event for event in events if event.get("event") == v2_jobs.LEDGER_HANDED_OFF] == [
        {
            "event": v2_jobs.LEDGER_HANDED_OFF,
            "job_id": job_id,
            "job_kind": "build",
            "ask_bytes": ledger.budget,
        }
    ]


def test_an_inline_build_of_a_caller_at_the_queue_cap_fails_at_hand_off(
    store, tmp_path, monkeypatch
):
    """The starting caller has `CALLER_QUEUED_MAX` queued jobs, and a signed-in caller with
    none joins the build. The hand-off fails the job at the starting caller's cap: that
    caller is answered `429 rate_limited`, and the joiner, whose own queue is empty, the
    retryable `503 capacity_exhausted`."""
    rig = _rig(store, tmp_path)
    caller = _SIGNED_IN["x-dfo-caller"]
    for n in range(CALLER_QUEUED_MAX):
        _sql(
            "INSERT INTO datasets.operation (id, kind, dataset, fingerprint, request_identity, "
            "options, coverage_stamp, state, estimate_rows, estimate_requests, rows_written, "
            "attempt_count, priority, caller, created_at, updated_at) VALUES (%s, 'build', %s, "
            "%s, %s, '{}', '', 'pending', 1, 1, 0, 0, 'foreground', %s, now(), now())",
            f"job_{n:026d}",
            f"spec_{n:032d}",
            "f",
            '{"mode": "latest", "build_rule": "r"}',
            caller,
        )
    started = _running_until_stopped(monkeypatch)
    joiner = {**_SIGNED_IN, "x-dfo-caller": "user:" + "b" * 32}
    answers: dict[str, httpx.Response] = {}

    def post(name: str, headers: dict[str, str]) -> None:
        answers[name] = rig.post(headers=headers)

    # Each thread carries the test's bound release, as a request carries its scope's.
    owner = threading.Thread(
        target=contextvars.copy_context().run,
        args=(post, "owner", {**_SIGNED_IN, **_WAIT_ONE}),
    )
    owner.start()
    try:
        assert started.wait(30)
        post("joiner", {**joiner, "Prefer": "wait=10"})
    finally:
        owner.join()

    refused, joined = answers["owner"], answers["joiner"]
    assert refused.status_code == 429, refused.text
    problem = refused.json()
    assert (problem["code"], problem["action"]) == ("rate_limited", "retry")
    assert refused.headers["retry-after"] == str(problem["retry_after"])
    assert joined.status_code == 503, joined.text
    assert (joined.json()["code"], joined.json()["action"]) == ("capacity_exhausted", "retry")
    assert joined.headers["retry-after"] == str(joined.json()["retry_after"])
    [(job_id, state)] = _sql(
        "SELECT id, state FROM datasets.operation WHERE dataset = %s", rig.dataset
    )
    assert state == "failed"
    # The job read gives each caller the same problem as its build request. A credential
    # that does not resolve reads as another caller, and the read still answers the job.
    unresolved = {**_SIGNED_IN, "x-dfo-caller-principal": "not-the-secret"}
    readers = (
        ("owner", _SIGNED_IN),
        ("joiner", joiner),
        ("anonymous", {}),
        ("unresolved", unresolved),
    )
    read = {}
    for name, headers in readers:
        answer = rig.client.get(f"/v2/jobs/{job_id}", headers=headers)
        read[name] = (answer.status_code, answer.json()["problem"]["code"])
    assert read == {
        "owner": (200, "rate_limited"),
        "joiner": (200, "capacity_exhausted"),
        "anonymous": (200, "capacity_exhausted"),
        "unresolved": (200, "capacity_exhausted"),
    }
    assert rig.tasks.enqueued == []
    assert (_build_threads(), rig.runtime.slots.busy) == ([], 0)


def test_a_class_mode_inline_build_at_the_wait_deadline_is_handed_off_and_frees_its_seat(
    store, tmp_path, monkeypatch
):
    from dfo_apis.datasets.admission import classes
    from dfo_apis.datasets.admission.ledger import Tier

    monkeypatch.setenv("DFO_ADMISSION", "classes")
    monkeypatch.setattr(classes, "instance_vcpus", lambda: 2)
    rig = _rig(store, tmp_path, slots=0)
    _running_until_stopped(monkeypatch)
    with rig.client as client:
        accepted = rig.post(headers={**_SIGNED_IN, **_WAIT_ONE})
        admission = client.app.state.class_admission
        seats = [admission.take(classes.WorkClass.build, Tier.SIGNED_IN) for _ in range(2)]
        for seat in seats:
            if seat is not None:
                seat.release()

    assert accepted.status_code == 202, accepted.text
    job_id = accepted.json()["id"]
    assert _job_row(job_id)[:4] == ("pending", 1, 1, True)
    assert rig.tasks.enqueued == [(job_id, 1)]
    # Both build seats are free once the route answers: the stopped build returned its own.
    assert None not in seats


@pytest.fixture(params=["modules", "classes"])
def one_seat(request, store, tmp_path, monkeypatch) -> Iterator[_Rig]:
    """A rig whose instance has one build seat, in both admission modes, on one event loop."""
    from dfo_apis.datasets.admission import classes

    monkeypatch.setenv("DFO_ADMISSION", request.param)
    monkeypatch.setattr(classes, "instance_vcpus", lambda: 1)
    rig = _rig(store, tmp_path, slots=1)
    with rig.client:
        yield rig


@contextlib.contextmanager
def _seat_taken(rig: _Rig, monkeypatch: pytest.MonkeyPatch) -> Iterator[threading.Event]:
    """The rig's one seat, held by a build of a second dataset until the yielded event is set
    or the block ends. Its request is answered `201` by then."""
    started, release = threading.Event(), threading.Event()
    other = register_definition(rig.deps, window={"kind": "latest"})
    assert other != rig.dataset
    build_and_publish = v2_jobs.build_and_publish

    def held(**kwargs):
        if not started.is_set():
            started.set()
            assert release.wait(30)
        return build_and_publish(**kwargs)

    monkeypatch.setattr(v2_jobs, "build_and_publish", held)
    first = _Posting(replace(rig, dataset=other), {**_SIGNED_IN, "Prefer": "wait=50"})
    try:
        assert started.wait(30)
        yield release
    finally:
        release.set()
        answer = first.answer()
    assert answer.status_code == 201, answer.text


class _Posting:
    """A version request sent from a thread, which carries the test's bound release, as a
    request carries its scope's."""

    def __init__(self, rig: _Rig, headers: dict[str, str]) -> None:
        self._answers: list[httpx.Response] = []
        self._thread = threading.Thread(
            target=contextvars.copy_context().run,
            args=(lambda: self._answers.append(rig.post(headers=headers)),),
        )
        self._thread.start()

    def answer(self) -> httpx.Response:
        self._thread.join(60)
        [answer] = self._answers
        return answer


def _until(condition: Callable[[], bool]) -> None:
    give_up = time.monotonic() + 30
    while not condition():
        assert time.monotonic() < give_up
        time.sleep(0.01)


def _slowed(check: Callable[..., bool], seconds: float) -> Callable[..., bool]:
    def slow(*args, **kwargs):
        time.sleep(seconds)
        return check(*args, **kwargs)

    return slow


def _count_tries(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The dataset of every look for a live job, one for each try that finds no seat. A try that
    finds one looks too, before it counts the build, so the count starts once the seat is taken."""
    tries: list[str] = []
    join_live = LiveJobStore.join_live

    def counted(self, **kwargs):
        tries.append(kwargs["dataset"])
        return join_live(self, **kwargs)

    monkeypatch.setattr(LiveJobStore, "join_live", counted)
    return tries


def test_a_build_answers_as_it_ends_and_its_version_is_served_in_three_transactions(
    one_seat, monkeypatch
):
    """The next poll is past the assertion's bound, so the build's end answers. The stored version
    then takes one transaction before admission, one that judges it and records its use, and one
    that reads the answer."""
    monkeypatch.setattr(jobs_routes, "POLL_SECONDS", 20.0)
    asked = time.monotonic()
    built = one_seat.post(headers=_SIGNED_IN)
    took = time.monotonic() - asked
    opened: list[float] = []
    transaction = LiveDatasetStore.transaction

    def counted(self, **kwargs):
        opened.append(time.monotonic())
        return transaction(self, **kwargs)

    monkeypatch.setattr(LiveDatasetStore, "transaction", counted)
    served = one_seat.post(headers=_SIGNED_IN)

    assert (built.status_code, served.status_code) == (201, 200), built.text
    assert took < 15
    assert len(opened) == 3


def test_a_request_with_no_build_seat_builds_once_the_seat_is_free(one_seat, monkeypatch):
    """Its build keeps the deadline of the request's wait, whenever it starts."""
    deadlines: list[float] = []
    runs: list[builds.InlineRun] = []
    wait_deadline, inline_build = datasets_routes.wait_deadline, builds._inline_build

    def deadline_of(seconds: float) -> float:
        deadlines.append(wait_deadline(seconds))
        return deadlines[-1]

    def recorded(runtime, run):
        runs.append(run)
        inline_build(runtime, run)

    monkeypatch.setattr(datasets_routes, "wait_deadline", deadline_of)
    monkeypatch.setattr(builds, "_inline_build", recorded)
    monkeypatch.setattr(builds, "SEAT_WAIT_SECONDS", 30.0)
    with _seat_taken(one_seat, monkeypatch) as release:
        second = _Posting(one_seat, {"Prefer": "wait=40"})
        _until(lambda: one_seat.runtime.seat_waits.total == 1)
        release.set()
        answer = second.answer()

    assert answer.status_code == 201, answer.text
    assert [run.deadline for run in runs] == deadlines
    assert one_seat.runtime.seat_waits.total == 0
    assert one_seat.tasks.enqueued == []


def test_a_build_whose_thread_cannot_start_goes_to_the_worker(one_seat, monkeypatch):
    """Its request fails, and its job does not stay `running` until its lease lapses."""
    start = threading.Thread.start

    def no_build_thread(thread: threading.Thread) -> None:
        if thread.name.startswith(("build-", "class-build")):
            raise RuntimeError("can't start new thread")
        start(thread)

    with monkeypatch.context() as patched:
        patched.setattr(threading.Thread, "start", no_build_thread)
        with contextlib.suppress(RuntimeError):  # The test client raises a server error.
            assert one_seat.post(headers=_SIGNED_IN).status_code == 503

    [(job_id,)] = _sql("SELECT id FROM datasets.operation WHERE dataset = %s", one_seat.dataset)
    assert _job_row(job_id)[:4] == ("pending", 1, 1, True)
    assert one_seat.tasks.enqueued == [(job_id, 1)]


@pytest.mark.parametrize(
    ("seat_wait", "prefer"),
    [
        pytest.param(0.3, "wait=2", id="past_the_seat_wait"),
        pytest.param(30.0, "wait=1", id="past_its_own_wait"),
    ],
)
def test_a_request_whose_wait_for_a_build_seat_ends_queues_one_job(
    one_seat, monkeypatch, seat_wait, prefer
):
    monkeypatch.setattr(builds, "SEAT_WAIT_SECONDS", seat_wait)
    # Looks are due only as a wait of its own bound ends.
    monkeypatch.setattr(builds, "SEAT_LOOK_SECONDS", 60.0)
    if seat_wait < 1:
        # The bound passes while a check runs, and the last look is still taken.
        for owner, name in ((InlineSlots, "has_slot"), (ClassAdmission, "has_seat")):
            monkeypatch.setattr(owner, name, _slowed(getattr(owner, name), seat_wait - 0.02))
    with _seat_taken(one_seat, monkeypatch):
        tries = _count_tries(monkeypatch)
        queued = one_seat.post(headers={"Prefer": prefer})

    assert (queued.status_code, queued.json()["status"]) == (202, "queued"), queued.text
    # The request waits for the job with what the seat wait left of its own wait.
    assert ("Preference-Applied" in queued.headers) == (seat_wait < 1)
    assert tries == [one_seat.dataset] * 2
    assert one_seat.tasks.queues == ["background"]
    assert _sql("SELECT count(*) FROM datasets.operation WHERE dataset = %s", one_seat.dataset) == [
        (1,)
    ]
    assert one_seat.runtime.seat_waits.total == 0


def test_a_request_waiting_for_a_build_seat_joins_a_job_another_request_starts(
    one_seat, monkeypatch
):
    monkeypatch.setattr(builds, "SEAT_WAIT_SECONDS", 30.0)
    monkeypatch.setattr(builds, "SEAT_LOOK_SECONDS", 0.2)
    with _seat_taken(one_seat, monkeypatch):
        waiting = _Posting(one_seat, {"Prefer": "wait=4"})
        _until(lambda: one_seat.runtime.seat_waits.total == 1)
        queued = one_seat.post(headers={**_SIGNED_IN, "Prefer": "wait=0"})
        joined = waiting.answer()

    assert (queued.status_code, joined.status_code) == (202, 202), joined.text
    assert joined.json()["id"] == queued.json()["id"]


def test_a_request_past_the_instances_seat_waits_queues_at_once(one_seat, monkeypatch):
    monkeypatch.setattr(builds, "SEAT_WAIT_SECONDS", 30.0)
    waits = one_seat.runtime.seat_waits
    with _seat_taken(one_seat, monkeypatch), contextlib.ExitStack() as held:
        tries = _count_tries(monkeypatch)
        for n in range(waits.instance_limit):
            assert held.enter_context(waits.holding(f"other:{n}"))
        queued = one_seat.post(headers=_WAIT_ONE)

    assert (queued.status_code, queued.json()["status"]) == (202, "queued"), queued.text
    assert queued.headers["Preference-Applied"] == "wait=1"
    assert tries == [one_seat.dataset] * 2


def test_a_reader_who_disconnects_stops_waiting_for_a_build_seat(one_seat, monkeypatch):
    monkeypatch.setattr(builds, "SEAT_WAIT_SECONDS", 30.0)
    monkeypatch.setattr(builds, "SEAT_LOOK_SECONDS", 60.0)
    messages = [{"type": "http.request", "body": b"{}"}]
    statuses: list[int] = []

    async def receive() -> dict:
        return messages.pop() if messages else {"type": "http.disconnect"}

    async def send(message) -> None:
        if message["type"] == "http.response.start":
            statuses.append(message["status"])

    path = f"/v2/datasets/{one_seat.dataset}/versions"
    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [(b"content-type", b"application/json"), (b"prefer", b"wait=40")],
        "client": ("testclient", 1),
        "server": ("testserver", 80),
    }
    with _seat_taken(one_seat, monkeypatch):
        tries = _count_tries(monkeypatch)
        asyncio.run(asyncio.wait_for(one_seat.client.app(scope, receive, send), timeout=20))

    assert statuses == [503]
    assert tries == [one_seat.dataset]
    assert one_seat.runtime.seat_waits.total == 0


@pytest.mark.parametrize(
    ("caller", "prefer", "queue"),
    [
        pytest.param(_SIGNED_IN, "wait=1", "default", id="signed_in_waits"),
        pytest.param(_SIGNED_IN, "wait=0", "default", id="signed_in_no_wait"),
        pytest.param({}, "wait=1", "background", id="anonymous_waits"),
    ],
)
def test_a_class_mode_request_with_no_free_wait_seat_goes_to_the_worker(
    store, tmp_path, monkeypatch, caller, prefer, queue
):
    """Every wait seat is taken: a request queues its job with no inline build, and it and a poll
    of the job answer at once with no `Preference-Applied`."""
    from dfo_apis.datasets.admission import classes
    from dfo_apis.datasets.admission.ledger import Tier

    monkeypatch.setenv("DFO_ADMISSION", "classes")
    monkeypatch.setattr(classes, "instance_vcpus", lambda: 2)
    rig = _rig(store, tmp_path)
    started: list[str] = []
    monkeypatch.setattr(builds, "run_build_job", lambda **kwargs: started.append(kwargs["job"].id))
    with rig.client as client:
        admission = client.app.state.class_admission
        seats = []
        for tier in Tier:
            while (seat := admission.take(classes.WorkClass.wait, tier)) is not None:
                seats.append(seat)
        try:
            answered = rig.post(headers={**caller, "Prefer": prefer})
            polled = client.get(
                f"/v2/jobs/{answered.json()['id']}", headers={**caller, "Prefer": prefer}
            )
        finally:
            for seat in seats:
                seat.release()

    assert seats
    assert (answered.status_code, answered.json()["status"]) == (202, "queued"), answered.text
    assert started == []
    assert "Preference-Applied" not in answered.headers
    assert (polled.status_code, polled.json()["status"]) == (200, "queued"), polled.text
    assert "Preference-Applied" not in polled.headers
    state, attempt, _submission, dispatched, _priority, _rows = _job_row(answered.json()["id"])
    assert (state, attempt, dispatched) == ("pending", 0, True)
    assert rig.tasks.queues == [queue]


@pytest.mark.parametrize("case", ["background", "no_wait", "waits_full"])
def test_a_request_that_will_not_wait_starts_no_inline_build(store, tmp_path, monkeypatch, case):
    rig = _rig(store, tmp_path)
    started: list[str] = []
    monkeypatch.setattr(builds, "run_build_job", lambda **kwargs: started.append(kwargs["job"].id))
    body, headers = "{}", {**_SIGNED_IN, **_WAIT_ONE}
    if case == "background":
        body = '{"priority": "background"}'
    elif case == "no_wait":
        headers = {**_SIGNED_IN, "Prefer": "wait=0"}
    with contextlib.ExitStack() as held:
        if case == "waits_full":
            for n in range(rig.runtime.waits.instance_limit):
                assert held.enter_context(rig.runtime.waits.holding(f"other:{n}"))
        accepted = rig.post(headers=headers, body=body)

    assert accepted.status_code == 202, accepted.text
    assert started == []
    assert rig.runtime.slots.busy == 0
    state, attempt, _submission, dispatched, _priority, _rows = _job_row(accepted.json()["id"])
    assert (state, attempt, dispatched) == ("pending", 0, True)


def test_a_route_that_raises_during_the_wait_hands_the_job_off(store, tmp_path, monkeypatch):
    rig = _rig(store, tmp_path)
    started = _running_until_stopped(monkeypatch)

    async def broken_wait(runtime, job, *, deadline, ended):
        assert started.wait(10)
        raise RuntimeError("the wait broke")

    monkeypatch.setattr(datasets_routes, "wait_for_job", broken_wait)

    with contextlib.suppress(RuntimeError):
        rig.post(headers={**_SIGNED_IN, **_WAIT_ONE})
    left = _build_threads()

    [(job_id,)] = _sql("SELECT id FROM datasets.operation WHERE kind = 'build'")
    assert left == []
    assert _job_row(job_id)[:4] == ("pending", 1, 1, True)
    assert rig.tasks.enqueued == [(job_id, 1)]


def test_a_cancelled_request_hands_the_job_off(store, tmp_path, monkeypatch):
    rig = _rig(store, tmp_path)
    started = _running_until_stopped(monkeypatch)

    async def cancelled() -> None:
        transport = httpx.ASGITransport(app=rig.client.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            request = asyncio.create_task(
                client.post(
                    f"/v2/datasets/{rig.dataset}/versions",
                    content="{}",
                    headers={**_JSON, **_SIGNED_IN, "Prefer": "wait=30"},
                )
            )
            while not started.is_set():
                await asyncio.sleep(0.02)
            await asyncio.sleep(0.3)
            request.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await request

    asyncio.run(cancelled())
    left = _build_threads()

    [(job_id,)] = _sql("SELECT id FROM datasets.operation WHERE kind = 'build'")
    assert left == []
    assert _job_row(job_id)[:4] == ("pending", 1, 1, True)
    assert rig.tasks.enqueued == [(job_id, 1)]


@pytest.mark.parametrize("reader", ["job_read", "joining_post"])
def test_a_hand_off_whose_enqueue_failed_is_dispatched_by_its_next_reader_after_the_bound(
    store, tmp_path, monkeypatch, reader
):
    """With no `recover` run, the job's next reader re-dispatches it once its row is more than
    `ENQUEUE_RECOVERY_SECONDS` old, and reads it as queued with no enqueue before that."""
    rig = _rig(store, tmp_path)
    _running_until_stopped(monkeypatch)

    def unavailable(**kwargs):
        raise RuntimeError("Cloud Tasks did not answer")

    monkeypatch.setattr(rig.tasks, "enqueue", unavailable)
    accepted = rig.post(headers={**_SIGNED_IN, **_WAIT_ONE})
    job_id = accepted.json()["id"]
    handed = _job_row(job_id)
    monkeypatch.delattr(rig.tasks, "enqueue")

    def read(age_seconds: float) -> dict:
        _sql(
            "UPDATE datasets.operation SET updated_at = now() - make_interval(secs => %s) "
            "WHERE id = %s",
            age_seconds,
            job_id,
        )
        if reader == "job_read":
            return rig.client.get(f"/v2/jobs/{job_id}").json()
        return rig.post(headers={**_SIGNED_IN, "Prefer": "wait=0"}).json()

    early = read(ENQUEUE_RECOVERY_SECONDS - 5)
    enqueued_early = list(rig.tasks.enqueued)
    late = read(ENQUEUE_RECOVERY_SECONDS + 5)

    assert accepted.status_code == 202, accepted.text
    assert handed[:4] == ("pending", 1, 1, False)
    assert (early["id"], early["status"], enqueued_early) == (job_id, "queued", [])
    assert (late["id"], late["status"]) == (job_id, "queued")
    assert rig.tasks.enqueued == [(job_id, 1)]
    assert _job_row(job_id)[:4] == ("pending", 1, 1, True)


@pytest.mark.parametrize("live_job", [False, True], ids=["none_to_join", "joins"])
def test_an_anonymous_request_asking_no_wait_joins_or_is_refused_as_a_build_after_its_request(
    store, tmp_path, live_job
):
    rig = _rig(store, tmp_path)
    queued = rig.post(headers={**_SIGNED_IN, "Prefer": "wait=0"}) if live_job else None

    anonymous = rig.post(headers={"Prefer": "wait=0"})

    if live_job:
        assert queued is not None and queued.status_code == 202, queued.text
        assert anonymous.status_code == 202, anonymous.text
        assert anonymous.json()["id"] == queued.json()["id"]
        return
    assert anonymous.status_code == 401, anonymous.text
    problem = anonymous.json()
    assert (problem["code"], problem["action"]) == ("unauthenticated", "fix")
    # The refusal of a build that runs after its request, not the past-budget one.
    assert not problem.get("next")
    assert _sql("SELECT count(*) FROM datasets.operation") == [(0,)]
    assert rig.tasks.enqueued == []


def test_an_anonymous_request_with_no_open_wait_room_queues_a_job_or_is_served(store, tmp_path):
    rig = _rig(store, tmp_path)
    with contextlib.ExitStack() as held:
        for n in range(rig.runtime.waits.instance_limit):
            assert held.enter_context(rig.runtime.waits.holding(f"other:{n}"))
        queued, joined = rig.post(), rig.post()
        other = replace(rig, dataset=register_definition(rig.deps, window={"kind": "latest"}))
        held.pop_all().close()
        built = other.post()
        for n in range(rig.runtime.waits.instance_limit):
            assert held.enter_context(rig.runtime.waits.holding(f"other:{n}"))
        served = other.post()

    assert (queued.status_code, queued.json()["status"]) == (202, "queued"), queued.text
    assert "Preference-Applied" not in queued.headers
    assert (joined.status_code, joined.json()["id"]) == (202, queued.json()["id"])
    # The guest's join of a build within the budget raises it.
    assert rig.tasks.queues == ["background", "default"]
    assert (built.status_code, served.status_code) == (201, 200)
    assert rig.runtime.slots.busy == 0
