"""`dfo_apis.v2.builds`: the refusals of a build before it runs (`admit`), the `build` limits a
request's job takes (`_job_for`), and where the build of a request with no free slot runs
(`request_version`)."""

from __future__ import annotations

import asyncio
import re
import threading
import time
from contextlib import nullcontext
from datetime import date
from types import SimpleNamespace
from typing import Any, cast

import pytest

from dfo_apis.contract import document, largest_build, minute_rates
from dfo_apis.datasets.admission import classes
from dfo_apis.datasets.admission.classes import (
    AdmissionSettings,
    ClassAdmission,
    WorkClass,
    build_class_executors,
    using_classes,
)
from dfo_apis.datasets.execution.v2_jobs import (
    ANONYMOUS_REQUESTS,
    ANONYMOUS_ROWS,
    CEILING_REQUESTS,
    CEILING_ROWS,
    TreeEstimate,
    _dispatch_left,
)
from dfo_apis.datasets.serving.operations.jobs import (
    CALLER_QUEUED_MAX,
    CALLER_QUEUED_TOTAL_MAX,
    CallerQueueFull,
)
from dfo_apis.v2 import builds, jobs
from dfo_apis.v2.builds import admit
from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.limits.admission import Admission
from dfo_apis.v2.limits.ledger import BUILD_CLASS, CountExhausted, Window
from dfo_apis.v2.limits.minute import MinuteBuckets, RateLimited
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import InlineSlots, OpenWaits
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate


def test_an_anonymous_background_build_is_refused_with_the_builds_scope_challenge():
    with pytest.raises(ProblemError, match="unauthenticated") as refused:
        admit(
            Estimate(rows=1, requests=1),
            caller=V2Caller(Tier.ANONYMOUS, "ip:" + "c" * 32),
            priority="background",
        )
    assert refused.value.headers == {
        "WWW-Authenticate": 'Bearer realm="dfo", error="insufficient_scope", scope="builds"'
    }


_GUEST = V2Caller(Tier.ANONYMOUS, "ip:" + "c" * 32)


@pytest.mark.parametrize("tier", [Tier.SIGNED_IN, Tier.FIRST_PARTY])
def test_the_largest_build_of_every_other_tier_is_the_ceiling_a_build_is_held_to(tier):
    """`ceiling_problem` takes no tier, so the contract states one ceiling for both."""
    assert largest_build(tier.value) == (CEILING_ROWS, CEILING_REQUESTS)


def test_an_anonymous_build_at_both_limits_is_admitted():
    at_both = Estimate(rows=ANONYMOUS_ROWS, requests=ANONYMOUS_REQUESTS)
    assert admit(at_both, caller=_GUEST, priority="foreground") is None


@pytest.mark.parametrize(
    ("rows", "requests", "params"),
    [
        pytest.param(300_001, 150, {"rows_estimated": 300_001, "cap": 300_000}, id="rows"),
        pytest.param(300_000, 151, {"requests_estimated": 151, "requests_cap": 150}, id="requests"),
        pytest.param(
            300_001,
            151,
            {
                "rows_estimated": 300_001,
                "cap": 300_000,
                "requests_estimated": 151,
                "requests_cap": 150,
            },
            id="both",
        ),
    ],
)
def test_an_anonymous_build_over_a_cap_is_refused_naming_it_with_the_builds_scope_challenge(
    rows, requests, params
):
    with pytest.raises(ProblemError, match="unauthenticated") as refused:
        admit(Estimate(rows=rows, requests=requests), caller=_GUEST, priority="foreground")
    assert refused.value.params == params
    signed_in = V2Caller(Tier.SIGNED_IN, "user:" + "c" * 32)
    assert (
        admit(Estimate(rows=rows, requests=requests), caller=signed_in, priority="foreground")
        is None
    )
    assert refused.value.headers == {
        "WWW-Authenticate": 'Bearer realm="dfo", error="insufficient_scope", scope="builds"'
    }


def test_the_contract_states_both_limits_on_a_callers_queued_jobs():
    limits = document()["paths"]["/v2/datasets/{id}/versions"]["post"]["x-job-limits"]
    [stated] = re.findall(r"A caller may have [^.]*", limits)
    assert re.findall(r"\d+", stated) == [str(CALLER_QUEUED_MAX), str(CALLER_QUEUED_TOTAL_MAX)]


_ACCOUNT = V2Caller(Tier.SIGNED_IN, "user:" + "c" * 32)


class _DailyBuilds:
    """A ledger holding one caller's daily count of builds."""

    def __init__(self, *, full: bool = False) -> None:
        self.count = 0
        self.full = full

    def take(self, caller, amount, *, metered_class):
        assert metered_class == BUILD_CLASS
        if self.full:
            raise CountExhausted(
                metered_class=metered_class, window=Window(limit=1, used=1, reset_seconds=60)
            )
        self.count += amount
        return date(2000, 1, 1)

    def give_back(self, caller, amount, *, day, metered_class):
        self.count -= amount


@pytest.mark.parametrize(
    ("live", "written", "daily_full", "tokens", "code", "started"),
    [
        pytest.param(None, True, False, 1, None, 1, id="inserted"),
        pytest.param(None, False, False, 1, None, 0, id="joined-at-the-insert"),
        pytest.param(
            None, CallerQueueFull(queued=4, limit=4), False, 1, "rate_limited", 0, id="queue-full"
        ),
        pytest.param(None, True, True, 1, "allowance_exhausted", 0, id="daily-limit"),
        pytest.param(None, True, False, 0, "rate_limited", 0, id="minute-limit"),
        pytest.param("live", True, False, 0, None, 0, id="joined-at-the-minute-limit"),
    ],
)
def test_only_a_request_that_inserts_a_job_uses_the_build_limits(
    monkeypatch, live, written, daily_full, tokens, code, started
):
    monkeypatch.setattr(builds, "_input_needs", lambda *_: ())
    monkeypatch.setattr(builds, "_dispatched", lambda _runtime, job, *, written: job)
    buckets, daily = MinuteBuckets(clock=lambda: 0), _DailyBuilds(full=daily_full)
    for _ in range(minute_rates()["signed-in"][BUILD_CLASS] - tokens):
        buckets.take(_ACCOUNT, BUILD_CLASS)

    def create_or_join(**_):
        if isinstance(written, Exception):
            raise written
        return SimpleNamespace(state="pending"), written

    runtime = SimpleNamespace(
        settings=SimpleNamespace(sync_budget_rows=1, sync_budget_requests=1, single_holder_bytes=1),
        definition_deps=lambda: SimpleNamespace(
            spec_reader=SimpleNamespace(read_definition=lambda _id: None)
        ),
        job_store=SimpleNamespace(
            join_live=lambda **_: live and (live, False), create_or_join=create_or_join
        ),
        build_rule="r",
        admission=Admission(
            caller_of=lambda _: _ACCOUNT,
            address_of=lambda _: _ACCOUNT,
            buckets=buckets,
            ledger=lambda: daily,
        ),
    )

    def request():
        return builds._job_for(
            runtime,
            dataset_id="ds_" + "0" * 32,
            mode="latest",
            cost=TreeEstimate(Estimate(rows=1, requests=1)),
            caller=_ACCOUNT,
            priority="background",
            wait_deadline=None,
            wait_declined=False,
            queue=False,
        )

    if code is None:
        request()
    else:
        with pytest.raises(ProblemError) as refused:
            request()
        assert refused.value.code == code
    assert daily.count == started
    for _ in range(tokens - started):
        buckets.take(_ACCOUNT, BUILD_CLASS)
    with pytest.raises(RateLimited):
        buckets.check(_ACCOUNT, BUILD_CLASS)


@pytest.mark.parametrize("mode", ["classes", "modules"])
@pytest.mark.parametrize(
    ("caller", "case", "made"),
    [
        pytest.param(_GUEST, "slot_frees", [(True, "foreground")], id="guest-slot-frees"),
        pytest.param(_GUEST, "busy", [(False, "background")], id="guest-busy"),
        pytest.param(_ACCOUNT, "busy", [(False, "foreground")], id="signed-in-busy"),
        pytest.param(
            _GUEST, "seat_waits_full", [(False, "background")], id="guest-seat-waits-full"
        ),
        pytest.param(_GUEST, "no_open_wait", [(False, "background")], id="guest-no-open-wait"),
        pytest.param(_GUEST, "wait_declined", "unauthenticated", id="guest-wait-0"),
        pytest.param(_GUEST, "uncounted", "unauthenticated", id="guest-uncounted"),
        pytest.param(_GUEST, "reader_gone", "capacity_exhausted", id="guest-reader-gone"),
    ],
)
def test_a_build_that_finds_no_slot_makes_one_job(monkeypatch, mode, caller, case, made):
    """`made` is whether each job made runs inline and its priority, or the refusal of none."""
    monkeypatch.setattr(classes, "instance_vcpus", lambda: 1)
    monkeypatch.setattr(builds, "SEAT_WAIT_SECONDS", 30.0 if case == "slot_frees" else 0.1)
    monkeypatch.setattr(builds, "_stored_state", lambda *_, **__: None)
    monkeypatch.setattr(builds, "_input_needs", lambda *_: ())
    monkeypatch.setattr(builds, "_dispatched", lambda _runtime, job, *, written: job)
    monkeypatch.setattr(builds, "_inline_build", lambda *_: None)
    cost = TreeEstimate(Estimate(rows=1, requests=1), uncounted=case == "uncounted")

    def admitted(runtime, *, recorded, **kwargs):
        return builds._job_for(runtime, **{**kwargs, "cost": cost})

    monkeypatch.setattr(builds, "_admitted_job", admitted)
    jobs: list[tuple[bool, str]] = []

    def create_or_join(*, inline, priority, **_):
        jobs.append((inline, priority))
        return SimpleNamespace(id="job", state="running" if inline else "pending"), True

    runtime = SimpleNamespace(
        settings=SimpleNamespace(sync_budget_rows=1, sync_budget_requests=1, single_holder_bytes=1),
        definition_deps=lambda: SimpleNamespace(
            spec_reader=SimpleNamespace(read_definition=lambda _id: None), materialise_ledger=None
        ),
        job_store=SimpleNamespace(join_live=lambda **_: None, create_or_join=create_or_join),
        build_rule="r",
        admission=SimpleNamespace(take_build=lambda _: None, give_back_build=lambda *_: None),
        slots=InlineSlots(1),
        seat_waits=OpenWaits(instance_limit=0 if case == "seat_waits_full" else 4),
    )
    admission = (
        ClassAdmission(build_class_executors(AdmissionSettings(admission="classes")))
        if mode == "classes"
        else None
    )

    async def ask():
        async def disconnected() -> bool:
            return case == "reader_gone"

        if admission is None:
            assert runtime.slots.try_acquire(Tier.SIGNED_IN)
            free = runtime.slots.release
        else:
            seat = admission.take(WorkClass.build, Tier.SIGNED_IN)
            assert seat is not None
            free = seat.release
        if case == "slot_frees":
            asyncio.get_running_loop().call_later(0.1, free)
        waits = case not in ("no_open_wait", "wait_declined")
        try:
            return await builds.request_version(
                runtime,
                dataset_id="ds_" + "0" * 32,
                caller=caller,
                priority="foreground",
                rebuild=None,
                hold_wait=lambda: time.monotonic() + 30 if waits else None,
                wait_declined=case == "wait_declined",
                disconnected=disconnected,
            )
        finally:
            if case != "slot_frees":
                free()
            if admission is not None:
                await admission.close()

    with nullcontext() if admission is None else using_classes(admission):
        if isinstance(made, str):
            with pytest.raises(ProblemError) as refused:
                asyncio.run(ask())
            assert (refused.value.code, jobs) == (made, [])
        else:
            building = asyncio.run(ask())
            assert (building.inline is not None, jobs) == (made[0][0], made)


@pytest.mark.parametrize("mode", ["classes", "modules"])
@pytest.mark.parametrize("ends", ["before_the_wait", "during_the_wait"])
def test_the_end_of_an_inline_build_wakes_the_request_that_waits_for_it(monkeypatch, mode, ends):
    """The next poll is a minute away, so only the build's end can answer in time. The finished
    job is not read again as the run ends."""
    monkeypatch.setattr(classes, "instance_vcpus", lambda: 1)
    monkeypatch.setattr(jobs, "POLL_SECONDS", 60.0)
    release, built = threading.Event(), threading.Event()
    reads: list[bool] = []

    def build(*_):
        assert release.wait(10)
        built.set()

    def readable(*_):
        reads.append(built.is_set())
        return SimpleNamespace(
            id="job", status="succeeded" if built.is_set() else "running", dispatched_at=None
        )

    monkeypatch.setattr(builds, "_inline_build", build)
    monkeypatch.setattr(jobs, "_readable", readable)
    monkeypatch.setattr(jobs, "recovery_due", lambda _: False)
    running = SimpleNamespace(id="job", state="running", status="running")
    runtime = cast(
        Any,
        SimpleNamespace(
            settings=SimpleNamespace(sync_budget_rows=1, sync_budget_requests=1),
            definition_deps=lambda: SimpleNamespace(
                spec_reader=SimpleNamespace(read_definition=lambda _id: None),
                materialise_ledger=None,
            ),
            job_store=SimpleNamespace(
                join_live=lambda **_: None, create_or_join=lambda **_: (running, True)
            ),
            build_rule="r",
            admission=SimpleNamespace(take_build=lambda _: None),
            slots=InlineSlots(1),
        ),
    )
    admission = (
        ClassAdmission(build_class_executors(AdmissionSettings(admission="classes")))
        if mode == "classes"
        else None
    )

    async def ask():
        deadline = time.monotonic() + 8
        job, run = builds._job_for(
            runtime,
            dataset_id="ds_" + "0" * 32,
            mode="latest",
            cost=TreeEstimate(Estimate(rows=1, requests=1)),
            caller=_ACCOUNT,
            priority="foreground",
            wait_deadline=deadline,
            wait_declined=False,
            queue=False,
        )
        assert run is not None
        try:
            if ends == "before_the_wait":
                release.set()
                assert run.wait_ended(5)
            else:
                asyncio.get_running_loop().call_later(0.05, release.set)
            job = await jobs.wait_for_job(runtime, job, deadline=deadline, ended=run.ended_event())
            return builds.end_inline(runtime, run, job)
        finally:
            release.set()
            if admission is not None:
                await admission.close()

    with nullcontext() if admission is None else using_classes(admission):
        assert asyncio.run(ask()).status == "succeeded"
    assert reads == [True]


def test_the_jobs_a_publication_left_are_dispatched_three_at_a_time_before_the_build_ends():
    """Three creates wait for each other to start, the fourth starts once one of them ends, and
    one that fails stops none of them."""
    started = threading.Barrier(3, timeout=5)
    fourth = threading.Event()
    beside_the_fourth: list[bool] = []
    created: list[str] = []

    def dispatch(job) -> None:
        if job.id == "components":
            fourth.set()
        else:
            started.wait()
            beside_the_fourth.append(fourth.wait(0.05))
            started.wait()
        if job.id == "xlsx":
            raise RuntimeError("the queue did not answer")
        created.append(job.id)

    left = [SimpleNamespace(id=kind, kind=kind) for kind in ("xlsx", "bundle", "pass")]
    published = SimpleNamespace(
        file_jobs=left[:2],
        pass_job=left[2],
        component_pass_job=SimpleNamespace(id="components", kind="components"),
        job=SimpleNamespace(id="job"),
    )

    _dispatch_left(cast(Any, published), services=cast(Any, SimpleNamespace(dispatch=dispatch)))

    assert beside_the_fourth == [False] * 3
    assert sorted(created) == ["bundle", "components", "pass"]


@pytest.mark.parametrize("threads", [0, 1])
def test_the_jobs_a_publication_left_are_dispatched_when_a_thread_cannot_start(
    monkeypatch: pytest.MonkeyPatch, threads: int
):
    start = threading.Thread.start
    started: list[str] = []
    created: list[str] = []

    def few_threads(thread: threading.Thread) -> None:
        if len(started) == threads:
            raise RuntimeError("can't start new thread")
        started.append(thread.name)
        start(thread)

    published = SimpleNamespace(
        file_jobs=[SimpleNamespace(id=kind, kind=kind) for kind in ("xlsx", "bundle")],
        pass_job=SimpleNamespace(id="pass", kind="pass"),
        component_pass_job=None,
        job=SimpleNamespace(id="job"),
    )
    services = SimpleNamespace(dispatch=lambda job: created.append(job.id))
    monkeypatch.setattr(threading.Thread, "start", few_threads)

    _dispatch_left(cast(Any, published), services=cast(Any, services))

    assert sorted(created) == ["bundle", "pass", "xlsx"]
