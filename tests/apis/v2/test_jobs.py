"""`jobs.wait_for_job` and `jobs.recover`: one monotonic deadline bounds the polls and their
recovering reads."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

from dfo_apis.v2 import jobs


def _job(status: str) -> SimpleNamespace:
    return SimpleNamespace(id="job_" + "0" * 26, status=status)


def _reads(
    monkeypatch: pytest.MonkeyPatch, *, seconds: float, status: str, deadlines: list | None = None
) -> list[float]:
    """Make every read take `seconds` and answer a job of `status`; return the reads' starts,
    and record each read's deadline in `deadlines`."""
    started: list[float] = []

    async def read_job(_runtime, _job_id, *, deadline=None):
        started.append(time.monotonic())
        if deadlines is not None:
            deadlines.append(deadline)
        await asyncio.sleep(seconds)
        return _job(status)

    monkeypatch.setattr(jobs, "read_job", read_job)
    return started


def test_each_poll_recovers_to_the_waits_deadline(monkeypatch: pytest.MonkeyPatch):
    deadlines: list = []
    _reads(monkeypatch, seconds=0, status="succeeded", deadlines=deadlines)

    async def wait():
        deadline = jobs.wait_deadline(0.3)
        job = await jobs.wait_for_job(None, _job("queued"), deadline=deadline)  # ty: ignore[invalid-argument-type]
        return job, deadline

    job, deadline = asyncio.run(wait())

    assert job.status == "succeeded"
    assert deadlines == [deadline]


@pytest.mark.parametrize(
    ("left", "timeouts"),
    [
        pytest.param(None, [jobs.ENQUEUE_TIMEOUT_SECONDS], id="no-wait"),
        pytest.param(5.0, ["under-5"], id="time-left"),
        pytest.param(jobs.RECOVERY_FLOOR_SECONDS / 2, [], id="under-the-floor"),
    ],
)
def test_a_recovery_times_out_its_calls_at_the_deadline_or_is_skipped(
    monkeypatch: pytest.MonkeyPatch, left, timeouts
):
    given: list[float] = []

    def recovered(_runtime, job, *, timeout):
        given.append(timeout)
        return job

    monkeypatch.setattr(jobs, "_recovered", recovered)
    deadline = None if left is None else jobs.wait_deadline(left)

    asyncio.run(jobs.recover(None, _job("queued"), deadline=deadline))  # ty: ignore[invalid-argument-type]

    assert [
        "under-5" if left == 5.0 and 4.5 < timeout <= 5.0 else timeout for timeout in given
    ] == timeouts


def test_a_spent_deadline_starts_no_read(monkeypatch: pytest.MonkeyPatch):
    started = _reads(monkeypatch, seconds=0, status="succeeded")

    job = asyncio.run(
        jobs.wait_for_job(None, _job("queued"), deadline=jobs.wait_deadline(0))  # ty: ignore[invalid-argument-type]
    )

    assert (job.status, started) == ("queued", [])


def test_no_read_starts_past_the_deadline(monkeypatch: pytest.MonkeyPatch):
    started = _reads(monkeypatch, seconds=0, status="running")

    async def wait():
        deadline = jobs.wait_deadline(0.6)
        await jobs.wait_for_job(None, _job("queued"), deadline=deadline)  # ty: ignore[invalid-argument-type]
        return deadline

    deadline = asyncio.run(wait())

    assert len(started) == 2
    assert all(start < deadline for start in started)
