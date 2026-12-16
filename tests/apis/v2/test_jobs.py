"""`jobs.wait_for_job`: one monotonic deadline bounds the polls, which read the job's row and
recover nothing."""

from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

from dfo_apis.v2 import jobs
from tests.apis.v2.test_versions_live import inline_builds_left


def _job(status: str) -> SimpleNamespace:
    return SimpleNamespace(id="job_" + "0" * 26, status=status)


def _reads(
    monkeypatch: pytest.MonkeyPatch, *, status: str, seconds: float = 0
) -> tuple[list[float], list[str]]:
    """Make every row read take `seconds` and answer a job of `status`, and record any
    recovery; return the reads' starts and the ids of the jobs a recovery was asked for."""
    started: list[float] = []
    recovered: list[str] = []

    def readable(_runtime, _job_id):
        started.append(time.monotonic())
        time.sleep(seconds)
        return _job(status)

    def claim_and_dispatch_job(job, **_kwargs):
        recovered.append(job.id)
        return job

    monkeypatch.setattr(jobs, "_readable", readable)
    monkeypatch.setattr(jobs, "claim_and_dispatch_job", claim_and_dispatch_job)
    return started, recovered


def test_a_poll_with_little_time_left_reads_the_row_and_claims_no_retry(
    monkeypatch: pytest.MonkeyPatch,
):
    started, recovered = _reads(monkeypatch, status="running")

    # The first poll starts with about 0.35 s left.
    async def wait():
        deadline = jobs.wait_deadline(0.6)
        job = await jobs.wait_for_job(None, _job("queued"), deadline=deadline)  # ty: ignore[invalid-argument-type]
        return job, deadline

    job, deadline = asyncio.run(wait())

    assert job.status == "running"
    assert started
    assert all(start < deadline for start in started)
    assert recovered == []


def test_a_spent_deadline_starts_no_read(monkeypatch: pytest.MonkeyPatch):
    started, _ = _reads(monkeypatch, status="succeeded")

    job = asyncio.run(
        jobs.wait_for_job(None, _job("queued"), deadline=jobs.wait_deadline(0))  # ty: ignore[invalid-argument-type]
    )

    assert (job.status, started) == ("queued", [])


def test_no_read_starts_past_the_deadline(monkeypatch: pytest.MonkeyPatch):
    started, _ = _reads(monkeypatch, status="running")

    async def wait():
        deadline = jobs.wait_deadline(0.6)
        await jobs.wait_for_job(None, _job("queued"), deadline=deadline)  # ty: ignore[invalid-argument-type]
        return deadline

    deadline = asyncio.run(wait())

    assert len(started) == 2
    assert all(start < deadline for start in started)


def test_a_read_still_running_at_the_deadline_leaves_the_job_as_last_read(
    monkeypatch: pytest.MonkeyPatch,
):
    started, _ = _reads(monkeypatch, status="succeeded", seconds=0.5)

    async def wait():
        deadline = jobs.wait_deadline(0.3)
        job = await jobs.wait_for_job(None, _job("queued"), deadline=deadline)  # ty: ignore[invalid-argument-type]
        return job, time.monotonic() - deadline

    job, overrun = asyncio.run(wait())

    assert job.status == "queued"
    assert len(started) == 1
    # The wait answers at the deadline, not when the read ends.
    assert overrun < 0.15


def test_the_inline_build_check_names_a_build_still_running():
    """The live rigs' teardown check (`inline_builds_left`) names a `build-` thread that has not
    ended, and nothing once it has."""
    release = threading.Event()
    thread = threading.Thread(target=release.wait, name="build-leak", daemon=True)
    thread.start()
    try:
        running = inline_builds_left(timeout=0.1)
    finally:
        release.set()
    thread.join()

    assert running == ["build-leak"]
    assert inline_builds_left(timeout=0.1) == []
