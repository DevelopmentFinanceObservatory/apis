"""`jobs.wait_for_job`: one monotonic deadline bounds the polls and their recovering reads."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

from dfo_apis.v2 import jobs


def _job(status: str) -> SimpleNamespace:
    return SimpleNamespace(id="job_" + "0" * 26, status=status)


def _reads(monkeypatch: pytest.MonkeyPatch, *, seconds: float, status: str) -> list[float]:
    """Make every read take `seconds` and answer a job of `status`; return the reads' starts."""
    started: list[float] = []

    async def read_job(_runtime, _job_id):
        started.append(time.monotonic())
        await asyncio.sleep(seconds)
        return _job(status)

    monkeypatch.setattr(jobs, "read_job", read_job)
    return started


def test_a_read_still_recovering_at_the_deadline_leaves_the_job_as_last_read(
    monkeypatch: pytest.MonkeyPatch,
):
    started = _reads(monkeypatch, seconds=0.5, status="succeeded")

    async def wait():
        deadline = jobs.wait_deadline(0.3)
        job = await jobs.wait_for_job(None, _job("queued"), deadline=deadline)  # ty: ignore[invalid-argument-type]
        return job, time.monotonic() - deadline

    job, overrun = asyncio.run(wait())

    assert job.status == "queued"
    assert len(started) == 1
    # The answer leaves at the deadline, not when the read ends.
    assert overrun < 0.15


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
