"""The jobs route group: route 12, mounted by `DFO_V2_MOUNT_JOBS`.

`GET /v2/jobs/{id}` reads the job row (`LiveJobStore.get`) and answers it as the contract's
`Job`: its status (`pending` is `queued`, `done` is `succeeded`), progress, a succeeded job's
`result` naming the exact version it published, and a failed job's `problem`. The problem is
the stored body under its v2 code (`dfo_apis.v2.codes.stored_problem`), with its detail,
pointer, cause, wait and `next`, so its status and action are the registry's whatever the row
stored, and it is the problem route 8 answers for the same refusal.

Every row the route reads goes through the job's recovery
(`operations.dispatch.claim_and_dispatch_job`): a running job whose lease lapsed is settled
and dispatched to the worker, and a queued job whose dispatch was lost is dispatched again. That
makes the read the one `GET` that writes.

`Prefer: wait=N` (at most 60) reads the row every 250 ms until the job ends or the wait runs
out. The wait runs to one monotonic deadline taken as the request arrives. The first read of
the row counts against it, and its recovery runs to it: a recovery still running at the
deadline is left to finish in its thread (`within`), and the route answers the row as first
read with no `Preference-Applied`, since it never waited on the job. No later read starts past
the deadline, and a read still recovering at it is left to finish in its thread while the
route answers the job as last read. The wait counts against the open waits of the caller and
the instance (`runtime.OpenWaits`), as route 8's does, and finding no room it answers at once
with no `Preference-Applied`. Without `Prefer` the route answers at once, after the first
read's recovery. A job row created more than `JOB_READABLE_FOR` ago
answers `404 not_found`, as one removed by the daily delete (`delete_terminal_operations`, run
with `operation_retention_days`, 30) does.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Callable, Mapping
from datetime import timedelta
from functools import partial
from typing import Any

from fastapi import APIRouter, Request, Response

from dfo_apis.datasets.serving.operations.dispatch import claim_and_dispatch_job
from dfo_apis.datasets.serving.operations.jobs import Job, ready_in
from dfo_apis.stores.database import v2_versions
from dfo_apis.v2.caching import CacheClass
from dfo_apis.v2.callers import v2_caller
from dfo_apis.v2.codes import error_body, stored_problem
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import DatasetsRuntime, RuntimeCell
from dfo_apis.v2.versions import rebuild_changes, version_href, wire_time

JOB_READABLE_FOR = timedelta(days=30)
POLL_SECONDS = 0.25
MAX_WAIT_SECONDS = 60
REBUILD_PREFIX = "rebuild:"

_JOB_ID = re.compile(r"job_[0-9A-HJKMNP-TV-Z]{26}")
_WAIT = re.compile(r"(?:^|[,;\s])wait\s*=\s*(\d+)", re.IGNORECASE)
# The most digits a wait is read with, so `int` never meets a number past its digit limit.
_WAIT_DIGITS_MAX = 4


def prefer_wait(request: Request, *, default: int) -> int:
    """The seconds `Prefer: wait=N` asks for, at most `MAX_WAIT_SECONDS`, or `default` when the
    request states none.

    Raises:
        ProblemError: `400 request_invalid` for a wait of more than four digits.
    """
    header = request.headers.get("prefer")
    found = _WAIT.search(header) if header else None
    if found is None:
        return default
    digits = found.group(1)
    if len(digits) > _WAIT_DIGITS_MAX:
        raise ProblemError("request_invalid", detail="Prefer: wait= takes at most 4 digits.")
    return min(int(digits), MAX_WAIT_SECONDS)


def job_href(job_id: str) -> str:
    return f"/v2/jobs/{job_id}"


def job_retry_after(job: Job) -> int:
    """The `Retry-After` of a `202` with `job` (`jobs.ready_in`)."""
    return ready_in(job)


def job_problem(stored: Mapping[str, object] | None) -> dict[str, Any]:
    """A failed job's problem: the stored body under its v2 code, with its detail, pointer,
    cause, wait and `next`, and the registry's status and action (`codes.stored_problem`)."""
    return error_body(stored_problem(stored))


def job_result(runtime: DatasetsRuntime, job: Job) -> dict[str, Any]:
    """A succeeded job's `result`: the version it published, and for a rebuild that returned
    another `cv_`, what changed."""
    assert job.result_version is not None
    result: dict[str, Any] = {
        "version": job.result_version,
        "href": version_href(job.dataset, job.result_version),
    }
    if job.mode.startswith(REBUILD_PREFIX):
        with runtime.store.transaction() as tx:
            built = v2_versions.get_version(tx, job.result_version)
            requested = v2_versions.get_version(tx, job.mode.removeprefix(REBUILD_PREFIX))
            if built is not None:
                result.update(rebuild_changes(tx, requested, built=built))
    return result


def job_body(runtime: DatasetsRuntime, job: Job) -> dict[str, Any]:
    """The contract's `Job` for `job`."""
    body: dict[str, Any] = {
        "id": job.id,
        "kind": job.kind,
        "dataset": job.dataset,
        "status": job.status,
        "progress": {"rows_written": job.rows_written, "rows_estimated": job.estimate.rows},
        "created_at": wire_time(job.created_at),
    }
    if job.status == "succeeded" and job.result_version is not None:
        body["result"] = job_result(runtime, job)
    elif job.status == "failed":
        body["problem"] = job_problem(job.problem)
    return body


def json_response(
    body: object, *, status_code: int = 200, headers: Mapping[str, str] | None = None
) -> Response:
    """`body` as a `no-store` JSON response."""
    return Response(
        json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode(),
        status_code=status_code,
        media_type="application/json",
        headers={"Cache-Control": CacheClass.NO_STORE.cache_control, **(headers or {})},
    )


def _recovered(runtime: DatasetsRuntime, job: Job) -> Job:
    return claim_and_dispatch_job(job, job_store=runtime.job_store, task_client=runtime.task_client)


def _readable(runtime: DatasetsRuntime, job_id: str) -> Job | None:
    """The job row as stored, or `None` for an id that names no readable job. A file job
    (`jobs.insert_file_jobs`) is the worker's work and no caller's, so it is not readable here:
    its file's state is on the version (route 8)."""
    job = runtime.job_store.get(job_id)
    if job is None or job.kind != "build" or job.created_at < job.read_at - JOB_READABLE_FOR:
        return None
    return job


async def read_job(runtime: DatasetsRuntime, job_id: str) -> Job | None:
    """The job row after its recovery, or `None` for an id that names no readable job
    (`_readable`)."""
    job = await asyncio.to_thread(_readable, runtime, job_id)
    if job is None:
        return None
    return await asyncio.to_thread(_recovered, runtime, job)


async def within[T](deadline: float, work: Callable[[], T]) -> T | None:
    """The result of `work`, run in a thread, or `None` when the `time.monotonic` `deadline`
    passes first. The thread runs on to its end either way, so a dispatch or recovery it
    started completes, and an exception it raises after the deadline is retrieved and
    dropped."""
    task = asyncio.ensure_future(asyncio.to_thread(work))
    task.add_done_callback(lambda done: done.cancelled() or done.exception())
    try:
        return await asyncio.wait_for(
            asyncio.shield(task), timeout=max(0.0, deadline - time.monotonic())
        )
    except TimeoutError:
        return None


def wait_deadline(seconds: float) -> float:
    """The `time.monotonic` deadline of a wait of `seconds` that starts now."""
    return time.monotonic() + seconds


async def wait_for_job(runtime: DatasetsRuntime, job: Job, *, deadline: float) -> Job:
    """`job` as it stands once it ends or the `time.monotonic` `deadline` passes, read every
    `POLL_SECONDS`. No read starts at or past the deadline, and a read with its recovery
    still running at it leaves `job` as last read. The read finishes in its thread."""
    while job.status in ("queued", "running"):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        await asyncio.sleep(min(POLL_SECONDS, remaining))
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            current = await asyncio.wait_for(read_job(runtime, job.id), timeout=remaining)
        except TimeoutError:
            break
        if current is not None:
            job = current
    return job


def jobs_router(cell: RuntimeCell | None = None) -> APIRouter:
    """Route 12, reading the runtime in `cell`. Without a cell the group declares no route."""
    router = APIRouter()
    if cell is None:
        return router

    @router.get("/v2/jobs/{job_id}")
    async def get_job(job_id: str, request: Request) -> Response:
        runtime = cell.get()
        if not _JOB_ID.fullmatch(job_id):
            raise ProblemError("not_found", detail=f"No job {job_id}.")
        wait = prefer_wait(request, default=0)
        deadline = wait_deadline(wait)
        job = await asyncio.to_thread(_readable, runtime, job_id)
        if job is None:
            raise ProblemError("not_found", detail=f"No job {job_id}.")
        headers: dict[str, str] = {}
        if not wait:
            job = await asyncio.to_thread(_recovered, runtime, job)
        elif (recovered := await within(deadline, partial(_recovered, runtime, job))) is not None:
            job = recovered
            caller = v2_caller(
                request, principals=runtime.principals, caller=runtime.settings.caller
            )
            with runtime.waits.holding(caller.key) as admitted:
                if admitted:
                    job = await wait_for_job(runtime, job, deadline=deadline)
                    headers["Preference-Applied"] = f"wait={wait}"
        body = await asyncio.to_thread(job_body, runtime, job)
        return json_response(body, headers=headers)

    return router


__all__ = [
    "JOB_READABLE_FOR",
    "MAX_WAIT_SECONDS",
    "POLL_SECONDS",
    "job_body",
    "job_href",
    "job_problem",
    "job_retry_after",
    "jobs_router",
    "json_response",
    "prefer_wait",
    "read_job",
    "wait_deadline",
    "wait_for_job",
    "within",
]
