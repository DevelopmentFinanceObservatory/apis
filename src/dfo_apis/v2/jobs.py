"""The jobs route group: route 12, mounted with the Datasets surface.

The first read of a job goes through its recovery, which makes this the one `GET` that writes.
`Prefer: wait=N` polls until one monotonic deadline taken as the request arrives, and no poll or
recovery made during the wait takes the answer past it. The first read's recovery can.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Mapping
from datetime import timedelta
from typing import Any

from fastapi import APIRouter, Request, Response

from dfo_apis.datasets.admission.oidc import OidcUnavailable
from dfo_apis.datasets.serving.operations.dispatch import claim_and_dispatch_job, recovery_due
from dfo_apis.datasets.serving.operations.jobs import (
    Job,
    problem_for,
    ready_in,
    started_for_guest,
)
from dfo_apis.datasets.serving.operations.task_client import ENQUEUE_TIMEOUT_SECONDS
from dfo_apis.stores.database import v2_versions
from dfo_apis.v2.access import single_authorization
from dfo_apis.v2.caching import CacheClass
from dfo_apis.v2.callers import V2Caller, v2_caller
from dfo_apis.v2.codes import error_body, stored_problem
from dfo_apis.v2.deliveries import version_requested
from dfo_apis.v2.known import set_aside_datasets
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import DatasetsRuntime, RuntimeCell
from dfo_apis.v2.versions import (
    dataset_ref,
    later_files,
    rebuild_changes,
    version_dataset_ref,
    version_files,
    version_href,
    wire_time,
)
from dfo_apis.v2.work import blocking, wait_slot

JOB_READABLE_FOR = timedelta(days=30)
POLL_SECONDS = 0.25
MAX_WAIT_SECONDS = 60
REBUILD_PREFIX = "rebuild:"
# What a poll's recovery leaves beside its Cloud Tasks budget for its store statements, and the wait
# keeps for its last reads.
RECOVERY_MARGIN_SECONDS = 2.0

_JOB_ID = re.compile(r"job_[0-9A-HJKMNP-TV-Z]{26}")
_WAIT = re.compile(r"(?:^|[,;\s])wait\s*=\s*0*(\d+)", re.IGNORECASE)


def prefer_wait(request: Request, *, default: int) -> int:
    header = request.headers.get("prefer")
    found = _WAIT.search(header) if header else None
    if found is None:
        return default
    digits = found.group(1)
    # `int` refuses a number past its digit limit, so a longer one is capped unread.
    return min(int(digits), MAX_WAIT_SECONDS) if len(digits) <= 4 else MAX_WAIT_SECONDS


def job_href(job_id: str) -> str:
    return f"/v2/jobs/{job_id}"


def job_retry_after(job: Job) -> int:
    return ready_in(job)


def job_problem(stored: Mapping[str, object] | None, *, job_id: str) -> dict[str, Any]:
    return error_body(stored_problem(stored, job_id=job_id))


def job_result(
    runtime: DatasetsRuntime, job: Job, *, tells: bool = False
) -> tuple[dict[str, Any], v2_versions.AnsweredVersion | None]:
    """A succeeded job's `result` and its version's row, `None` where it is gone.

    A version that is gone or withdrawn has no files and no changes. `tells` means the caller the
    version was built for reads of it here, which logs the delivery line.
    """
    assert job.result_version is not None
    result: dict[str, Any] = {
        "kind": "version",
        "version": job.result_version,
        "href": version_href(job.dataset, job.result_version),
        "files": {},
    }
    with runtime.store.transaction() as tx:
        built = v2_versions.get_answered_version(tx, job.result_version)
        if built is None or v2_versions.get_withdrawal(tx, built.version_id) is not None:
            return result, built
        result["files"] = version_files(built, later=later_files(tx, built))
        if job.mode.startswith(REBUILD_PREFIX):
            requested = v2_versions.get_version(tx, job.mode.removeprefix(REBUILD_PREFIX))
            result.update(rebuild_changes(tx, requested, built=built))
    # A guest's build runs on the background queue whatever its request asked for.
    if tells and (job.priority != "background" or started_for_guest(job.options)):
        version_requested(built)
    return result, built


def job_body(
    runtime: DatasetsRuntime, job: Job, *, caller: str | None, tells: bool = False
) -> dict[str, Any]:
    """`rows_estimated` is null until the build is estimated, which is stored as 0."""
    body: dict[str, Any] = {
        "id": job.id,
        "kind": job.kind,
        "dataset": dataset_ref(job.dataset),
        "status": job.status,
        "done": job.status in ("succeeded", "failed"),
        "progress": {"rows_written": job.rows_written, "rows_estimated": job.estimate.rows or None},
        "created_at": wire_time(job.created_at),
    }
    if job.status == "succeeded" and job.result_version is not None:
        body["result"], built = job_result(runtime, job, tells=tells)
        if built is not None:
            body["dataset"] = version_dataset_ref(built)
    elif job.mode.startswith(REBUILD_PREFIX) and set_aside_datasets(runtime.store, [job.dataset]):
        body["dataset"] = dataset_ref(job.dataset, stored=job.mode.removeprefix(REBUILD_PREFIX))
    if job.status == "failed":
        body["problem"] = job_problem(problem_for(job, caller), job_id=job.id)
    return body


def json_response(
    body: object, *, status_code: int = 200, headers: Mapping[str, str] | None = None
) -> Response:
    return Response(
        json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode(),
        status_code=status_code,
        media_type="application/json",
        headers={"Cache-Control": CacheClass.NO_STORE.cache_control, **(headers or {})},
    )


def _recovered(runtime: DatasetsRuntime, job: Job) -> Job:
    return claim_and_dispatch_job(job, job_store=runtime.job_store, task_client=runtime.task_client)


def _readable(runtime: DatasetsRuntime, job_id: str) -> Job | None:
    """A file job is the worker's and no caller's: its state is on the version."""
    job = runtime.job_store.get(job_id)
    if job is None or job.kind != "build" or job.created_at < job.read_at - JOB_READABLE_FOR:
        return None
    return job


async def read_job(runtime: DatasetsRuntime, job_id: str) -> Job | None:
    job = await blocking(_readable, runtime, job_id)
    if job is None:
        return None
    return await blocking(_recovered, runtime, job)


def wait_deadline(seconds: float) -> float:
    return time.monotonic() + seconds


async def _set_within(event: asyncio.Event, seconds: float) -> bool:
    try:
        return await asyncio.wait_for(event.wait(), timeout=seconds)
    except TimeoutError:
        return False


async def wait_for_job(
    runtime: DatasetsRuntime,
    job: Job,
    *,
    deadline: float,
    ended: asyncio.Event | None = None,
) -> Job:
    """`job` as it stands once it ends or the `time.monotonic` `deadline` passes.

    `ended` is set when the build this process runs for `job` ends, which starts one read at once. A
    row due a recovery is recovered at most once, and only when the enqueue timeout and
    `RECOVERY_MARGIN_SECONDS` fit before the deadline.
    """
    recovered = False
    while job.status in ("queued", "running"):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        pause = min(POLL_SECONDS, remaining)
        woken = False
        if ended is None:
            await asyncio.sleep(pause)
        elif woken := await _set_within(ended, pause):
            ended = None
        # A sleep to the deadline can end a fraction of a millisecond before it.
        if (remaining < POLL_SECONDS and not woken) or deadline - time.monotonic() <= 0:
            break
        try:
            current = await asyncio.wait_for(
                blocking(_readable, runtime, job.id),
                timeout=deadline - time.monotonic(),
            )
        except TimeoutError:
            break
        if current is None:
            continue
        job = current
        if (
            not recovered
            and recovery_due(job)
            and deadline - time.monotonic() >= ENQUEUE_TIMEOUT_SECONDS + RECOVERY_MARGIN_SECONDS
        ):
            recovered = True
            try:
                job = await asyncio.wait_for(
                    blocking(_recovered, runtime, job),
                    timeout=deadline - time.monotonic() - RECOVERY_MARGIN_SECONDS,
                )
            except TimeoutError:
                continue
    return job


def _reader(runtime: DatasetsRuntime, request: Request) -> V2Caller | None:
    """The caller reading a failed job, whose problem depends on who reads it, or `None`.

    A job read without a wait refuses no visitor token or relay that fails to resolve, so a refusal
    here reads as no caller.
    """
    try:
        return v2_caller(request, principals=runtime.principals, caller=runtime.settings.caller)
    except (ProblemError, OidcUnavailable):
        return None


def jobs_router(cell: RuntimeCell | None = None) -> APIRouter:
    """Without a cell the group declares no route."""
    router = APIRouter()
    if cell is None:
        return router

    @router.get("/v2/jobs/{job_id}")
    async def get_job(job_id: str, request: Request) -> Response:
        runtime = cell.get()
        single_authorization(request)
        if not _JOB_ID.fullmatch(job_id):
            raise ProblemError("not_found", detail=f"No job {job_id}.")
        wait = prefer_wait(request, default=0)
        deadline = wait_deadline(wait)
        job = await read_job(runtime, job_id)
        if job is None:
            raise ProblemError("not_found", detail=f"No job {job_id}.")
        headers: dict[str, str] = {}
        caller: V2Caller | None = None
        if wait and time.monotonic() < deadline:
            caller = v2_caller(
                request, principals=runtime.principals, caller=runtime.settings.caller
            )
            with wait_slot(caller) as admitted:
                if admitted:
                    job = await wait_for_job(runtime, job, deadline=deadline)
                    headers["Preference-Applied"] = f"wait={wait}"
        if job.status == "failed" and caller is None:
            caller = _reader(runtime, request)
        key = None if caller is None else caller.key
        body = await blocking(job_body, runtime, job, caller=key, tells=True)
        return json_response(body, headers=headers)

    return router


__all__ = [
    "JOB_READABLE_FOR",
    "MAX_WAIT_SECONDS",
    "POLL_SECONDS",
    "RECOVERY_MARGIN_SECONDS",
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
]
