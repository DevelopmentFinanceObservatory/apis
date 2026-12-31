"""The jobs route group: route 12, mounted with the Datasets surface.

`GET /v2/jobs/{id}` reads the job row (`LiveJobStore.get`) and answers it as the contract's
`Job`: its status (`pending` is `queued`, `done` is `succeeded`), `done`, true once the job
ended, its dataset as a reference (`versions.dataset_ref`), about the version it published or, for
a rebuild that has published none, the version it rebuilds, progress, a succeeded job's
`result` (`job_result`) and a failed job's `problem`. The problem is
the stored body under its v2 code (`dfo_apis.v2.codes.stored_problem`), with its detail,
pointer, cause, wait and `next`, so its status and action are the registry's whatever the row
stored, and it is the problem route 8 answers for the same refusal.

Every read refuses a repeated `Authorization` and an API key that is invalid or could not be
checked before it reads the row, and where this service does not verify keys, any `X-API-Key`
header (`access.single_authorization`).

The first row the route reads goes through the job's recovery
(`operations.dispatch.claim_and_dispatch_job`): a running job whose lease lapsed is settled
and dispatched to the worker, and a queued job whose dispatch was lost is dispatched again. That
makes the read the one `GET` that writes.

`Prefer: wait=N` (at most 60) reads the row every 250 ms until the job ends or the wait runs
out. The wait runs to one monotonic deadline taken as the request arrives, and that deadline
bounds the polls; admission, the first read's recovery and the body read after the wait have
their own timeouts. Route 8's wait on a build that runs in this process also reads the row as the
build ends, so it answers without waiting for the next poll. The first read recovers the job
once, before the wait starts. A recovery makes at most one Cloud Tasks call, for the job or, when
its settle fails the job, for the first job waiting on it, and that call waits at most the enqueue
timeout (`task_client.ENQUEUE_TIMEOUT_SECONDS`). A poll reads the row (`wait_for_job`), and when the row is due a recovery
(`dispatch.recovery_due`, the test the first read applies) and a full enqueue timeout plus
`RECOVERY_MARGIN_SECONDS` fits before the deadline, it recovers the job once more, and waits for it at most the time left less the margin, so a recovery whose store
statements stall never carries the answer past the deadline. A row that falls due later in the
wait is left to the client's next request, or to the `recover` task when nobody asks. A healthy poll writes nothing, and no poll asks a queue
whether a task exists. Polls start only before the deadline, and one still reading at it leaves
the job as last read. A recovery that ends at or past the deadline leaves a zero wait, and the
route answers without `Preference-Applied`. The wait counts against the open waits of the caller
and the instance (`work.wait_slot`), as route 8's does, and on finding the waits full it
answers at once without `Preference-Applied`. Without `Prefer`, or with `wait=0`, the route
answers at once, after the read's recovery. A job row created more than `JOB_READABLE_FOR` ago
answers `404 not_found`, as one removed by the daily delete (`delete_terminal_operations`, run
with `operation_retention_days`, 30) does.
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
# What a poll's recovery leaves for its store statements beside its Cloud Tasks budget, and
# what the wait keeps after the recovery for its last reads.
RECOVERY_MARGIN_SECONDS = 2.0

_JOB_ID = re.compile(r"job_[0-9A-HJKMNP-TV-Z]{26}")
_WAIT = re.compile(r"(?:^|[,;\s])wait\s*=\s*0*(\d+)", re.IGNORECASE)


def prefer_wait(request: Request, *, default: int) -> int:
    """The seconds `Prefer: wait=N` asks for, at most `MAX_WAIT_SECONDS`, or `default` when the
    request states none."""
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
    """The `Retry-After` of a `202` with `job` (`jobs.ready_in`)."""
    return ready_in(job)


def job_problem(stored: Mapping[str, object] | None, *, job_id: str) -> dict[str, Any]:
    """A failed job's problem: the stored body under its v2 code, with its detail, pointer,
    cause, wait and `next`, and the registry's status and action (`codes.stored_problem`)."""
    return error_body(stored_problem(stored, job_id=job_id))


def job_result(
    runtime: DatasetsRuntime, job: Job, *, tells: bool = False
) -> tuple[dict[str, Any], v2_versions.AnsweredVersion | None]:
    """A succeeded job's `result` and its version's row, `None` where it is gone: `kind` `version`,
    the version it published with its `files` as routes 8 and 10 state them
    (`versions.version_files`), and for a rebuild that returned another `cv_`, what changed. A
    version whose row is gone or that was withdrawn has no files and no changes, and its `href`
    answers why. With `tells`, the caller that the version was built for reads of it here, so the
    version's delivery line is logged (`deliveries.version_requested`)."""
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
    """The contract's `Job` for `job`, read by the caller of key `caller`, whose failed job's
    problem is the one that caller reads (`jobs.problem_for`). `rows_estimated` is null until the
    build is estimated, which is stored as 0. `tells` is `job_result`'s."""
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
    """The job row after its recovery (`claim_and_dispatch_job`), which runs once and makes at
    most one Cloud Tasks call, bounded by the enqueue timeout, or `None` for an id that names no
    readable job (`_readable`)."""
    job = await blocking(_readable, runtime, job_id)
    if job is None:
        return None
    return await blocking(_recovered, runtime, job)


def wait_deadline(seconds: float) -> float:
    """The `time.monotonic` deadline of a wait of `seconds` that starts now."""
    return time.monotonic() + seconds


async def _set_within(event: asyncio.Event, seconds: float) -> bool:
    """Wait at most `seconds` for `event`, and return whether it was set."""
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
    """`job` as it stands once it ends or the `time.monotonic` `deadline` passes, its row read
    every `POLL_SECONDS` (`_readable`). No read starts at or past the deadline, and a read still
    running at it leaves `job` as last read: the wait answers at the deadline and the read's
    thread ends with its statement.

    `ended` is set once the build this process runs for `job` has ended
    (`builds.InlineRun.ended_event`). It starts one read at once. A build that handed its job to
    the worker has ended with the job unfinished, so from then on the row is read every
    `POLL_SECONDS` alone.

    A row due a recovery (`recovery_due`) is recovered (`claim_and_dispatch_job`) when the
    enqueue timeout plus `RECOVERY_MARGIN_SECONDS` fits before the deadline, at most once a
    wait. The wait gives the recovery the time left less the margin: a recovery whose store
    statements run past it leaves `job` as last read and its thread ends on its own, so the
    wait still answers by the deadline. A row that falls due with less left is left to the next
    request."""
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
    """The caller reading a failed job, whose problem depends on who reads it
    (`jobs.problem_for`), or `None` when the request's credentials do not resolve.

    `callers` has no resolver that does not refuse, and a job read without a wait refuses no
    visitor token or relay that fails to resolve, so a refusal here, or a principal check the
    certificate service cannot make, reads as no caller: the view of a caller other than the
    one of the job."""
    try:
        return v2_caller(request, principals=runtime.principals, caller=runtime.settings.caller)
    except (ProblemError, OidcUnavailable):
        return None


def jobs_router(cell: RuntimeCell | None = None) -> APIRouter:
    """Route 12, reading the runtime in `cell`. Without a cell the group declares no route."""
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
