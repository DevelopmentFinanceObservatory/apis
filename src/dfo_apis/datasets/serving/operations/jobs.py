"""`LiveJobStore` keeps v2 jobs in `datasets.operation`.

At most one non-terminal job exists per dataset and fingerprint, which a partial unique index
enforces; a repeat after a terminal job starts a new one. Every claim increments `attempt_count`,
the fencing token that each later write of the attempt checks. Leases use v1's columns, so v1's
rules read v2 rows unchanged. A lapsed lease is settled before v1 can abandon it. A store changes
only jobs of the `kinds` it names, so a kind that a later release added waits untouched after a
rollback. Every statement reads the database clock (`_CLOCK`) unless a test passes an instant.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import secrets
import time
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Literal, Protocol, cast

from dfo_apis.contract import input_bounds
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.operations.amounts_check import record_unmade_check
from dfo_apis.datasets.serving.operations.store import (
    _BACKLOG_LOCK_KEY,
    _CLAIM_INSTANT,
    _CLOCK,
    _NOW,
    REBUILD_MODE_PREFIX,
    UNTRACKED_LEASE,
    OperationBacklogFull,
    OperationState,
    _guarded,
    live_at,
    now_minus,
)
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.database.v2_versions import can_make_sql, withdrawn_condition
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.platform.telemetry.timings import phase

type JobKind = Literal["build", "xlsx", "bundle", "pass", "component_pass"]
type PassKind = Literal["pass", "component_pass"]
type FileKind = Literal["xlsx", "bundle"]
type JobStatus = Literal["queued", "running", "succeeded", "failed"]
type JobPriority = Literal["foreground", "background"]
type Clock = Callable[[], datetime]

JOB_ID_PREFIX = "job_"

JOB_KINDS: tuple[JobKind, ...] = ("build", "xlsx", "bundle", "pass", "component_pass")

FILE_KINDS: tuple[FileKind, ...] = ("xlsx", "bundle")
FILE_MODE_PREFIX = "file:"

PASS_MODE_PREFIX = "pass:"
COMPONENT_PASS_MODE_PREFIX = "component_pass:"

JOB_LEASE_SECONDS = 120

JOB_MAX_ATTEMPTS = 3

# A file that always fails then runs at most `JOB_MAX_ATTEMPTS` attempts a day.
FILE_RESTART_BACKOFF = timedelta(days=1)

# A lapsed attempt above this share of memory counts as out of memory.
OOM_MEMORY_FRACTION = 0.85
OOM_ATTEMPTS_TO_FAIL = 2

OOM_REPEAT_WINDOW = timedelta(hours=24)

QUEUED_REDISPATCH_AFTER = timedelta(minutes=10)

KEEP_RETRY_AFTER = timedelta(minutes=10)

CALLER_QUEUED_MAX = 4

DERIVE_INPUTS_MAX = input_bounds()["derive_inputs"]
DERIVE_STEPS_MAX = input_bounds()["derive_steps"]

# A derived build and its inputs. A deeper tree can need more, and its last build is then refused
# until some have started.
CALLER_QUEUED_TOTAL_MAX = DERIVE_INPUTS_MAX + 1


# So that the builds of other callers and the repairs of stored versions still find a place.
GUEST_HEADROOM_SHARE = 2

# Below the guests' share, which counts these builds too. One place is kept for the checks, so that
# they go on while live datasets are due.
UPKEEP_SHARE = 4

GUEST_TIER = "anonymous"


def guest_options(address: str | None) -> Mapping[str, object]:
    """The options of a build job inserted for an anonymous caller, and of its input jobs. `address`
    is set where the caller key is a token's subject.
    """
    return {"tier": GUEST_TIER} | ({} if address is None else {"address": address})


def started_for_guest(options: Mapping[str, object]) -> bool:
    return options.get("tier") == GUEST_TIER


class CallerQueueFull(Exception):
    """A worker job would pass a limit on the caller's queued jobs. A join never raises it."""

    def __init__(self, *, queued: int, limit: int) -> None:
        super().__init__(f"the caller has {queued} queued jobs, at the limit of {limit}")
        self.queued = queued
        self.limit = limit


_STATUS: Mapping[OperationState, JobStatus] = {
    "pending": "queued",
    "running": "running",
    "done": "succeeded",
    "failed": "failed",
}

_REBUILD_MODE = re.compile(r"rebuild:cv_[0-9a-f]{32}")

# The route adds `type`, `title` and `trace_id`.
TOO_MANY_ROWS: Mapping[str, object] = {
    "status": 422,
    "code": "too_many_rows",
    "action": "fix",
    "detail": "The build ran out of memory twice. Ask for fewer rows.",
}
BUILD_INTERRUPTED: Mapping[str, object] = {
    "status": 503,
    "code": "service_unavailable",
    "cause": "build_interrupted",
    "action": "retry",
    "detail": f"The build stopped {JOB_MAX_ATTEMPTS} times before it finished.",
}
# What route 8 answers for the same cap at a worker insert.
BACKLOG_FULL: Mapping[str, object] = {
    "status": 503,
    "code": "capacity_exhausted",
    "action": "retry",
    "detail": "The build queue is full.",
    "retry_after": 30,
}
GUEST_BACKLOG_FULL: Mapping[str, object] = {
    **BACKLOG_FULL,
    "detail": "Many builds are waiting. Ask again in a minute, or sign in.",
    "retry_after": 60,
}
CALLER_QUEUE_FULL: Mapping[str, object] = {
    "status": 429,
    "code": "rate_limited",
    "cause": "caller_queue_full",
    "action": "retry",
    "detail": f"A caller may have {CALLER_QUEUED_MAX} queued builds besides those a new build "
    f"waits on, and {CALLER_QUEUED_TOTAL_MAX} in all. Ask again once one has started.",
    "retry_after": 60,
}
GUEST_QUEUE_FULL: Mapping[str, object] = {
    **CALLER_QUEUE_FULL,
    "detail": f"{CALLER_QUEUE_FULL['detail']} Builds asked for from the same network without "
    "signing in count together.",
}
_QUEUE_CAPS = (BACKLOG_FULL, GUEST_BACKLOG_FULL, CALLER_QUEUE_FULL, GUEST_QUEUE_FULL)
# Read by other callers, who can retry with a build of their own.
JOINED_QUEUE_FULL: Mapping[str, object] = {
    "status": 503,
    "code": "capacity_exhausted",
    "action": "retry",
    "detail": "The build this request joined was stopped at its starting caller's queue cap. "
    "Ask again to start a build of your own.",
    "retry_after": 3,
}
FILES_REPLACED: Mapping[str, object] = {
    "status": 410,
    "code": "version_expired",
    "action": "stop",
    "detail": "A build replaced the files this file was to be written from. The build's own "
    "file job writes it.",
}
INTERNAL_ERROR: Mapping[str, object] = {
    "status": 500,
    "code": "internal_error",
    "action": "retry",
    "detail": "The build failed.",
}

_COLUMNS = (
    "id, kind, dataset, fingerprint, request_identity, state, estimate_rows, estimate_requests, "
    "rows_written, memory_fraction, attempt_count, oom_attempts, claimed_at, lease_seconds, "
    "final_delivery, submission_count, dispatched_at, submitted_at, priority, caller, inputs, "
    "problem, result_version, created_at, updated_at, deferrals, waiting_on, options, "
    "resume_state"
)

# No statement here reads or writes a v1 operation.
_V2 = "kind IS NOT NULL"

_LEASE_END = "claimed_at + make_interval(secs => lease_seconds)"
_LAPSED = f"(state = 'running' AND {_LEASE_END} < {_NOW})"
# Must match `dispatch.job_queue`.
_ON_BACKGROUND_QUEUE = "(kind = 'build' AND priority IS NOT DISTINCT FROM 'background')"


def _on_queue(queue: Literal["default", "background"] | None) -> str:
    return {
        None: "TRUE",
        "background": _ON_BACKGROUND_QUEUE,
        "default": f"NOT {_ON_BACKGROUND_QUEUE}",
    }[queue]


_UNCLAIMED = (
    f"(dispatched_at IS NOT NULL "
    f"AND dispatched_at < {now_minus(QUEUED_REDISPATCH_AFTER.total_seconds())})"
)

# `memory_fraction` is `real`, so compare at `real` precision: a stored 0.85 widened to double reads
# above 0.85.
_OOM_COUNTED = (
    f"(oom_attempts + CASE WHEN COALESCE(memory_fraction, 0) > {OOM_MEMORY_FRACTION}::real "
    "THEN 1 ELSE 0 END)"
)
_OUT_OF_MEMORY = f"({_OOM_COUNTED} >= {OOM_ATTEMPTS_TO_FAIL})"
_ATTEMPTS_RUN = "(attempt_count - deferrals)"
_INTERRUPTED = f"(NOT {_OUT_OF_MEMORY} AND {_ATTEMPTS_RUN} >= {JOB_MAX_ATTEMPTS})"
_RETRIES = f"(NOT {_OUT_OF_MEMORY} AND {_ATTEMPTS_RUN} < {JOB_MAX_ATTEMPTS})"

_NON_TERMINAL = "state IN ('pending', 'running')"
_JOIN_KEY = f"fingerprint IS NOT NULL AND {_NON_TERMINAL}"

# Only a restart of a failed file job clears it, so the first deferral's time outlives each claim.
_SWAP_DEFERRED = (
    "jsonb_build_object("
    "'swap_deferrals', COALESCE((resume_state->>'swap_deferrals')::integer, 0) + 1, "
    f"'swap_deferred_since', COALESCE(resume_state->'swap_deferred_since', to_jsonb({_NOW})))"
)

_REFUSED = "refused"

_STATEMENT_CLOCK = object()

# Crockford's base32.
_BASE32 = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


def new_job_id() -> str:
    """A `job_` ULID, so ids sort by creation."""
    value = (time.time_ns() // 1_000_000) << 80 | secrets.randbits(80)
    chars = [_BASE32[(value >> shift) & 31] for shift in range(125, -1, -5)]
    return JOB_ID_PREFIX + "".join(chars)


def rebuild_mode(version_id: str) -> str:
    return f"{REBUILD_MODE_PREFIX}{version_id}"


def job_fingerprint(*, kind: JobKind, dataset: str, mode: str, build_rule: str) -> str:
    """The join key of a job within `dataset`.

    Raises:
        ValueError: a mode other than `latest` or `rebuild:cv_...`.
    """
    if mode != "latest" and not _REBUILD_MODE.fullmatch(mode):
        raise ValueError(f"{mode!r} is not a job mode")
    canonical = json.dumps(
        {"kind": kind, "dataset": dataset, "mode": mode, "build_rule": build_rule},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


# Nearly every file is ready within seconds; one that waits for a worker to start takes under this.
_FILE_COLD_START = timedelta(seconds=50)


def ready_in(job: Job) -> int:
    """Seconds a caller waits before asking again. A queued file job waits out a worker start, so
    that a client retrying twice gets the file.
    """
    if job.state == "running":
        return 3
    queued = job.read_at - job.submitted_at
    if job.file_version is None or queued < timedelta(seconds=8):
        return 8
    return max(8, math.ceil((_FILE_COLD_START - queued).total_seconds()))


def file_fingerprint(*, version_id: str, kind: FileKind) -> str:
    return f"{version_id}:{kind}"


def pass_fingerprint(version_id: str, *, kind: PassKind = "pass") -> str:
    prefix = PASS_MODE_PREFIX if kind == "pass" else COMPONENT_PASS_MODE_PREFIX
    return prefix + version_id


@dataclass(frozen=True)
class Job:
    """One v2 job row.

    `state` is the v1 state and `status` the v2 one. `waiting_on` is kept through the next claim so
    that the resumed attempt can read that job's outcome. A join never changes `options`. `read_at`
    is the store's clock at the statement that returned the row.
    """

    id: str
    kind: JobKind
    dataset: str
    fingerprint: str
    mode: str
    build_rule: str
    state: OperationState
    estimate: Estimate
    rows_written: int
    memory_fraction: float | None
    attempt_count: int
    oom_attempts: int
    claimed_at: datetime | None
    lease_seconds: int | None
    final_delivery: bool | None
    submission_count: int
    dispatched_at: datetime | None
    submitted_at: datetime
    priority: JobPriority
    caller: str | None
    inputs: Mapping[str, object] | None
    problem: Mapping[str, object] | None
    result_version: str | None
    created_at: datetime
    updated_at: datetime
    deferrals: int
    waiting_on: str | None
    options: Mapping[str, object] = field(default_factory=dict, kw_only=True)
    swap_deferrals: int = field(default=0, kw_only=True)
    swap_deferred_since: datetime | None = field(default=None, kw_only=True)
    refused: Mapping[str, object] | None = field(default=None, kw_only=True)
    read_at: datetime = field(kw_only=True, compare=False)

    @property
    def status(self) -> JobStatus:
        return _STATUS[self.state]

    @property
    def file_version(self) -> str | None:
        if not self.mode.startswith(FILE_MODE_PREFIX):
            return None
        return self.mode.removeprefix(FILE_MODE_PREFIX)

    @property
    def pass_version(self) -> str | None:
        if self.kind == "pass":
            return self.mode.removeprefix(PASS_MODE_PREFIX)
        if self.kind == "component_pass":
            return self.mode.removeprefix(COMPONENT_PASS_MODE_PREFIX)
        return None

    def lease_lapsed(self, now: datetime) -> bool:
        if self.state != "running" or self.claimed_at is None or self.lease_seconds is None:
            return False
        return self.claimed_at + timedelta(seconds=self.lease_seconds) < now


def _job_from_row(row: Mapping[str, object]) -> Job:
    identity = cast("Mapping[str, str]", row["request_identity"])
    waits = cast("Mapping[str, Any] | None", row["resume_state"]) or {}
    since = waits.get("swap_deferred_since")
    return Job(
        read_at=cast(datetime, row["read_at"]),
        id=cast(str, row["id"]),
        kind=cast(JobKind, row["kind"]),
        dataset=cast(str, row["dataset"]),
        fingerprint=cast(str, row["fingerprint"]),
        mode=identity["mode"],
        build_rule=identity["build_rule"],
        state=cast(OperationState, row["state"]),
        estimate=Estimate(
            rows=cast(int, row["estimate_rows"]), requests=cast(int, row["estimate_requests"])
        ),
        rows_written=cast(int, row["rows_written"]),
        memory_fraction=cast("float | None", row["memory_fraction"]),
        attempt_count=cast(int, row["attempt_count"]),
        oom_attempts=cast(int, row["oom_attempts"]),
        claimed_at=cast("datetime | None", row["claimed_at"]),
        lease_seconds=cast("int | None", row["lease_seconds"]),
        final_delivery=cast("bool | None", row["final_delivery"]),
        submission_count=cast(int, row["submission_count"]),
        dispatched_at=cast("datetime | None", row["dispatched_at"]),
        submitted_at=cast(datetime, row["submitted_at"]),
        priority=cast(JobPriority, row["priority"]),
        caller=cast("str | None", row["caller"]),
        inputs=cast("Mapping[str, object] | None", row["inputs"]),
        problem=_problem(row),
        result_version=cast("str | None", row["result_version"]),
        created_at=cast(datetime, row["created_at"]),
        updated_at=cast(datetime, row["updated_at"]),
        deferrals=cast(int, row["deferrals"]),
        waiting_on=cast("str | None", row["waiting_on"]),
        options=cast("Mapping[str, object] | None", row["options"]) or {},
        swap_deferrals=waits.get("swap_deferrals", 0),
        swap_deferred_since=None if since is None else datetime.fromisoformat(since),
        refused=waits.get(_REFUSED),
    )


def _problem(row: Mapping[str, object]) -> Mapping[str, object] | None:
    """A failed row with no problem was failed by v1's abandonment."""
    stored = cast("Mapping[str, object] | None", row["problem"])
    if stored is None and row["state"] == "failed":
        return INTERNAL_ERROR
    return stored


def _fetch_job(
    tx: Transaction, sql: str, params: tuple[object, ...], clock: datetime | None
) -> Job | None:
    row = tx.fetch_one(sql, tuple(clock if p is _STATEMENT_CLOCK else p for p in params))
    return None if row is None else _job_from_row(row)


def _update(
    tx: Transaction,
    *,
    set_sql: str,
    where_sql: str,
    params: tuple[object, ...],
    clock: datetime | None,
) -> Job | None:
    """Update a v2 row, stamping `updated_at`. `params` fill `set_sql`, `_CLOCK` (as
    `_STATEMENT_CLOCK`) and `where_sql`, in that order.
    """
    return _fetch_job(
        tx,
        f"UPDATE datasets.operation SET {set_sql}, updated_at = {_NOW} FROM {_CLOCK} "
        f"WHERE {_V2} AND {where_sql} RETURNING {_COLUMNS}, {_NOW} AS read_at",
        params,
        clock,
    )


def complete_job(
    tx: Transaction, *, job_id: str, attempt: int, version_id: str, at: datetime | None = None
) -> Job | None:
    """Mark a running job of this attempt `done` inside the caller's transaction, so publication
    fences on the attempt. `None` when stale.
    """
    return _check_ended(
        tx,
        _update(
            tx,
            set_sql="state = 'done', result_version = %s",
            where_sql="id = %s AND state = 'running' AND attempt_count = %s",
            params=(version_id, _STATEMENT_CLOCK, job_id, attempt),
            clock=at,
        ),
    )


def _check_ended(tx: Transaction, job: Job | None) -> Job | None:
    """Record how `job` ended on the stored version it was to give again. Every statement that ends
    a build must pass its job here, in its own transaction, as `store.fail_abandoned_operations`
    does.
    """
    if job is None or job.kind != "build" or not job.mode.startswith(REBUILD_MODE_PREFIX):
        return job
    version_id = job.mode.removeprefix(REBUILD_MODE_PREFIX)
    if job.status == "failed" or (job.status == "succeeded" and job.result_version != version_id):
        retryable = job.status == "failed" and (job.problem or {}).get("action") == "retry"
        record_unmade_check(
            tx, version_id, retryable=retryable, began=job.created_at, problem=job.problem
        )
    return job


def fence_job(tx: Transaction, *, job_id: str, attempt: int) -> Job | None:
    """Lock a running job of this attempt until the transaction ends, `None` when stale. A claim of
    the next attempt then waits for the commit and finds the job terminal.
    """
    return _fetch_job(
        tx,
        f"SELECT {_COLUMNS}, {_NOW} AS read_at FROM datasets.operation, {_CLOCK} "
        f"WHERE {_V2} AND id = %s AND state = 'running' AND attempt_count = %s "
        "FOR UPDATE OF operation",
        (_STATEMENT_CLOCK, job_id, attempt),
        None,
    )


def fail_job(
    tx: Transaction,
    *,
    job_id: str,
    attempt: int,
    problem: Mapping[str, object],
    refused: Mapping[str, object] | None = None,
    at: datetime | None = None,
) -> Job | None:
    """Fail a running job of this attempt inside the caller's transaction, `None` when stale."""
    keep = ", resume_state = COALESCE(resume_state, '{}'::jsonb) || %s::jsonb" if refused else ""
    ended = _update(
        tx,
        set_sql=f"state = 'failed', problem = %s, refusal_code = %s, retryable = %s{keep}",
        where_sql="id = %s AND state = 'running' AND attempt_count = %s",
        params=(
            dict(problem),
            problem["code"],
            problem.get("action") == "retry",
            *(({_REFUSED: dict(refused)},) if refused else ()),
            _STATEMENT_CLOCK,
            job_id,
            attempt,
        ),
        clock=at,
    )
    return _check_ended(tx, ended)


def defer_job(
    tx: Transaction,
    *,
    job_id: str,
    attempt: int,
    waiting_on: str | None,
    for_swap: bool = False,
    at: datetime | None = None,
) -> Job | None:
    """Return a running job to `pending` on a new submission, inside the caller's transaction, using
    none of `JOB_MAX_ATTEMPTS`. Without `waiting_on`, `recover` dispatches it. `attempt_count` is
    kept, so a later claim takes a new token.
    """
    counted = f", resume_state = {_SWAP_DEFERRED}" if for_swap else ""
    return _update(
        tx,
        set_sql=(
            "state = 'pending', claimed_at = NULL, lease_seconds = NULL, "
            "final_delivery = NULL, memory_fraction = NULL, inputs = NULL, "
            "submission_count = submission_count + 1, dispatched_at = NULL, "
            f"submitted_at = {_NOW}, deferrals = deferrals + 1, waiting_on = %s"
            f"{counted}"
        ),
        where_sql="id = %s AND state = 'running' AND attempt_count = %s",
        params=(waiting_on, _STATEMENT_CLOCK, job_id, attempt),
        clock=at,
    )


def insert_file_jobs(
    tx: Transaction, *, dataset: str, version_id: str, at: datetime | None = None
) -> list[Job]:
    """Insert a file job for each file the row of `version_id` can make, inside the publication
    transaction, and return every live one.
    """
    row = tx.fetch_one(
        "SELECT ARRAY(SELECT kind FROM unnest(%s::text[]) AS k(kind) "
        f"WHERE {can_make_sql('v.files', 'k.kind')}) AS kinds "
        "FROM datasets.v2_version AS v WHERE v.id = %s",
        (list(FILE_KINDS), version_id),
    )
    makeable = set(cast("list[str]", row["kinds"])) if row is not None else set()
    jobs: list[Job] = []
    for kind in (kind for kind in FILE_KINDS if kind in makeable):
        found = insert_file_job(tx, dataset=dataset, version_id=version_id, kind=kind, at=at)
        if found is not None:
            jobs.append(found)
    return jobs


def insert_file_job(
    tx: Transaction,
    *,
    dataset: str,
    version_id: str,
    kind: FileKind,
    at: datetime | None = None,
) -> Job | None:
    """The version's live job of `kind`, inserting it if none. `None` only when a concurrent
    transaction ended that row between the insert and the read.
    """
    fingerprint = file_fingerprint(version_id=version_id, kind=kind)
    identity = {"dataset": dataset, "mode": FILE_MODE_PREFIX + version_id, "build_rule": ""}
    inserted = _fetch_job(
        tx,
        "INSERT INTO datasets.operation (id, kind, dataset, fingerprint, request_identity, "
        "options, coverage_stamp, state, estimate_rows, estimate_requests, rows_written, "
        "attempt_count, priority, created_at, updated_at, submitted_at) "
        "SELECT %s, %s, %s, %s, %s, '{}'::jsonb, '', 'pending', 0, 0, 0, 0, 'background', "
        f"{_NOW}, {_NOW}, {_NOW} FROM {_CLOCK} WHERE TRUE "
        f"ON CONFLICT (dataset, fingerprint) WHERE {_JOIN_KEY} DO NOTHING "
        f"RETURNING {_COLUMNS}, updated_at AS read_at",
        (new_job_id(), kind, dataset, fingerprint, identity, _STATEMENT_CLOCK),
        at,
    )
    return inserted or _fetch_job(
        tx,
        f"SELECT {_COLUMNS}, {_NOW} AS read_at FROM datasets.operation, {_CLOCK} "
        f"WHERE dataset = %s AND fingerprint = %s AND {_JOIN_KEY}",
        (_STATEMENT_CLOCK, dataset, fingerprint),
        at,
    )


def insert_pass_job(
    tx: Transaction,
    *,
    dataset: str,
    version_id: str,
    rewind_to: int = 0,
    kind: PassKind = "pass",
    at: datetime | None = None,
) -> Job:
    """The live pass job to `version_id`, inserting it if none. An existing one has its
    `pass_cursor` moved back to `rewind_to` when that is lower.
    """
    fingerprint = pass_fingerprint(version_id, kind=kind)
    identity = {"dataset": dataset, "mode": fingerprint, "build_rule": ""}
    found = _fetch_job(
        tx,
        "INSERT INTO datasets.operation AS operation (id, kind, dataset, fingerprint, "
        "request_identity, options, coverage_stamp, state, estimate_rows, estimate_requests, "
        "rows_written, attempt_count, priority, pass_cursor, created_at, updated_at, "
        "submitted_at) "
        "SELECT %s, %s, %s, %s, %s, '{}'::jsonb, '', 'pending', 0, 0, 0, 0, 'background', "
        f"%s, {_NOW}, {_NOW}, {_NOW} FROM {_CLOCK} WHERE TRUE "
        f"ON CONFLICT (dataset, fingerprint) WHERE {_JOIN_KEY} DO UPDATE SET "
        "pass_cursor = LEAST(operation.pass_cursor, EXCLUDED.pass_cursor) "
        f"RETURNING {_COLUMNS}, updated_at AS read_at",
        (new_job_id(), kind, dataset, fingerprint, identity, rewind_to, _STATEMENT_CLOCK),
        at,
    )
    assert found is not None
    return found


def pass_cursor(tx: Transaction, job_id: str) -> int:
    """The last `datasets.hold` id the pass job finished, 0 before the first."""
    row = tx.fetch_one(
        "SELECT pass_cursor FROM datasets.operation WHERE kind IN ('pass', 'component_pass') AND id = %s",
        (job_id,),
    )
    return cast(int, row["pass_cursor"]) if row is not None and row["pass_cursor"] else 0


def advance_pass(
    tx: Transaction,
    *,
    job_id: str,
    attempt: int,
    expected: int,
    cursor: int,
    at: datetime | None = None,
) -> int | None:
    """Move a running pass job's cursor and renew its lease. Returns the row's cursor, which an
    insert can have moved back since, and the attempt goes on from there. `None` when stale.
    """
    row = tx.fetch_one(
        "UPDATE datasets.operation SET pass_cursor = CASE WHEN pass_cursor = %s THEN %s "
        "ELSE pass_cursor END, lease_seconds = CEIL(EXTRACT(EPOCH FROM "
        f"({_NOW} - claimed_at)))::int + {JOB_LEASE_SECONDS}, updated_at = {_NOW} "
        f"FROM {_CLOCK} WHERE kind IN ('pass', 'component_pass') AND id = %s AND state = 'running' "
        "AND attempt_count = %s RETURNING pass_cursor",
        (expected, cursor, at, job_id, attempt),
    )
    return None if row is None else cast(int, row["pass_cursor"])


def file_jobs_of(tx: Transaction, *, dataset: str, version_id: str) -> dict[FileKind, Job]:
    rows = tx.fetch_all(
        f"SELECT {_COLUMNS}, {_NOW} AS read_at FROM datasets.operation, {_CLOCK} "
        "WHERE dataset = %s AND fingerprint = ANY(%s) ORDER BY created_at, id",
        (
            None,
            dataset,
            [file_fingerprint(version_id=version_id, kind=kind) for kind in FILE_KINDS],
        ),
    )
    newest: dict[FileKind, Job] = {}
    for row in rows:
        job = _job_from_row(row)
        newest[cast(FileKind, job.kind)] = job
    return newest


def fail_live_file_jobs(
    tx: Transaction,
    *,
    version_id: str,
    problem: Mapping[str, object],
    at: datetime | None = None,
) -> list[str]:
    """Fail every live file job of `version_id`, whatever its attempt, and return their ids. A
    running attempt then records nothing.
    """
    rows = tx.fetch_all(
        "UPDATE datasets.operation SET state = 'failed', problem = %s, refusal_code = %s, "
        f"retryable = %s, updated_at = {_NOW} FROM {_CLOCK} "
        f"WHERE {_V2} AND fingerprint = ANY(%s) AND {_NON_TERMINAL} RETURNING id",
        (
            dict(problem),
            problem["code"],
            problem.get("action") == "retry",
            at,
            [file_fingerprint(version_id=version_id, kind=kind) for kind in FILE_KINDS],
        ),
    )
    return sorted(cast(str, row["id"]) for row in rows)


def file_restart_at(job: Job) -> datetime | None:
    """When `recover` may next prepare the file of the failed `job`, `None` for one that failed for
    good.
    """
    if not _failed_for_retry(job):
        return None
    if _attempts_run(job) < JOB_MAX_ATTEMPTS:
        return job.updated_at
    return job.updated_at + FILE_RESTART_BACKOFF


def _attempts_run(job: Job) -> int:
    return job.attempt_count - job.deferrals


def _failed_for_retry(job: Job) -> bool:
    return job.status == "failed" and (job.problem or {}).get("action") == "retry"


def _file_wanted(version: str, kind: str) -> str:
    """The SQL condition that the file is wanted."""
    return (
        "EXISTS (SELECT 1 FROM datasets.v2_version AS v "
        f"WHERE v.id = {version} AND {can_make_sql('v.files', kind)} "
        f"AND NOT (v.files ? {kind}) "
        f"AND (v.expires_at IS NULL OR v.expires_at > {_NOW})) "
        f"AND NOT {withdrawn_condition(version)}"
    )


def retry_failed_file_jobs(
    tx: Transaction,
    *,
    limit: int,
    kinds: Collection[str] = FILE_KINDS,
    at: datetime | None = None,
) -> list[Job]:
    """Return failed file jobs with action `retry` and attempts left to `pending` on a new
    submission. The attempt count stays, so `JOB_MAX_ATTEMPTS` bounds attempts across resets.
    """
    file_kinds = [kind for kind in FILE_KINDS if kind in kinds]
    if not file_kinds:
        return []
    wanted = _file_wanted("split_part(f.fingerprint, ':', 1)", "f.kind")
    candidates = tx.fetch_all(
        f"SELECT f.id FROM datasets.operation AS f, {_CLOCK} "
        "WHERE f.kind = ANY(%s) AND f.state = 'failed' "
        "AND COALESCE(f.problem->>'action', 'retry') = 'retry' "
        f"AND f.attempt_count - f.deferrals < {JOB_MAX_ATTEMPTS} "
        "AND NOT EXISTS (SELECT 1 FROM datasets.operation AS n WHERE n.dataset = f.dataset "
        "AND n.fingerprint = f.fingerprint AND (n.created_at, n.id) > (f.created_at, f.id)) "
        f"AND {wanted} "
        "ORDER BY f.updated_at, f.id LIMIT %s FOR UPDATE OF f SKIP LOCKED",
        (at, file_kinds, limit),
    )
    retried: list[Job] = []
    for row in candidates:
        job = _update(
            tx,
            set_sql=(
                "state = 'pending', problem = NULL, refusal_code = NULL, retryable = NULL, "
                "claimed_at = NULL, lease_seconds = NULL, final_delivery = NULL, "
                "memory_fraction = NULL, submission_count = submission_count + 1, "
                f"dispatched_at = NULL, submitted_at = {_NOW}, resume_state = NULL"
            ),
            where_sql="id = %s AND state = 'failed'",
            params=(_STATEMENT_CLOCK, row["id"]),
            clock=at,
        )
        if job is not None:
            retried.append(job)
    return retried


def insert_missing_file_jobs(
    tx: Transaction,
    *,
    limit: int,
    kinds: Collection[str] = FILE_KINDS,
    at: datetime | None = None,
) -> list[Job]:
    """Insert file jobs for files that have none, or whose newest failed with action `retry` at the
    attempt cap `FILE_RESTART_BACKOFF` ago. A job that failed for good stands.
    """
    file_kinds = [kind for kind in FILE_KINDS if kind in kinds]
    if not file_kinds:
        return []
    missing = tx.fetch_all(
        "SELECT v2_version.dataset_id, v2_version.id, k.kind "
        "FROM datasets.v2_version CROSS JOIN unnest(%s::text[]) AS k(kind) "
        "LEFT JOIN LATERAL (SELECT o.state, o.problem, "
        "o.attempt_count - o.deferrals AS attempts_run, o.updated_at "
        "FROM datasets.operation AS o WHERE o.dataset = v2_version.dataset_id "
        "AND o.fingerprint = v2_version.id || ':' || k.kind "
        "ORDER BY o.created_at DESC, o.id DESC LIMIT 1) AS newest ON TRUE, "
        f"{_CLOCK} WHERE {_file_wanted('v2_version.id', 'k.kind')} "
        "AND (newest.state IS NULL OR (newest.state = 'failed' "
        "AND COALESCE(newest.problem->>'action', 'retry') = 'retry' "
        f"AND newest.attempts_run >= {JOB_MAX_ATTEMPTS} "
        f"AND newest.updated_at <= {now_minus(FILE_RESTART_BACKOFF.total_seconds())})) "
        "ORDER BY v2_version.built_at, v2_version.id, k.kind LIMIT %s",
        (file_kinds, at, limit),
    )
    inserted: list[Job] = []
    for row in missing:
        job = insert_file_job(
            tx,
            dataset=cast(str, row["dataset_id"]),
            version_id=cast(str, row["id"]),
            kind=cast(FileKind, row["kind"]),
            at=at,
        )
        if job is not None:
            inserted.append(job)
    return inserted


class JobStore(Protocol):
    def claim(
        self, id: str, *, submission_count: int, kinds: Collection[str] | None = None
    ) -> Job | None: ...

    def progress(
        self,
        id: str,
        *,
        attempt: int,
        rows_written: int,
        rows_estimated: int,
        memory_fraction: float,
    ) -> Job | None: ...

    def record_inputs(
        self, id: str, *, attempt: int, inputs: Mapping[str, object]
    ) -> Job | None: ...

    def create_or_join(
        self,
        *,
        kind: JobKind,
        dataset: str,
        mode: str,
        build_rule: str,
        estimate: Estimate,
        inline: bool,
        priority: JobPriority = "foreground",
        caller: str | None = None,
        options: Mapping[str, object] | None = None,
        needs: Collection[tuple[str, str]] = (),
    ) -> tuple[Job, bool]: ...

    def defer(
        self, id: str, *, attempt: int, waiting_on: str | None, for_swap: bool = False
    ) -> Job | None: ...

    def waiters(self, id: str) -> list[Job]: ...

    def complete(self, id: str, *, attempt: int, version_id: str) -> Job | None: ...

    def fail(self, id: str, *, attempt: int, problem: Mapping[str, object]) -> Job | None: ...

    def get(self, id: str) -> Job | None: ...


class LiveJobStore:
    def __init__(
        self,
        *,
        store: DatasetStore,
        now: Clock | None = None,
        backlog_max: int | None = None,
        deadline_seconds: int | None = None,
        settings: DatasetsBuildSettings | None = None,
        kinds: Collection[str] = JOB_KINDS,
        background_queue: bool | None = None,
    ) -> None:
        """`background_queue` says background builds have a separate queue, so that a foreground
        join moves a raised build to a new submission.
        """
        _settings = settings
        if _settings is None and (backlog_max is None or deadline_seconds is None):
            _settings = DatasetsBuildSettings.from_env()
        if _settings is not None:
            if backlog_max is None:
                backlog_max = _settings.operation_backlog_max
            if deadline_seconds is None:
                deadline_seconds = _settings.operation_deadline_seconds
            if background_queue is None:
                background_queue = _settings.tasks_background_queue is not None
        assert backlog_max is not None and deadline_seconds is not None
        self._store = store
        self._now = now
        self._backlog_max = backlog_max
        self._deadline_seconds = deadline_seconds
        self._kinds = list(kinds)
        self._background_queue = background_queue is not False

    def _clock(self) -> datetime | None:
        return self._now() if self._now is not None else None

    def _one(
        self, action: str, run: Callable[[Transaction, datetime | None], Job | None]
    ) -> Job | None:
        """No request deadline cuts it, since a build that outlives its request still reads, renews
        and ends through it.
        """

        def _run() -> Job | None:
            with phase("pg_job"), self._store.transaction(deadline=None) as tx:
                return run(tx, self._clock())

        return _guarded(action, _run)

    def create_or_join(
        self,
        *,
        kind: JobKind,
        dataset: str,
        mode: str,
        build_rule: str,
        estimate: Estimate,
        inline: bool,
        priority: JobPriority = "foreground",
        caller: str | None = None,
        options: Mapping[str, object] | None = None,
        needs: Collection[tuple[str, str]] = (),
    ) -> tuple[Job, bool]:
        """The non-terminal job of this key or a new one, and whether this call wrote it, for the
        caller to start or dispatch.

        `needs` is the dataset and mode of each input build the new job may wait on. A join is never
        refused by a cap.

        Raises:
            OperationBacklogFull, CallerQueueFull: a worker insert past a cap.
        """
        fingerprint = job_fingerprint(kind=kind, dataset=dataset, mode=mode, build_rule=build_rule)

        # `_guarded` wraps every exception but `OperationBacklogFull`, so the caller cap's refusal
        # comes back as a value.
        def _run() -> tuple[Job, bool] | CallerQueueFull | None:
            with phase("pg_job"), self._store.transaction() as tx:
                clock = self._clock()
                for _ in range(3):
                    found = _joined_job(tx, clock, dataset=dataset, fingerprint=fingerprint)
                    if found is None and not inline:
                        # Worker inserts hold the backlog lock until commit, so a same-key insert
                        # that took it first is visible to this second read, which joins it before
                        # any cap is counted.
                        _lock_backlog(tx)
                        found = _joined_job(tx, clock, dataset=dataset, fingerprint=fingerprint)
                    if found is not None:
                        return self._joined(tx, clock, found, priority=priority)
                    if not inline:
                        self._check_backlog(
                            tx,
                            clock,
                            options=options or {},
                            upkeep=mode if caller is None and priority == "background" else None,
                        )
                        needed = _live_job_ids(tx, needs, kind=kind, build_rule=build_rule)
                        if caller is not None and (
                            full := _caller_queue_full(
                                tx, caller, options=options or {}, needed=needed
                            )
                        ):
                            return full
                    inserted = self._insert(
                        tx,
                        clock,
                        kind=kind,
                        dataset=dataset,
                        fingerprint=fingerprint,
                        identity={"dataset": dataset, "mode": mode, "build_rule": build_rule},
                        estimate=estimate,
                        inline=inline,
                        priority=priority,
                        caller=caller,
                        options=options or {},
                    )
                    if inserted is not None:
                        return inserted, True
                return None

        written = _guarded(f"creating a {kind} job for {dataset!r}", _run)
        if isinstance(written, CallerQueueFull):
            raise written
        if written is None:
            raise DatasetsStoreUnavailable(
                f"creating a {kind} job for {dataset!r} failed: the join key changed under "
                "each attempt to read or insert it"
            )
        return written

    def join_live(
        self,
        *,
        kind: JobKind,
        dataset: str,
        mode: str,
        build_rule: str,
        priority: JobPriority = "foreground",
    ) -> tuple[Job, bool] | None:
        """As `create_or_join`, but it never inserts."""
        fingerprint = job_fingerprint(kind=kind, dataset=dataset, mode=mode, build_rule=build_rule)

        def _run() -> tuple[Job, bool] | None:
            with phase("pg_job"), self._store.transaction() as tx:
                clock = self._clock()
                found = _joined_job(tx, clock, dataset=dataset, fingerprint=fingerprint)
                if found is None:
                    return None
                return self._joined(tx, clock, found, priority=priority)

        return _guarded(f"joining the live {kind} job of {dataset!r}", _run)

    def _joined(
        self, tx: Transaction, clock: datetime | None, found: Job, *, priority: JobPriority
    ) -> tuple[Job, bool]:
        if priority == "foreground" and _waits_in_background(found):
            raised = _raise_to_foreground(tx, clock, found, moves_queue=self._background_queue)
            if raised is not None:
                return raised, True
        return found, False

    def _check_backlog(
        self,
        tx: Transaction,
        clock: datetime | None,
        *,
        options: Mapping[str, object],
        upkeep: str | None = None,
        already_counted: int = 0,
    ) -> None:
        """Raise `OperationBacklogFull` at the cap. The caller must already hold the backlog lock.
        `already_counted` rows are the caller's and are left out.
        """
        live = live_at(
            _NOW,
            now_minus(UNTRACKED_LEASE.total_seconds()),
            now_minus(self._deadline_seconds),
        )
        row = tx.fetch_one(
            "SELECT count(*) AS n, count(*) FILTER (WHERE kind = 'build' AND caller IS NULL "
            "AND priority = 'background') AS upkeep, count(*) FILTER (WHERE kind = 'build' "
            "AND caller IS NULL AND priority = 'background' "
            "AND request_identity->>'mode' = 'latest') AS latest "
            f"FROM datasets.operation, {_CLOCK} WHERE {live}",
            (clock,),
        )
        assert row is not None
        in_flight = cast(int, row["n"]) - already_counted
        headroom = self._backlog_max // GUEST_HEADROOM_SHARE
        share = max(1, self._backlog_max // UPKEEP_SHARE)
        if (
            in_flight >= self._backlog_max
            or (started_for_guest(options) and in_flight + headroom >= self._backlog_max)
            or (upkeep is not None and cast(int, row["upkeep"]) >= share)
            or (upkeep == "latest" and cast(int, row["latest"]) >= max(1, share - 1))
        ):
            raise OperationBacklogFull(in_flight=in_flight, limit=self._backlog_max)

    def upkeep_waits(self, *, check: bool = False) -> bool:
        """Whether a `background` build of no caller would find no place. The insert checks again
        under the lock.
        """
        mode = REBUILD_MODE_PREFIX if check else "latest"

        def _run() -> bool:
            with self._store.transaction() as tx:
                try:
                    self._check_backlog(tx, self._clock(), options={}, upkeep=mode)
                except OperationBacklogFull:
                    return True
                return False

        return _guarded("counting the live jobs", _run)

    def _insert(
        self,
        tx: Transaction,
        clock: datetime | None,
        *,
        kind: JobKind,
        dataset: str,
        fingerprint: str,
        identity: Mapping[str, str],
        estimate: Estimate,
        inline: bool,
        priority: JobPriority,
        caller: str | None,
        options: Mapping[str, object],
    ) -> Job | None:
        """`None` when a concurrent insert of the key committed first."""
        if inline:
            state, attempt, claimed_at, lease, final = (
                "'running'",
                1,
                _CLAIM_INSTANT,
                JOB_LEASE_SECONDS,
                "FALSE",
            )
        else:
            state, attempt, claimed_at, lease, final = ("'pending'", 0, "NULL", None, "NULL")
        claim_params: tuple[object, ...] = (_STATEMENT_CLOCK,) if inline else ()
        return _fetch_job(
            tx,
            "INSERT INTO datasets.operation (id, kind, dataset, fingerprint, request_identity, "
            "options, coverage_stamp, state, estimate_rows, estimate_requests, rows_written, "
            "attempt_count, claimed_at, lease_seconds, final_delivery, priority, caller, "
            "created_at, updated_at, submitted_at) "
            f"SELECT %s, %s, %s, %s, %s, %s, '', {state}, %s, %s, 0, %s, "
            f"{claimed_at}, %s, {final}, %s, %s, {_NOW}, {_NOW}, {_NOW} FROM {_CLOCK} WHERE TRUE "
            f"ON CONFLICT (dataset, fingerprint) WHERE {_JOIN_KEY} DO NOTHING "
            f"RETURNING {_COLUMNS}, updated_at AS read_at",
            (
                new_job_id(),
                kind,
                dataset,
                fingerprint,
                dict(identity),
                dict(options),
                estimate.rows,
                estimate.requests,
                attempt,
                *claim_params,
                lease,
                priority,
                caller,
                _STATEMENT_CLOCK,
            ),
            clock,
        )

    def claim(
        self, id: str, *, submission_count: int, kinds: Collection[str] | None = None
    ) -> Job | None:
        """Claim a `pending` job, or a lapsed one once settled, for this submission's delivery.
        `None` when there is nothing to claim.
        """
        claimed_kinds = self._kinds if kinds is None else list(kinds)

        def _run(tx: Transaction, clock: datetime | None) -> Job | None:
            current = _fetch_job(
                tx,
                f"SELECT {_COLUMNS}, {_NOW} AS read_at FROM datasets.operation, {_CLOCK} "
                f"WHERE {_V2} AND id = %s AND kind = ANY(%s) FOR UPDATE OF operation",
                (_STATEMENT_CLOCK, id, claimed_kinds),
                clock,
            )
            if current is None or current.submission_count != submission_count:
                return None
            if current.lease_lapsed(current.read_at):
                settled = self._settle(
                    tx,
                    clock,
                    id=id,
                    attempt=current.attempt_count,
                    new_submission=False,
                    kinds=claimed_kinds,
                )
                if settled is None or settled.state != "pending":
                    return None
            return _update(
                tx,
                set_sql="state = 'running', attempt_count = attempt_count + 1, "
                f"claimed_at = {_CLAIM_INSTANT}, lease_seconds = {JOB_LEASE_SECONDS}, "
                "final_delivery = FALSE, memory_fraction = NULL, rows_written = 0, "
                "inputs = NULL",
                where_sql="id = %s AND submission_count = %s AND state = 'pending'",
                params=(_STATEMENT_CLOCK, _STATEMENT_CLOCK, id, submission_count),
                clock=clock,
            )

        return self._one(f"claiming job {id!r}", _run)

    def progress(
        self,
        id: str,
        *,
        attempt: int,
        rows_written: int,
        rows_estimated: int,
        memory_fraction: float,
    ) -> Job | None:
        """Record progress and renew the lease, `None` when stale."""
        return self._one(
            f"recording progress for job {id!r}",
            lambda tx, clock: _update(
                tx,
                set_sql="rows_written = %s, estimate_rows = %s, memory_fraction = %s, "
                "lease_seconds = CEIL(EXTRACT(EPOCH FROM "
                f"({_NOW} - claimed_at)))::int + {JOB_LEASE_SECONDS}",
                where_sql="id = %s AND state = 'running' AND attempt_count = %s",
                params=(
                    rows_written,
                    rows_estimated,
                    memory_fraction,
                    _STATEMENT_CLOCK,
                    id,
                    attempt,
                ),
                clock=clock,
            ),
        )

    def record_inputs(self, id: str, *, attempt: int, inputs: Mapping[str, object]) -> Job | None:
        """Record the resolved inputs and clear `waiting_on`."""
        return self._one(
            f"recording the inputs of job {id!r}",
            lambda tx, clock: _update(
                tx,
                set_sql="inputs = %s, waiting_on = NULL",
                where_sql="id = %s AND state = 'running' AND attempt_count = %s",
                params=(dict(inputs), _STATEMENT_CLOCK, id, attempt),
                clock=clock,
            ),
        )

    def defer(
        self, id: str, *, attempt: int, waiting_on: str | None, for_swap: bool = False
    ) -> Job | None:
        """`defer_job` in a new transaction."""
        return self._one(
            f"deferring job {id!r}",
            lambda tx, clock: defer_job(
                tx, job_id=id, attempt=attempt, waiting_on=waiting_on, for_swap=for_swap, at=clock
            ),
        )

    def complete(self, id: str, *, attempt: int, version_id: str) -> Job | None:
        return self._one(
            f"completing job {id!r}",
            lambda tx, clock: complete_job(
                tx, job_id=id, attempt=attempt, version_id=version_id, at=clock
            ),
        )

    def fail(self, id: str, *, attempt: int, problem: Mapping[str, object]) -> Job | None:
        return self._one(
            f"failing job {id!r}",
            lambda tx, clock: fail_job(tx, job_id=id, attempt=attempt, problem=problem, at=clock),
        )

    def settle_lapsed(self, id: str, *, attempt: int, new_submission: bool) -> Job | None:
        """Settle a lapsed lease: fail the job as out of memory or interrupted, or return it to
        `pending`. `None` when the lease is live or the attempt stale.
        """
        return self._one(
            f"settling the lapsed lease of job {id!r}",
            lambda tx, clock: self._settle(
                tx, clock, id=id, attempt=attempt, new_submission=new_submission, kinds=self._kinds
            ),
        )

    def hand_off(
        self,
        id: str,
        *,
        attempt: int,
        priority: JobPriority | None = None,
        waiting_on: str | None = None,
        needs: Collection[tuple[str, str]] = (),
    ) -> Job | None:
        """Hand an inline build whose request stopped waiting to the worker, counting no attempt.

        It meets the caps a worker insert meets, and fails at this attempt when over one. `None`
        when stale.
        """

        def _run(tx: Transaction, clock: datetime | None) -> Job | None:
            _lock_backlog(tx)
            current = _fetch_job(
                tx,
                f"SELECT {_COLUMNS}, {_NOW} AS read_at FROM datasets.operation, {_CLOCK} "
                f"WHERE {_V2} AND id = %s AND attempt_count = %s AND state = 'running'",
                (_STATEMENT_CLOCK, id, attempt),
                clock,
            )
            if current is None:
                return None
            try:
                self._check_backlog(tx, clock, options=current.options, already_counted=1)
            except OperationBacklogFull:
                full = GUEST_BACKLOG_FULL if started_for_guest(current.options) else BACKLOG_FULL
                return fail_job(tx, job_id=id, attempt=attempt, problem=full, at=clock)
            needed = _live_job_ids(tx, needs, kind=current.kind, build_rule=current.build_rule)
            if waiting_on is not None:
                needed.append(waiting_on)
            if current.caller is not None and _caller_queue_full(
                tx, current.caller, options=current.options, needed=needed
            ):
                full = GUEST_QUEUE_FULL if started_for_guest(current.options) else CALLER_QUEUE_FULL
                return fail_job(tx, job_id=id, attempt=attempt, problem=full, at=clock)
            return self._settle(
                tx,
                clock,
                id=id,
                attempt=attempt,
                new_submission=True,
                kinds=self._kinds,
                handed_off=True,
                priority=priority,
                waiting_on=waiting_on,
            )

        return self._one(f"handing job {id!r} to the worker", _run)

    def _settle(
        self,
        tx: Transaction,
        clock: datetime | None,
        *,
        id: str,
        attempt: int,
        new_submission: bool,
        kinds: list[str],
        handed_off: bool = False,
        priority: JobPriority | None = None,
        waiting_on: str | None = None,
    ) -> Job | None:
        """The one statement that returns a running job to `pending`, for a lapsed lease or a
        hand-off.
        """
        if handed_off:
            oom_counted, retries, out_of_memory, interrupted = (
                "oom_attempts",
                "TRUE",
                "FALSE",
                "FALSE",
            )
            held, uncounted = "state = 'running'", 1
        else:
            oom_counted, retries, out_of_memory, interrupted = (
                _OOM_COUNTED,
                _RETRIES,
                _OUT_OF_MEMORY,
                _INTERRUPTED,
            )
            held, uncounted = _LAPSED, 0
        moves = f"({retries} AND %s)"
        settled = _update(
            tx,
            set_sql=(
                f"oom_attempts = {oom_counted}, "
                f"state = CASE WHEN {retries} THEN 'pending' ELSE 'failed' END, "
                f"problem = CASE WHEN {out_of_memory} THEN %s::jsonb "
                f"WHEN {interrupted} THEN %s::jsonb END, "
                f"refusal_code = CASE WHEN {out_of_memory} THEN 'too_many_rows' "
                f"WHEN {interrupted} THEN 'service_unavailable' END, "
                f"retryable = CASE WHEN {retries} THEN NULL ELSE {interrupted} END, "
                "claimed_at = NULL, lease_seconds = NULL, final_delivery = NULL, "
                f"memory_fraction = NULL, deferrals = deferrals + {uncounted}, "
                "priority = COALESCE(%s::text, priority), "
                "waiting_on = COALESCE(%s::text, waiting_on), "
                f"submission_count = submission_count + CASE WHEN {moves} THEN 1 ELSE 0 END, "
                f"dispatched_at = CASE WHEN {moves} THEN NULL ELSE dispatched_at END, "
                f"submitted_at = CASE WHEN {moves} THEN {_NOW} ELSE submitted_at END"
            ),
            where_sql=f"id = %s AND attempt_count = %s AND kind = ANY(%s) AND {held}",
            params=(
                json.dumps(TOO_MANY_ROWS),
                json.dumps(BUILD_INTERRUPTED),
                priority,
                waiting_on,
                new_submission,
                new_submission,
                new_submission,
                _STATEMENT_CLOCK,
                id,
                attempt,
                kinds,
            ),
            clock=clock,
        )
        return _check_ended(tx, settled)

    def claim_dispatch_retry(
        self,
        id: str,
        *,
        submission_count: int,
        retry_after: timedelta,
        unclaimed_after: timedelta | None = None,
    ) -> Job | None:
        """Claim the re-dispatch of a queued job, for one caller across instances. A lost create
        keeps its submission, so the create repeats the task name. Pass `unclaimed_after` only
        once the task is known to be gone.
        """
        lost = f"(dispatched_at IS NULL AND updated_at < {now_minus(retry_after.total_seconds())})"
        unclaimed = (
            "FALSE"
            if unclaimed_after is None
            else f"(dispatched_at IS NOT NULL "
            f"AND dispatched_at < {now_minus(unclaimed_after.total_seconds())})"
        )
        moves = "(dispatched_at IS NOT NULL)"
        return self._one(
            f"claiming the re-dispatch of job {id!r}",
            lambda tx, clock: _update(
                tx,
                set_sql=(
                    f"submission_count = submission_count + CASE WHEN {moves} THEN 1 ELSE 0 END, "
                    f"submitted_at = CASE WHEN {moves} THEN {_NOW} ELSE submitted_at END, "
                    "dispatched_at = NULL"
                ),
                where_sql=(
                    "id = %s AND submission_count = %s AND state = 'pending' "
                    f"AND kind = ANY(%s) AND ({lost} OR {unclaimed})"
                ),
                params=(_STATEMENT_CLOCK, id, submission_count, self._kinds),
                clock=clock,
            ),
        )

    def mark_dispatched(self, id: str, *, submission_count: int) -> Job | None:
        """Record that the task create returned, `None` when already recorded or superseded."""
        return self._one(
            f"recording the dispatch of job {id!r}",
            lambda tx, clock: _update(
                tx,
                set_sql=f"dispatched_at = {_NOW}",
                where_sql="id = %s AND submission_count = %s AND dispatched_at IS NULL",
                params=(_STATEMENT_CLOCK, id, submission_count),
                clock=clock,
            ),
        )

    def get(self, id: str) -> Job | None:
        return self._one(
            f"reading job {id!r}",
            lambda tx, clock: _fetch_job(
                tx,
                f"SELECT {_COLUMNS}, {_NOW} AS read_at FROM datasets.operation, {_CLOCK} "
                f"WHERE {_V2} AND id = %s",
                (_STATEMENT_CLOCK, id),
                clock,
            ),
        )

    def waiters(self, id: str) -> list[Job]:
        clock = self._clock()

        def _run() -> list[Job]:
            with phase("pg_job"), self._store.transaction() as tx:
                rows = tx.fetch_all(
                    f"SELECT {_COLUMNS}, {_NOW} AS read_at FROM datasets.operation, {_CLOCK} "
                    f"WHERE {_V2} AND waiting_on = %s AND state = 'pending' "
                    "AND dispatched_at IS NULL ORDER BY updated_at, id",
                    (clock, id),
                )
            return [_job_from_row(row) for row in rows]

        return _guarded(f"listing the jobs waiting on job {id!r}", _run)

    def recoverable_jobs(
        self,
        *,
        retry_after: timedelta,
        limit: int,
        queue: Literal["default", "background"] | None = None,
    ) -> list[Job]:
        """Jobs that `recover` can recover without asking a queue. v1 operations are never listed."""
        lost = f"(dispatched_at IS NULL AND updated_at < {now_minus(retry_after.total_seconds())})"
        return self._list_jobs(
            f"({_LAPSED} OR (state = 'pending' AND {lost})) AND {_on_queue(queue)}",
            limit=limit,
            action="listing the v2 jobs to recover",
        )

    def unclaimed_jobs(
        self, *, limit: int, queue: Literal["default", "background"] | None = None
    ) -> list[Job]:
        """Jobs dispatched long ago and never claimed, least recently asked first."""
        return self._list_jobs(
            f"state = 'pending' AND {_UNCLAIMED} AND {_on_queue(queue)}",
            limit=limit,
            action="listing the unclaimed v2 jobs",
        )

    def note_lookup(self, id: str, *, submission_count: int) -> Job | None:
        """Move the job behind the others in `unclaimed_jobs`. The operation deadline counts from
        `dispatched_at`, which stays.
        """
        return self._one(
            f"recording the task lookup of job {id!r}",
            lambda tx, clock: _update(
                tx,
                set_sql="dispatched_at = dispatched_at",
                where_sql=(
                    "id = %s AND submission_count = %s AND state = 'pending' "
                    "AND dispatched_at IS NOT NULL AND kind = ANY(%s)"
                ),
                params=(_STATEMENT_CLOCK, id, submission_count, self._kinds),
                clock=clock,
            ),
        )

    def _list_jobs(self, where: str, *, limit: int, action: str) -> list[Job]:
        clock = self._clock()

        def _run() -> list[Job]:
            with phase("pg_job"), self._store.transaction() as tx:
                rows = tx.fetch_all(
                    f"SELECT {_COLUMNS}, {_NOW} AS read_at FROM datasets.operation, {_CLOCK} "
                    f"WHERE {_V2} AND kind = ANY(%s) AND {where} "
                    "ORDER BY updated_at, id LIMIT %s",
                    (clock, self._kinds, limit),
                )
            return [_job_from_row(row) for row in rows]

        return _guarded(action, _run)

    def retry_failed_file_jobs(self, *, limit: int) -> list[Job]:
        def _run() -> list[Job]:
            with phase("pg_job"), self._store.transaction() as tx:
                return retry_failed_file_jobs(tx, limit=limit, kinds=self._kinds, at=self._clock())

        return _guarded("restarting the failed v2 file jobs", _run)

    def insert_missing_file_jobs(self, *, limit: int) -> list[Job]:
        def _run() -> list[Job]:
            with phase("pg_job"), self._store.transaction() as tx:
                return insert_missing_file_jobs(
                    tx, limit=limit, kinds=self._kinds, at=self._clock()
                )

        return _guarded("inserting the missing v2 file jobs", _run)


def _joined_job(
    tx: Transaction, clock: datetime | None, *, dataset: str, fingerprint: str
) -> Job | None:
    key = (dataset, fingerprint)
    found = _fetch_job(
        tx,
        f"SELECT {_COLUMNS}, {_NOW} AS read_at FROM datasets.operation, {_CLOCK} "
        f"WHERE dataset = %s AND fingerprint = %s AND {_JOIN_KEY}",
        (_STATEMENT_CLOCK, *key),
        clock,
    )
    if found is not None:
        return found
    return _fetch_job(
        tx,
        f"SELECT {_COLUMNS}, {_NOW} AS read_at FROM datasets.operation, {_CLOCK} "
        "WHERE dataset = %s AND fingerprint = %s AND state = 'failed' "
        f"AND oom_attempts >= {OOM_ATTEMPTS_TO_FAIL} "
        f"AND updated_at >= {now_minus(OOM_REPEAT_WINDOW.total_seconds())} "
        "ORDER BY updated_at DESC LIMIT 1",
        (_STATEMENT_CLOCK, *key),
        clock,
    )


def last_refused_job(
    tx: Transaction, *, dataset: str, mode: str, build_rule: str, within: timedelta
) -> Job | None:
    fingerprint = job_fingerprint(kind="build", dataset=dataset, mode=mode, build_rule=build_rule)
    return _fetch_job(
        tx,
        f"SELECT {_COLUMNS}, {_NOW} AS read_at FROM datasets.operation, {_CLOCK} "
        "WHERE dataset = %s AND fingerprint = %s AND state = 'failed' "
        f"AND resume_state->'{_REFUSED}' IS NOT NULL "
        f"AND updated_at >= {now_minus(within.total_seconds())} "
        "ORDER BY updated_at DESC LIMIT 1",
        (_STATEMENT_CLOCK, dataset, fingerprint),
        None,
    )


def built_lately(
    tx: Transaction, *, dataset: str, mode: str, build_rule: str, within: timedelta
) -> bool:
    row = tx.fetch_one(
        "SELECT state <> 'failed' AND created_at > now() - make_interval(secs => %s) AS built "
        "FROM datasets.operation WHERE dataset = %s AND fingerprint = %s "
        "ORDER BY created_at DESC, id DESC LIMIT 1",
        (
            within.total_seconds(),
            dataset,
            job_fingerprint(kind="build", dataset=dataset, mode=mode, build_rule=build_rule),
        ),
    )
    return row is not None and bool(row["built"])


def failed_lately(
    tx: Transaction,
    *,
    dataset: str,
    mode: str,
    build_rule: str,
    within: timedelta,
    longest: timedelta,
) -> bool:
    """Whether the last caller-less build of the key failed within `within`, doubled for each
    failure in a row up to `longest`. Builds with a caller are not counted, as callers can ask
    many times in one outage.
    """
    row = tx.fetch_one(
        """
        WITH build AS (
            SELECT state, created_at, updated_at FROM datasets.operation
            WHERE dataset = %s AND fingerprint = %s
                AND (state <> 'failed' OR (caller IS NULL AND (problem IS NULL
                    OR NOT problem::jsonb = ANY(%s::text[]::jsonb[]))))
        )
        SELECT count(*) AS failures, extract(epoch FROM now() - max(updated_at)) AS age FROM build
        WHERE created_at > coalesce(
            (SELECT max(created_at) FROM build WHERE state <> 'failed'), '-infinity')
        """,
        (
            dataset,
            job_fingerprint(kind="build", dataset=dataset, mode=mode, build_rule=build_rule),
            [json.dumps(dict(cap)) for cap in _QUEUE_CAPS],
        ),
    )
    failures = cast(int, row["failures"]) if row else 0
    if row is None or not failures:
        return False
    wait = within
    for _ in range(failures - 1):
        wait = min(wait * 2, longest)
    return float(cast(float, row["age"])) < wait.total_seconds()


def _lock_backlog(tx: Transaction) -> None:
    """A second take in one transaction returns at once."""
    tx.execute("SELECT pg_advisory_xact_lock(%s)", (_BACKLOG_LOCK_KEY,))


def _waits_in_background(job: Job) -> bool:
    return job.kind == "build" and job.priority == "background" and job.state == "pending"


def _raise_to_foreground(
    tx: Transaction, clock: datetime | None, job: Job, *, moves_queue: bool
) -> Job | None:
    """Raise a queued background build to `foreground`, `None` when a claim or another call was
    first. With `moves_queue` it takes a new submission, so the background task finds itself
    superseded.
    """
    moves = (
        f", submission_count = submission_count + 1, submitted_at = {_NOW}, dispatched_at = NULL"
        if moves_queue
        else ""
    )
    return _update(
        tx,
        set_sql=f"priority = 'foreground'{moves}",
        where_sql="id = %s AND state = 'pending' AND priority = 'background'",
        params=(_STATEMENT_CLOCK, job.id),
        clock=clock,
    )


def _live_job_ids(
    tx: Transaction, needs: Collection[tuple[str, str]], *, kind: JobKind, build_rule: str
) -> list[str]:
    if not needs:
        return []
    keys = [
        (dataset, job_fingerprint(kind=kind, dataset=dataset, mode=mode, build_rule=build_rule))
        for dataset, mode in needs
    ]
    rows = tx.fetch_all(
        "SELECT id FROM datasets.operation "
        "JOIN unnest(%s::text[], %s::text[]) AS k(d, f) ON dataset = k.d AND fingerprint = k.f "
        f"WHERE {_NON_TERMINAL}",
        ([dataset for dataset, _ in keys], [fingerprint for _, fingerprint in keys]),
    )
    return [cast(str, row["id"]) for row in rows]


def _queued_jobs(tx: Transaction, caller: str, *, needed: Collection[str] = ()) -> int:
    """The queued jobs of `caller`, leaving out `needed` and all they wait on, which the build
    cannot run without.
    """
    row = tx.fetch_one(
        "WITH RECURSIVE needed AS ("
        "SELECT id, waiting_on FROM datasets.operation WHERE id = ANY(%s) "
        "UNION SELECT o.id, o.waiting_on FROM datasets.operation o "
        "JOIN needed n ON o.id = n.waiting_on) "
        "SELECT count(*) AS n FROM datasets.operation "
        f"WHERE {_V2} AND state = 'pending' AND (caller = %s OR options->>'address' = %s) "
        "AND id NOT IN (SELECT id FROM needed)",
        (list(needed), caller, caller),
    )
    return cast(int, row["n"]) if row is not None else 0


def problem_for(job: Job, caller: str | None) -> Mapping[str, object] | None:
    """The failed job's problem as `caller` reads it. A cap's problem reaches only the caller whose
    cap it was.
    """
    problem = job.problem
    if (
        problem is not None
        and (problem.get("cause") == CALLER_QUEUE_FULL["cause"] or problem == GUEST_BACKLOG_FULL)
        and caller != job.caller
    ):
        return JOINED_QUEUE_FULL
    return problem


def _caller_queue_full(
    tx: Transaction, caller: str, *, options: Mapping[str, object], needed: Collection[str]
) -> CallerQueueFull | None:
    """The refusal of a new worker job past the caller's limits. It must run under the backlog lock,
    so that concurrent inserts cannot pass a limit together.
    """
    address = options.get("address")
    keys = [caller] if address is None or address == caller else [caller, str(address)]
    for limit, left_out in ((CALLER_QUEUED_MAX, needed), (CALLER_QUEUED_TOTAL_MAX, ())):
        queued = max(_queued_jobs(tx, key, needed=left_out) for key in keys)
        if queued >= limit:
            return CallerQueueFull(queued=queued, limit=limit)
    return None


__all__ = [
    "BACKLOG_FULL",
    "BUILD_INTERRUPTED",
    "CALLER_QUEUED_MAX",
    "CALLER_QUEUED_TOTAL_MAX",
    "CALLER_QUEUE_FULL",
    "DERIVE_INPUTS_MAX",
    "FILE_KINDS",
    "FILE_MODE_PREFIX",
    "FILE_RESTART_BACKOFF",
    "GUEST_BACKLOG_FULL",
    "GUEST_HEADROOM_SHARE",
    "GUEST_QUEUE_FULL",
    "GUEST_TIER",
    "INTERNAL_ERROR",
    "JOB_ID_PREFIX",
    "JOB_KINDS",
    "JOB_LEASE_SECONDS",
    "JOB_MAX_ATTEMPTS",
    "JOINED_QUEUE_FULL",
    "OOM_ATTEMPTS_TO_FAIL",
    "OOM_MEMORY_FRACTION",
    "OOM_REPEAT_WINDOW",
    "PASS_MODE_PREFIX",
    "QUEUED_REDISPATCH_AFTER",
    "TOO_MANY_ROWS",
    "CallerQueueFull",
    "FileKind",
    "Job",
    "JobKind",
    "JobStore",
    "LiveJobStore",
    "advance_pass",
    "complete_job",
    "fail_job",
    "fail_live_file_jobs",
    "fence_job",
    "file_fingerprint",
    "file_jobs_of",
    "file_restart_at",
    "guest_options",
    "insert_file_job",
    "insert_file_jobs",
    "insert_missing_file_jobs",
    "insert_pass_job",
    "job_fingerprint",
    "new_job_id",
    "pass_cursor",
    "pass_fingerprint",
    "problem_for",
    "ready_in",
    "rebuild_mode",
    "retry_failed_file_jobs",
    "started_for_guest",
]
