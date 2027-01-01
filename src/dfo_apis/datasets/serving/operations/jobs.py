"""`LiveJobStore` keeps v2 jobs in `datasets.operation` (`1003_v2_jobs.sql`).

A v2 job is a row with a `job_` id and a non-NULL `kind`, `dataset` and `fingerprint`. Every
job is a new row. The fingerprint is the join key within the dataset (`job_fingerprint`): the
kind, the mode (`latest`, or `rebuild:` with the named `cv_`) and the build-rule revision.
Input versions are outside it. `create_or_join` returns the non-terminal job of that key when
one exists, and inserts a new row otherwise, so a repeat after a terminal job starts a new one.
The partial unique index `operation_v2_job_join` decides a race: the loser's insert does nothing
and its next read joins the winner's row. The one exception to a new row is a key whose last job
failed out of memory (`oom_attempts` at `OOM_ATTEMPTS_TO_FAIL`) within `OOM_REPEAT_WINDOW`: the
caller gets that failed job, and its problem, with no new build.

Inline and worker builds share one state machine. An inline build inserts its row `running`
at attempt 1, claimed and leased at once, so it takes the join key while it builds. A worker
build inserts its row `pending`, and the worker's delivery claims it (`claim`). Each claim
increments `attempt_count`, the fencing token every later write of the attempt checks. The lease
sits in v1's columns: a claim sets `claimed_at` and `lease_seconds = JOB_LEASE_SECONDS`, and every
progress write sets `lease_seconds` to the whole seconds since `claimed_at` plus
`JOB_LEASE_SECONDS`, so the lease ends `JOB_LEASE_SECONDS` after the last progress write. Every
v2 claim stores `final_delivery` FALSE. v1's lease, abandonment and backlog rules in
`operations.store` therefore read a v2 row with no edit: its renewed lease is live, and a lapsed
one is abandoned by `fail_abandoned_operations` only once the operation deadline has passed,
which leaves the lapse to `settle_lapsed` first. v1's reads by id (`LiveOperationStore.get`)
see v1 rows only, so the v1 operations route answers 404 for a `job_` id.

A lapsed lease is lost progress of unknown cause. `settle_lapsed` counts the lapsed attempt in
`oom_attempts` when its last progress write recorded a `memory_fraction` above
`OOM_MEMORY_FRACTION`. At `OOM_ATTEMPTS_TO_FAIL` counted attempts the job fails with
`TOO_MANY_ROWS`. Otherwise, once `JOB_MAX_ATTEMPTS` attempts have run, it fails with
`BUILD_INTERRUPTED`. Otherwise it returns to `pending` for the next attempt.

A claim whose derived build finds an input's job live in another caller's hands returns the
job to `pending` (`defer`) and runs no attempt. Its claim still increments `attempt_count`,
the fencing token every write checks, so no two claims share a token. `deferrals` counts those
returns, those of a build or file job that a graph release swap refused its bytes, which waits
on no job (`v2_jobs`), and route 8's hand-offs of an inline build to the worker (`hand_off`), and the cap
reads `attempt_count - deferrals`, the attempts that ran. The deferred job records the input's
job in `waiting_on`, which the next claim keeps and `record_inputs` clears.
When that job publishes, fails or completes, its runner dispatches each `pending` job that
waits on it (`waiters`), as does a settle of its lapsed lease that fails it
(`dispatch.claim_and_dispatch_job`, the worker's claim), and the `recover` task's re-dispatch
of a queued job stays the fallback.

A worker job counts against v1's backlog cap (`DATASETS_OPERATION_BACKLOG_MAX`): its insert takes
the v1 backlog lock and counts every live row, v1 and v2, and every v2 row, inline ones
included, is a live row in the counts v1 takes. An inline insert is not refused on the worker
backlog, since it runs in the API. A worker insert for a caller also meets two limits on the
caller's queued jobs (`CallerQueueFull`), counted under the same lock (`_caller_queue_full`):
`CALLER_QUEUED_MAX` on those the new build does not wait on, and `CALLER_QUEUED_TOTAL_MAX` on
all of them. The first leaves out the live jobs of the build's own inputs (`needs`), and any
those wait on in turn (`_queued_jobs`), since the build cannot run without them. The backlog
count leaves out none. Only an insert meets the caps: a request that joins a live job is never
refused by them, and a worker request reads its key again once it has the lock, so one that
lost the race to a same-key insert joins that job. The hand-off of an inline job to the worker
(`hand_off`) meets the same caps by the same counts, and fails the job at its attempt when it
is over one. Jobs started for anonymous callers (`guest_options`) share half of the backlog, counted in builds alone: an
insert or a hand-off of one is refused unless `1 / GUEST_HEADROOM_SHARE` of the places stay
free. Builds at `background` priority of no caller, which no request waits for, take at most
`1 / UPKEEP_SHARE` of the places, so some are left for both kinds of caller, and the last of those
is kept for the checks of stored versions (`rebuild_mode`). An anonymous caller's queued jobs also count by its address, whichever subjects they were
asked under. The caller's limits are the starting caller's, so a job failed at it reads as that
caller's `429` to that caller alone, and as a retryable `503` to any caller that joined it
(`problem_for`). A queued job makes v1's move facts sweep yield (`foreground_waiting`) only at
`foreground` priority.

A build asked at `background` priority goes to the background queue, which dispatches one task
at a time (`dispatch.job_queue`). A `foreground` request that joins such a build while it is
still queued raises it to `foreground` (`create_or_join`, and `join_live`, which joins and
never inserts). When background builds have a separate queue, the raise also moves the build
to a new submission with no recorded dispatch, so
the caller dispatches it on the default queue and the background queue's task finds itself
superseded. When both priorities share the default queue, the build keeps its submission and
its queued task.

A file job prepares one file of a published version: kind `xlsx` or `bundle`, inserted
`pending` by the publication transaction (`insert_file_jobs`) with the fingerprint
`<cv>:<kind>` (`file_fingerprint`), so the join index admits one live row per version and
kind and a repeat publication of the version finds it. Only publication and the `recover`
task create or restart file jobs: `recover` starts again the newest failed job of a file when
its problem has action `retry` and it ran fewer than `JOB_MAX_ATTEMPTS` attempts
(`retry_failed_file_jobs`), and inserts one for a file of a live version that has no file job
at all, or whose newest job failed with action `retry` at `JOB_MAX_ATTEMPTS` attempts at least
`FILE_RESTART_BACKOFF` ago (`insert_missing_file_jobs`). Both write a file job only for a
file its version can make (`v2_versions.can_make`). A file job's
mode is `file:<cv>`. It has no caller and
`background` priority, and v1's backlog count leaves it out (`store.live_at`), so it stays out
of the caller cap, the backlog cap and `foreground_waiting`. The worker claims it,
renews its lease and fences its writes exactly as a build's, and the recovery of a lapsed or
lost row is the same.
A takedown fails the live file jobs of each version it withdraws, whatever their attempt
(`fail_live_file_jobs`), so nothing is left to retry.

A pass job moves the live share slots over a dataset to a version: kind `pass`, mode and
fingerprint `pass:<cv>` (`pass_fingerprint`), no caller and `background` priority, so like a file
job it stays out of v1's backlog count, the caller cap and `foreground_waiting`, and its task
goes to the default queue. `insert_pass_job` inserts it `pending` through the join index, one
live row per dataset and target version. A live row found there keeps its id and moves its
`pass_cursor`, the last `datasets.hold` id the pass finished, back to the insert's `rewind_to`
when that is lower, so the pass visits the `hold` rows from there again. A claim leaves
`pass_cursor` alone, so the next attempt resumes where the last stopped. `advance_pass` writes the
cursor after each batch and renews the lease, fenced on the attempt, and keeps a cursor an
insert moved back meanwhile, which the runner then resumes from. A `component_pass` attempt that
finds the graph down for its label reads returns its job to `pending` with no `waiting_on`
(`defer_job`), using no attempt, and the `recover` task's re-dispatch of a queued job with no
recorded dispatch runs it again, so an outage of any length leaves the job queued.

A store changes the state of a job only when the job's kind is one it names (`kinds`, by default
`JOB_KINDS`): its claims, settles, re-dispatches, file-job restarts and inserts filter on it, and a
worker claims with the kinds it has a runner for. Its reads take every kind. A row of a kind a
later release added, left by a rollback, therefore waits `pending` and untouched until an image
that names its kind claims it.

Every statement reads the store's clock as `operations.store` does (`_CLOCK`): the database's
clock, or the instant a test store passes.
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

# Every kind of job this code runs, recovers or settles. A `LiveJobStore` changes the state of
# a job of these kinds alone, so a row of a kind a later release added waits `pending` for an
# image that names it.
JOB_KINDS: tuple[JobKind, ...] = ("build", "xlsx", "bundle", "pass", "component_pass")

# The files the worker prepares after publication, one file job each.
FILE_KINDS: tuple[FileKind, ...] = ("xlsx", "bundle")
FILE_MODE_PREFIX = "file:"

# The mode and fingerprint prefix of a pass job.
PASS_MODE_PREFIX = "pass:"
COMPONENT_PASS_MODE_PREFIX = "component_pass:"

# A claim's lease, renewed by every progress write to this many seconds past it.
JOB_LEASE_SECONDS = 120

# Attempts a job runs before a lapse fails it with `BUILD_INTERRUPTED`.
JOB_MAX_ATTEMPTS = 3

# How long after a file job fails with action `retry` at `JOB_MAX_ATTEMPTS` attempts the
# `recover` task inserts a fresh job for its file. A file whose preparation fails on every
# attempt then runs at most `JOB_MAX_ATTEMPTS` attempts a day, and one stopped by an outage
# that outlasted its attempts is prepared within a day of the last.
FILE_RESTART_BACKOFF = timedelta(days=1)

# A lapsed attempt counts as out of memory when its last progress write recorded more than
# this fraction of the instance memory limit, and this many counted attempts fail the job.
OOM_MEMORY_FRACTION = 0.85
OOM_ATTEMPTS_TO_FAIL = 2

# How long a key whose job failed out of memory answers that job without a new build.
OOM_REPEAT_WINDOW = timedelta(hours=24)

# How long a dispatched job waits unclaimed before the `recover` task asks the queue whether its
# task still exists (`dispatch.recover_jobs`).
QUEUED_REDISPATCH_AFTER = timedelta(minutes=10)

# How long a `hold` row may wait for its version's `kept_at` before the `recover` task
# finishes the keep (`dfo_apis.datasets.serving.builds.keeping.recover_keeps`).
KEEP_RETRY_AFTER = timedelta(minutes=10)

# Queued jobs one caller may have, besides those a new build of the caller's waits on.
CALLER_QUEUED_MAX = 4

# The most inputs a derived definition may name, and the most steps it may have.
DERIVE_INPUTS_MAX = input_bounds()["derive_inputs"]
DERIVE_STEPS_MAX = input_bounds()["derive_steps"]

# Queued jobs one caller may have in all, those a new build waits on included: a derived build
# and the most inputs it may name. A deeper tree whose builds are all asked for can need more,
# and its last build is then refused until some have started.
CALLER_QUEUED_TOTAL_MAX = DERIVE_INPUTS_MAX + 1


# A worker job for an anonymous caller leaves `1 / GUEST_HEADROOM_SHARE` of the backlog free, so
# the builds of other callers and the repairs of stored versions still find a place.
GUEST_HEADROOM_SHARE = 2

# `1 / UPKEEP_SHARE` of the backlog is the most that `background` builds of no caller take: the
# refresh of live datasets, and the repairs and checks of stored versions. It is below the guests'
# share, which counts these builds too. One of two places or more is kept for the checks, so that
# they go on while live datasets are due.
UPKEEP_SHARE = 4

GUEST_TIER = "anonymous"


def guest_options(address: str | None) -> Mapping[str, object]:
    """The options (`Job.options`) of a build job inserted for an anonymous caller, and of the
    input jobs its build inserts. `address` is the key of the caller's address where its caller
    key is a token's subject. Each worker attempt of a derived one is held to that caller's
    limits (`v2_jobs`), and an inline attempt to the synchronous budget."""
    return {"tier": GUEST_TIER} | ({} if address is None else {"address": address})


def started_for_guest(options: Mapping[str, object]) -> bool:
    """Whether `options` are those of a job inserted for an anonymous caller."""
    return options.get("tier") == GUEST_TIER


class CallerQueueFull(Exception):
    """Raised when a worker job would be inserted for a caller at `CALLER_QUEUED_MAX` or
    `CALLER_QUEUED_TOTAL_MAX`, `limit` being the one met by `queued` jobs. A request that joins
    a live job never raises it."""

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

# The problem bodies the store writes itself. The route adds `type`, `title` and `trace_id`.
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
# The problems a hand-off fails an inline job with when the worker job it would become meets a
# cap `create_or_join` checks: what route 8 answers for the same cap at a worker insert.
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
# `CALLER_QUEUE_FULL` as an anonymous caller reads it, whose queued jobs count by its address.
GUEST_QUEUE_FULL: Mapping[str, object] = {
    **CALLER_QUEUE_FULL,
    "detail": f"{CALLER_QUEUE_FULL['detail']} Builds asked for from the same network without "
    "signing in count together.",
}
_QUEUE_CAPS = (BACKLOG_FULL, GUEST_BACKLOG_FULL, CALLER_QUEUE_FULL, GUEST_QUEUE_FULL)
# The problem of a job failed at a cap of its own caller (`CALLER_QUEUE_FULL`,
# `GUEST_QUEUE_FULL`, `GUEST_BACKLOG_FULL`) as any other caller reads it (`problem_for`): a retry
# by another caller inserts a build of its own.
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

# Selects only v2 rows, so no statement here reads or writes a v1 operation.
_V2 = "kind IS NOT NULL"

_LEASE_END = "claimed_at + make_interval(secs => lease_seconds)"
_LAPSED = f"(state = 'running' AND {_LEASE_END} < {_NOW})"
# The rows whose task `dispatch.job_queue` sends to the background queue: builds at
# `background` priority. Every other row's task goes to the default queue, a build with no
# priority included.
_ON_BACKGROUND_QUEUE = "(kind = 'build' AND priority IS NOT DISTINCT FROM 'background')"


def _on_queue(queue: Literal["default", "background"] | None) -> str:
    """The rows whose task `dispatch.job_queue` sends to `queue`, or every row for `None`."""
    return {
        None: "TRUE",
        "background": _ON_BACKGROUND_QUEUE,
        "default": f"NOT {_ON_BACKGROUND_QUEUE}",
    }[queue]


# A dispatch more than `QUEUED_REDISPATCH_AFTER` ago that no delivery claimed, on a queued row.
_UNCLAIMED = (
    f"(dispatched_at IS NOT NULL "
    f"AND dispatched_at < {now_minus(QUEUED_REDISPATCH_AFTER.total_seconds())})"
)

# `oom_attempts` once the lapsed attempt is counted, read from the row before the update.
# `memory_fraction` is `real`, so the threshold is compared at `real` precision too: a stored 0.85
# widened to double reads 0.8500000238, above a double 0.85.
_OOM_COUNTED = (
    f"(oom_attempts + CASE WHEN COALESCE(memory_fraction, 0) > {OOM_MEMORY_FRACTION}::real "
    "THEN 1 ELSE 0 END)"
)
_OUT_OF_MEMORY = f"({_OOM_COUNTED} >= {OOM_ATTEMPTS_TO_FAIL})"
# The attempts that ran: every claim but those a deferral returned to the queue.
_ATTEMPTS_RUN = "(attempt_count - deferrals)"
_INTERRUPTED = f"(NOT {_OUT_OF_MEMORY} AND {_ATTEMPTS_RUN} >= {JOB_MAX_ATTEMPTS})"
_RETRIES = f"(NOT {_OUT_OF_MEMORY} AND {_ATTEMPTS_RUN} < {JOB_MAX_ATTEMPTS})"

_NON_TERMINAL = "state IN ('pending', 'running')"
_JOIN_KEY = f"fingerprint IS NOT NULL AND {_NON_TERMINAL}"

# `resume_state` after one more deferral for a release swap. Nothing but a restart of a failed
# file job clears it, so the instant of the first deferral outlives each claim and submission.
_SWAP_DEFERRED = (
    "jsonb_build_object("
    "'swap_deferrals', COALESCE((resume_state->>'swap_deferrals')::integer, 0) + 1, "
    f"'swap_deferred_since', COALESCE(resume_state->'swap_deferred_since', to_jsonb({_NOW})))"
)

# The key of `resume_state` with what a refused build had read (`Job.refused`).
_REFUSED = "refused"

# Stands for `_CLOCK`'s parameter in a statement's parameter list.
_STATEMENT_CLOCK = object()

# Crockford's base32, as a ULID writes it.
_BASE32 = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


def new_job_id() -> str:
    """`job_` and a ULID: 48 bits of Unix milliseconds and 80 random bits, so ids sort by
    creation."""
    value = (time.time_ns() // 1_000_000) << 80 | secrets.randbits(80)
    chars = [_BASE32[(value >> shift) & 31] for shift in range(125, -1, -5)]
    return JOB_ID_PREFIX + "".join(chars)


def rebuild_mode(version_id: str) -> str:
    """The mode of a `rebuild=cv_...` request."""
    return f"{REBUILD_MODE_PREFIX}{version_id}"


def job_fingerprint(*, kind: JobKind, dataset: str, mode: str, build_rule: str) -> str:
    """The join key of a job within `dataset`: the SHA-256 of the canonical JSON of the kind,
    the dataset, the mode and the build-rule revision. Raises `ValueError` for a mode other
    than `latest` or `rebuild:cv_...`."""
    if mode != "latest" and not _REBUILD_MODE.fullmatch(mode):
        raise ValueError(f"{mode!r} is not a job mode")
    canonical = json.dumps(
        {"kind": kind, "dataset": dataset, "mode": mode, "build_rule": build_rule},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


# Of 856 files the v2 environment wrote, 839 were ready within 5 s of their version, and the
# slowest, which waited for a worker to start, in 45 s.
_FILE_COLD_START = timedelta(seconds=50)


def ready_in(job: Job) -> int:
    """The seconds a caller waits before asking again for what `job` makes: 3 once a worker
    has claimed it, 8 while it is queued. Route 8's `ready_in` of a pending file, route 11's
    `Retry-After` for it and a `202`'s `Retry-After` all read it.

    A file job that is queued for longer than those 8 s waits for a worker to start, so its wait is
    what is left of `_FILE_COLD_START`. A client that retries twice, the SDKs' default, then gets
    the file."""
    if job.state == "running":
        return 3
    queued = job.read_at - job.submitted_at
    if job.file_version is None or queued < timedelta(seconds=8):
        return 8
    return max(8, math.ceil((_FILE_COLD_START - queued).total_seconds()))


def file_fingerprint(*, version_id: str, kind: FileKind) -> str:
    """The join key of the file job that prepares `version_id`'s `kind` file."""
    return f"{version_id}:{kind}"


def pass_fingerprint(version_id: str, *, kind: PassKind = "pass") -> str:
    """The join key, and the mode, of the pass job that moves a dataset's live share slots to
    `version_id`."""
    prefix = PASS_MODE_PREFIX if kind == "pass" else COMPONENT_PASS_MODE_PREFIX
    return prefix + version_id


@dataclass(frozen=True)
class Job:
    """One v2 job row.

    `state` is the row's v1 state and `status` the job's v2 status. `mode` and `build_rule`
    are what the job builds, `estimate.rows` the rows the latest progress write estimated, and
    `memory_fraction` the instance memory that write recorded. `inputs` are the input versions
    the current attempt resolved. `problem` is the body a failed job ends with, `INTERNAL_ERROR`
    on a job v1's abandonment failed. `result_version` is the `cv_` a
    succeeded job published. `deferrals` counts the claims `defer` returned to the queue and
    the inline attempts route 8 handed to the worker (`LiveJobStore.hand_off`), and
    `waiting_on` is the job a deferred job waits on, kept through the next claim so the resumed
    attempt can read that job's outcome, and cleared when the attempt records its inputs
    (`record_inputs`). `options` is the JSON object the insert stored: for a build started for
    an anonymous caller, `guest_options`, and empty for any other. A later joiner of any tier
    leaves it as it is. `swap_deferrals` counts the deferrals for a release swap, or of a file job for
    want of memory, and
    `swap_deferred_since` is when the first of them was (`defer_job`). `refused` is what a build had
    read when it was refused (`builds.refused_reads.RefusedRead`). `read_at` is the store's clock at the statement that returned the
    row."""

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
        """The `cv_` a file job prepares a file of, `None` for a build."""
        if not self.mode.startswith(FILE_MODE_PREFIX):
            return None
        return self.mode.removeprefix(FILE_MODE_PREFIX)

    @property
    def pass_version(self) -> str | None:
        """The `cv_` a pass job moves the live share slots to, `None` for any other job."""
        if self.kind == "pass":
            return self.mode.removeprefix(PASS_MODE_PREFIX)
        if self.kind == "component_pass":
            return self.mode.removeprefix(COMPONENT_PASS_MODE_PREFIX)
        return None

    def lease_lapsed(self, now: datetime) -> bool:
        """Whether this is a `running` job whose lease ended before `now`."""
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
    """The stored problem. A failed row with none was failed by v1's abandonment, which
    writes `internal_error` alone."""
    stored = cast("Mapping[str, object] | None", row["problem"])
    if stored is None and row["state"] == "failed":
        return INTERNAL_ERROR
    return stored


def _fetch_job(
    tx: Transaction, sql: str, params: tuple[object, ...], clock: datetime | None
) -> Job | None:
    """Runs one statement that reads `_CLOCK` and returns at most one job row with `read_at`."""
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
    """One update of a v2 row that stamps `updated_at` with the statement's instant and
    returns the row. `params` fill `set_sql`, then `_CLOCK`, then `where_sql`, and include
    `_STATEMENT_CLOCK` in `_CLOCK`'s place."""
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
    """Marks a running job of this attempt `done` with the `cv_` it published, inside the
    caller's transaction, so the publication transaction fences on the attempt. Returns `None`
    when the attempt is stale or the job left `running`. `at` replaces the database clock in
    tests."""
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
    """Record how `job` ended on the stored version it was to give again
    (`amounts_check.record_unmade_check`), and return it. Every statement that ends a build passes
    its job here, in its own transaction, and the sweep past the operation deadline writes the same record
    (`store.fail_abandoned_operations`). One that gave the version again published its record."""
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
    """Locks a running job of this attempt until the caller's transaction ends and returns
    it, or returns `None` when the attempt is stale or the job left `running`. A publication
    takes it first, so a claim of the next attempt waits for the publication to commit and
    then finds the job terminal."""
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
    """Fails a running job of this attempt with the problem body the synchronous call would
    answer, inside the caller's transaction. `refused` is what the build had read, kept on the row
    (`Job.refused`). Returns `None` when the attempt is stale or the job left `running`. `at`
    replaces the database clock in tests."""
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
    """Returns a running job of this attempt to `pending` on a new submission with no recorded
    dispatch, its lease and inputs cleared, inside the caller's transaction. The attempt counts
    in `deferrals`, so it uses none of `JOB_MAX_ATTEMPTS`, and `attempt_count` keeps its value,
    so a later claim takes a new token. `waiting_on` names the job whose finish dispatches it
    (`LiveJobStore.waiters`). Without one, the `recover` task's re-dispatch of a queued job
    with no recorded dispatch (`dispatch.claim_and_dispatch_job`) dispatches it once
    `ENQUEUE_RECOVERY_SECONDS` have passed. `for_swap` says a release swap, or for a file job a full ledger, caused the deferral, and
    `resume_state` keeps the count of those and the instant of the first (`Job.swap_deferrals`, `Job.swap_deferred_since`). Returns `None` when the attempt is stale or
    the job left `running`. `at` replaces the database clock in tests."""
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
    """Inserts a `pending` file job for each of `FILE_KINDS` whose source files the row of
    `version_id` records (`v2_versions.can_make_sql`), inside the publication transaction, and
    returns every live file job of those kinds: the ones this call inserted and any a concurrent or
    earlier publication left live. A version kept from a pinned frame records no named Parquet and
    no codebook, so it gets no file job until its row records them. `at` replaces the database clock
    in tests."""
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
    """Inserts a `pending` job for `version_id`'s `kind` file through the join index and
    returns the version's live job of that kind: the one inserted, or the one already live,
    which the index keeps the insert from duplicating. `None` only when a concurrent
    transaction ended that live row between the insert and the read. `at` replaces the
    database clock in tests."""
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
    """Inserts a `pending` pass job moving `dataset`'s live share slots to `version_id`
    through the join index, inside the caller's transaction, and returns the live job of that
    key: the one inserted, at `pass_cursor` `rewind_to`, or the one already live, whose
    `pass_cursor` moves back to `rewind_to` when that is lower. `at` replaces the database
    clock in tests."""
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
    # The upsert returns the inserted row or the live one it updated.
    assert found is not None
    return found


def pass_cursor(tx: Transaction, job_id: str) -> int:
    """The last `datasets.hold` id the pass job `job_id` finished, 0 before the first."""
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
    """Moves a running pass job of this attempt from `expected` to `cursor` and renews its
    lease to `JOB_LEASE_SECONDS` from now. Returns the cursor the row has afterwards:
    `cursor`, or the lower one an insert moved it back to since the attempt read `expected`
    (`insert_pass_job`), from which the attempt goes on. Returns `None` when the attempt is
    stale or the job left `running`. `at` replaces the database clock in tests."""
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
    """The newest file job of each kind of `version_id`, by kind. A kind with no row is
    left out."""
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
    """Fails every `pending` or `running` file job of `version_id` with `problem`, whatever its
    attempt, inside the caller's transaction, and returns their ids, sorted. A running attempt
    then finds its job failed and records nothing (`fence_job`). `at` replaces the database
    clock in tests."""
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


def recover_retries(job: Job) -> bool:
    """Whether the `recover` task starts `job` again (`retry_failed_file_jobs`) once it is the
    newest failed job of its file: its problem has action `retry` and it ran fewer than
    `JOB_MAX_ATTEMPTS` attempts, its deferrals left out. A failed row with no problem counts as `INTERNAL_ERROR`, as
    `Job.problem` reads it."""
    return _failed_for_retry(job) and _attempts_run(job) < JOB_MAX_ATTEMPTS


def file_restart_at(job: Job) -> datetime | None:
    """When the `recover` task may next prepare the file whose newest job is the failed `job`:
    from its last update for a job it starts again (`recover_retries`), `FILE_RESTART_BACKOFF`
    after it for one that failed with action `retry` at `JOB_MAX_ATTEMPTS` attempts, which
    `insert_missing_file_jobs` replaces, and `None` for one that failed for good."""
    if not _failed_for_retry(job):
        return None
    if _attempts_run(job) < JOB_MAX_ATTEMPTS:
        return job.updated_at
    return job.updated_at + FILE_RESTART_BACKOFF


def _attempts_run(job: Job) -> int:
    """`_ATTEMPTS_RUN` of a job already read."""
    return job.attempt_count - job.deferrals


def _failed_for_retry(job: Job) -> bool:
    return job.status == "failed" and (job.problem or {}).get("action") == "retry"


def _file_wanted(version: str, kind: str) -> str:
    """The SQL condition that the `kind` file of the version whose id is `version` is wanted:
    the version is stored, unexpired on `_CLOCK` and not withdrawn
    (`v2_versions.withdrawn_condition`), can make the file (`v2_versions.can_make`) and has not
    recorded it."""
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
    """Returns up to `limit` failed file jobs of `kinds` to `pending`, oldest update first,
    inside the caller's transaction, and returns them: each the newest job of its file, failed
    as `recover_retries` describes, of a file its version still wants. Each moves to a new
    submission with no recorded dispatch, so its next task takes a new name and a delivery of
    an earlier submission claims nothing. Its attempt count stays, so `JOB_MAX_ATTEMPTS` bounds
    the attempts across every reset, and its swap deferrals start again. `at` replaces the database clock in tests."""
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
    """Inserts a `pending` file job (`insert_file_job`) for up to `limit` files, oldest version
    first, inside the caller's transaction, and returns the live jobs: each a file of
    `FILE_KINDS` among `kinds` the version is due, as `retry_failed_file_jobs` reads it, that has no file job
    at all, such as one of a version published before its file jobs existed, or whose newest
    job failed with action `retry` at `JOB_MAX_ATTEMPTS` attempts at least
    `FILE_RESTART_BACKOFF` ago (`file_restart_at`). The fresh job starts a new attempt count.
    A file whose newest job failed for good keeps that job, so its refusal stands. `at`
    replaces the database clock in tests."""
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
    """What a job's runner and the worker route call on the store."""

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
        """Uses `backlog_max` and `deadline_seconds`, else the caller's settings, else the
        environment's, the values `LiveOperationStore` reads. `kinds` are the job kinds whose
        rows the store claims, settles, re-dispatches, restarts and inserts. `now` replaces the
        database clock in tests.

        `background_queue` says whether background builds have a separate queue
        (`DFO_TASKS_BACKGROUND_QUEUE`), so that a foreground join moves a raised build to a new
        submission (`create_or_join`). Unset, it comes from the settings the store reads, and
        is `True` when the caller gives both numbers and no settings."""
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
        def _run() -> Job | None:
            with phase("pg_job"), self._store.transaction() as tx:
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
        """Returns the non-terminal job of this key, or inserts a new one, with whether this
        call wrote it for the caller to start or dispatch. An inline job starts `running` at
        attempt 1 under this call's lease. A `foreground` call that finds a queued build at
        `background` priority raises it to `foreground` (`_raise_to_foreground`) and counts as
        a write. A worker job starts `pending` with no dispatch, and its insert raises
        `OperationBacklogFull` when the live rows reach the backlog cap, or the share of it of a
        guest (`guest_options`) or of a `background` build with no `caller`, and `CallerQueueFull` when `caller` is at a limit of `_caller_queue_full`. `needs` is the dataset and mode of
        each input build the new one may wait on. A key whose last job failed out of memory
        within `OOM_REPEAT_WINDOW` returns that job. A new row stores `options`. A joined row keeps the `options` it has."""
        fingerprint = job_fingerprint(kind=kind, dataset=dataset, mode=mode, build_rule=build_rule)

        # `_guarded` wraps every exception but `OperationBacklogFull`, so the caller cap's
        # refusal comes back as a value and is raised past it.
        def _run() -> tuple[Job, bool] | CallerQueueFull | None:
            with phase("pg_job"), self._store.transaction() as tx:
                clock = self._clock()
                for _ in range(3):
                    found = _joined_job(tx, clock, dataset=dataset, fingerprint=fingerprint)
                    if found is None and not inline:
                        # Worker inserts keep the backlog lock until their commit, so a same-key
                        # insert that took the lock first is visible to this second read,
                        # which joins it before either cap is counted.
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
        """What `create_or_join` returns for a key with a job, written by the same join: the
        non-terminal job of the key, else its job that failed out of memory within
        `OOM_REPEAT_WINDOW`, raised to `foreground` as `create_or_join` raises it, with whether
        this call raised it. `None` when the key has no such job: this call never inserts."""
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
        """`found`, joined at `priority`: a `foreground` join of a queued background build
        raises it (`_raise_to_foreground`), and the raise counts as a write."""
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
        """Raises `OperationBacklogFull` at the cap, under the backlog lock (`_lock_backlog`),
        which the caller has already taken. `already_counted` live rows are the caller's own
        and are left out of the count, each a build. A job of `options` started for an anonymous
        caller also leaves `1 / GUEST_HEADROOM_SHARE` of the places free of builds. Other live
        rows, such as the checks v1 queues itself, do not count towards that share. `upkeep` is the
        mode of a build at `background` priority of no caller. It is refused once its kind has
        `1 / UPKEEP_SHARE` of the places, or one where that is less, and a `latest` build once those
        of its mode have all but one of them."""
        live = live_at(
            _NOW,
            now_minus(UNTRACKED_LEASE.total_seconds()),
            now_minus(self._deadline_seconds),
        )
        row = tx.fetch_one(
            "SELECT count(*) AS n, count(*) FILTER (WHERE kind = 'build') AS builds, "
            "count(*) FILTER (WHERE kind = 'build' AND caller IS NULL "
            "AND priority = 'background') AS upkeep, count(*) FILTER (WHERE kind = 'build' "
            "AND caller IS NULL AND priority = 'background' "
            "AND request_identity->>'mode' = 'latest') AS latest "
            f"FROM datasets.operation, {_CLOCK} WHERE {live}",
            (clock,),
        )
        assert row is not None
        in_flight = cast(int, row["n"]) - already_counted
        builds = cast(int, row["builds"]) - already_counted
        headroom = self._backlog_max // GUEST_HEADROOM_SHARE
        share = max(1, self._backlog_max // UPKEEP_SHARE)
        if (
            in_flight >= self._backlog_max
            or (started_for_guest(options) and builds + headroom >= self._backlog_max)
            or (upkeep is not None and cast(int, row["upkeep"]) >= share)
            or (upkeep == "latest" and cast(int, row["latest"]) >= max(1, share - 1))
        ):
            raise OperationBacklogFull(in_flight=in_flight, limit=self._backlog_max)

    def upkeep_waits(self, *, check: bool = False) -> bool:
        """Whether a `background` build of no caller would find no place, a `check` of a stored
        version or else a `latest` build (`_check_backlog`). The insert checks again under the
        backlog lock."""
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
        """Inserts the job with `options`, or returns `None` when a concurrent insert of the key
        committed first. An inline job is inserted claimed: `running`, attempt 1, leased now."""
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
        """Claims a job of `kinds`, else of the store's kinds, for this submission's delivery:
        a `pending` one, or a `running` one whose lease lapsed, which `settle_lapsed` settles
        first. Increments the fencing token and starts the lease. Returns `None` for an unknown
        or terminal job, a job of another kind, another submission, a live lease, or a lapse
        that failed the job."""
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
        """Records the attempt's progress and the instance's memory use over its limit, and
        renews the lease to `JOB_LEASE_SECONDS` from now. Returns `None` when the attempt is
        stale or the job left `running`."""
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
        """Records the input versions this attempt resolved and clears `waiting_on`, since the
        attempt has read past the job it waited on. Returns `None` when the attempt is stale or
        the job left `running`."""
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
        """`defer_job` in a new transaction, for an attempt that found the job `waiting_on`
        running elsewhere, or `for_swap` for one that was refused its memory, which its caller
        dispatches. The finish of `waiting_on` dispatches the job (`waiters`), and the
        re-dispatch of a queued job whose create was lost (`dispatch.claim_and_dispatch_job`,
        the `recover` task) does once `ENQUEUE_RECOVERY_SECONDS` have passed."""
        return self._one(
            f"deferring job {id!r}",
            lambda tx, clock: defer_job(
                tx, job_id=id, attempt=attempt, waiting_on=waiting_on, for_swap=for_swap, at=clock
            ),
        )

    def complete(self, id: str, *, attempt: int, version_id: str) -> Job | None:
        """`complete_job` in a new transaction."""
        return self._one(
            f"completing job {id!r}",
            lambda tx, clock: complete_job(
                tx, job_id=id, attempt=attempt, version_id=version_id, at=clock
            ),
        )

    def fail(self, id: str, *, attempt: int, problem: Mapping[str, object]) -> Job | None:
        """`fail_job` in a new transaction."""
        return self._one(
            f"failing job {id!r}",
            lambda tx, clock: fail_job(tx, job_id=id, attempt=attempt, problem=problem, at=clock),
        )

    def settle_lapsed(self, id: str, *, attempt: int, new_submission: bool) -> Job | None:
        """Settles a running job of this attempt whose lease lapsed: counts the attempt in
        `oom_attempts` when its last progress recorded memory above `OOM_MEMORY_FRACTION`, then
        fails the job with `TOO_MANY_ROWS` at `OOM_ATTEMPTS_TO_FAIL`, or with
        `BUILD_INTERRUPTED` after `JOB_MAX_ATTEMPTS` attempts, and otherwise returns it to
        `pending`. With `new_submission` a pending job moves to a new submission with no
        recorded dispatch, so its next task takes a new name. Returns `None` when the lease
        is live, the attempt stale, the job not `running` or of a kind the store leaves."""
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
        """Returns a running job of this attempt to `pending` on a new submission with no
        recorded dispatch, live lease or lapsed, for the worker to run: the hand-off of an
        inline build whose request stopped waiting for it. It is `settle_lapsed`'s statement
        with the attempt left uncounted: it counts in `deferrals`, so it uses none of
        `JOB_MAX_ATTEMPTS`, and adds nothing to `oom_attempts`. With `priority` the job takes
        that priority, so its task goes to that priority's queue (`dispatch.job_queue`). With
        `waiting_on` it waits on that job, whose finish dispatches it, as `defer` has it wait.

        The job meets the caps a worker insert meets (`create_or_join`), under the same backlog
        lock: with the live rows other than itself at the backlog cap it fails at this attempt
        with `BACKLOG_FULL`, or a guest's job at its share with `GUEST_BACKLOG_FULL`, and with its caller at a limit of `_caller_queue_full` with
        `CALLER_QUEUE_FULL`, the problems route 8 answers for those caps. `needs` is as
        `create_or_join` takes it, and `waiting_on` counts as one of its jobs. Returns the job as
        the statement left it, or `None` when the attempt is stale or the job left `running`."""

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
                # The running job is one of the live rows the cap counts.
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
        """The one statement that returns a running attempt's job to `pending`, for one of two
        causes: its lease lapsed, which counts the attempt and may fail the job
        (`settle_lapsed`), or route 8 handed it to the worker, which counts no attempt and
        always returns it (`hand_off`)."""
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
        """Claims the re-dispatch of a queued job of this submission and of the store's kinds,
        for one caller across instances: one with no recorded dispatch whose `updated_at` is
        more than `retry_after` old, whose task create was lost, keeps its submission, so the
        create repeats the task's name. With `unclaimed_after`, one dispatched more than that
        long ago and never claimed moves to a new submission with no recorded dispatch, so its
        next task takes a new name. `dispatch.recover_jobs` passes it only once it found the
        task gone from its queue. Returns the row when this call claimed it, else `None`."""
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
        """Records that this submission's task create returned. Returns `None` when the job
        already records a dispatch or moved to another submission."""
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
        """Returns the job in any state, or `None` for an id that names no job."""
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
        """The `pending` jobs that wait on the job `id` (`defer`) with no recorded dispatch,
        oldest update first."""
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
        """Up to `limit` jobs of the store's kinds, oldest update first, that
        `dispatch.recover_jobs` recovers without asking a queue: a `running` job whose lease
        lapsed, and a queued job with no recorded dispatch whose `updated_at` is more than
        `retry_after` old, whose task goes to `queue` (`dispatch.job_queue`) when one is named.
        v1 operations are never listed."""
        lost = f"(dispatched_at IS NULL AND updated_at < {now_minus(retry_after.total_seconds())})"
        return self._list_jobs(
            f"({_LAPSED} OR (state = 'pending' AND {lost})) AND {_on_queue(queue)}",
            limit=limit,
            action="listing the v2 jobs to recover",
        )

    def unclaimed_jobs(
        self, *, limit: int, queue: Literal["default", "background"] | None = None
    ) -> list[Job]:
        """Up to `limit` queued jobs of the store's kinds dispatched more than
        `QUEUED_REDISPATCH_AFTER` ago and never claimed, whose task goes to `queue`
        (`dispatch.job_queue`) when one is named: the jobs `dispatch.recover_jobs` asks the
        queue about. The least recently asked come first: each lookup moves the job's
        `updated_at` (`note_lookup`), so successive runs reach every waiting job however few
        lookups each run makes."""
        return self._list_jobs(
            f"state = 'pending' AND {_UNCLAIMED} AND {_on_queue(queue)}",
            limit=limit,
            action="listing the unclaimed v2 jobs",
        )

    def note_lookup(self, id: str, *, submission_count: int) -> Job | None:
        """Records that `dispatch.recover_jobs` asked the queue about the task of this
        submission: sets `updated_at` to the statement's instant, so the job goes behind the
        others in `unclaimed_jobs`. Nothing else reads `updated_at` on a queued row with a
        recorded dispatch: the operation deadline counts from `dispatched_at`, which stays.
        Returns `None` when the job left `pending`, moved to another submission or records no
        dispatch."""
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
        """`retry_failed_file_jobs` in a new transaction."""

        def _run() -> list[Job]:
            with phase("pg_job"), self._store.transaction() as tx:
                return retry_failed_file_jobs(tx, limit=limit, kinds=self._kinds, at=self._clock())

        return _guarded("restarting the failed v2 file jobs", _run)

    def insert_missing_file_jobs(self, *, limit: int) -> list[Job]:
        """`insert_missing_file_jobs` in a new transaction."""

        def _run() -> list[Job]:
            with phase("pg_job"), self._store.transaction() as tx:
                return insert_missing_file_jobs(
                    tx, limit=limit, kinds=self._kinds, at=self._clock()
                )

        return _guarded("inserting the missing v2 file jobs", _run)

    def queued_jobs(self, caller: str) -> int:
        """How many queued jobs `caller` has, the count `CALLER_QUEUED_TOTAL_MAX` caps."""

        def _run() -> int:
            with phase("pg_job"), self._store.transaction() as tx:
                return _queued_jobs(tx, caller)

        return _guarded(f"counting the queued jobs of {caller!r}", _run)


def _joined_job(
    tx: Transaction, clock: datetime | None, *, dataset: str, fingerprint: str
) -> Job | None:
    """The job a request of the key joins: the non-terminal job of the key, else its job that
    failed out of memory within `OOM_REPEAT_WINDOW`, whose `422` the request answers."""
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
    """The last build of the key that failed less than `within` ago and kept what it had read
    (`Job.refused`)."""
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
    """Whether the last build of the key was queued less than `within` ago and has not failed."""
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
    """Whether the last build of the key whose job names no caller failed, less than `within` ago.
    Each earlier such failure in a row doubles the time, up to `longest`, and any build that did
    not fail starts the count again. A failed build that names a caller is not counted, since
    callers can ask many times in one outage, nor is a job that a queue cap stopped, which says
    nothing about the build."""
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
    """Takes v1's backlog lock to the end of the transaction. A second take in one transaction
    returns at once."""
    tx.execute("SELECT pg_advisory_xact_lock(%s)", (_BACKLOG_LOCK_KEY,))


def _waits_in_background(job: Job) -> bool:
    """Whether `job` is a queued build at `background` priority."""
    return job.kind == "build" and job.priority == "background" and job.state == "pending"


def _raise_to_foreground(
    tx: Transaction, clock: datetime | None, job: Job, *, moves_queue: bool
) -> Job | None:
    """Raises a queued background build to `foreground`, or returns `None` when a worker
    claimed it or another call raised it first. With `moves_queue`, the build moves to a new
    submission with no recorded dispatch, so its task goes to the default queue and the
    background queue's task finds itself superseded. Without it both priorities share one
    queue, so the build keeps its submission and its dispatch, and its queued task still
    claims it."""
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
    """The ids of the live jobs of `needs`, each a dataset and mode."""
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
    """How many queued jobs `caller` has, leaving out the jobs `needed` and every job they
    wait on, directly or through others. For an address key, those started for an anonymous
    caller at that address count too (`guest_options`)."""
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
    """The problem of the failed `job` as `caller`, a caller key, reads it: the stored problem,
    or `JOINED_QUEUE_FULL` for a job failed at its own caller's queue cap
    (`CALLER_QUEUE_FULL`) or at the guests' share of the backlog (`GUEST_BACKLOG_FULL`) read by
    any other caller. Every reader of a job's problem other
    than the job's own caller passes its key, so the cap's own problem reaches only that caller."""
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
    """The refusal of a new worker job for `caller` that waits on the jobs `needed`: at
    `CALLER_QUEUED_MAX` queued jobs besides `needed` and the jobs those wait on, or at
    `CALLER_QUEUED_TOTAL_MAX` with them. A job whose `options` name an address meets both limits
    by the address too. A job being handed off is `running`, so neither count
    takes it in. Runs under the backlog lock (`_lock_backlog`), so
    concurrent inserts for one caller cannot pass a limit together."""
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
    "recover_retries",
    "retry_failed_file_jobs",
    "started_for_guest",
]
