"""`LiveOperationStore` persists async jobs in `datasets.operation`.

`compute_operation_id` hashes canonical JSON of `request_identity` (the subject and its sorted
member dcids), `origin_catalogue_build_id`, and the rendering key. Identical inputs share an id.
Different renderings get separate operations, and so does a new catalogue build, whose admission
may change what the same request returns. A new graph release leaves the id unchanged, so it
never orphans a done operation. Raw options stay on the row, while sorted-key JSON makes mapping
order and type irrelevant to the id.

`create_or_join` inserts a new row `pending` with a NULL `dispatched_at`, commits, and tells only
the caller whose statement wrote the row that it did (`create_or_get` drops that answer). That
caller creates the Cloud Tasks task and calls `mark_dispatched`, which sets `dispatched_at` once
for the submission. A `pending` row whose `dispatched_at` stays NULL had its create lost. The
operations poll, or a caller that reads the row without polling it (a head check, a render
ahead, a renewal, a facts refill), creates the task again under the same name
(`dfo_apis.datasets.serving.operations.dispatch.dispatch_if_due`) once it has claimed that retry with
`claim_dispatch_retry`, which moves the row's `updated_at` and so admits one caller per retry
interval across instances. Nothing else reads `updated_at` on a `pending` row. A submission has
at most one first-delivery task whoever creates it, since that task is named by the operation and
its submission (`operations.task_client`). The worker's scheduled retries of a failed attempt are
the deliberate exception, each named `-retry{n}` after it. The claim limits the recovery of a lost
create to one create per interval.

A caller whose finished row must not run again (a render ahead, a renewal, a facts refill) calls
`create_or_join` with `reset_done` false: a `done` row is final, and a retryable failed or an
abandoned row resets under a new submission, so an abandoned row runs again at the next queue.

Every stamp and every time rule reads the database's clock in the statement that applies it
(`_CLOCK`), and each row a store method returns includes that statement's instant as
`Operation.read_at`, so a caller judging a row by its age judges it on the clock that stamped
it.

`attempt_count` is a monotonic fencing token. `claim` moves a `pending` row, or a `running` row
whose lease has ended, to `running`, increments the token and sets `claimed_at`. The lease is
static: a claim owns the row until `claimed_at + lease_seconds` and is never renewed. The claim
also stores `final_delivery`, whether the delivery that made it is the task's last. A
claim inside a live lease, for another submission, of a terminal row, or of a row past the
operation deadline returns `None`.
`progress`, `record_estimate`, `complete`, `fail`, and `release` require `state = 'running'` and
the claim's token, and return `None` once the token is stale or the row leaves `running`.
`release` returns a running row to `pending` and clears its lease and `final_delivery`, so the
next delivery claims it at once. `submission_attempts` counts the claims of the submission
`submission_attempts_of` names. `claim` adds one when that is the row's `submission_count` and
otherwise starts the count at 1 for the current submission, in the same statement, so a reset by
any image starts the next submission's count without writing it. `release` leaves both. With a
cap, the claim stores `final_delivery` true when the delivery is the task's last or its count
reaches the cap. The worker reads the count for the attempt cap
(`dfo_apis.datasets.doors.worker.app`).

A lease that has ended means its attempt has stopped owning the row. Whether another delivery
will run it is what `final_delivery` records. A row is abandoned when nothing will finish it:

- a `running` row whose lease has ended and whose `final_delivery` is true or NULL, since no
  later delivery is due or none is known.
- a `running` row whose lease has ended and whose `final_delivery` is false, once the operation
  deadline (`DATASETS_OPERATION_DEADLINE_SECONDS`) has passed since its dispatch, or its
  submission when no dispatch is recorded. Until then a later delivery is due and claims it.
- a `pending` row once the operation deadline has passed since its dispatch or else its
  submission.

A `running` row with no `claimed_at` was claimed by an image that renewed its lease by updating
`updated_at` and stored no `final_delivery`. Its lease has ended once `updated_at` is
`LEASE_SECONDS` old. `abandon` fails an abandoned row as retryable `internal_error` in one
update fenced on the attempt its caller read. The operations poll calls it, and so does the
worker route for a delivery that arrives past the deadline, so the deadline ends a submission
whether or not anyone polls it. `fail_abandoned_operations` applies the same update to every
abandoned v1 row and job row of a kind its caller names, for the `datasets-maintenance
age-operations` job.

`create_or_get` returns an existing row unchanged unless it is resettable: a retryable failure,
a `running` row whose lease has ended, whichever delivery claimed it, a `pending` row past the
operation deadline, or any `done` row. A submission reaches the store only when the subject's
head could not answer it, and the rerun serves through `serve_current`, which applies the head
rule at run time. So a `done` row resets regardless of its version, the 202 reads `pending`, and
the run serves what the current head gives for this rendering. A reset of a row a later delivery
is still due for moves it to a new submission, and that delivery answers `superseded`. That
preserves the original options and estimate. A reset returns the row to `pending`, clears the
lease, `final_delivery`, `refusal_code`, `refusal`, `retryable` and `dispatched_at`, sets
`rows_written` to 0, and updates `submitted_at` while incrementing `submission_count`, so its
task gets a new name. Identity, options, admission coverage, and catalogue build keep their
admitted values. The attempt token continues, so a superseded attempt's late writes stay
fenced. Deterministic failures stay unchanged. A reset stamps `reset_at`. A caller that
passes `create_or_join` a `reset_spacing` (a move facts sweep, a place scope repair) joins a
resettable row while its last reset, or its creation when it has none, is younger than that,
decided in the reset statement, so callers in every process keep the spacing between them.

A new row or a reset takes `pg_advisory_xact_lock`, re-reads the id under the lock, and counts
live rows other than the row being inserted or reset. These are `pending` or `running` rows
that are not abandoned, which
includes a row whose lease has ended while a later delivery is due. PostgreSQL READ COMMITTED
gives the re-read a fresh snapshot, so concurrent inserts or resets are visible. At or above
`DATASETS_OPERATION_BACKLOG_MAX`, the store raises `OperationBacklogFull`. Otherwise it inserts
or resets and reads the result back. `ON CONFLICT (id) DO NOTHING` protects the insert race.

`resubmit` moves a `running` row of the caller's attempt to `pending` under a new submission
with no recorded dispatch, as a reset does, for a run that hands its work to a later delivery
without spending the submission's attempts (a move facts sweep that yields). `finish` marks a
`running` row `done` naming no version, for an operation that serves none (a move facts sweep),
with its last `resume_state` when given; the `subject_id` and `content_version` stay NULL, which
the version foreign key admits.
`record_resume_state` writes where a running sweep's next run starts (`resume_state`), which no
reset clears. `foreground_waiting` answers whether a `pending` row whose identity names none of
the markers it is given, the background kinds, waits for a worker now, so a sweep can tell a
mint, an export or a head check waits: its current submission has not made a claim, so no
scheduled retry delays it, and its task create is recorded or started within
`ENQUEUE_RECOVERY_SECONDS`, so it is no lost create.

`fail_unservable_done` fails a `done` row as retryable `internal_error` in one update guarded by
`state = 'done'` and the `attempt_count` the poll read. The operations poll calls it when the
snapshot does not list any artefact for the row's rendering, so the next resubmit resets the row and
re-runs it. A re-run claims a higher attempt, so a poll that stalls across one leaves the newer
completion done, even when it repeats the content version.

`delete_terminal_operations` deletes `done` and `failed` rows whose `updated_at` is older than a
retention window, in bounded batches, reading only the store and the clock. It never touches a
`pending` or `running` row, and keeps a `failed` file job while its version row exists. The `datasets-maintenance age-operations` job calls it with the
advertised `operation_retention_days`, after `fail_abandoned_operations`.

`fail` stores the caller's retryability classification. Deterministic failures are not reset on
resubmit and include their classified refusal in `refusal`. A failure a takedown caused includes
its refusal and is reset on resubmit. Transient failures and abandoned runs
are retryable and record `refusal_code` alone. A stored refusal this image cannot parse reads as
`None` with a logged warning, so the row still names its `refusal_code`. Every statement selects
the columns of `0024_operation_attempt_fencing.sql`, so the store needs that migration applied
before it runs. The store reads the database's clock in each statement (`_CLOCK`). The `now`
a `LiveOperationStore` takes replaces it in tests only.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Literal, Protocol, cast

from pydantic import ValidationError

from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.operations.amounts_check import record_unmade_check
from dfo_apis.datasets.serving.operations.lease import LEASE_SECONDS
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.datasets.versions.storage.version_store import rendering_key
from dfo_apis.datasets.wire.refusals.backpressure import Backpressure
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.materialise.vocabulary.trace import (
    RecordedFamily,
    StatedFamily,
    parse_recorded_family,
    recorded_family_json,
)
from dfo_data_tools.platform.wire.problem import ProblemSpec
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate, safe_diagnostics

logger = logging.getLogger(__name__)

OperationState = Literal["pending", "running", "done", "failed"]

Clock = Callable[[], datetime]

_COLUMNS = (
    "id, request_identity, options, coverage_stamp, state, estimate_rows, "
    "estimate_requests, rows_written, subject_id, content_version, refusal_code, "
    "attempt_count, claimed_at, lease_seconds, created_at, updated_at, "
    "submission_count, retryable, dispatched_at, submitted_at, origin_catalogue_build_id, "
    "refusal, final_delivery, confirmed_at, family, submission_attempts, submission_attempts_of, "
    "resume_state, reset_at"
)

# The count a claim gives the current submission, read from the row before the claim.
_NEXT_SUBMISSION_ATTEMPT = (
    "(CASE WHEN submission_attempts_of = submission_count "
    "THEN COALESCE(submission_attempts, 0) + 1 ELSE 1 END)"
)

# The end of a running row's static lease.
_LEASE_END = "claimed_at + make_interval(secs => lease_seconds)"

# The time the operation deadline runs from: the current submission's dispatch, or its
# submission when no dispatch is recorded.
_QUEUED_SINCE = "COALESCE(dispatched_at, submitted_at)"


def lease_ended_at(now: str, untracked_cutoff: str) -> str:
    """A running row whose lease ended at `now`, with `untracked_cutoff` now minus
    `LEASE_SECONDS`. A row with no `claimed_at` includes its lease in `updated_at`, which the
    image that claimed it renewed."""
    return (
        f"(state = 'running' AND ({_LEASE_END} < {now} "
        f"OR (claimed_at IS NULL AND updated_at < {untracked_cutoff})))"
    )


def _pending_past_deadline_at(deadline_cutoff: str) -> str:
    """A pending row queued before `deadline_cutoff`, now minus the operation deadline."""
    return f"(state = 'pending' AND {_QUEUED_SINCE} < {deadline_cutoff})"


def _abandoned_at(now: str, untracked_cutoff: str, deadline_cutoff: str) -> str:
    """Rows nothing will finish at `now`. A running row whose lease ended is abandoned at once
    unless its claim recorded that a later delivery is due (`final_delivery = FALSE`). That row
    and a pending row are abandoned past the deadline."""
    return (
        f"(({lease_ended_at(now, untracked_cutoff)} AND (final_delivery IS DISTINCT FROM FALSE "
        f"OR {_QUEUED_SINCE} < {deadline_cutoff})) OR {_pending_past_deadline_at(deadline_cutoff)})"
    )


def _claimable_at(now: str, untracked_cutoff: str, deadline_cutoff: str) -> str:
    """Rows `claim` accepts at `now`: unclaimed, or claimed under an ended lease, and queued
    inside the operation deadline. Every such row past the deadline is abandoned."""
    return (
        f"((state = 'pending' OR {lease_ended_at(now, untracked_cutoff)}) "
        f"AND {_QUEUED_SINCE} >= {deadline_cutoff})"
    )


# The store's clock in one statement: the database's `statement_timestamp()`, or the instant a
# test store passes as its parameter. Every `LiveOperationStore` statement that stamps a row or
# judges it by age reads `_CLOCK` in its FROM clause and `_NOW` where it needs the instant, so the
# read and the stamp are one statement's instant. That instant is the statement's start: after
# any lock an earlier statement of its transaction waited for, and before any row lock the
# statement itself waits on. `create_or_join` reads its row again under the backlog lock for
# that reason, and a claim stamps `claimed_at` with `_CLAIM_INSTANT`.
_CLOCK = "(SELECT COALESCE(%s::timestamptz, statement_timestamp()) AS t) AS clock"
_NOW = "clock.t"

# The instant a claim takes its row: the database's `clock_timestamp()`, or the instant a test
# store passes. A claim that waits on a row lock whose holder commits re-reads the row and
# projects its update again once the lock is free, so the stamp follows the wait. One whose
# holder aborts keeps the projection made before the wait, so its stamp can precede the wait;
# the worker counts its deadline from before the claim call either way.
_CLAIM_INSTANT = "COALESCE(%s::timestamptz, clock_timestamp())"

# Stands in `_update_one`'s `set_params` for the statement's `_CLOCK` parameter, so a test
# clock is read once per statement.
_STATEMENT_CLOCK = object()


def now_minus(seconds: float) -> str:
    """`_NOW` less `seconds`, written in fixed point so the text has one form for any value."""
    return f"({_NOW} - make_interval(secs => {float(seconds):.6f}))"


def _cutoff(seconds: float) -> str:
    """The store's clock less `seconds` as a scalar subquery, for a statement whose FROM clause
    cannot include `_CLOCK`, at `_CLOCK`'s parameter."""
    return f"(SELECT {now_minus(seconds)} FROM {_CLOCK})"


def _resettable_at(
    now: str,
    untracked_cutoff: str,
    deadline_cutoff: str,
    *,
    reset_done: bool,
    spacing_cutoff: str | None = None,
) -> str:
    """Rows `create_or_join` resets at `now`. With `reset_done`: a retryable failure, a running
    row whose lease ended, a pending row past the deadline, or any done row. Without it, for a
    caller whose `done` row is final: a retryable failure or an abandoned row. A running row
    whose lease ended while a later delivery is due, inside the deadline, is that delivery's,
    and is joined. With `spacing_cutoff`, now minus the caller's reset spacing, only a row last
    reset, or created when never reset, at or before it."""
    if not reset_done:
        rule = (
            f"((state = 'failed' AND retryable) "
            f"OR {_abandoned_at(now, untracked_cutoff, deadline_cutoff)})"
        )
    else:
        rule = (
            f"((state = 'failed' AND retryable) OR {lease_ended_at(now, untracked_cutoff)} "
            f"OR {_pending_past_deadline_at(deadline_cutoff)} OR state = 'done')"
        )
    if spacing_cutoff is None:
        return rule
    return f"({rule} AND COALESCE(reset_at, created_at) <= {spacing_cutoff})"


def live_at(now: str, untracked_cutoff: str, deadline_cutoff: str) -> str:
    """Rows the backlog counts at `now`: everything in flight except an abandoned row, a v2
    file job (`jobs.insert_file_jobs`) and a v2 pass job (`jobs.insert_pass_job`). A file job
    prepares a file of a published version, and a pass job moves live share slots to a
    published version. Neither takes a caller's place. `IS NOT TRUE` counts a row whose lease
    columns are NULL."""
    abandoned = _abandoned_at(now, untracked_cutoff, deadline_cutoff)
    return (
        f"(state IN ('pending', 'running') AND {abandoned} IS NOT TRUE "
        "AND (kind IS NULL OR kind = 'build'))"
    )


# A request identity marker `foreground_waiting` writes into its statement as a literal.
_MARKER = re.compile(r"[a-z_]+")

# How long a running row with no `claimed_at` stays claimed after its last `updated_at`.
UNTRACKED_LEASE = timedelta(seconds=LEASE_SECONDS)

# The mode of a build that gives a stored version again is this and its `cv_` (`jobs.rebuild_mode`).
REBUILD_MODE_PREFIX = "rebuild:"

# Serialises the backlog count and insert across transactions.
_BACKLOG_LOCK_KEY = 0x4446_4F5F_4F50_424C  # "DFO_OPBL" packed into an int

# Passes `create_or_get` makes under the backlog lock. A pass whose insert or reset writes no row
# saw a concurrent commit change the row after its read, so the next pass decides again on the
# row as it now stands. Each extra pass needs another such commit inside the same transaction.
_CREATE_PASSES = 3


def utc_now() -> datetime:
    return datetime.now(UTC)


def compute_operation_id(
    *,
    request_identity: Mapping[str, object],
    origin_catalogue_build_id: str,
    options: Mapping[str, object],
) -> str:
    """Returns `op_` plus the SHA-256 hex digest of the canonical identity, origin catalogue
    build id, and rendering key."""
    canonical = json.dumps(
        {
            "request_identity": dict(request_identity),
            "origin_catalogue_build_id": origin_catalogue_build_id,
            "rendering": rendering_key(options),
        },
        sort_keys=True,
        default=str,
    )
    return "op_" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class OperationBacklogFull(Exception):
    """Raised when the live-row count is at `DATASETS_OPERATION_BACKLOG_MAX` before a new row is
    added. A known id returns its row, including after a concurrent insert or reset.

    A transaction-scoped advisory lock serialises the exact count and insert across API
    instances, so concurrent submissions cannot overshoot the limit. `claim` refuses a row
    past the operation deadline, so a late delivery cannot return to the count a `pending` row,
    or one a non-final delivery claimed, that the count has dropped. A delivery that reclaims a
    lease-ended row whose claim was the final delivery or recorded none does return that row to
    the count. The API maps this exception to retryable 503 `service_unavailable` with
    `Retry-After`.
    """

    def __init__(self, *, in_flight: int, limit: int) -> None:
        self.in_flight = in_flight
        self.limit = limit
        super().__init__(
            f"datasets.operation already holds {in_flight} live pending/running row(s), at or "
            f"above the configured backlog max {limit}"
        )


def classify_operation_store_exception(exc: BaseException) -> ProblemSpec | None:
    if isinstance(exc, OperationBacklogFull):
        return ProblemSpec(
            status=503,
            code="service_unavailable",
            detail="the async operations backlog is full; retry shortly",
            retryable=True,
            headers=Backpressure.headers,
        )
    return None


@dataclass(frozen=True)
class Operation:
    """One durable async operation.

    `subject_id`, `content_version`, `confirmed_at` and `family` are set together on completion.
    The poll uses them to rebuild a done row's manifest. `confirmed_at` is the instant the run
    confirmed the subject head, `None` on a row completed by an image that records no such
    instant. `family` is the member family the run served, recorded with the head confirmation
    it completed at and the basis it was resolved under (`adapter.family_basis`). The poll
    states it in place of the stored version's only while that confirmation equals
    `confirmed_at` and that basis the serving one (`dfo_data_tools.materialise.vocabulary.trace.family_stated_at`), and
    states the family unknown otherwise. It is `None` on a row completed before families were
    recorded or reset by this image since its last completion. An older image's reset leaves
    it in place. When that image completes the row at another confirmation the poll states the
    family unknown, and when it writes the confirmation the family was recorded at, the poll
    states that family while its basis matches the serving basis. Failed rows include `refusal_code` and `retryable`
    to mark transient failures. `refusal` is the classified refusal a deterministic failure
    ended on, and `None` on every other row, including one whose stored refusal this image
    cannot parse.
    `submission_count` starts at 0 and increments on each reset. Monotonic `attempt_count`
    fences worker writes. `submission_attempts` is how many claims the current submission has
    made, 0 before its first claim and on a row no claim of this image has counted. `claimed_at`
    and `lease_seconds` are the current claim's static lease, set on every `running` row.
    `final_delivery` is whether that claim was made by the task's last delivery or reached the
    claim's attempt cap, and `None` on a row that is not claimed or that an image
    recording no delivery claimed. `dispatched_at` is when the current submission's
    task create returned, `None` until then. `coverage_stamp` records admission, and `estimate`
    is the latest estimate, replaced by the worker's re-estimate. `origin_catalogue_build_id`
    is the catalogue build the submitting request was bound to, `None` on a row submitted
    before the column existed. `read_at` is the store's clock, the database's on a live store,
    at the statement that read or wrote this row, and for a claim the instant it stamped
    `claimed_at`. Every row a store returns includes it. `resume_state` is where a move facts
    sweep's next run starts (`record_resume_state`), and how it ended once `done`. On a v2 job
    it holds the count of its deferrals for a release swap and the instant of the first
    (`jobs.defer_job`), and what a refused build had read (`jobs.fail_job`), and is `None` before
    either and after a failed file job starts again. It is `None`
    on every other operation. No reset clears it. `reset_at` is when `create_or_join` last reset
    the row, `None` on a row never reset.
    """

    id: str
    request_identity: Mapping[str, object]
    options: Mapping[str, object]
    coverage_stamp: str
    state: OperationState
    estimate: Estimate
    rows_written: int
    subject_id: str | None
    content_version: str | None
    refusal_code: str | None
    attempt_count: int
    claimed_at: datetime | None
    lease_seconds: int | None
    created_at: datetime
    updated_at: datetime
    submission_count: int
    retryable: bool | None
    dispatched_at: datetime | None
    submitted_at: datetime
    origin_catalogue_build_id: str | None
    refusal: ProblemSpec | None = None
    final_delivery: bool | None = None
    confirmed_at: datetime | None = None
    family: RecordedFamily | None = None
    submission_attempts: int = 0
    resume_state: Mapping[str, object] | None = None
    reset_at: datetime | None = None
    # The read instant is not part of the row, so two reads of one row compare equal.
    read_at: datetime = field(kw_only=True, compare=False)

    def lease_ended(self, now: datetime) -> bool:
        """Whether this is a `running` row whose claim has stopped owning it at `now`, the rule
        `lease_ended_at` applies in SQL."""
        if self.state != "running":
            return False
        if self.claimed_at is None:
            return self.updated_at < now - UNTRACKED_LEASE
        return (
            self.lease_seconds is not None
            and self.claimed_at + timedelta(seconds=self.lease_seconds) < now
        )

    def abandoned(self, now: datetime, *, deadline: timedelta) -> bool:
        """Whether nothing will finish this row at `now`, the rule `_abandoned_at` applies in
        SQL. A `running` row whose lease ended is abandoned unless its claim recorded that a
        later delivery is due (`final_delivery` false). That row, and a `pending` row, are
        abandoned once queued, since their dispatch or else their submission, more than
        `deadline` ago."""
        queued_since = self.dispatched_at if self.dispatched_at is not None else self.submitted_at
        past_deadline = queued_since < now - deadline
        if self.state == "pending":
            return past_deadline
        return self.lease_ended(now) and (self.final_delivery is not False or past_deadline)

    def reset_spaced(self, now: datetime, *, spacing: timedelta | None) -> bool:
        """Whether a reset that keeps `spacing` between two resets of this row, its creation
        counting as the first, may reset it at `now`, the rule `_resettable_at` applies in SQL
        with a spacing cutoff: always without one, else when the row was last reset, or created
        when never reset, at least `spacing` before `now`."""
        if spacing is None:
            return True
        last = self.reset_at if self.reset_at is not None else self.created_at
        return last <= now - spacing


class OperationStore(Protocol):
    def create_or_get(
        self,
        *,
        request_identity: Mapping[str, object],
        options: Mapping[str, object],
        coverage_stamp: str,
        origin_catalogue_build_id: str,
        estimate: Estimate,
        headroom: int = 0,
    ) -> Operation:
        """Creates or reuses the operation keyed by identity, catalogue build, and rendering.

        A new row commits `pending` with no dispatch. Existing rows remain unchanged unless
        resettable. A `done` row always is. Raises `OperationBacklogFull` when a new row
        would leave fewer than `headroom` of the configured backlog limit free. A background
        mint leaves one for foreground callers.
        """
        ...

    def create_or_join(
        self,
        *,
        request_identity: Mapping[str, object],
        options: Mapping[str, object],
        coverage_stamp: str,
        origin_catalogue_build_id: str,
        estimate: Estimate,
        headroom: int = 0,
        reset_done: bool = True,
        reset_spacing: timedelta | None = None,
    ) -> tuple[Operation, bool]:
        """`create_or_get`, with whether this call wrote the row: true for the one call whose
        transaction inserted it or reset it under a new submission, false for every call that
        found it standing, so concurrent callers never both read themselves as its writer.
        With `reset_done` false a `done` row is final and joined, decided under the same lock
        as the reset, for a caller whose finished row must not run again. With
        `reset_spacing`, a row last reset less than that ago (`Operation.reset_at`), or created
        less than that ago when never reset, is joined, decided in the reset statement, so the
        spacing applies across processes.
        """
        ...

    def mark_dispatched(self, id: str, *, submission_count: int) -> Operation | None:
        """Records that this submission's task create returned. Returns `None` when the row
        already records a dispatch or has moved to another submission."""
        ...

    def claim_dispatch_retry(
        self, id: str, *, submission_count: int, retry_after: timedelta
    ) -> Operation | None:
        """Claims the retry of a lost task create: moves `updated_at` to now on a `pending` row
        of this submission with no recorded dispatch whose `updated_at` is more than
        `retry_after` old. Returns the row when this call claimed it, else `None`, so one caller
        per `retry_after` retries the create across instances."""
        ...

    def claim(
        self,
        id: str,
        *,
        submission_count: int,
        lease_seconds: int,
        final_delivery: bool,
        max_attempts: int | None = None,
    ) -> Operation | None:
        """Claims a pending row, or a running row whose lease ended, for this submission and
        increments the fencing token and the submission's claim count
        (`Operation.submission_attempts`). It stores `final_delivery` true when the claiming
        delivery is the task's last or the incremented count reaches `max_attempts`, so the
        stored flag matches the run's last-attempt rule. Returns `None` for an unknown or terminal row, another submission, a
        live lease, or a row past the operation deadline.
        """
        ...

    def progress(self, id: str, *, attempt: int, rows_written: int) -> Operation | None: ...

    def record_estimate(self, id: str, *, attempt: int, estimate: Estimate) -> Operation | None:
        """Replaces the admission estimate with the worker's re-estimate. Returns `None` when
        this attempt token does not match a running row."""
        ...

    def complete(
        self,
        id: str,
        *,
        attempt: int,
        subject_id: str,
        content_version: str,
        confirmed_at: datetime,
        family: StatedFamily,
        basis: str,
    ) -> Operation | None:
        """Marks a running row `done` with the version its run served, the instant that run
        confirmed the subject head, and the member `family` it served, `UNKNOWN_FAMILY` when
        the run could not state the whole family, resolved under `basis`
        (`adapter.family_basis`). Returns `None` when this attempt token does not match a
        running row."""
        ...

    def fail(
        self,
        id: str,
        *,
        attempt: int,
        refusal_code: str,
        retryable: bool,
        refusal: ProblemSpec | None = None,
    ) -> Operation | None:
        """Stores the failure code and whether a resubmit may retry the operation. `refusal`
        is the classified refusal, stored as `ProblemSpec.to_canonical_data()` for the poll to
        render."""
        ...

    def release(self, id: str, *, attempt: int) -> Operation | None: ...

    def abandon(self, id: str, *, attempt: int) -> Operation | None:
        """Fails an abandoned row (`Operation.abandoned`) at that attempt as retryable
        `internal_error`. Returns `None` for any other row, including a running row whose lease
        ended while a later delivery is due, or an unknown id."""
        ...

    def fail_unservable_done(self, id: str, *, attempt: int) -> Operation | None:
        """Fails a `done` row whose rendering the snapshot does not list any artefact for as retryable
        `internal_error`, so a resubmit resets and re-runs it. `attempt` is the `attempt_count`
        the poll read. Returns `None` for any row not `done` at that attempt or an unknown
        id."""
        ...

    def resubmit(
        self, id: str, *, attempt: int, resume_state: Mapping[str, object] | None = None
    ) -> Operation | None:
        """Moves a running row of this attempt to `pending` under a new submission with no
        recorded dispatch, as a reset does, so a run that hands its work to a later delivery
        (a move facts sweep that yields) spends none of the submission's attempts. Records
        `resume_state` in the same statement when given, so the new submission and where it
        resumes commit together. Returns `None` when the token is stale or the row left
        `running`."""
        ...

    def finish(
        self, id: str, *, attempt: int, resume_state: Mapping[str, object] | None = None
    ) -> Operation | None:
        """Marks a running row of this attempt `done` naming no version, for an operation that
        serves none (a move facts sweep). Records `resume_state` in the same statement when
        given, so how the sweep ended commits with its terminal state. Returns `None` when the
        token is stale or the row left `running`."""
        ...

    def record_resume_state(
        self, id: str, *, attempt: int, resume_state: Mapping[str, object]
    ) -> Operation | None:
        """Records `resume_state` on a running row of this attempt, where its next run starts
        (a move facts sweep's cursor). No reset clears it. Returns `None` when the token is
        stale or the row left `running`."""
        ...

    def foreground_waiting(self, *, background_markers: Collection[str]) -> bool:
        """Whether a live `pending` row whose request identity names none of
        `background_markers`, a mint, an export or a head check, waits for a worker now: its
        current submission has not made a claim, so it waits on no scheduled retry, and its task
        create is recorded, or was started within `ENQUEUE_RECOVERY_SECONDS`, so it is no lost
        create. A v2 job counts only at `foreground` priority."""
        ...

    def get(self, id: str) -> Operation | None:
        """Returns any v1 operation state, or `None` for an unknown id. A v2 job's row (`kind`
        set) reads as `None`, so the v1 operations route answers 404 for a `job_` id."""
        ...


class NullOperationStore:
    """A no-op store whose reads and updates return `None`.

    `create_or_get` raises to enforce the pollable-operation contract. Use this for tests or
    deployments where operation handling is disabled.
    """

    def create_or_get(
        self,
        *,
        request_identity: Mapping[str, object],
        options: Mapping[str, object],
        coverage_stamp: str,
        origin_catalogue_build_id: str,
        estimate: Estimate,
        headroom: int = 0,
    ) -> Operation:
        raise NotImplementedError(
            "NullOperationStore cannot create an operation it could never find again"
        )

    def create_or_join(
        self,
        *,
        request_identity: Mapping[str, object],
        options: Mapping[str, object],
        coverage_stamp: str,
        origin_catalogue_build_id: str,
        estimate: Estimate,
        headroom: int = 0,
        reset_done: bool = True,
        reset_spacing: timedelta | None = None,
    ) -> tuple[Operation, bool]:
        raise NotImplementedError(
            "NullOperationStore cannot create an operation it could never find again"
        )

    def mark_dispatched(self, id: str, *, submission_count: int) -> Operation | None:
        return None

    def claim_dispatch_retry(
        self, id: str, *, submission_count: int, retry_after: timedelta
    ) -> Operation | None:
        return None

    def claim(
        self,
        id: str,
        *,
        submission_count: int,
        lease_seconds: int,
        final_delivery: bool,
        max_attempts: int | None = None,
    ) -> Operation | None:
        return None

    def progress(self, id: str, *, attempt: int, rows_written: int) -> Operation | None:
        return None

    def record_estimate(self, id: str, *, attempt: int, estimate: Estimate) -> Operation | None:
        return None

    def complete(
        self,
        id: str,
        *,
        attempt: int,
        subject_id: str,
        content_version: str,
        confirmed_at: datetime,
        family: StatedFamily,
        basis: str,
    ) -> Operation | None:
        return None

    def fail(
        self,
        id: str,
        *,
        attempt: int,
        refusal_code: str,
        retryable: bool,
        refusal: ProblemSpec | None = None,
    ) -> Operation | None:
        return None

    def release(self, id: str, *, attempt: int) -> Operation | None:
        return None

    def abandon(self, id: str, *, attempt: int) -> Operation | None:
        return None

    def fail_unservable_done(self, id: str, *, attempt: int) -> Operation | None:
        return None

    def resubmit(
        self, id: str, *, attempt: int, resume_state: Mapping[str, object] | None = None
    ) -> Operation | None:
        return None

    def finish(
        self, id: str, *, attempt: int, resume_state: Mapping[str, object] | None = None
    ) -> Operation | None:
        return None

    def record_resume_state(
        self, id: str, *, attempt: int, resume_state: Mapping[str, object]
    ) -> Operation | None:
        return None

    def foreground_waiting(self, *, background_markers: Collection[str]) -> bool:
        return False

    def get(self, id: str) -> Operation | None:
        return None


def _submission_attempts(row: Mapping[str, object]) -> int:
    """The claims of the row's current submission: the stored count when it belongs to that
    submission, else 0."""
    if row["submission_attempts_of"] != row["submission_count"]:
        return 0
    return cast("int | None", row["submission_attempts"]) or 0


def _operation_from_row(row: Mapping[str, object], *, read_at: datetime) -> Operation:
    return Operation(
        read_at=read_at,
        id=cast(str, row["id"]),
        request_identity=cast(Mapping[str, object], row["request_identity"]),
        options=cast(Mapping[str, object], row["options"]),
        coverage_stamp=cast(str, row["coverage_stamp"]),
        state=cast(OperationState, row["state"]),
        estimate=Estimate(
            rows=cast(int, row["estimate_rows"]), requests=cast(int, row["estimate_requests"])
        ),
        rows_written=cast(int, row["rows_written"]),
        subject_id=cast("str | None", row["subject_id"]),
        content_version=cast("str | None", row["content_version"]),
        refusal_code=cast("str | None", row["refusal_code"]),
        attempt_count=cast(int, row["attempt_count"]),
        claimed_at=cast("datetime | None", row["claimed_at"]),
        lease_seconds=cast("int | None", row["lease_seconds"]),
        created_at=cast(datetime, row["created_at"]),
        updated_at=cast(datetime, row["updated_at"]),
        submission_count=cast(int, row["submission_count"]),
        retryable=cast("bool | None", row["retryable"]),
        dispatched_at=cast("datetime | None", row["dispatched_at"]),
        submitted_at=cast(datetime, row["submitted_at"]),
        origin_catalogue_build_id=cast("str | None", row["origin_catalogue_build_id"]),
        refusal=_stored_refusal(row),
        final_delivery=cast("bool | None", row["final_delivery"]),
        confirmed_at=cast("datetime | None", row["confirmed_at"]),
        family=parse_recorded_family(row["family"]),
        submission_attempts=_submission_attempts(row),
        resume_state=cast("Mapping[str, object] | None", row["resume_state"]),
        reset_at=cast("datetime | None", row["reset_at"]),
    )


def _stored_refusal(row: Mapping[str, object]) -> ProblemSpec | None:
    """Parse the row's `refusal`, or return `None` when it has none or one this image cannot
    parse: a key a newer worker image wrote, or a value of the wrong type. `refusal_code`
    still names the failure, so the poll answers with the code alone."""
    stored = cast("Mapping[str, object] | None", row["refusal"])
    if stored is None:
        return None
    try:
        return ProblemSpec.from_canonical_data(stored)
    except ValidationError as exc:
        logger.warning(
            "Datasets operation %r stores a refusal this image cannot parse; reading it as "
            "refusal_code %r alone: %s",
            row["id"],
            row["refusal_code"],
            exc,
        )
        return None


def _guarded[T](failure_prefix: str, run: Callable[[], T]) -> T:
    """Runs one store call, raising `DatasetsStoreUnavailable` with a safe summary of any
    error but `OperationBacklogFull`."""
    failure: str | None = None
    sqlstate: str | None = None
    try:
        return run()
    except OperationBacklogFull:
        # Policy refusals bypass store-error wrapping.
        raise
    except Exception as exc:
        # Store a safe summary. Raise outside this handler to keep `__context__` unset.
        failure = f"{failure_prefix} failed: {safe_diagnostics(exc)}"
        sqlstate = extract_sqlstate(exc)
    raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)


def resettable(
    row: Mapping[str, object],
    now: datetime,
    *,
    deadline: timedelta,
    reset_done: bool = True,
    reset_spacing: timedelta | None = None,
) -> bool:
    """`_resettable_at` on a row already read, keeping `done` rows unless `reset_done`, and a
    row last reset, or created when never reset, within `reset_spacing` of `now`."""
    operation = _operation_from_row(row, read_at=now)
    if not operation.reset_spaced(now, spacing=reset_spacing):
        return False
    if operation.state == "failed" and bool(operation.retryable):
        return True
    if not reset_done:
        return operation.abandoned(now, deadline=deadline)
    return (
        operation.lease_ended(now)
        or operation.abandoned(now, deadline=deadline)
        or operation.state == "done"
    )


class LiveOperationStore:
    def __init__(
        self,
        *,
        store: DatasetStore,
        now: Clock | None = None,
        backlog_max: int | None = None,
        deadline_seconds: int | None = None,
        settings: DatasetsBuildSettings | None = None,
    ) -> None:
        """Uses `backlog_max` and `deadline_seconds`, else the caller's resolved settings,
        else the environment's. Every stamp and every time rule reads the database's clock in
        the statement that applies it (`_CLOCK`), so a wait for a lock never backdates a stamp
        and instances with skewed clocks judge one row alike. `now` replaces that clock with a
        test's, passed into the same statements."""
        if backlog_max is None or deadline_seconds is None:
            _settings = settings if settings is not None else DatasetsBuildSettings.from_env()
            if backlog_max is None:
                backlog_max = _settings.operation_backlog_max
            if deadline_seconds is None:
                deadline_seconds = _settings.operation_deadline_seconds
        self._store = store
        self._now = now
        self._backlog_max = backlog_max
        self._deadline = timedelta(seconds=deadline_seconds)

    def _clock_param(self) -> datetime | None:
        """`_CLOCK`'s parameter: a test's instant, or `None` for the database's clock."""
        return self._now() if self._now is not None else None

    def _untracked_cutoff(self) -> str:
        return now_minus(UNTRACKED_LEASE.total_seconds())

    def _deadline_cutoff(self) -> str:
        return now_minus(self._deadline.total_seconds())

    def _read(self, tx: Transaction, id: str) -> tuple[Mapping[str, object] | None, datetime]:
        """The v1 row `id` as one statement reads it, `None` when there is none, and that
        statement's instant on the store's clock."""
        row = tx.fetch_one(
            f"SELECT {_NOW} AS read_at, {_COLUMNS} FROM {_CLOCK} "
            "LEFT JOIN datasets.operation AS op ON op.id = %s AND op.kind IS NULL",
            (self._clock_param(), id),
        )
        assert row is not None
        read_at = cast(datetime, row["read_at"])
        return (row if row["id"] is not None else None), read_at

    def _update_one(
        self,
        action: str,
        id: str,
        *,
        set_sql: str = "",
        set_params: tuple[object, ...] = (),
        where_sql: str,
        where_params: tuple[object, ...],
        read_at_column: str = "updated_at",
    ) -> Operation | None:
        """Runs one transactional update of `datasets.operation`, which reads the store's clock
        as `_NOW` and stamps `updated_at` with it, and returns its row, if any, read at the
        time stored in `read_at_column`. `_STATEMENT_CLOCK` in `set_params` takes `_CLOCK`'s
        parameter."""

        def _run() -> Operation | None:
            clock = self._clock_param()
            params = tuple(clock if p is _STATEMENT_CLOCK else p for p in set_params)
            with self._store.transaction() as tx:
                row = tx.fetch_one(
                    f"UPDATE datasets.operation SET {set_sql}{', ' if set_sql else ''}"
                    f"updated_at = {_NOW} "
                    f"FROM {_CLOCK} WHERE {where_sql} "
                    f"RETURNING {_COLUMNS}, {read_at_column} AS read_at",
                    (*params, clock, *where_params),
                )
            if row is None:
                return None
            return _operation_from_row(row, read_at=cast(datetime, row["read_at"]))

        return _guarded(f"{action} operation {id!r}", _run)

    def create_or_get(
        self,
        *,
        request_identity: Mapping[str, object],
        options: Mapping[str, object],
        coverage_stamp: str,
        origin_catalogue_build_id: str,
        estimate: Estimate,
        headroom: int = 0,
    ) -> Operation:
        operation, _wrote = self.create_or_join(
            request_identity=request_identity,
            options=options,
            coverage_stamp=coverage_stamp,
            origin_catalogue_build_id=origin_catalogue_build_id,
            estimate=estimate,
            headroom=headroom,
        )
        return operation

    def create_or_join(
        self,
        *,
        request_identity: Mapping[str, object],
        options: Mapping[str, object],
        coverage_stamp: str,
        origin_catalogue_build_id: str,
        estimate: Estimate,
        headroom: int = 0,
        reset_done: bool = True,
        reset_spacing: timedelta | None = None,
    ) -> tuple[Operation, bool]:
        id = compute_operation_id(
            request_identity=request_identity,
            origin_catalogue_build_id=origin_catalogue_build_id,
            options=options,
        )

        def _run() -> tuple[Mapping[str, object], bool, datetime] | None:
            with self._store.transaction() as tx:
                existing, now = self._read(tx, id)
                if existing is not None and not resettable(
                    existing,
                    now,
                    deadline=self._deadline,
                    reset_done=reset_done,
                    reset_spacing=reset_spacing,
                ):
                    return existing, False, now
                # Lock before counting or inserting a new row or resetting one.
                tx.execute("SELECT pg_advisory_xact_lock(%s)", (_BACKLOG_LOCK_KEY,))
                for _ in range(_CREATE_PASSES):
                    row = self._create_or_reset_locked(
                        tx,
                        id=id,
                        headroom=headroom,
                        request_identity=request_identity,
                        options=options,
                        coverage_stamp=coverage_stamp,
                        origin_catalogue_build_id=origin_catalogue_build_id,
                        estimate=estimate,
                        reset_done=reset_done,
                        reset_spacing=reset_spacing,
                    )
                    if row is not None:
                        return row
                return None

        written = _guarded(f"creating operation {id!r}", _run)
        if written is None:
            raise DatasetsStoreUnavailable(
                f"creating operation {id!r} failed: the row changed under each of "
                f"{_CREATE_PASSES} attempts to insert or reset it"
            )
        row, wrote, read_at = written
        return _operation_from_row(row, read_at=read_at), wrote

    def _create_or_reset_locked(
        self,
        tx: Transaction,
        *,
        id: str,
        request_identity: Mapping[str, object],
        options: Mapping[str, object],
        coverage_stamp: str,
        origin_catalogue_build_id: str,
        estimate: Estimate,
        headroom: int,
        reset_done: bool,
        reset_spacing: timedelta | None,
    ) -> tuple[Mapping[str, object], bool, datetime] | None:
        """One pass of `create_or_join` under the backlog lock.

        Returns the row as read, with false, when it is not resettable, else the row the insert
        or reset wrote, with true: `RETURNING` hands that row only to the transaction whose
        statement wrote it. Each comes with the instant of the statement that read or wrote it.
        The read runs under the lock, and the backlog count, the insert and the reset each
        judge and stamp at their statement's instant, so a wait for the lock never
        backdates a stamp. Returns `None` when a commit since the read left the insert or reset
        nothing to write, which leaves the decision to the next pass.
        """
        # Each statement takes a fresh snapshot, so re-read under the lock.
        existing, now = self._read(tx, id)
        if existing is not None and not resettable(
            existing,
            now,
            deadline=self._deadline,
            reset_done=reset_done,
            reset_spacing=reset_spacing,
        ):
            return existing, False, now
        # The row being reset keeps its place, so only the others count. The v1 backlog counts
        # v1 rows alone. A v2 job (`kind` set) has its cap in `jobs.LiveJobStore`.
        live = live_at(_NOW, self._untracked_cutoff(), self._deadline_cutoff())
        backlog_row = tx.fetch_one(
            f"SELECT count(*) AS n FROM datasets.operation, {_CLOCK} "
            f"WHERE id <> %s AND kind IS NULL AND {live}",
            (self._clock_param(), id),
        )
        in_flight = cast(int, backlog_row["n"]) if backlog_row is not None else 0
        if in_flight + headroom >= self._backlog_max:
            raise OperationBacklogFull(in_flight=in_flight, limit=self._backlog_max)
        if existing is None:
            # `WHERE TRUE` keeps the upsert's ON from reading as a join's under SQLite.
            inserted = tx.fetch_one(
                "INSERT INTO datasets.operation "
                "(id, request_identity, options, coverage_stamp, state, estimate_rows, "
                "estimate_requests, rows_written, attempt_count, created_at, updated_at, "
                "submitted_at, origin_catalogue_build_id) "
                f"SELECT %s, %s, %s, %s, 'pending', %s, %s, 0, 0, {_NOW}, {_NOW}, {_NOW}, %s "
                f"FROM {_CLOCK} WHERE TRUE "
                f"ON CONFLICT (id) DO NOTHING RETURNING {_COLUMNS}, created_at AS read_at",
                (
                    id,
                    dict(request_identity),
                    dict(options),
                    coverage_stamp,
                    estimate.rows,
                    estimate.requests,
                    origin_catalogue_build_id,
                    self._clock_param(),
                ),
            )
            if inserted is None:
                return None
            return inserted, True, cast(datetime, inserted["read_at"])
        # The reset rule re-checks the row as it stands when the update runs, and the update
        # stamps the instant of its statement.
        rule = _resettable_at(
            _NOW,
            self._untracked_cutoff(),
            self._deadline_cutoff(),
            reset_done=reset_done,
            spacing_cutoff=None
            if reset_spacing is None
            else now_minus(reset_spacing.total_seconds()),
        )
        reset = tx.fetch_one(
            "UPDATE datasets.operation SET state = 'pending', "
            "claimed_at = NULL, lease_seconds = NULL, final_delivery = NULL, "
            "refusal_code = NULL, refusal = NULL, retryable = NULL, rows_written = 0, "
            "family = NULL, "
            "submission_count = submission_count + 1, dispatched_at = NULL, "
            f"submitted_at = {_NOW}, reset_at = {_NOW}, updated_at = {_NOW} "
            f"FROM {_CLOCK} WHERE id = %s AND {rule} "
            f"RETURNING {_COLUMNS}, updated_at AS read_at",
            (self._clock_param(), id),
        )
        if reset is None:
            return None
        return reset, True, cast(datetime, reset["read_at"])

    def mark_dispatched(self, id: str, *, submission_count: int) -> Operation | None:
        return self._update_one(
            "recording the dispatch of",
            id,
            set_sql=f"dispatched_at = {_NOW}",
            where_sql="id = %s AND submission_count = %s AND dispatched_at IS NULL",
            where_params=(id, submission_count),
        )

    def claim_dispatch_retry(
        self, id: str, *, submission_count: int, retry_after: timedelta
    ) -> Operation | None:
        return self._update_one(
            "claiming the task create retry of",
            id,
            where_sql="id = %s AND submission_count = %s AND state = 'pending' "
            f"AND dispatched_at IS NULL AND updated_at < {now_minus(retry_after.total_seconds())}",
            where_params=(id, submission_count),
        )

    def claim(
        self,
        id: str,
        *,
        submission_count: int,
        lease_seconds: int,
        final_delivery: bool,
        max_attempts: int | None = None,
    ) -> Operation | None:
        claimable = _claimable_at(_NOW, self._untracked_cutoff(), self._deadline_cutoff())
        return self._update_one(
            "claiming",
            id,
            set_sql="state = 'running', attempt_count = attempt_count + 1, "
            f"submission_attempts = {_NEXT_SUBMISSION_ATTEMPT}, "
            "submission_attempts_of = submission_count, "
            f"claimed_at = {_CLAIM_INSTANT}, lease_seconds = %s, "
            f"final_delivery = (%s OR COALESCE({_NEXT_SUBMISSION_ATTEMPT} >= %s, FALSE))",
            set_params=(_STATEMENT_CLOCK, lease_seconds, final_delivery, max_attempts),
            where_sql=f"id = %s AND submission_count = %s AND {claimable}",
            where_params=(id, submission_count),
            read_at_column="claimed_at",
        )

    def progress(self, id: str, *, attempt: int, rows_written: int) -> Operation | None:
        return self._update_one(
            "reporting progress for",
            id,
            set_sql="rows_written = %s",
            set_params=(rows_written,),
            where_sql="id = %s AND state = 'running' AND attempt_count = %s",
            where_params=(id, attempt),
        )

    def record_estimate(self, id: str, *, attempt: int, estimate: Estimate) -> Operation | None:
        return self._update_one(
            "recording the estimate for",
            id,
            set_sql="estimate_rows = %s, estimate_requests = %s",
            set_params=(estimate.rows, estimate.requests),
            where_sql="id = %s AND state = 'running' AND attempt_count = %s",
            where_params=(id, attempt),
        )

    def complete(
        self,
        id: str,
        *,
        attempt: int,
        subject_id: str,
        content_version: str,
        confirmed_at: datetime,
        family: StatedFamily,
        basis: str,
    ) -> Operation | None:
        return self._update_one(
            "completing",
            id,
            set_sql="state = 'done', subject_id = %s, content_version = %s, confirmed_at = %s, "
            "family = %s",
            set_params=(
                subject_id,
                content_version,
                confirmed_at,
                recorded_family_json(
                    RecordedFamily(stated=family, confirmed_at=confirmed_at, basis=basis)
                ),
            ),
            where_sql="id = %s AND state = 'running' AND attempt_count = %s",
            where_params=(id, attempt),
        )

    def fail(
        self,
        id: str,
        *,
        attempt: int,
        refusal_code: str,
        retryable: bool,
        refusal: ProblemSpec | None = None,
    ) -> Operation | None:
        return self._update_one(
            "failing",
            id,
            set_sql="state = 'failed', refusal_code = %s, refusal = %s, retryable = %s",
            set_params=(
                refusal_code,
                None if refusal is None else refusal.to_canonical_data(),
                retryable,
            ),
            where_sql="id = %s AND state = 'running' AND attempt_count = %s",
            where_params=(id, attempt),
        )

    def release(self, id: str, *, attempt: int) -> Operation | None:
        return self._update_one(
            "releasing",
            id,
            set_sql="state = 'pending', claimed_at = NULL, lease_seconds = NULL, "
            "final_delivery = NULL",
            where_sql="id = %s AND state = 'running' AND attempt_count = %s",
            where_params=(id, attempt),
        )

    def abandon(self, id: str, *, attempt: int) -> Operation | None:
        abandoned = _abandoned_at(_NOW, self._untracked_cutoff(), self._deadline_cutoff())
        return self._update_one(
            "abandoning",
            id,
            set_sql="state = 'failed', refusal_code = 'internal_error', retryable = TRUE",
            where_sql=f"id = %s AND attempt_count = %s AND {abandoned}",
            where_params=(id, attempt),
        )

    def fail_unservable_done(self, id: str, *, attempt: int) -> Operation | None:
        return self._update_one(
            "failing an unservable completion of",
            id,
            set_sql="state = 'failed', refusal_code = 'internal_error', retryable = TRUE",
            where_sql="id = %s AND state = 'done' AND attempt_count = %s",
            where_params=(id, attempt),
        )

    def resubmit(
        self, id: str, *, attempt: int, resume_state: Mapping[str, object] | None = None
    ) -> Operation | None:
        return self._update_one(
            "resubmitting",
            id,
            set_sql="state = 'pending', claimed_at = NULL, lease_seconds = NULL, "
            "final_delivery = NULL, rows_written = 0, "
            "submission_count = submission_count + 1, dispatched_at = NULL, "
            f"submitted_at = {_NOW}" + ("" if resume_state is None else ", resume_state = %s"),
            set_params=() if resume_state is None else (dict(resume_state),),
            where_sql="id = %s AND state = 'running' AND attempt_count = %s",
            where_params=(id, attempt),
        )

    def finish(
        self, id: str, *, attempt: int, resume_state: Mapping[str, object] | None = None
    ) -> Operation | None:
        return self._update_one(
            "finishing",
            id,
            set_sql="state = 'done'" + ("" if resume_state is None else ", resume_state = %s"),
            set_params=() if resume_state is None else (dict(resume_state),),
            where_sql="id = %s AND state = 'running' AND attempt_count = %s",
            where_params=(id, attempt),
        )

    def record_resume_state(
        self, id: str, *, attempt: int, resume_state: Mapping[str, object]
    ) -> Operation | None:
        return self._update_one(
            "recording where it resumes for",
            id,
            set_sql="resume_state = %s",
            set_params=(dict(resume_state),),
            where_sql="id = %s AND state = 'running' AND attempt_count = %s",
            where_params=(id, attempt),
        )

    def foreground_waiting(self, *, background_markers: Collection[str]) -> bool:
        # The import is deferred: `dispatch` imports this module.
        from dfo_apis.datasets.serving.operations.dispatch import ENQUEUE_RECOVERY_SECONDS

        for marker in background_markers:
            if not _MARKER.fullmatch(marker):
                raise ValueError(f"{marker!r} is not a request identity marker")
        # The markers are this image's constants, written into the statement as literals, so
        # no driver has to type a parameter on either side of `->`.
        unmarked = "".join(
            f" AND (request_identity -> '{marker}') IS NULL" for marker in background_markers
        )
        live = live_at(_NOW, self._untracked_cutoff(), self._deadline_cutoff())
        # A claim of the current submission means it was released for a scheduled retry, and a
        # create unrecorded past the recovery window was lost. Neither runs now.
        unclaimed = (
            "(submission_attempts_of IS DISTINCT FROM submission_count "
            "OR COALESCE(submission_attempts, 0) = 0)"
        )
        dispatched = (
            f"(dispatched_at IS NOT NULL OR submitted_at >= {now_minus(ENQUEUE_RECOVERY_SECONDS)})"
        )
        sql = (
            "SELECT EXISTS (SELECT 1 FROM datasets.operation, "
            f"{_CLOCK} WHERE state = 'pending' AND {live} AND {unclaimed} AND {dispatched}"
            f" AND (kind IS NULL OR priority = 'foreground'){unmarked}) AS waiting"
        )

        def _run() -> bool:
            with self._store.transaction() as tx:
                row = tx.fetch_one(sql, (self._clock_param(),))
            return row is not None and bool(row["waiting"])

        return _guarded("reading the waiting operations", _run)

    def get(self, id: str) -> Operation | None:
        def _run() -> Operation | None:
            with self._store.transaction() as tx:
                row = tx.fetch_one(
                    f"SELECT {_NOW} AS read_at, {_COLUMNS} FROM {_CLOCK} "
                    "JOIN datasets.operation AS op ON op.id = %s AND op.kind IS NULL",
                    (self._clock_param(), id),
                )
            if row is None:
                return None
            return _operation_from_row(row, read_at=cast(datetime, row["read_at"]))

        return _guarded(f"reading operation {id!r}", _run)


def fail_abandoned_operations(
    *,
    store: DatasetStore,
    deadline: timedelta,
    kinds: Collection[str],
    now: Clock | None = None,
) -> int:
    """Fails every abandoned row (`Operation.abandoned`) as retryable `internal_error`, the
    update `LiveOperationStore.abandon` makes for one row, judged and stamped on the database's
    clock (`_CLOCK`), or on `now` in a test.

    An abandoned row nobody polls and no delivery reaches otherwise stays `pending` or
    `running`. `deadline` is the operation deadline the API and the worker read. The sweep
    changes v1 rows (no `kind`) and job rows of `kinds`, the job kinds the caller's image names
    (`jobs.JOB_KINDS`), so a job of a kind a later release added stays as it is. A build that was to
    give a stored version again leaves its record on that version, as any other end of it does
    (`amounts_check.record_unmade_check`). Returns the number of rows failed.

    Those builds are failed in a transaction of their own, after the other rows: it locks version rows
    while it holds job rows, and a takedown that holds the version rows waits for their file jobs.
    Neither transaction waits for a job row that another one holds: it passes over that row, and the
    next run takes it if it is still abandoned.
    """
    abandoned = _abandoned_at(
        _NOW,
        now_minus(UNTRACKED_LEASE.total_seconds()),
        now_minus(deadline.total_seconds()),
    )

    def sql(rebuilds: str) -> str:
        return (
            f"WITH due AS (SELECT id AS due_id, {_NOW} AS failed_at "
            f"FROM datasets.operation, {_CLOCK} WHERE {abandoned} "
            "AND (kind IS NULL OR kind = ANY(%s)) "
            f"AND (kind = 'build' AND starts_with(request_identity ->> 'mode', %s)) {rebuilds} "
            "FOR UPDATE OF operation SKIP LOCKED) "
            "UPDATE datasets.operation SET state = 'failed', refusal_code = 'internal_error', "
            "retryable = TRUE, updated_at = failed_at FROM due WHERE id = due_id "
            "RETURNING request_identity ->> 'mode' AS mode, created_at"
        )

    def _run() -> int:
        params = (now() if now is not None else None, list(kinds), REBUILD_MODE_PREFIX)
        with store.transaction() as tx:
            others = tx.fetch_all(sql("IS NOT TRUE"), params)
        with store.transaction() as tx:
            rebuilds = tx.fetch_all(sql("IS TRUE"), params)
            rebuilt = [
                (
                    cast(str, row["mode"]).removeprefix(REBUILD_MODE_PREFIX),
                    cast(datetime, row["created_at"]),
                )
                for row in rebuilds
            ]
            # In id order, as every transaction locks version rows.
            for version_id, began in sorted(rebuilt):
                record_unmade_check(tx, version_id, retryable=True, began=began)
        return len(others) + len(rebuilds)

    return _guarded("failing abandoned operations", _run)


def delete_terminal_operations(
    *,
    store: DatasetStore,
    older_than: timedelta,
    now: Clock | None = None,
    batch_size: int = 1_000,
) -> int:
    """Deletes `done` and `failed` rows last updated more than `older_than` ago on the
    database's clock (`_CLOCK`), or on `now` in a test.

    It reads only `store` and the clock, so a job that runs it does not need any settings. Each batch of
    at most `batch_size` rows commits in its transaction, and the run stops at the first
    short batch. The outer predicate repeats the state and age test, so a row a concurrent
    resubmit resets to `pending` between the select and the delete stays. A `failed` file job
    (kind `xlsx` or `bundle`, fingerprint `<cv>:<kind>`) stays while its `datasets.v2_version`
    row exists, because it is the only record of the file's refusal; once the version row is
    gone the job is deleted like any other. Returns the number of rows deleted.
    """
    stale = (
        f"state IN ('done', 'failed') AND updated_at < {_cutoff(older_than.total_seconds())} "
        "AND (state = 'done' OR kind IS NULL OR kind NOT IN ('xlsx', 'bundle') OR NOT EXISTS ("
        "SELECT 1 FROM datasets.v2_version AS v "
        "WHERE substr(fingerprint, 1, length(v.id) + 1) = v.id || ':'))"
    )
    sql = (
        f"DELETE FROM datasets.operation WHERE {stale} AND id IN "
        f"(SELECT id FROM datasets.operation WHERE {stale} LIMIT %s) RETURNING id"
    )
    deleted = 0

    def _delete_batch() -> int:
        with store.transaction() as tx:
            at = now() if now is not None else None
            return len(tx.fetch_all(sql, (at, at, batch_size)))

    while True:
        batch = _guarded("deleting terminal operations", _delete_batch)
        deleted += batch
        if batch < batch_size:
            return deleted
