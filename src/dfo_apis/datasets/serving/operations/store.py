"""Rules every row of `datasets.operation` shares, and the maintenance statements over them.

`jobs.LiveJobStore` writes the rows of v2 jobs. Rows with no `kind` were written by v1, and
nothing claims them any more. `live_at` leaves out the abandoned ones, `fail_abandoned_operations`
fails them, and `delete_terminal_operations` deletes them with the finished jobs. The
`datasets-maintenance age-operations` job runs both, the second with the advertised
`operation_retention_days`.

A row is abandoned when nothing will finish it:

- a `running` row whose lease has ended and whose `final_delivery` is true or NULL, since no
  later delivery is due or none is known.
- a `running` row whose lease has ended and whose `final_delivery` is false, once the operation
  deadline (`DATASETS_OPERATION_DEADLINE_SECONDS`) has passed since its dispatch, or its
  submission when no dispatch is recorded. Until then a later delivery is due and claims it.
- a `pending` row once the operation deadline has passed since its dispatch or else its
  submission.

A `running` row with no `claimed_at` was claimed by an image that renewed its lease by updating
`updated_at`. Its lease has ended once `updated_at` is `LEASE_SECONDS` old.

Every stamp and every time rule reads the database's clock in the statement that applies it
(`_CLOCK`). A `now` given to a store or a statement replaces it in tests only.
"""

from __future__ import annotations

from collections.abc import Callable, Collection
from datetime import UTC, datetime, timedelta
from typing import Literal, cast

from dfo_apis.datasets.serving.operations.amounts_check import record_unmade_check
from dfo_apis.datasets.serving.operations.lease import LEASE_SECONDS
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.stores.database.store import DatasetStore
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate, safe_diagnostics

OperationState = Literal["pending", "running", "done", "failed"]

Clock = Callable[[], datetime]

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


# The store's clock in one statement: the database's `statement_timestamp()`, or the instant a
# test store passes as its parameter. Every statement that stamps a row or judges it by age
# reads `_CLOCK` in its FROM clause and `_NOW` where it needs the instant, so the
# read and the stamp are one statement's instant. That instant is the statement's start: after
# any lock an earlier statement of its transaction waited for, and before any row lock the
# statement itself waits on, so a claim stamps `claimed_at` with `_CLAIM_INSTANT`.
_CLOCK = "(SELECT COALESCE(%s::timestamptz, statement_timestamp()) AS t) AS clock"
_NOW = "clock.t"

# The instant a claim takes its row: the database's `clock_timestamp()`, or the instant a test
# store passes. A claim that waits on a row lock whose holder commits re-reads the row and
# projects its update again once the lock is free, so the stamp follows the wait. One whose
# holder aborts keeps the projection made before the wait, so its stamp can precede the wait;
# the worker counts its deadline from before the claim call either way.
_CLAIM_INSTANT = "COALESCE(%s::timestamptz, clock_timestamp())"


def now_minus(seconds: float) -> str:
    """`_NOW` less `seconds`, written in fixed point so the text has one form for any value."""
    return f"({_NOW} - make_interval(secs => {float(seconds):.6f}))"


def _cutoff(seconds: float) -> str:
    """The store's clock less `seconds` as a scalar subquery, for a statement whose FROM clause
    cannot include `_CLOCK`, at `_CLOCK`'s parameter."""
    return f"(SELECT {now_minus(seconds)} FROM {_CLOCK})"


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


# How long a running row with no `claimed_at` stays claimed after its last `updated_at`.
UNTRACKED_LEASE = timedelta(seconds=LEASE_SECONDS)

# The mode of a build that gives a stored version again is this and its `cv_` (`jobs.rebuild_mode`).
REBUILD_MODE_PREFIX = "rebuild:"

# Serialises the backlog count and insert across transactions.
_BACKLOG_LOCK_KEY = 0x4446_4F5F_4F50_424C  # "DFO_OPBL" packed into an int


def utc_now() -> datetime:
    return datetime.now(UTC)


class OperationBacklogFull(Exception):
    """Raised when the live-row count is at `DATASETS_OPERATION_BACKLOG_MAX` before a new row is
    added. A known id returns its row, including after a concurrent insert or reset.

    A transaction-scoped advisory lock serialises the exact count and insert across API
    instances, so concurrent submissions cannot overshoot the limit. The API maps this exception to retryable 503 `service_unavailable` with
    `Retry-After`.
    """

    def __init__(self, *, in_flight: int, limit: int) -> None:
        self.in_flight = in_flight
        self.limit = limit
        super().__init__(
            f"datasets.operation already holds {in_flight} live pending/running row(s), at or "
            f"above the configured backlog max {limit}"
        )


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


def fail_abandoned_operations(
    *,
    store: DatasetStore,
    deadline: timedelta,
    kinds: Collection[str],
    now: Clock | None = None,
) -> int:
    """Fails every abandoned row (`_abandoned_at`) as retryable `internal_error`, judged and
    stamped on the database's clock (`_CLOCK`), or on `now` in a test.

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
