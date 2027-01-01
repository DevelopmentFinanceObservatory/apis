"""Rules every row of `datasets.operation` shares, and the maintenance over them.

A row with no `kind` is v1's and nothing claims it. A lapsed row with `final_delivery` false is
abandoned only past the operation deadline, since a later delivery is due. Every stamp and age rule
reads the database clock in the statement that applies it.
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

_LEASE_END = "claimed_at + make_interval(secs => lease_seconds)"

_QUEUED_SINCE = "COALESCE(dispatched_at, submitted_at)"


def lease_ended_at(now: str, untracked_cutoff: str) -> str:
    """A row with no `claimed_at` has its lease in `updated_at`."""
    return (
        f"(state = 'running' AND ({_LEASE_END} < {now} "
        f"OR (claimed_at IS NULL AND updated_at < {untracked_cutoff})))"
    )


def _pending_past_deadline_at(deadline_cutoff: str) -> str:
    return f"(state = 'pending' AND {_QUEUED_SINCE} < {deadline_cutoff})"


def _abandoned_at(now: str, untracked_cutoff: str, deadline_cutoff: str) -> str:
    return (
        f"(({lease_ended_at(now, untracked_cutoff)} AND (final_delivery IS DISTINCT FROM FALSE "
        f"OR {_QUEUED_SINCE} < {deadline_cutoff})) OR {_pending_past_deadline_at(deadline_cutoff)})"
    )


# The instant is the statement's start, before any row lock the statement waits on, so a claim
# stamps with `_CLAIM_INSTANT`.
_CLOCK = "(SELECT COALESCE(%s::timestamptz, statement_timestamp()) AS t) AS clock"
_NOW = "clock.t"

# `clock_timestamp()`, so that a claim that waited on a row lock is stamped after the wait. Where
# the holder aborts the stamp can precede the wait, which is safe as the worker counts its deadline
# from before the claim.
_CLAIM_INSTANT = "COALESCE(%s::timestamptz, clock_timestamp())"


def now_minus(seconds: float) -> str:
    """Fixed point, so the text has one form for any value."""
    return f"({_NOW} - make_interval(secs => {float(seconds):.6f}))"


def _cutoff(seconds: float) -> str:
    """For a statement whose FROM clause cannot include `_CLOCK`."""
    return f"(SELECT {now_minus(seconds)} FROM {_CLOCK})"


def live_at(now: str, untracked_cutoff: str, deadline_cutoff: str) -> str:
    """The rows the backlog counts. `IS NOT TRUE` counts a row whose lease columns are NULL."""
    abandoned = _abandoned_at(now, untracked_cutoff, deadline_cutoff)
    return f"(state IN ('pending', 'running') AND {abandoned} IS NOT TRUE AND kind = 'build')"


UNTRACKED_LEASE = timedelta(seconds=LEASE_SECONDS)

# Must match `jobs.rebuild_mode`.
REBUILD_MODE_PREFIX = "rebuild:"

_BACKLOG_LOCK_KEY = 0x4446_4F5F_4F50_424C  # "DFO_OPBL" packed into an int


def utc_now() -> datetime:
    return datetime.now(UTC)


class OperationBacklogFull(Exception):
    """The live-row count is at the cap. An advisory lock serialises count and insert, and a known
    id returns its row. The API answers a retryable 503.
    """

    def __init__(self, *, in_flight: int, limit: int) -> None:
        self.in_flight = in_flight
        self.limit = limit
        super().__init__(
            f"datasets.operation already holds {in_flight} live pending/running row(s), at or "
            f"above the configured backlog max {limit}"
        )


def _guarded[T](failure_prefix: str, run: Callable[[], T]) -> T:
    failure: str | None = None
    sqlstate: str | None = None
    try:
        return run()
    except OperationBacklogFull:
        raise
    except Exception as exc:
        # Raise outside this handler to keep `__context__` unset.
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
    """Fail every abandoned row as retryable `internal_error` and return how many.

    Only v1 rows and `kinds` this image names are changed. Rebuilds of stored versions are failed in
    a separate transaction, as it locks version rows while holding job rows and a takedown holds
    them in the other order. Neither waits on a locked job row.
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
            # Every transaction locks version rows in id order.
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
    """Delete old `done` and `failed` rows in batches and return how many.

    The outer predicate repeats the test, so a row reset to `pending` meanwhile stays. A failed file
    job stays while its version row exists, as it is the only record of the refusal.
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
