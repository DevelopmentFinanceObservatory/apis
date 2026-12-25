"""Run `LiveOperationStore` SQL against a shared in-memory SQLite database.

One store lock serialises transactions. Foreign keys are not enforced. The lease-end expression
`claimed_at + make_interval(secs => lease_seconds)` runs as a registered `lease_end`
function, since SQLite has no interval arithmetic. `before_backlog_lock` runs
at the advisory-lock boundary, after the unlocked read, for deterministic race setup.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timedelta
from typing import override

from dfo_apis.datasets.serving.operations.store import LiveOperationStore, Operation
from dfo_apis.datasets.serving.operations.task_client import FakeTaskClient
from dfo_apis.stores.database.clock import utc_now
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.materialise.vocabulary.trace import UNKNOWN_FAMILY

_OPERATION_SCHEMA = """
CREATE TABLE datasets.operation (
    id TEXT PRIMARY KEY,
    request_identity TEXT NOT NULL,
    options TEXT NOT NULL,
    coverage_stamp TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'pending',
    estimate_rows INTEGER NOT NULL,
    estimate_requests INTEGER NOT NULL,
    rows_written INTEGER NOT NULL DEFAULT 0,
    subject_id TEXT,
    content_version TEXT,
    refusal_code TEXT,
    attempt_count INTEGER NOT NULL DEFAULT 0,
    claimed_at TEXT,
    lease_seconds INTEGER,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    submission_count INTEGER NOT NULL DEFAULT 0,
    retryable INTEGER,
    dispatched_at TEXT,
    submitted_at TEXT NOT NULL,
    origin_catalogue_build_id TEXT,
    refusal TEXT,
    final_delivery INTEGER,
    confirmed_at TEXT,
    family TEXT,
    submission_attempts INTEGER,
    submission_attempts_of INTEGER,
    resume_state TEXT,
    reset_at TEXT,
    kind TEXT,
    priority TEXT,
    dataset TEXT,
    fingerprint TEXT
);
-- `maintenance.run_age_operations` deletes aged rows of this table and of the next beside aged
-- operations, and `_version_record_store` takes them from here with the rest of this schema.
CREATE TABLE datasets.file_read (
    subject_id TEXT NOT NULL,
    content_version TEXT NOT NULL,
    artifact_digest TEXT NOT NULL,
    read_at TEXT NOT NULL,
    PRIMARY KEY (subject_id, content_version, artifact_digest)
);
CREATE TABLE datasets.version_sum_refusal (
    subject_id TEXT NOT NULL,
    content_version TEXT NOT NULL,
    options_sha256 TEXT NOT NULL,
    rendered_under TEXT NOT NULL,
    fold_version INTEGER NOT NULL,
    method_status TEXT NOT NULL,
    axis TEXT NOT NULL,
    precondition TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    PRIMARY KEY (
        subject_id, content_version, options_sha256, rendered_under, fold_version, method_status
    )
);
"""

_LEASE_END_SQL = "claimed_at + make_interval(secs => lease_seconds)"

# `operation_store._now_minus` writes its seconds in fixed point, so this is every form it emits.
_NOW_MINUS = re.compile(r"\(clock\.t - make_interval\(secs => (-?[0-9]+\.[0-9]+)\)\)")

_QUOTED_LITERAL_OR_PERCENT = re.compile(r"('(?:[^']|'')*')|%(.)")


def _to_sqlite_paramstyle(sql: str) -> str:
    def _sub(match: re.Match[str]) -> str:
        quoted = match.group(1)
        if quoted is not None:
            return quoted
        following = match.group(2)
        if following == "s":
            return "?"
        if following == "%":
            return "%"
        raise ValueError("Only %s and %% are supported in the query.")

    sql = sql.replace(_LEASE_END_SQL, "lease_end(claimed_at, lease_seconds)")
    # The store's clock: SQLite has no casts to timestamptz and no interval arithmetic.
    sql = sql.replace("%s::timestamptz", "%s")
    sql = _NOW_MINUS.sub(r"seconds_before(clock.t, \1)", sql)
    # The store lock serialises transactions, so SQLite needs no row lock and passes over none.
    sql = sql.replace(" FOR SHARE", "").replace(" FOR UPDATE OF operation SKIP LOCKED", "")
    # SQLite has no arrays: `_sqlite_param` passes a list as a JSON array.
    sql = sql.replace("= ANY(%s)", "IN (SELECT value FROM json_each(%s))")
    return _QUOTED_LITERAL_OR_PERCENT.sub(_sub, sql)


def _lease_end(claimed_at: str | None, lease_seconds: int | None) -> str | None:
    if claimed_at is None or lease_seconds is None:
        return None
    end = datetime.fromisoformat(claimed_at) + timedelta(seconds=lease_seconds)
    return end.isoformat()


def _starts_with(text: str | None, prefix: str | None) -> bool | None:
    return None if text is None or prefix is None else text.startswith(prefix)


def _sqlite_param(value: object) -> object:
    if isinstance(value, dict | list):
        return json.dumps(value)
    if isinstance(value, datetime):
        return value.isoformat()
    return value


_JSON_COLUMNS = frozenset({"request_identity", "options", "refusal", "family", "resume_state"})
_TIMESTAMP_COLUMNS = frozenset(
    {
        "claimed_at",
        "created_at",
        "updated_at",
        "dispatched_at",
        "submitted_at",
        "confirmed_at",
        "read_at",
        "reset_at",
    }
)
_BOOL_COLUMNS = frozenset({"retryable", "final_delivery"})


def _decode_row(row: sqlite3.Row) -> dict[str, object]:
    decoded: dict[str, object] = {}
    for key in row.keys():  # noqa: SIM118 -- sqlite3.Row.__iter__ yields values, not keys
        value = row[key]
        if isinstance(value, str) and key in _JSON_COLUMNS:
            value = json.loads(value)
        elif isinstance(value, str) and key in _TIMESTAMP_COLUMNS:
            value = datetime.fromisoformat(value)
        elif isinstance(value, int) and key in _BOOL_COLUMNS:
            # SQLite stores booleans as 1/0. Keep NULL where the column is unset.
            value = bool(value)
        decoded[key] = value
    return decoded


class _OperationFakeTransaction:
    def __init__(self, conn: sqlite3.Connection, store: FakeOperationDatasetStore) -> None:
        self._conn = conn
        self._store = store

    def execute(self, sql: str, params: Sequence[object] = ()) -> None:
        if sql.strip().upper().startswith("SELECT PG_ADVISORY_XACT_LOCK"):
            # The store lock serialises transactions, so SQLite needs no advisory-lock function.
            # Invoke the hook at this boundary so tests can inject a competing write.
            if self._store.before_backlog_lock is not None:
                self._store.before_backlog_lock(self._conn)
            return
        self._conn.execute(_to_sqlite_paramstyle(sql), tuple(_sqlite_param(p) for p in params))

    def fetch_one(self, sql: str, params: Sequence[object] = ()) -> Mapping[str, object] | None:
        rows = self.fetch_all(sql, params)
        if not rows:
            return None
        if len(rows) > 1:
            raise ValueError(f"fetch_one got {len(rows)} rows for {sql!r}")
        return rows[0]

    def fetch_all(self, sql: str, params: Sequence[object] = ()) -> list[Mapping[str, object]]:
        cursor = self._conn.execute(
            _to_sqlite_paramstyle(sql), tuple(_sqlite_param(p) for p in params)
        )
        return [_decode_row(row) for row in cursor.fetchall()]


def _seconds_before(at: str, seconds: float) -> str:
    return (datetime.fromisoformat(at) - timedelta(seconds=seconds)).isoformat()


def database_clock(
    conn: sqlite3.Connection,
    clock: Callable[[], datetime],
    row_clock: Callable[[], datetime] | None = None,
) -> None:
    """Give `conn` the `statement_timestamp()` a `LiveOperationStore` with no clock of its own
    reads, answering `clock`, the `clock_timestamp()` it reads once a row lock is held,
    answering `row_clock` (`clock` by default), and the arithmetic its statements do on them."""
    conn.create_function("statement_timestamp", 0, lambda: clock().isoformat())
    conn.create_function("clock_timestamp", 0, lambda: (row_clock or clock)().isoformat())
    conn.create_function("seconds_before", 2, _seconds_before, deterministic=True)


class FakeOperationDatasetStore:
    """Share one SQLite connection across transactions so committed writes remain visible.
    `clock` is the database's clock, which a `LiveOperationStore` built with no `now` reads, and
    `row_lock_wait` how far `clock_timestamp()` runs ahead of it, as a statement that waited
    that long for a row lock reads it."""

    def __init__(self, *, clock: Callable[[], datetime] = utc_now) -> None:
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.create_function("lease_end", 2, _lease_end, deterministic=True)
        self._conn.create_function("starts_with", 2, _starts_with, deterministic=True)
        database_clock(self._conn, lambda: self.clock(), lambda: self.clock() + self.row_lock_wait)
        self.clock = clock
        self.row_lock_wait = timedelta(0)
        self._conn.execute("ATTACH DATABASE ':memory:' AS datasets")
        self._conn.executescript(_OPERATION_SCHEMA)
        self._conn.execute("CREATE TABLE datasets.v2_version (id TEXT PRIMARY KEY)")
        self._lock = threading.Lock()
        self.before_backlog_lock: Callable[[sqlite3.Connection], None] | None = None

    def close(self) -> None:
        self._conn.close()

    @contextmanager
    def transaction(
        self, *, deadline: float | None = None
    ) -> Generator[_OperationFakeTransaction, None, None]:
        with self._lock:
            tx = _OperationFakeTransaction(self._conn, self)
            try:
                yield tx
            except BaseException:
                self._conn.rollback()
                raise
            else:
                self._conn.commit()


class CutInOperationStore(LiveOperationStore):
    """A `LiveOperationStore` over `FakeOperationDatasetStore` that runs `cut_in` once, on entry
    to the next `create_or_join`, as another caller's whole queueing landing after this caller
    started and before its create. With `losing_the_first_create` as the task client, the row
    that caller wrote stays undispatched, so a later caller that took the row for its own would
    create its task again."""

    cut_in: Callable[[], object] | None = None

    def __init__(self, *, backlog_max: int = 20, now: Callable[[], datetime] | None = None) -> None:
        if now is None:
            super().__init__(store=FakeOperationDatasetStore(), backlog_max=backlog_max)
        else:
            super().__init__(store=FakeOperationDatasetStore(), backlog_max=backlog_max, now=now)

    @override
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
        cut_in, self.cut_in = self.cut_in, None
        if cut_in is not None:
            cut_in()
        return super().create_or_join(
            request_identity=request_identity,
            options=options,
            coverage_stamp=coverage_stamp,
            origin_catalogue_build_id=origin_catalogue_build_id,
            estimate=estimate,
            headroom=headroom,
            reset_done=reset_done,
            reset_spacing=reset_spacing,
        )


def losing_the_first_create() -> FakeTaskClient:
    """A task client that records every create and raises on the first, as a create whose
    outcome was lost."""
    lost: list[bool] = []

    def lose_first(_operation_id: str, _submission_count: int) -> None:
        if not lost:
            lost.append(True)
            raise TimeoutError("create_task deadline exceeded")

    return FakeTaskClient(on_enqueue=lose_first)


def cut_in_task_client(row: str) -> FakeTaskClient:
    """The task client of a `CutInOperationStore` test: one that loses the cutting-in caller's
    create (`lost_create`), or one that creates every task (`done`)."""
    return losing_the_first_create() if row == "lost_create" else FakeTaskClient()


def cutting_in(
    operation_store: LiveOperationStore,
    tasks: FakeTaskClient,
    queue: Callable[[], object],
    *,
    row: str,
) -> Callable[[], None]:
    """The cut-in that runs `queue` as the other caller and, for `done`, runs its operation to
    completion, as a worker finishing it before this caller's create."""

    # `_version_record_store` imports this module, so its basis is read when the cut-in runs.
    from tests.apis.datasets._version_record_store import TEST_BASIS

    def cut_in() -> None:
        queue()
        if row != "done":
            return
        ((operation_id, submission),) = tasks.enqueued
        claimed = operation_store.claim(
            operation_id, submission_count=submission, lease_seconds=60, final_delivery=False
        )
        assert claimed is not None
        assert operation_store.complete(
            operation_id,
            attempt=claimed.attempt_count,
            subject_id="spec_a",
            content_version="cv_a",
            confirmed_at=claimed.updated_at,
            family=UNKNOWN_FAMILY,
            basis=TEST_BASIS,
        )

    return cut_in
