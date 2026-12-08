"""Refills the move facts of recently read files once the facts stamp moves, before a reader
asks for them.

A file's move facts are keyed by the facts stamp (`move_facts.facts_stamp`): the code index's
content hash, the release's coverage key and the facts' format. A release that moves the
stamp, at a deploy that changes the index or an import that changes the coverage, leaves every
stored file with no row under it, and a door that lists such a file answers with no facts and
offers its refill (`move_facts_refill.deliver_manifest`). The sweep reads those facts ahead of
the readers, for the files a reader listed in the last `SWEEP_WINDOW`, so a reader of a
recently read file finds them stored. A file the sweep has not reached, or one last read
before the window, keeps the lazy refill.

A file's last read is `datasets.file_read.read_at`, which a listing writes: every door that
answers a manifest and every analysis root read, the Presentation frames, components and
shares doors among them, write it for each bare frame-layout Parquet file they list, at most
once an hour a process (`move_facts_refill.offer_served_refills`, `mark_listed_read`). The
sweep and the refills read files for no caller and write none, so the window holds the files
callers read, whatever the sweeps before it refilled. The daily `datasets-maintenance
age-operations` run deletes the reads older than `FILE_READ_RETENTION`.

Each Datasets process ensures the sweep of the stamp it serves when it opens its release, at
startup and after each release swap (`follow_stamp_moves`), on a surface whose operation store
and task client the lifespan built. The sweep is one operation row per stamp: its
`request_identity` is `{sweep_move_facts: <stamp>}`, keyed under no catalogue build
(`SWEEP_CATALOGUE_BUILD`), so every process and every catalogue build ensures the same row, and
`create_or_join` with `reset_done` false keeps a finished sweep finished. A queue of a refill
recovers the sweep (`recover_sweep`): the first one under a stamp in a process ensures it, so a
row a full backlog kept from startup is created then, at most once every
`SWEEP_REFUSED_RETRY_SECONDS` while the backlog stays full; later ones read the row, recreate
a lost task create, and reset a row that failed retryable or was abandoned, at most once every
`SWEEP_RESET_INTERVAL_SECONDS` a stamp, so a sweep that fails for a reason of its own costs a
process its runs at most once an hour. A process that
reads the row `done` remembers it and reads it no more.

The worker runs it (`worker.sweep_move_facts`): it selects the files (`SweptFiles.select`), every
`(subject_id, content_version, artifact_digest)` read since the window opened with no row of
`datasets.move_facts` under the sweep's stamp, of no derived version (an `ops_` subject),
newest read first, after the run's cursor, up to `SWEEP_MAX_FILES` across the whole sweep. It
then reads each file's facts in the worker's process (`move_facts_refill.refill_move_facts`),
for each link that links the file, under the background ledger class, as a refill does. Where
the sweep resumes is on its row (`SweepProgress`, `Operation.resume_state`): after each file
whose read ends, with facts or for a reason of the file's own, the worker records the file as
the keyset cursor, so a requeue, a transient failure or a reset resumes after it and a file
costs the sweep at most one try per stamp.

A file whose read ends for a reason of its own is logged and left to the lazy refill: it is
gone, over the ledger or past the fold ceiling (`FactsUnreadable`), out of its budget
(`FactsUnread`), or there is nothing to read (`RefillOutcome.NOTHING`). A store failure, a
failed read of the names (`FactsNamesUnread`) or a declined reservation fails the run, which
takes the transient path and spends an attempt, and the next run retries the file. Any other
failure is counted against the run: `worker.SWEEP_FAILURE_STREAK` of them in a row, or more
than half the files a run reached, fail it the same way, and the cursor stays before them.

Before each file the sweep hands the slot back when a mint, export or head check waits for a
worker now (`OperationStore.foreground_waiting`), until it has spent `SWEEP_YIELD_BUDGET`
handed back, and when less than `worker.SWEEP_FILE_RESERVE_S` of the run's work deadline
remains. A sweep that hands the slot back moves its row to a new submission
(`OperationStore.resubmit`), so a yield spends none of the submission's attempts, and the
worker route schedules that submission's task `SWEEP_RETRY_SECONDS` ahead, or at once after a
deadline.

A worker serving another stamp than the sweep's, as during a deploy or before the worker's own
release swap, reads nothing and hands the row back the same way, until the row is
`SWEEP_INDEX_WAIT` old, when no worker serving it is still expected and the row finishes. A
sweep that reaches the end of its files finishes its row `done`, naming no version
(`OperationStore.finish`). The operations poll answers a sweep's id `operation_not_found`.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Protocol, cast

from dataset_store import DatasetStore
from datasets_api.config import DatasetsBuildSettings
from datasets_api.operation_store import (
    Operation,
    OperationBacklogFull,
    OperationStore,
    compute_operation_id,
)
from datasets_api.operations.dispatch import claim_and_dispatch, dispatch_if_due
from datasets_api.operations.head_check import (
    HEAD_CHECK_ENQUEUE_TIMEOUT_SECONDS,
    HEAD_CHECK_HEADROOM_SHARE,
    HEAD_CHECK_OPTIONS,
)
from datasets_api.operations.task_client import TaskClient
from datasets_api.store_errors import DatasetsStoreUnavailable
from dfo_platform.store_errors import extract_sqlstate, safe_diagnostics
from graph_release.context import bound_served_release
from series_coverage.index import Estimate

if TYPE_CHECKING:
    from graph_release.service import ReleaseService

logger = logging.getLogger(__name__)

# The `request_identity` key that marks an operation as a move facts sweep, with the facts
# stamp it sweeps.
SWEEP_MARKER = "sweep_move_facts"

SWEEP_CATALOGUE_BUILD = ""
"""The origin catalogue build a sweep row is keyed under: none, so one row serves the stamp
whatever build each process that ensures it has loaded. The worker runs a row of no build under
the published build (`worker_app`)."""

SWEEP_WINDOW = timedelta(days=7)
"""How far back a file's last read (`datasets.file_read`) may lie for the sweep to read it.
Dev served 2,353 distinct versions of `spec_` subjects in the 7 days to 2026-12-07, with one or
two frame-layout files each."""

FILE_READ_RETENTION = SWEEP_WINDOW + timedelta(days=1)
"""How long `datasets.file_read` keeps a file's last read: the sweep's window and a day's
margin, so the daily `datasets-maintenance age-operations` run deletes no read a sweep may
still select (`version_store.delete_aged_file_reads`)."""

SWEEP_MAX_FILES = 10_000
"""The most files one sweep passes, across its runs (`SweepProgress.files`)."""

SWEEP_YIELD_BUDGET = timedelta(hours=1)
"""The longest a sweep hands its slot back to waiting mints, exports and head checks, summed
over its yields (`SweepProgress.yielded_seconds`). Past it the sweep reads on whatever waits,
so steady foreground load delays a stamp's sweep by an hour at most."""

SWEEP_RESET_INTERVAL_SECONDS = 3600.0
"""The least time between two resets a process makes of a stamp's sweep row that failed
retryable or was abandoned (`recover_sweep`), so a sweep that fails on every run for a
reason of its own spends a process's worker runs at most once an hour."""

SWEEP_REFUSED_RETRY_SECONDS = 60.0
"""How long a process waits before it creates a sweep again after a full backlog refused it
(`recover_sweep`), so the listings after a stamp move, when refills fill the backlog, do not
each take the backlog lock."""

SWEEP_RETRY_SECONDS = 60
"""How far ahead the worker route schedules a sweep that handed its slot back to a waiting
mint, or that a worker serving another stamp read nothing of."""

SWEEP_INDEX_WAIT = timedelta(hours=1)
"""How long a sweep waits for a worker that serves its stamp. A rollout swaps every worker
within minutes, so a sweep older than this names a stamp no worker is expected to serve, and
it finishes."""

_ZERO_ESTIMATE = Estimate(rows=0, requests=0)

# The subject id prefix of a derived version, whose files no sweep reads.
_DERIVED_SUBJECT_PREFIX = "ops_"


def sweep_identity(stamp: str) -> dict[str, object]:
    """The `request_identity` of the sweep of `stamp`."""
    return {SWEEP_MARKER: stamp}


def sweep_stamp(request_identity: object) -> str | None:
    """The stamp a sweep operation's `request_identity` names, or `None` for any other
    operation."""
    if not isinstance(request_identity, Mapping):
        return None
    stamp = request_identity.get(SWEEP_MARKER)
    return stamp if isinstance(stamp, str) else None


def sweep_operation_id(stamp: str) -> str:
    """The operation id of the sweep of `stamp`, which every process computes alike."""
    return compute_operation_id(
        request_identity=sweep_identity(stamp),
        origin_catalogue_build_id=SWEEP_CATALOGUE_BUILD,
        options=HEAD_CHECK_OPTIONS.model_dump(mode="json"),
    )


class SweepQueueDeps(Protocol):
    """What ensuring a sweep reads (`move_facts_refill.ServedRefillQueue` has it)."""

    @property
    def settings(self) -> DatasetsBuildSettings: ...

    @property
    def operation_store(self) -> OperationStore: ...

    @property
    def task_client(self) -> TaskClient: ...

    @property
    def facts_stamp(self) -> str: ...


# What this process knows of the sweep of each stamp: the stamps whose row it ensured, so a
# listing that recovers the sweep (`recover_sweep`) creates it at most once per stamp, the
# stamps whose row it read `done`, so a listing reads it no more, and the monotonic instant a
# full backlog last refused each stamp's create or the process last reset its row. A release
# swap clears them.
_ensured: set[str] = set()
_done: set[str] = set()
_refused_at: dict[str, float] = {}
_reset_at: dict[str, float] = {}
_ensured_lock = threading.Lock()
_monotonic = time.monotonic


def ensure_sweep(deps: SweepQueueDeps) -> bool:
    """Queue the sweep of `deps.facts_stamp` unless its row is live or finished: create a
    missing row, reset a retryable failed or abandoned one, or claim a `pending` row whose task
    create was lost. A new row leaves half of `DATASETS_OPERATION_BACKLOG_MAX` free, as a
    refill's does. Returns whether the row stands, which the process remembers for the stamp
    (`recover_sweep`), with the instant a full backlog refused it and whether the row is
    `done`. Every failure, a full backlog among them, is logged and swallowed and returns
    false."""
    stamp = deps.facts_stamp
    try:
        operation, wrote = deps.operation_store.create_or_join(
            request_identity=sweep_identity(stamp),
            options=HEAD_CHECK_OPTIONS.model_dump(mode="json"),
            coverage_stamp="",
            origin_catalogue_build_id=SWEEP_CATALOGUE_BUILD,
            estimate=_ZERO_ESTIMATE,
            headroom=deps.settings.operation_backlog_max // HEAD_CHECK_HEADROOM_SHARE,
            reset_done=False,
        )
    except OperationBacklogFull as exc:
        with _ensured_lock:
            _refused_at[stamp] = _monotonic()
        logger.warning("Datasets move facts sweep of stamp %r not queued: %s", stamp, exc)
        return False
    except Exception:
        logger.warning("Datasets move facts sweep of stamp %r not queued", stamp, exc_info=True)
        return False
    with _ensured_lock:
        _ensured.add(stamp)
        _refused_at.pop(stamp, None)
        if operation.state == "done":
            _done.add(stamp)
    dispatch = dispatch_if_due if wrote else claim_and_dispatch
    try:
        dispatch(
            operation,
            operation_store=deps.operation_store,
            task_client=deps.task_client,
            timeout=HEAD_CHECK_ENQUEUE_TIMEOUT_SECONDS,
        )
    except Exception:
        logger.warning("Datasets move facts sweep of stamp %r not dispatched", stamp, exc_info=True)
    return True


def forget_ensured_stamps() -> None:
    """Forget what this process knows of each stamp's sweep, so the next listing under the
    stamp a swap serves ensures its sweep again (`recover_sweep`)."""
    with _ensured_lock:
        _ensured.clear()
        _done.clear()
        _refused_at.clear()
        _reset_at.clear()


def follow_stamp_moves(
    release: ReleaseService, queue: Callable[[], SweepQueueDeps]
) -> Callable[[], None]:
    """Ensure the sweep of the stamp the process serves (`ensure_sweep`) under `release`'s
    served release now, and again after each swap, in the recheck thread
    (`ReleaseService.on_swap`), which first forgets the stamps ensured before it
    (`forget_ensured_stamps`). `queue` builds the deps under the bound release, so the stamp
    is the swapped release's. Returns the call that stops following the swaps."""

    def ensure() -> None:
        try:
            with bound_served_release(release):
                deps = queue()
        except Exception:
            logger.warning("Datasets move facts sweep not queued", exc_info=True)
            return
        ensure_sweep(deps)

    def swapped(_release: object) -> None:
        forget_ensured_stamps()
        ensure()

    ensure()
    return release.on_swap(swapped)


def recover_sweep(deps: SweepQueueDeps) -> None:
    """Recover the sweep of `deps.facts_stamp` for a listing of a file due under it. A stamp
    whose row this process read `done` needs nothing. The first listing of a stamp in this
    process ensures the sweep (`ensure_sweep`), which creates the row a startup or swap left
    missing, and a row a full backlog refused waits `SWEEP_REFUSED_RETRY_SECONDS` before the
    next try. Once it stands, each listing reads the row: one that is gone is ensured again,
    which creates it, one that failed retryable or was abandoned is ensured again, which
    resets it, at most once every `SWEEP_RESET_INTERVAL_SECONDS`, and a `pending` row whose
    task create was lost past `dispatch.ENQUEUE_RECOVERY_SECONDS` has its task created again
    (`claim_and_dispatch`). Every failure is logged and swallowed."""
    stamp = deps.facts_stamp
    with _ensured_lock:
        if stamp in _done:
            return
        ensured = stamp in _ensured
        refused_at = _refused_at.get(stamp)
    if not ensured:
        if refused_at is None or _monotonic() - refused_at >= SWEEP_REFUSED_RETRY_SECONDS:
            ensure_sweep(deps)
        return
    try:
        operation = deps.operation_store.get(sweep_operation_id(stamp))
        if operation is None:
            ensure_sweep(deps)
            return
        if _resettable(operation, deps=deps):
            now = _monotonic()
            with _ensured_lock:
                reset_at = _reset_at.get(stamp)
                due = reset_at is None or now - reset_at >= SWEEP_RESET_INTERVAL_SECONDS
                if due:
                    _reset_at[stamp] = now
            if due:
                ensure_sweep(deps)
            return
        if operation.state == "done":
            with _ensured_lock:
                _done.add(stamp)
            return
        claim_and_dispatch(
            operation,
            operation_store=deps.operation_store,
            task_client=deps.task_client,
            timeout=HEAD_CHECK_ENQUEUE_TIMEOUT_SECONDS,
        )
    except Exception:
        logger.warning("Datasets move facts sweep of stamp %r not recovered", stamp, exc_info=True)


def _resettable(operation: Operation, *, deps: SweepQueueDeps) -> bool:
    """Whether the sweep row `operation` is one `create_or_join` resets: failed retryable, or
    abandoned at the instant the store read it. A `done` row is final."""
    if operation.state == "failed":
        return operation.retryable is True
    return operation.abandoned(
        operation.read_at,
        deadline=timedelta(seconds=deps.settings.operation_deadline_seconds),
    )


@dataclass(frozen=True)
class SweepCursor:
    """The last file a sweep passed, in its selection's order: newest read first, then by
    subject, version and digest, each descending."""

    read_at: datetime
    subject_id: str
    content_version: str
    artifact_digest: str


@dataclass(frozen=True)
class SweepProgress:
    """Where a sweep's next run starts, stored on its row (`Operation.resume_state`): the last
    file it passed (`cursor`), how many it has passed (`files`), the seconds it has spent
    handed back to waiting work (`yielded_seconds`), and whether its last run ended by handing
    its slot back (`yielding`), so the next run adds the time since to `yielded_seconds`."""

    cursor: SweepCursor | None = None
    files: int = 0
    yielded_seconds: float = 0.0
    yielding: bool = False

    @classmethod
    def of(cls, resume_state: Mapping[str, object] | None) -> SweepProgress:
        """The progress `resume_state` records, a new sweep's when it records none or one
        this image cannot read."""
        if not resume_state:
            return cls()
        try:
            cursor = resume_state.get("cursor")
            return cls(
                cursor=None
                if cursor is None
                else SweepCursor(
                    read_at=datetime.fromisoformat(str(cast(Mapping, cursor)["read_at"])),
                    subject_id=str(cast(Mapping, cursor)["subject_id"]),
                    content_version=str(cast(Mapping, cursor)["content_version"]),
                    artifact_digest=str(cast(Mapping, cursor)["artifact_digest"]),
                ),
                files=int(cast(int, resume_state.get("files", 0))),
                yielded_seconds=float(cast(float, resume_state.get("yielded_seconds", 0.0))),
                yielding=bool(resume_state.get("yielding", False)),
            )
        except (KeyError, TypeError, ValueError):
            logger.warning("Datasets move facts sweep: unreadable resume state %r", resume_state)
            return cls()

    def to_json(self) -> dict[str, object]:
        """The `resume_state` this progress is stored as."""
        cursor = self.cursor
        return {
            "cursor": None
            if cursor is None
            else {
                "read_at": cursor.read_at.isoformat(),
                "subject_id": cursor.subject_id,
                "content_version": cursor.content_version,
                "artifact_digest": cursor.artifact_digest,
            },
            "files": self.files,
            "yielded_seconds": self.yielded_seconds,
            "yielding": self.yielding,
        }

    def passed(self, file: SweptFile) -> SweepProgress:
        """This progress once the sweep has passed `file`."""
        return replace(
            self,
            cursor=SweepCursor(
                read_at=file.read_at,
                subject_id=file.subject_id,
                content_version=file.content_version,
                artifact_digest=file.artifact_digest,
            ),
            files=self.files + 1,
        )


@dataclass(frozen=True)
class SweptFile:
    """A file a sweep reads the facts of, the version that links it, and its last read."""

    subject_id: str
    content_version: str
    artifact_digest: str
    read_at: datetime


class SweptFiles(Protocol):
    """Selects the files a sweep reads (`LiveSweptFiles`)."""

    def select(
        self, *, stamp: str, since: datetime, after: SweepCursor | None, limit: int
    ) -> list[SweptFile]:
        """The files read at or after `since` (`datasets.file_read`) with no row of
        `datasets.move_facts` under `stamp`, of no derived version, newest read first and then
        by subject, version and digest, each descending, after `after` in that order, at most
        `limit`."""
        ...


_SWEPT_FILES_SQL = (
    "SELECT r.subject_id, r.content_version, r.artifact_digest, r.read_at "
    "FROM datasets.file_read AS r "
    "WHERE r.read_at >= %s {after}"
    "AND substr(r.subject_id, 1, 4) <> %s "
    "AND NOT EXISTS (SELECT 1 FROM datasets.move_facts AS n "
    "WHERE n.subject_id = r.subject_id AND n.content_version = r.content_version "
    "AND n.artifact_digest = r.artifact_digest AND n.stamp = %s) "
    "ORDER BY r.read_at DESC, r.subject_id DESC, r.content_version DESC, "
    "r.artifact_digest DESC "
    "LIMIT %s"
)

# The keyset condition of a run that resumes after a cursor (`SweepCursor`).
_AFTER_SQL = (
    "AND (r.read_at, r.subject_id, r.content_version, r.artifact_digest) < (%s, %s, %s, %s) "
)


class LiveSweptFiles:
    """`SweptFiles` over `datasets.file_read`, read in one statement down the
    `file_read_recency` index from the cursor, with one probe of `datasets.move_facts`'s
    primary key for each file read."""

    def __init__(self, *, store: DatasetStore) -> None:
        self._store = store

    def select(
        self, *, stamp: str, since: datetime, after: SweepCursor | None, limit: int
    ) -> list[SweptFile]:
        """See `SweptFiles.select`.

        Raises:
            DatasetsStoreUnavailable: The read failed.
        """
        keyset: tuple[object, ...] = (
            ()
            if after is None
            else (after.read_at, after.subject_id, after.content_version, after.artifact_digest)
        )
        sql = _SWEPT_FILES_SQL.format(after="" if after is None else _AFTER_SQL)
        failure: str | None = None
        sqlstate: str | None = None
        rows: list[Mapping[str, object]] = []
        try:
            with self._store.transaction() as tx:
                rows = tx.fetch_all(sql, (since, *keyset, _DERIVED_SUBJECT_PREFIX, stamp, limit))
        except Exception as exc:
            failure = f"selecting the files to sweep failed: {safe_diagnostics(exc)}"
            sqlstate = extract_sqlstate(exc)
        if failure is not None:
            raise DatasetsStoreUnavailable(failure, sqlstate=sqlstate)
        return [
            SweptFile(
                subject_id=cast(str, row["subject_id"]),
                content_version=cast(str, row["content_version"]),
                artifact_digest=cast(str, row["artifact_digest"]),
                read_at=cast(datetime, row["read_at"]),
            )
            for row in rows
        ]


__all__ = [
    "FILE_READ_RETENTION",
    "SWEEP_CATALOGUE_BUILD",
    "SWEEP_INDEX_WAIT",
    "SWEEP_MARKER",
    "SWEEP_MAX_FILES",
    "SWEEP_REFUSED_RETRY_SECONDS",
    "SWEEP_RESET_INTERVAL_SECONDS",
    "SWEEP_RETRY_SECONDS",
    "SWEEP_WINDOW",
    "SWEEP_YIELD_BUDGET",
    "LiveSweptFiles",
    "SweepCursor",
    "SweepProgress",
    "SweepQueueDeps",
    "SweptFile",
    "SweptFiles",
    "ensure_sweep",
    "follow_stamp_moves",
    "forget_ensured_stamps",
    "recover_sweep",
    "sweep_identity",
    "sweep_operation_id",
    "sweep_stamp",
]
