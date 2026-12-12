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
once an hour a process (`move_facts_refill.offer_listed_reads`, `mark_listed_read`). The
sweep and the refills read files for no caller and write none, so the window contains the files
callers read, whatever the sweeps before it refilled. The daily `datasets-maintenance
age-operations` run deletes the reads older than `FILE_READ_RETENTION`.

Each Datasets process ensures the sweep of the stamp it serves when it opens its release, at
startup on a daemon thread, so startup waits for no store, and after each release swap
(`follow_stamp_moves`), on a surface whose operation store and task client the lifespan
built. The sweep is one operation row per stamp: its `request_identity` is
`{sweep_move_facts: <stamp>}`, keyed under no catalogue build (`SWEEP_CATALOGUE_BUILD`), so
every process and every catalogue build ensures the same row, and `create_or_join` with
`reset_done` false keeps a finished sweep finished. A listing of a due file recovers the
sweep (`recover_sweep`) in a pool job no door waits for, offered at most once every
`SWEEP_RECOVER_INTERVAL_SECONDS` a process and stamp (`claim_recovery`): the first one under a stamp in a
process ensures it, so a row that a full backlog or a store failure kept from startup is
created then, at most once every `SWEEP_REFUSED_RETRY_SECONDS` while the create fails; later
ones read the row, recreate a lost task create, and reset a row that failed retryable or was
abandoned. The row records its last reset (`Operation.reset_at`), and the reset statement
refuses another within `SWEEP_RESET_INTERVAL_SECONDS` of it, or of the row's creation before its
first reset (`create_or_join`'s `reset_spacing`), so a sweep that fails costs its runs at most
once an hour across every process, its first restart included. A process that
reads the row `done` remembers it and reads it no more.

The worker runs it (`worker.sweep_move_facts`): it selects the files (`SweptFiles.select`), every
`(subject_id, content_version, artifact_digest)` read since the window opened with no row of
`datasets.move_facts` under the sweep's stamp, of no derived version (an `ops_` subject),
newest read first, after the run's cursor, a page of `SWEEP_PAGE_FILES` at a time, up to
`SWEEP_MAX_FILES` across the whole sweep. It then reads each file's facts in the worker's
process (`move_facts_refill.refill_move_facts`), for each link that links the file, under the
background ledger class, as a refill does. Where the sweep resumes is on its row
(`SweepProgress`, `Operation.resume_state`): after each file it passes, the worker records the
file as the keyset cursor, so a requeue, a transient failure or a reset resumes after it,
and a reset keeps the deferred files and their tries. A file costs a pass over the sweep's files
at most `SWEEP_HELD_TRIES` tries.

What a file's read does next follows one taxonomy (`worker.swept_file_class`):

- `OWN`, a closed list of outcomes that prove the file itself is at fault: it is gone, over
  the ledger or past the fold ceiling (`FactsUnreadable`), or there is nothing to read
  (`RefillOutcome.NOTHING`). The file is passed, logged with what ended it, and left to the
  lazy refill.
- `ENVIRONMENT`: a store failure, a failed read of the names (`FactsNamesUnread`) or a
  declined ledger reservation, which says nothing of the file, and so does a store failure
  of the selection, of the check for waiting work or of a write of the progress. The run backs
  off with the cursor before the file: it moves its row to a new submission, so it spends no
  attempt, scheduled `SWEEP_RETRY_SECONDS` ahead.
- `HELD`: everything else, a read past its budget and any exception the taxonomy does not
  name, as a storage 403 or 503, a transport error or a pool timeout. A large file and a
  failure nobody listed both cause it. The file is passed and deferred for another try
  (`SweepProgress.deferred`, at most `SWEEP_DEFERRED_MAX` files, with its tries), once the
  selection ends, and before a new file is read while the list is full. A deferred file whose read
  is deferred again is passed once the sweep has stored another file since it was deferred, which
  shows the stores answer, or once it has been tried `SWEEP_HELD_TRIES` times; until then
  each such try backs the run off. The first two tries can fall in one run, so the three
  span at least one back-off of `SWEEP_RETRY_SECONDS`. An outage that fails every read as
  deferred therefore passes about one deferred file a minute once it outlasts a back-off, until the
  yield budget is spent, and each later reset passes one or two more.

A finish guard keeps such an outage from finishing a sweep that stored nothing: the sweep
finishes `done` only when it stored at least one file in the pass, or deferred none of the files
it passed. One that reaches the end having stored nothing while it passed deferred files
(`worker.SweepOutcome.UNPROVEN`) records a new pass's progress, its cursor back at the start,
and fails retryable, so the hourly reset retries the whole set. The guard counts any store in
the pass, so the deferred files an outage passes after a file stored before it are left to the
lazy refill. After `SWEEP_MAX_RESTARTS` such restarts the next pass finishes `done`, logging
the deferred files it passed, which the lazy refill covers.

Before each file the sweep hands the slot back when a mint, export or head check waits for a
worker now (`OperationStore.foreground_waiting`), and when less than
`worker.SWEEP_FILE_RESERVE_S` of the run's work deadline remains. A yield, like a backoff,
moves the row to a new submission with its progress in the same statement
(`OperationStore.resubmit`), and the worker route schedules that submission's task
`SWEEP_RETRY_SECONDS` ahead, or at once after a deadline. Yields and backoffs share
`SWEEP_YIELD_BUDGET`: past it the sweep stops yielding, and its next backoff fails the row
retryable for a listing to reset. A waiting row whose task is gone counts as waiting until the
operation deadline, so it can spend the budget with no file read; the budget bounds that to an
hour.

A worker serving another stamp than the sweep's, as during a deploy or before the worker's
release swap, reads nothing and hands the row back the same way, until the row is
`SWEEP_INDEX_WAIT` old, when it fails retryable, so a worker rollout that lags the API's runs
the sweep once it lands. A sweep that ends finishes its row `done`, naming no version
(`OperationStore.finish`), and records in the same statement how it ended
(`SweepProgress.ending`, `SweepEnding`) with the files it stored on its last pass. The
operations poll answers a sweep's id `operation_not_found`.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol, cast

from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.operations.dispatch import claim_and_dispatch, dispatch_if_due
from dfo_apis.datasets.serving.operations.head_check import (
    HEAD_CHECK_ENQUEUE_TIMEOUT_SECONDS,
    HEAD_CHECK_HEADROOM_SHARE,
    HEAD_CHECK_OPTIONS,
)
from dfo_apis.datasets.serving.operations.store import (
    Operation,
    OperationBacklogFull,
    OperationStore,
    compute_operation_id,
)
from dfo_apis.datasets.serving.operations.task_client import TaskClient
from dfo_apis.datasets.wire.refusals.store_errors import DatasetsStoreUnavailable
from dfo_apis.stores.database.store import DatasetStore
from dfo_data_tools.indexes.binding.release import bound_served_release
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate, safe_diagnostics

if TYPE_CHECKING:
    from dfo_data_tools.release.serving.service import ReleaseService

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

SWEEP_PAGE_FILES = 200
"""The most files one selection reads (`SweptFiles.select`). A run reads about 1,500 s of
files at 0.2 to 30 s each, so a page of this size, and the next one when the run goes on,
reads few rows a run does not reach."""

SWEEP_DEFERRED_MAX = 8
"""The most files a sweep holds for another try (`SweepProgress.deferred`). The sweep reads
no new file while the list is full: it tries the held ones again first."""

SWEEP_HELD_TRIES = 3
"""How many times a sweep tries a held file's read before it passes the file when no file has
stored since it was held. The first two tries can fall in one run, when the held file is the
last one selected, so the three tries span at least one back-off, `SWEEP_RETRY_SECONDS`. An
outage that fails every read as held passes about one held file a minute once it outlasts a
back-off, until the yield budget is spent. When no file has stored in the pass, the finish
guard (`worker.SweepOutcome.UNPROVEN`) sweeps those files again; when one stored before the
outage, they are left to the lazy refill."""

SWEEP_MAX_RESTARTS = 2
"""How many times one stamp's sweep starts over after a pass that stored nothing while it
passed held files (`worker.SweepOutcome.UNPROVEN`). A pass past the cap finishes `done` and
logs the held files it passed, which the lazy refill covers: files that fail as held on three
passes an hour apart fail for reasons of their own."""

_HELD_NAMES_MAX = 20
"""The most held files a sweep's progress names for the warning a capped restart logs."""

SWEEP_RECOVER_INTERVAL_SECONDS = 60.0
"""The least time between two recoveries of one stamp's sweep a process offers
(`claim_recovery`), so the listings after a stamp move, nearly all of them due, read the
sweep's row once a minute a process."""

SWEEP_YIELD_BUDGET = timedelta(hours=1)
"""The longest a sweep hands its slot back, summed over its yields
(`SweepProgress.yielded_seconds`): to waiting mints, exports and head checks, and in a backoff
from a store, graph or ledger that failed or ran slow. Past it the sweep reads on whatever
waits, and the next backoff fails the row retryable, so steady foreground load or an outage
holds a stamp's sweep for an hour at most before a listing resets it."""

SWEEP_RESET_INTERVAL_SECONDS = 3600.0
"""The least time between two resets of a stamp's sweep row that failed retryable or was
abandoned, the row's creation counting as the first, so a sweep that fails on every run for a
reason of its own spends worker runs at most once an hour, and an outage from the start spends
`SWEEP_MAX_RESTARTS` restarts over at least that many hours. The reset statement keeps it
across processes from the row's last reset or creation (`create_or_join`'s `reset_spacing`,
`Operation.reset_at`); each process also keeps it from its own last reset (`recover_sweep`)."""

_RESET_SPACING = timedelta(seconds=SWEEP_RESET_INTERVAL_SECONDS)

SWEEP_REFUSED_RETRY_SECONDS = 60.0
"""How long a process waits before it creates a sweep again after a create failed, a full
backlog's refusal or a store failure (`recover_sweep`), so the listings after a stamp move,
when refills fill the backlog or the store browns out, do not each take the backlog lock."""

SWEEP_RETRY_SECONDS = 60
"""How far ahead the worker route schedules a sweep that handed its slot back to a waiting
mint, that backed off an outage, or that a worker serving another stamp read nothing of."""

SWEEP_INDEX_WAIT = timedelta(hours=1)
"""How long a sweep waits for a worker that serves its stamp before its row fails retryable.
A due listing under the stamp resets it, so a worker rollout that lags the API's runs the
sweep once it lands, and a stamp no process serves any more, as after a rollback, is left
failed."""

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
# stamps whose row it read `done`, so a listing reads it no more, and the monotonic instant
# each stamp's create last failed or the process last reset its row. A release swap clears
# them.
ensured_stamps: set[str] = set()
_done: set[str] = set()
create_refused_at: dict[str, float] = {}
row_reset_at: dict[str, float] = {}
_recovered_at: dict[str, float] = {}
_ensured_lock = threading.Lock()
monotonic = time.monotonic


def ensure_sweep(deps: SweepQueueDeps) -> bool:
    """Queue the sweep of `deps.facts_stamp` unless its row is live or finished: create a missing
    row, reset a retryable failed or abandoned one last reset, or created, at least
    `SWEEP_RESET_INTERVAL_SECONDS` ago, or claim a `pending` row whose task create was lost. A
    new row leaves half of `DATASETS_OPERATION_BACKLOG_MAX` free, as a refill's does. Returns
    whether the row stands, which the process remembers for the stamp (`recover_sweep`), with
    whether the row is `done`. Every failure, a full backlog among them, is logged and
    swallowed, returns false, and is remembered with its instant, so `recover_sweep` tries the
    stamp again only after `SWEEP_REFUSED_RETRY_SECONDS`."""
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
            reset_spacing=_RESET_SPACING,
        )
    except OperationBacklogFull as exc:
        with _ensured_lock:
            create_refused_at[stamp] = monotonic()
        logger.warning("Datasets move facts sweep of stamp %r not queued: %s", stamp, exc)
        return False
    except Exception:
        with _ensured_lock:
            create_refused_at[stamp] = monotonic()
        logger.warning("Datasets move facts sweep of stamp %r not queued", stamp, exc_info=True)
        return False
    with _ensured_lock:
        ensured_stamps.add(stamp)
        create_refused_at.pop(stamp, None)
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
        ensured_stamps.clear()
        _done.clear()
        create_refused_at.clear()
        row_reset_at.clear()
        _recovered_at.clear()


def follow_stamp_moves(
    release: ReleaseService,
    queue: Callable[[], SweepQueueDeps],
    *,
    start: Callable[[Callable[[], None]], None] | None = None,
) -> Callable[[], None]:
    """Ensure the sweep of the stamp the process serves (`ensure_sweep`) under `release`'s
    served release now, on a daemon thread `start` runs it on, so a slow store or task client
    delays no startup, and again after each swap, in the recheck thread
    (`ReleaseService.on_swap`), which first forgets the stamps ensured before it
    (`forget_ensured_stamps`). `queue` builds the deps under the bound release, so the stamp
    is the swapped release's. A first ensure that has not run when a listing comes is made
    by the listing (`recover_sweep`). Returns the call that stops following the swaps."""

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

    stop = release.on_swap(swapped)
    (start or _on_daemon_thread)(ensure)
    return stop


def _on_daemon_thread(run: Callable[[], None]) -> None:
    threading.Thread(target=run, name="datasets-sweep-ensure", daemon=True).start()


def claim_recovery(stamp: str) -> bool:
    """Whether a listing due under `stamp` should offer the recovery of its sweep
    (`recover_sweep`): at most once per `SWEEP_RECOVER_INTERVAL_SECONDS` a process, whatever
    the process knows of the row, remembered as offered now when it should. A recovery the
    pool refuses is given back (`release_recovery`)."""
    now = monotonic()
    with _ensured_lock:
        last = _recovered_at.get(stamp)
        if last is not None and now - last < SWEEP_RECOVER_INTERVAL_SECONDS:
            return False
        _recovered_at[stamp] = now
        return True


def release_recovery(stamp: str) -> None:
    """Forget a recovery of `stamp`'s sweep `claim_recovery` gave that never ran, so the next
    due listing offers it."""
    with _ensured_lock:
        _recovered_at.pop(stamp, None)


def recover_sweep(deps: SweepQueueDeps) -> None:
    """Recover the sweep of `deps.facts_stamp` for a listing of a file due under it. A stamp whose
    row this process read `done` needs nothing. The first listing of a stamp in this process
    ensures the sweep (`ensure_sweep`), which creates the row a startup or swap left missing,
    and a row a full backlog refused waits `SWEEP_REFUSED_RETRY_SECONDS` before the next try, as
    does one a store failure refused. Once it stands, each listing reads the row. One that is
    gone is ensured again, which creates it. One that failed retryable or was abandoned is left
    as it is until `SWEEP_RESET_INTERVAL_SECONDS` have passed since the row was created or last
    reset, and since this process last reset it, and is then ensured again, which resets it. A
    `pending` row whose task create was lost past `dispatch.ENQUEUE_RECOVERY_SECONDS` has its
    task created again (`claim_and_dispatch`). Every failure is logged and swallowed."""
    stamp = deps.facts_stamp
    with _ensured_lock:
        if stamp in _done:
            return
        ensured = stamp in ensured_stamps
        refused_at = create_refused_at.get(stamp)
    if not ensured:
        if refused_at is None or monotonic() - refused_at >= SWEEP_REFUSED_RETRY_SECONDS:
            ensure_sweep(deps)
        return
    try:
        operation = deps.operation_store.get(sweep_operation_id(stamp))
        if operation is None:
            ensure_sweep(deps)
            return
        if _resettable(operation, deps=deps):
            if not operation.reset_spaced(operation.read_at, spacing=_RESET_SPACING):
                # The reset statement would refuse it, and a task created for it now would
                # find a row no claim takes.
                return
            now = monotonic()
            with _ensured_lock:
                reset_at = row_reset_at.get(stamp)
                due = reset_at is None or now - reset_at >= SWEEP_RESET_INTERVAL_SECONDS
                if due:
                    row_reset_at[stamp] = now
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
    """Whether the sweep row `operation` is one `ensure_sweep`'s `create_or_join` resets once
    the spacing allows (`Operation.reset_spaced`): failed retryable, or abandoned at the instant
    the store read it. A `done` row is final."""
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
class DeferredFile:
    """A file a sweep passed with its read deferred (`worker.SweptFileClass.HELD`): how many files
    the sweep had stored when it deferred it (`SweepProgress.stored`), and how many times its read
    has been tried (`tries`)."""

    file: SweptFile
    stored: int
    tries: int = 1


class SweepEnding(StrEnum):
    """How a finished sweep ended, recorded on its row (`SweepProgress.ending`). `COMPLETE`: it
    passed every file its selection found. `FILE_CAP`: it passed `SWEEP_MAX_FILES` files and
    its selection had more, which are left to the lazy refill. `RESTARTS_EXHAUSTED`: its pass after
    `SWEEP_MAX_RESTARTS` restarts stored nothing while it passed deferred files, which it leaves to
    the lazy refill."""

    COMPLETE = "complete"
    FILE_CAP = "file_cap"
    RESTARTS_EXHAUSTED = "restarts_exhausted"


@dataclass(frozen=True)
class SweepProgress:
    """Where a sweep's next run starts, stored on its row (`Operation.resume_state`), which a
    reset keeps: the last file it passed (`cursor`), how many it has passed (`files`), stored
    facts of (`stored`) and passed with their read still deferred (`held_passed`, the first
    `_HELD_NAMES_MAX` of them named in `held_names`), the files it defers for another try
    (`deferred`, at most `SWEEP_DEFERRED_MAX`), how many times the sweep has started over
    (`restarts`), the seconds it has spent handed back (`yielded_seconds`), whether its last run
    ended by handing its slot back (`yielding`), so the next run adds the time since to
    `yielded_seconds`, and, once it finished, how it ended (`ending`). Every count but
    `restarts` and `yielded_seconds` is the current pass's."""

    cursor: SweepCursor | None = None
    files: int = 0
    stored: int = 0
    held_passed: int = 0
    held_names: tuple[str, ...] = ()
    restarts: int = 0
    deferred: tuple[DeferredFile, ...] = ()
    yielded_seconds: float = 0.0
    yielding: bool = False
    ending: SweepEnding | None = None

    @classmethod
    def of(cls, resume_state: Mapping[str, object] | None) -> SweepProgress:
        """The progress `resume_state` records, a new sweep's when it records none or one
        this image cannot read."""
        if not resume_state:
            return cls()
        try:
            cursor = resume_state.get("cursor")
            ending = resume_state.get("ending")
            return cls(
                cursor=None if cursor is None else _cursor_of(cast(Mapping, cursor)),
                files=int(cast(int, resume_state.get("files", 0))),
                stored=int(cast(int, resume_state.get("stored", 0))),
                held_passed=int(cast(int, resume_state.get("held_passed", 0))),
                held_names=tuple(
                    str(name) for name in cast(list, resume_state.get("held_names") or [])
                ),
                restarts=int(cast(int, resume_state.get("restarts", 0))),
                deferred=tuple(
                    DeferredFile(
                        file=_swept_file_of(cast(Mapping, held)),
                        stored=int(cast(Mapping, held)["stored"]),
                        tries=int(cast(Mapping, held).get("tries", 1)),
                    )
                    for held in cast(list, resume_state.get("deferred") or [])
                ),
                yielded_seconds=float(cast(float, resume_state.get("yielded_seconds", 0.0))),
                yielding=bool(resume_state.get("yielding", False)),
                ending=None if ending is None else SweepEnding(str(ending)),
            )
        except (KeyError, TypeError, ValueError):
            logger.warning("Datasets move facts sweep: unreadable resume state %r", resume_state)
            return cls()

    def to_json(self) -> dict[str, object]:
        """The `resume_state` this progress is stored as."""
        cursor = self.cursor
        return {
            "cursor": None if cursor is None else _file_json(cursor),
            "files": self.files,
            "stored": self.stored,
            "held_passed": self.held_passed,
            "held_names": list(self.held_names),
            "restarts": self.restarts,
            "deferred": [
                {**_file_json(held.file), "stored": held.stored, "tries": held.tries}
                for held in self.deferred
            ],
            "yielded_seconds": self.yielded_seconds,
            "yielding": self.yielding,
            "ending": None if self.ending is None else self.ending.value,
        }

    def passed(self, file: SweptFile, *, stored: bool, held: bool = False) -> SweepProgress:
        """This progress once the sweep has passed `file`, whose facts it `stored`, deferring
        its read for another try when `held`."""
        return replace(
            self,
            cursor=SweepCursor(
                read_at=file.read_at,
                subject_id=file.subject_id,
                content_version=file.content_version,
                artifact_digest=file.artifact_digest,
            ),
            files=self.files + 1,
            stored=self.stored + stored,
            deferred=(*self.deferred, DeferredFile(file=file, stored=self.stored))
            if held
            else self.deferred,
        )

    def retried(self, held: DeferredFile) -> DeferredFile:
        """`held` once another try of its read has ended deferred again."""
        return replace(held, tries=held.tries + 1)

    def holding(self, held: DeferredFile, again: DeferredFile) -> SweepProgress:
        """This progress with `held` replaced by `again`."""
        return replace(
            self, deferred=tuple(again if other == held else other for other in self.deferred)
        )

    def settled(
        self, held: DeferredFile, *, stored: bool, held_passed: bool = False
    ) -> SweepProgress:
        """This progress once another try of `held` ended: having `stored` its facts, or
        passing the file with its read still deferred (`held_passed`)."""
        named = held.file
        return replace(
            self,
            stored=self.stored + stored,
            held_passed=self.held_passed + held_passed,
            held_names=(
                *self.held_names,
                f"{named.subject_id} {named.content_version} {named.artifact_digest}",
            )[:_HELD_NAMES_MAX]
            if held_passed
            else self.held_names,
            deferred=tuple(other for other in self.deferred if other != held),
        )

    def restarted(self) -> SweepProgress:
        """A new pass's progress that keeps what this sweep has spent handed back and counts
        the restart."""
        return SweepProgress(yielded_seconds=self.yielded_seconds, restarts=self.restarts + 1)


def _file_json(file: SweepCursor | SweptFile) -> dict[str, object]:
    return {
        "read_at": file.read_at.isoformat(),
        "subject_id": file.subject_id,
        "content_version": file.content_version,
        "artifact_digest": file.artifact_digest,
    }


def _cursor_of(stored: Mapping[str, object]) -> SweepCursor:
    file = _swept_file_of(stored)
    return SweepCursor(
        read_at=file.read_at,
        subject_id=file.subject_id,
        content_version=file.content_version,
        artifact_digest=file.artifact_digest,
    )


def _swept_file_of(stored: Mapping[str, object]) -> SweptFile:
    return SweptFile(
        subject_id=str(stored["subject_id"]),
        content_version=str(stored["content_version"]),
        artifact_digest=str(stored["artifact_digest"]),
        read_at=datetime.fromisoformat(str(stored["read_at"])),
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
    "SWEEP_DEFERRED_MAX",
    "SWEEP_HELD_TRIES",
    "SWEEP_INDEX_WAIT",
    "SWEEP_MARKER",
    "SWEEP_MAX_FILES",
    "SWEEP_MAX_RESTARTS",
    "SWEEP_PAGE_FILES",
    "SWEEP_RECOVER_INTERVAL_SECONDS",
    "SWEEP_REFUSED_RETRY_SECONDS",
    "SWEEP_RESET_INTERVAL_SECONDS",
    "SWEEP_RETRY_SECONDS",
    "SWEEP_WINDOW",
    "SWEEP_YIELD_BUDGET",
    "DeferredFile",
    "LiveSweptFiles",
    "SweepCursor",
    "SweepEnding",
    "SweepProgress",
    "SweepQueueDeps",
    "SweptFile",
    "SweptFiles",
    "claim_recovery",
    "ensure_sweep",
    "follow_stamp_moves",
    "forget_ensured_stamps",
    "recover_sweep",
    "release_recovery",
    "sweep_identity",
    "sweep_operation_id",
    "sweep_stamp",
]
