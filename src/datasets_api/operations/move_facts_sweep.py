"""Refills the move facts of recently read files once the facts stamp moves, before a reader
asks for them.

A file's move facts are keyed by the facts stamp (`move_facts.facts_stamp`): the code index's
content hash, the release's coverage key and the facts' format. A release that moves the
stamp, at a deploy that changes the index or an import that changes the coverage, leaves every
stored file with no row under it, and a door that lists such a file answers with no facts and
offers its refill (`move_facts_refill.deliver_manifest`). The sweep reads those facts ahead of
the readers, for the files whose facts were read under another stamp in the last
`SWEEP_WINDOW`, so a reader of a recently read file finds them stored. A file the sweep has
not reached, or one last read before the window, keeps the lazy refill.

Each Datasets process ensures the sweep of the stamp it serves when it opens its release, at
startup and after each release swap (`follow_stamp_moves`), on a surface whose operation store
and task client the lifespan built. The sweep is one operation row per stamp: its
`request_identity` is `{sweep_move_facts: <stamp>}`, keyed under no catalogue build
(`SWEEP_CATALOGUE_BUILD`), so every process and every catalogue build ensures the same row, and
`create_or_join` with `reset_done` false keeps a finished sweep finished. A queue of a refill
recovers the sweep (`recover_sweep`): the first one under a stamp in a process ensures it, so a
row a full backlog kept from startup is created then, and later ones recreate a lost task
create.

The worker runs it (`worker.sweep_move_facts`): it selects the files (`SweptFiles.select`): every
`(subject_id, content_version, artifact_digest)` with a row of `datasets.move_facts` under
another stamp written since the window opened and no row under the sweep's stamp, of no
derived version (an `ops_` subject), newest first, at most `SWEEP_MAX_FILES`. It then reads
each file's facts in the worker's process (`move_facts_refill.refill_move_facts`), for each
link that links the file, under the background ledger class, as a refill does. A file whose
read ends without facts is logged and left to the lazy refill. Before each file the sweep
hands the slot back when a mint, export or head check waits for a worker
(`OperationStore.foreground_waiting`), and when less than `worker.SWEEP_FILE_RESERVE_S` of the run's
work deadline remains. A sweep that hands the slot back moves its row to a new submission
(`OperationStore.resubmit`), so a yield spends none of the submission's attempts, and the
worker route schedules that submission's task `SWEEP_RETRY_SECONDS` ahead, or at once after a
deadline. The next run selects again, and the files read since are no longer selected.

A worker serving another stamp than the sweep's, as during a deploy or before the worker's own
release swap, reads nothing and hands the row back the same way, until the row is
`SWEEP_INDEX_WAIT` old, when no worker serving it is still expected and the row finishes. A
sweep that reaches the end of its files finishes its row `done`, naming no version
(`OperationStore.finish`).
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Protocol, cast

from dataset_store import DatasetStore
from datasets_api.config import DatasetsBuildSettings
from datasets_api.operation_store import OperationStore, compute_operation_id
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
"""How far back a file's last read under another stamp may lie for the sweep to read it again.
Dev served 2,353 distinct versions of `spec_` subjects in the 7 days to 2026-12-07, with one or
two frame-layout files each."""

SWEEP_MAX_FILES = 10_000
"""The most files one run of a sweep selects."""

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


# The stamps whose sweep row this process has ensured, so a listing that recovers the sweep
# (`recover_sweep`) creates it at most once per stamp. A release swap clears it.
_ensured: set[str] = set()
_ensured_lock = threading.Lock()


def ensure_sweep(deps: SweepQueueDeps) -> bool:
    """Queue the sweep of `deps.facts_stamp` unless its row is live or finished: create a
    missing row, reset a retryable failed or abandoned one, or claim a `pending` row whose task
    create was lost. A new row leaves half of `DATASETS_OPERATION_BACKLOG_MAX` free, as a
    refill's does. Returns whether the row stands, which the process remembers for the stamp
    (`recover_sweep`). Every failure, a full backlog among them, is logged and swallowed and
    returns false."""
    try:
        operation, wrote = deps.operation_store.create_or_join(
            request_identity=sweep_identity(deps.facts_stamp),
            options=HEAD_CHECK_OPTIONS.model_dump(mode="json"),
            coverage_stamp="",
            origin_catalogue_build_id=SWEEP_CATALOGUE_BUILD,
            estimate=_ZERO_ESTIMATE,
            headroom=deps.settings.operation_backlog_max // HEAD_CHECK_HEADROOM_SHARE,
            reset_done=False,
        )
    except Exception:
        logger.warning(
            "Datasets move facts sweep of stamp %r not queued", deps.facts_stamp, exc_info=True
        )
        return False
    with _ensured_lock:
        _ensured.add(deps.facts_stamp)
    dispatch = dispatch_if_due if wrote else claim_and_dispatch
    try:
        dispatch(
            operation,
            operation_store=deps.operation_store,
            task_client=deps.task_client,
            timeout=HEAD_CHECK_ENQUEUE_TIMEOUT_SECONDS,
        )
    except Exception:
        logger.warning(
            "Datasets move facts sweep of stamp %r not dispatched",
            deps.facts_stamp,
            exc_info=True,
        )
    return True


def forget_ensured_stamps() -> None:
    """Forget the stamps whose sweep this process has ensured, so the next listing under the
    stamp a swap serves ensures its sweep again (`recover_sweep`)."""
    with _ensured_lock:
        _ensured.clear()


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
    """Recover the sweep of `deps.facts_stamp` for a listing of a file due under it. The first
    listing of a stamp in this process ensures the sweep (`ensure_sweep`), which creates the row
    a startup or swap left missing, as when the backlog was full; once it stands, each listing
    reads the row and creates its task again when a create was lost past
    `dispatch.ENQUEUE_RECOVERY_SECONDS` (`claim_and_dispatch`), writing nothing otherwise. Every
    failure is logged and swallowed."""
    stamp = deps.facts_stamp
    with _ensured_lock:
        ensured = stamp in _ensured
    if not ensured:
        ensure_sweep(deps)
        return
    try:
        operation = deps.operation_store.get(sweep_operation_id(stamp))
        if operation is not None:
            claim_and_dispatch(
                operation,
                operation_store=deps.operation_store,
                task_client=deps.task_client,
                timeout=HEAD_CHECK_ENQUEUE_TIMEOUT_SECONDS,
            )
    except Exception:
        logger.warning("Datasets move facts sweep of stamp %r not recovered", stamp, exc_info=True)


@dataclass(frozen=True)
class SweptFile:
    """A file a sweep reads the facts of, and the version that links it."""

    subject_id: str
    content_version: str
    artifact_digest: str


class SweptFiles(Protocol):
    """Selects the files a sweep reads (`LiveSweptFiles`)."""

    def select(self, *, stamp: str, since: datetime, limit: int) -> list[SweptFile]:
        """The files with a row of `datasets.move_facts` under another stamp than `stamp`
        written at or after `since`, and none under `stamp`, of no derived version, most
        recently written first, at most `limit`."""
        ...


_SWEPT_FILES_SQL = (
    "SELECT m.subject_id, m.content_version, m.artifact_digest, "
    "max(m.written_at) AS last_written "
    "FROM datasets.move_facts AS m "
    "WHERE m.stamp <> %s AND m.written_at >= %s "
    "AND substr(m.subject_id, 1, 4) <> %s "
    "AND NOT EXISTS (SELECT 1 FROM datasets.move_facts AS n "
    "WHERE n.subject_id = m.subject_id AND n.content_version = m.content_version "
    "AND n.artifact_digest = m.artifact_digest AND n.stamp = %s) "
    "GROUP BY m.subject_id, m.content_version, m.artifact_digest "
    "ORDER BY last_written DESC, m.subject_id, m.content_version, m.artifact_digest "
    "LIMIT %s"
)


class LiveSweptFiles:
    """`SweptFiles` over `datasets.move_facts`. The selection reads the key columns and
    `written_at` of the window's rows, in one statement."""

    def __init__(self, *, store: DatasetStore) -> None:
        self._store = store

    def select(self, *, stamp: str, since: datetime, limit: int) -> list[SweptFile]:
        """See `SweptFiles.select`.

        Raises:
            DatasetsStoreUnavailable: The read failed.
        """
        failure: str | None = None
        sqlstate: str | None = None
        rows: list[Mapping[str, object]] = []
        try:
            with self._store.transaction() as tx:
                rows = tx.fetch_all(
                    _SWEPT_FILES_SQL, (stamp, since, _DERIVED_SUBJECT_PREFIX, stamp, limit)
                )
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
            )
            for row in rows
        ]


__all__ = [
    "SWEEP_CATALOGUE_BUILD",
    "SWEEP_INDEX_WAIT",
    "SWEEP_MARKER",
    "SWEEP_MAX_FILES",
    "SWEEP_RETRY_SECONDS",
    "SWEEP_WINDOW",
    "LiveSweptFiles",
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
