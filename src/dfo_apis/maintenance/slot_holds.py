"""`datasets-maintenance reconcile-slot-holds`: bring every live share slot's `hold` rows in line
with its share, and build the datasets that only live shares read.

It settles each slot (`slot_pass.settle_slot`) that a live share's latest revision shows with a
frame (`presentation.store.shares.live_share_frames`), and each slot that has a live `hold`
row of kind `share` (`share_holds.share_holders`), so a slot whose share a door left unsettled,
was taken down, became a snapshot or dropped the card gets the `hold` rows its share asks for.
Each pass job a settle inserts is dispatched as it is inserted.

It then reads each dataset a version of which has a live
`hold` row of kind `share` (`share_holds.held_datasets`), and each a live component subscribes to
(`component_live.datasets`), a build is due for by the shared rule
(`upkeep.stale_live_datasets`). It visits them oldest head
observation first (`head_read_at`, a dataset with none first, then by id), and for each creates
or joins the build that is due at `background` priority and dispatches it at once, so a worker can
run it while the rest are inserted. A read of a slot the pass keeps runs no check, so this
build is what moves a slot over data no other caller builds. The first build the backlog cap
refuses ends the run's builds, since every later insert meets the same cap; a build moves its
dataset's head observation to the back, so the next run starts with the datasets this one
left. Then, in the places of the backlog left free, it queues the check for amounts counted twice of
the versions that a card, a share or a citation keeps (`upkeep.enqueue_pinned_checks`).

It then reads the keeps of a snapshot share of a v2 answer
(`share_holds.answer_holds`, holder `pin` / `share:<share id>`). It ends those placed more than
`ANSWER_HOLD_GRACE` ago whose share does not exist or was taken down. Those come from a create that stored no
share, or a delete whose release failed. The grace leaves a create that is running its keeps
alone.

It runs once before the first build that always runs the slot pass, once after a roll forward,
and daily. It writes one
`datasets_slot_holds_reconciled` line with the counts, and exits 1 when a settle, a build, a
dispatch or a release failed.
"""

from __future__ import annotations

from datetime import timedelta
from typing import NamedTuple

from dfo_apis.datasets.runtime.config import DatasetsConfigError
from dfo_apis.datasets.serving.builds import keeping
from dfo_apis.datasets.serving.builds.keeping import KeepingDeps
from dfo_apis.datasets.serving.builds.share_holds import (
    answer_holder,
    answer_holds,
    held_datasets,
    holder_slot,
    share_holders,
)
from dfo_apis.datasets.serving.operations.dispatch import dispatch_job_if_due
from dfo_apis.datasets.serving.operations.jobs import Job, LiveJobStore
from dfo_apis.datasets.serving.operations.task_client import (
    TaskClient,
    TaskClientSettings,
    build_live_task_client,
)
from dfo_apis.maintenance.upkeep import (
    enqueue_live_refresh,
    enqueue_pinned_checks,
    run_over_artifacts,
    stale_live_datasets,
)
from dfo_apis.presentation.shares.slot_pass import SlotDeps, settle_slot
from dfo_apis.presentation.store.provider import close_shared_pool as close_presentation_pool
from dfo_apis.presentation.store.provider import shared_pool as presentation_shared_pool
from dfo_apis.presentation.store.shares import LiveShareStore, ShareNotFound, live_share_frames
from dfo_apis.stores.artifacts.named import NamedCopies
from dfo_apis.stores.artifacts.store import ArtifactStore, LiveArtifactStore, Tier
from dfo_apis.stores.database import component_live
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore, Transaction
from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.telemetry.job_output import failure_text, key_digest

__all__ = [
    "ANSWER_HOLD_GRACE",
    "Reconciled",
    "reconcile_slot_holds_command",
    "run_reconcile_slot_holds",
]

# How old a snapshot answer share's keep is before a run may end it. It is far past the share door's
# request timeout, so the create that placed it has stored its share or given up.
ANSWER_HOLD_GRACE = timedelta(hours=1)

# The holders one page of `share_holders` reads.
_HOLDER_PAGE = 500


class Reconciled(NamedTuple):
    """What one run did: slots settled, pass jobs inserted, builds created or joined, answer
    share keeps released, and failures."""

    settled: int
    passes: int
    builds: int
    failed: int
    released: int = 0


def _release_orphaned_answer_keeps(
    store: DatasetStore, presentation: DatasetStore
) -> tuple[int, int]:
    """End every answer share keep older than `ANSWER_HOLD_GRACE` whose share does not exist or
    was taken down, and return how many it ended and how many releases failed."""
    with store.transaction() as tx:
        holds = answer_holds(tx, older_than=ANSWER_HOLD_GRACE)
    shares = LiveShareStore(store=presentation)
    standing: dict[str, bool] = {}
    released = failed = 0
    for share_id, version_id in holds:
        if share_id not in standing:
            try:
                shares.read_share(share_id=share_id)
                standing[share_id] = True
            except ShareNotFound:
                standing[share_id] = False
            except Exception as exc:
                # The share may stand, so its keeps stay for the next run.
                standing[share_id] = True
                failed += 1
                emit(
                    "datasets_answer_keep_release_failed",
                    severity="ERROR",
                    share_digest=key_digest("share", share_id),
                    error=failure_text(exc),
                )
        if standing[share_id]:
            continue
        try:
            keeping.release(store, version_id=version_id, holder=answer_holder(share_id))
        except Exception as exc:
            failed += 1
            emit(
                "datasets_answer_keep_release_failed",
                severity="ERROR",
                share_digest=key_digest("share", share_id),
                version=version_id,
                error=failure_text(exc),
            )
            continue
        released += 1
    return released, failed


def _slots(store: DatasetStore, presentation: DatasetStore) -> list[tuple[str, int]]:
    """Every slot a live share shows with a frame, and every slot with a live `hold` row of
    kind `share`, in order."""
    slots: set[tuple[str, int]] = set()
    with presentation.transaction() as tx:
        slots.update((frame.share_id, frame.slot) for frame in live_share_frames(tx))
    after = ""
    while True:
        with store.transaction() as tx:
            page = share_holders(tx, after=after, limit=_HOLDER_PAGE)
        for holder_id in page:
            if (parsed := holder_slot(holder_id)) is not None:
                slots.add(parsed)
        if len(page) < _HOLDER_PAGE:
            return sorted(slots)
        after = page[-1]


def run_reconcile_slot_holds(
    *,
    store: DatasetStore,
    copies: NamedCopies,
    task_client: TaskClient,
    presentation: DatasetStore,
    job_store: LiveJobStore | None = None,
) -> Reconciled:
    """Settle every slot, then build the stale datasets live shares keep, by the steps of the
    module docstring. `copies` copies a kept version to the pinned bucket, and `presentation`
    is Presentation's database."""
    jobs = job_store if job_store is not None else LiveJobStore(store=store)
    deps = SlotDeps.over(
        KeepingDeps(store=store, copies=copies, objects={}),
        LiveShareStore(store=presentation),
    )
    settled = failed = 0
    dispatched: set[str] = set()

    def dispatch(job: Job) -> None:
        nonlocal failed
        if job.id in dispatched:
            return
        dispatched.add(job.id)
        started = dispatch_job_if_due(job, job_store=jobs, task_client=task_client)
        if started.state == "pending" and started.dispatched_at is None:
            failed += 1

    passes: set[str] = set()
    for share_id, slot in _slots(store, presentation):
        try:
            inserted = settle_slot(share_id, slot, deps)
        except Exception as exc:
            failed += 1
            emit(
                "datasets_slot_settle_failed",
                severity="ERROR",
                share_digest=key_digest("share", share_id),
                slot=slot,
                error=failure_text(exc),
            )
            continue
        settled += 1
        if inserted is not None:
            passes.add(inserted.id)
            dispatch(inserted)

    def discover(tx: Transaction) -> set[str]:
        return {*held_datasets(tx), *component_live.datasets(tx)}

    builds, build_failures = enqueue_live_refresh(
        stale_live_datasets(store, discover),
        jobs=jobs,
        task_client=task_client,
        refusal_event="datasets_slot_build_refused",
    )
    checks, check_failures = enqueue_pinned_checks(store, jobs=jobs, task_client=task_client)
    builds += checks
    failed += build_failures + check_failures
    released, release_failed = _release_orphaned_answer_keeps(store, presentation)
    return Reconciled(
        settled=settled,
        passes=len(passes),
        builds=builds,
        failed=failed + release_failed,
        released=released,
    )


def reconcile_slot_holds_command() -> int:
    """Run `run_reconcile_slot_holds` over the runtime store, both buckets, Presentation's
    database and the task queue the worker reads, and emit its counts."""
    try:
        settings = TaskClientSettings.from_env()
    except DatasetsConfigError as exc:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="reconcile-slot-holds",
            error=failure_text(exc),
        )
        return 1
    task_client = build_live_task_client(
        queue=settings.tasks_queue,
        background_queue=settings.tasks_background_queue,
        worker_url=settings.worker_url,
        worker_invoker_service_account=settings.worker_invoker_service_account,
    )
    presentation = LiveDatasetStore(connections=presentation_shared_pool())

    def run(*, store: DatasetStore, artifact_store: ArtifactStore) -> int:
        assert isinstance(artifact_store, LiveArtifactStore)
        done = run_reconcile_slot_holds(
            store=store,
            copies=artifact_store.named_copies(source=Tier.working, target=Tier.pinned),
            task_client=task_client,
            presentation=presentation,
        )
        emit("datasets_slot_holds_reconciled", **done._asdict())
        return done.failed

    try:
        return run_over_artifacts("reconcile-slot-holds", run)
    finally:
        close_presentation_pool()
        task_client.close()
