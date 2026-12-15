"""`datasets-maintenance reconcile-slot-holds`: bring every live share slot's `hold` rows in line
with its share, and build the datasets that only live shares read.

It settles each slot (`slot_pass.settle_slot`) that a live share's latest revision shows with a
frame (`presentation.store.shares.live_share_frames`), and each slot that has a live `hold`
row of kind `share` (`share_holds.share_holders`), so a slot whose share a door left unsettled,
was taken down, became a snapshot or dropped the card gets the `hold` rows its share asks for.
Each pass job a settle inserts is dispatched as it is inserted.

While `DFO_V2_LIVE_SLOT_PASS` is on, it then reads each dataset a version of which has a live
`hold` row of kind `share` (`share_holds.held_datasets`) whose head is stale by the shared rule
(`staleness.dataset_stale_reason`, with no serving release). It visits them oldest head
observation first (`head_read_at`, a dataset with none first, then by id), and for each creates
or joins a `latest` build at `background` priority and dispatches it at once, so a worker can
run it while the rest are inserted. A slot read runs no check while the pass keeps it, so this
build is what moves a slot over data no other caller builds. The first build the backlog cap
refuses ends the run's builds, since every later insert meets the same cap; a build moves its
dataset's head observation to the back, so the next run starts with the datasets this one
left.

With the setting off every settle ends the slot's `hold` rows, so a run after the setting goes
off leaves none.

It runs once before the setting goes on, once after a roll forward, and daily. It writes one
`datasets_slot_holds_reconciled` line with the counts, and exits 1 when a settle, a build or a
dispatch failed.
"""

from __future__ import annotations

from typing import NamedTuple

from dfo_apis.datasets.runtime.config import DatasetsConfigError
from dfo_apis.datasets.serving.builds.keeping import KeepingDeps
from dfo_apis.datasets.serving.builds.share_holds import (
    held_datasets,
    holder_slot,
    live_slot_pass_enabled,
    share_holders,
)
from dfo_apis.datasets.serving.builds.staleness import dataset_stale_reason
from dfo_apis.datasets.serving.operations.dispatch import dispatch_job_if_due
from dfo_apis.datasets.serving.operations.jobs import Job, LiveJobStore
from dfo_apis.datasets.serving.operations.store import OperationBacklogFull
from dfo_apis.datasets.serving.operations.task_client import (
    TaskClient,
    TaskClientSettings,
    build_live_task_client,
)
from dfo_apis.datasets.wire.version import DATASETS_CAPABILITY_VERSION
from dfo_apis.maintenance.upkeep import run_over_artifacts
from dfo_apis.presentation.shares.slot_pass import SlotDeps, settle_slot
from dfo_apis.presentation.store.provider import close_shared_pool as close_presentation_pool
from dfo_apis.presentation.store.provider import shared_pool as presentation_shared_pool
from dfo_apis.presentation.store.shares import LiveShareStore, live_share_frames
from dfo_apis.stores.artifacts.named import NamedCopies
from dfo_apis.stores.artifacts.store import ArtifactStore, LiveArtifactStore, Tier
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.platform.publication.jobs import emit

__all__ = ["Reconciled", "reconcile_slot_holds_command", "run_reconcile_slot_holds"]

# The holders one page of `share_holders` reads.
_HOLDER_PAGE = 500

# A background build of a dataset only live shares read waits behind every other build, so its
# estimate does not affect admission.
_NO_ESTIMATE = Estimate(rows=0, requests=0)


class Reconciled(NamedTuple):
    """What one run did: slots settled, pass jobs inserted, builds created or joined, and
    failures."""

    settled: int
    passes: int
    builds: int
    failed: int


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


def _stale_held(store: DatasetStore) -> list[str]:
    """The datasets live shares keep a version of whose head is stale, oldest head
    observation first, a dataset with none first, then by id."""
    stale: list[v2_versions.Dataset] = []
    with store.transaction() as tx:
        now = v2_versions.database_now(tx)
        for dataset_id in held_datasets(tx):
            dataset = v2_versions.get_dataset(tx, dataset_id)
            if dataset is None or dataset.latest_version is None:
                continue
            if dataset_stale_reason(tx, dataset, serving=None, now=now) is not None:
                stale.append(dataset)
    stale.sort(key=lambda d: (d.head_read_at is not None, d.head_read_at, d.dataset_id))
    return [dataset.dataset_id for dataset in stale]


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
                share=share_id,
                slot=slot,
                error=repr(exc),
            )
            continue
        settled += 1
        if inserted is not None:
            passes.add(inserted.id)
            dispatch(inserted)
    builds = 0
    if live_slot_pass_enabled():
        stale = _stale_held(store)
        for index, dataset_id in enumerate(stale):
            try:
                job, _ = jobs.create_or_join(
                    kind="build",
                    dataset=dataset_id,
                    mode="latest",
                    build_rule=DATASETS_CAPABILITY_VERSION,
                    estimate=_NO_ESTIMATE,
                    inline=False,
                    priority="background",
                )
            except OperationBacklogFull as exc:
                failed += 1
                emit(
                    "datasets_slot_build_refused",
                    severity="WARNING",
                    dataset=dataset_id,
                    left=len(stale) - index,
                    error=str(exc),
                )
                break
            builds += 1
            dispatch(job)
    return Reconciled(settled=settled, passes=len(passes), builds=builds, failed=failed)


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
            error=str(exc),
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
