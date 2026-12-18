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
off leaves none. Before it does, each slot a live share shows with a frame pins the version the
slot has of that frame (its check's frame, else its card's), read under the slot's lock, for the
card's component (`pins.pin` with the component holder), and settles the slot under the same
lock, so a worker still switching the slot cannot move it between the read and the settle, and
the card keeps its frame as it does when a share is written with the setting off. A pin that
fails counts as a failure and leaves the slot's `hold` rows as they were, for the next run. The
frame store that pins is built at the first slot that has a version to pin, so a run that finds
none, as every run does once the setting has been off for one, reads no Presentation settings
and opens no graph client.

Whatever the setting, it then reads the keeps of a snapshot share of a v2 answer
(`share_holds.answer_holds`, holder `pin` / `share:<share id>`). It ends those placed more than
`ANSWER_HOLD_GRACE` ago whose share does not exist or was taken down. Those come from a create that stored no
share, or a delete whose release failed. The grace leaves a create that is running its keeps
alone.

It runs once before the setting goes on, once after a roll forward, and daily. It writes one
`datasets_slot_holds_reconciled` line with the counts, and exits 1 when a settle, a build, a
dispatch or a release failed.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import timedelta
from typing import NamedTuple, Protocol

from dfo_apis.datasets.runtime.config import DatasetsConfigError
from dfo_apis.datasets.serving.builds import keeping
from dfo_apis.datasets.serving.builds.keeping import Holder, KeepingDeps
from dfo_apis.datasets.serving.builds.share_holds import (
    answer_holder,
    answer_holds,
    held_datasets,
    holder_holds,
    holder_slot,
    live_slot_pass_enabled,
    lock_slot,
    share_holders,
    slot_holder,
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
from dfo_apis.presentation.config import PresentationSettings
from dfo_apis.presentation.reads.live import LiveFrames, build_live_frame_store
from dfo_apis.presentation.shares.slot_pass import SlotDeps, settle_locked_slot
from dfo_apis.presentation.store.provider import close_shared_pool as close_presentation_pool
from dfo_apis.presentation.store.provider import shared_pool as presentation_shared_pool
from dfo_apis.presentation.store.shares import LiveShareStore, ShareNotFound, live_share_frames
from dfo_apis.stores.artifacts.named import NamedCopies
from dfo_apis.stores.artifacts.store import ArtifactStore, LiveArtifactStore, Tier
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.provider import close_shared_pool as close_dataset_pool
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore
from dfo_data_tools.assembler.core.ports import FrameRef
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.platform.publication.jobs import emit

__all__ = [
    "ANSWER_HOLD_GRACE",
    "ComponentPins",
    "Reconciled",
    "reconcile_slot_holds_command",
    "run_reconcile_slot_holds",
]

# How old a snapshot answer share's keep is before a run may end it. It is far past the share door's
# request timeout, so the create that placed it has stored its share or given up.
ANSWER_HOLD_GRACE = timedelta(hours=1)

# The holders one page of `share_holders` reads.
_HOLDER_PAGE = 500

# A background build of a dataset only live shares read waits behind every other build, so its
# estimate does not affect admission.
_NO_ESTIMATE = Estimate(rows=0, requests=0)


class ComponentPins(Protocol):
    """A frame store whose pin keeps a frame for a holder it is given
    (`dfo_apis.presentation.frames.frame_store.LiveFrameStore.pin`)."""

    def pin(
        self, *, frame_ref: FrameRef, component_id: str, holder: Holder | None = None
    ) -> bool | None: ...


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
                    share=share_id,
                    error=repr(exc),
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
                share=share_id,
                version=version_id,
                error=repr(exc),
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


def _pin_for_component(
    share_id: str, slot: int, *, deps: SlotDeps, pins: Callable[[], ComponentPins]
) -> None:
    """Pin, for the card's component, each version the slot has of the frame its live share
    shows in it: its check's frame and its card's, read now, through the frame store `pins`
    returns, called only when the slot has one. The caller holds the slot's lock."""
    try:
        share = deps.share_store.read_share(share_id=share_id)
    except ShareNotFound:
        return
    if share.mode != "live" or not 1 <= slot <= len(share.slots):
        return
    card = share.slots[slot - 1].card
    if card is None or card.frame is None:
        return
    check = deps.share_store.slot_check(share_id=share_id, slot=slot, card=card)
    checked = None if check is None else check.frame
    refs = dict.fromkeys(ref for ref in (checked, card.frame) if ref is not None)
    with deps.keeping.store.transaction() as tx:
        held = {hold.version_id for hold in holder_holds(tx, slot_holder(share_id, slot).id)}
    for ref in refs:
        if ref.content_version in held:
            pins().pin(
                frame_ref=ref,
                component_id=card.component_id,
                holder=Holder(kind="component", id=card.component_id),
            )


def _reconcile_slot(
    share_id: str, slot: int, *, deps: SlotDeps, pins: Callable[[], ComponentPins] | None
) -> Job | None:
    """Pin the slot's frame for its component when `pins` is given, then settle the slot
    (`slot_pass.settle_locked_slot`), under one hold of the slot's lock, so no switch runs
    between the read, the pin and the settle. Returns the pass job the settle inserted."""
    with deps.locks.transaction() as lock_tx:
        lock_slot(lock_tx, slot_holder(share_id, slot).id)
        if pins is not None:
            _pin_for_component(share_id, slot, deps=deps, pins=pins)
        return settle_locked_slot(share_id, slot, deps)


def _stale_held(store: DatasetStore) -> list[str]:
    """The datasets live shares keep a version of whose head is stale, oldest head
    observation first, a dataset with none first, then by id."""
    stale: list[v2_versions.Dataset] = []
    with store.transaction() as tx:
        now = v2_versions.database_now(tx)
        for dataset_id in held_datasets(tx):
            head = v2_versions.get_head(tx, dataset_id)
            if head is None or head.dataset.latest_version is None:
                continue
            if dataset_stale_reason(tx, head, serving=None, now=now) is not None:
                stale.append(head.dataset)
    stale.sort(key=lambda d: (d.head_read_at is not None, d.head_read_at, d.dataset_id))
    return [dataset.dataset_id for dataset in stale]


def run_reconcile_slot_holds(
    *,
    store: DatasetStore,
    copies: NamedCopies,
    task_client: TaskClient,
    presentation: DatasetStore,
    pins: Callable[[], ComponentPins] | None,
    job_store: LiveJobStore | None = None,
) -> Reconciled:
    """Settle every slot, then build the stale datasets live shares keep, by the steps of the
    module docstring. `copies` copies a kept version to the pinned bucket, `presentation`
    is Presentation's database, and `pins` returns the frame store that pins a slot's frame for
    its card's component while the setting is off, called only for a slot that has a version
    to pin. `None` is for a run with the setting on.

    Raises:
        ValueError: the setting is off and `pins` is `None`.
    """
    slot_pass = live_slot_pass_enabled()
    if not slot_pass and pins is None:
        raise ValueError("a run with DFO_V2_LIVE_SLOT_PASS off needs pins")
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
            inserted = _reconcile_slot(share_id, slot, deps=deps, pins=None if slot_pass else pins)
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
    if slot_pass:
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
    # With the setting off a slot's frame is pinned for its component, through a frame store
    # that spends no limit or budget: the frame was paid for when the slot kept it.
    # It is built at the first slot that has a version to pin, and once per command.
    live: LiveFrames | None = None

    def frame_store() -> ComponentPins:
        nonlocal live
        if live is None:
            live = build_live_frame_store(settings=PresentationSettings.from_env(), allowances=None)
        return live.unmetered_frame_store

    def run(*, store: DatasetStore, artifact_store: ArtifactStore) -> int:
        assert isinstance(artifact_store, LiveArtifactStore)
        done = run_reconcile_slot_holds(
            store=store,
            copies=artifact_store.named_copies(source=Tier.working, target=Tier.pinned),
            task_client=task_client,
            presentation=presentation,
            pins=None if live_slot_pass_enabled() else frame_store,
        )
        emit("datasets_slot_holds_reconciled", **done._asdict())
        return done.failed

    try:
        return run_over_artifacts("reconcile-slot-holds", run)
    finally:
        if live is not None:
            live.graph.close()
            close_dataset_pool()
        close_presentation_pool()
        task_client.close()
