"""The live slot pass: a live share slot over a v2 frame keeps the version it draws, and a job
moves the slot to each new head version of its dataset.

A slot keeps its version through a `hold` row whose holder is the slot
(`share_holds.slot_holder`). The rule every writer keeps: the version a slot's check names
always has a live `hold` row from that slot. A keep is acknowledged before the check names the
version, and the `hold` row on the old version ends after the check has left it. After any
settle the slot holds exactly the version its check names, or none. Every writer of a slot's
`hold` rows or check takes the slot's lock (`share_holds.lock_slot`) in a dataset store
transaction it keeps open across its steps. Each write of a slot's check or served frame runs
inside a dataset store transaction fenced by `unservable`, which stays open across the
Presentation commit, so no takedown commits between the fence's read and the write.

`switch_slot` moves one slot to `target`, for the pass:

1. It reads the share, the slot's card and its check, and draws the card on `target`
   (`render_component`), within `DRAW_TIMEOUT_S` when the deps give a draw executor. No lock,
   no write.
2. Under the slot's lock it reads the dataset's `latest_version` and stops when it is not
   `target`. It reads the card and check again and starts over once when either changed.
3. A failed draw writes the check `stale` on the frame it had, due at once, in a transaction
   fenced by `unservable`, logs the refusal code, and stops. When the fence refuses that frame,
   withdrawn or no longer held, it writes nothing. The old `hold` row stays and `target` gets
   none.
4. It keeps `target` for the slot (`keeping.keep`, with no spend: the card's component pin paid
   for the card's frame, and the pass has no caller to bill), and reads the card's stored
   revision.
5. A dataset store transaction, the fence, takes the retention lock shared
   (`v2_versions.lock_retention`) and locks `target`'s row `FOR SHARE` (`unservable`), then
   locks the dataset row `FOR SHARE` (`_fence_head`), and reads again that `target` has a row and no withdrawal, that
   the slot has a live `hold` row on it, and that it is the dataset's `latest_version`. A
   `target` withdrawn, gone or no longer held ends the transaction and the slot's `hold` row
   on `target`, and the switch fails. A head moved off `target` does the same, and the switch
   stops as moved.
   Otherwise, inside that transaction, one Presentation transaction locks the share row,
   requires the share live and the slot to show the card read, writes the check `current` on
   `target` while it is on the frame read, and records the frame in `served_frame`
   (`ShareStore.switch_slot_check`). Takedown takes the retention lock exclusive and the
   dataset row lock conflicts with the one `v2_versions.observe_head` takes, so a withdrawal
   or a head move commits before the fence, which reads it, or after the Presentation write.
   A head move then inserts a pass whose batch reads the slot's `hold` row on `target`, so no
   slot is written `current` on a superseded head or on a withdrawn version. When the
   Presentation transaction writes nothing, the slot's `hold` row on `target` ends unless the
   check names `target`, and the switch starts over once.
6. It ends the slot's `hold` rows on every other version.

A check the pass writes is due at once (`next_check_at` = `checked_at`), so a read-time check
runs at the first read once the setting is off.

`settle_slot` brings one slot's `hold` rows in line with its share, after the shares door writes
the share and for `reconcile-slot-holds`. The slot's version is its check's frame, else its
card's frame, and none for a share taken down or a snapshot, an empty slot, a note and a v1
frame, and none for every slot while the setting is off. It keeps that version and ends the
slot's other `hold` rows. A keep that is refused ends them too, so the slot then holds that
version, when it held it already, or none. When the version is the dataset's head and the slot has
no `current` check it writes one, inside a dataset store transaction fenced by `unservable`, so a
takedown commits before the fence, which then writes no check, or after the check. When it is not
the head it inserts a pass job to the head (`jobs.insert_pass_job`) that visits the slot's `hold` row again, and returns it for the caller
to dispatch.

`repair_slot` ends a holder's `hold` rows on every version other than its check's, for the
`recover` task, once a stopped switch left more than one. A holder with none on its check's
version is left alone and logged at ERROR.

`run_pass_job` is the worker's entry point for a `pass` job. It reads 100 `hold` rows at a time
(`share_holds.pass_batch`), from the job's cursor, switches slots for up to `BATCH_SECONDS`, then
moves the cursor past those it visited and renews the lease (`jobs.advance_pass`). In that transaction, with the job
row locked, it reads the batch's span again, and a `hold` row there that committed after the
batch was read moves the cursor back behind it. A slot whose switch fails stays
behind the cursor, and the job succeeds. An empty batch, or a head other than the job's
version, completes the job, in the transaction that locked the job row (`jobs.fence_job`), read
its cursor and read the batch. `settle_slot` commits a slot's `hold` row before it inserts its
pass job, and that insert joins a live job through the job row. So either the pass's batch
read sees the new `hold` row, or the insert waits for the pass to commit, finds the job
terminal and inserts a new one: no slot settled during a pass is left behind it. With `DFO_V2_LIVE_SLOT_PASS` off the job completes without
a switch. `LiveSlotPass` runs it over the Presentation stores it opens at its first job.
"""

from __future__ import annotations

import contextvars
import logging
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import Executor, ThreadPoolExecutor
from concurrent.futures import TimeoutError as DrawTimeout
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum

from dfo_apis.datasets.serving.builds import keeping, share_holds
from dfo_apis.datasets.serving.builds.build import BuildServices
from dfo_apis.datasets.serving.builds.keeping import (
    Holder,
    KeepingDeps,
    KeepUnfinished,
    VersionExpired,
    VersionUnknown,
    VersionWithdrawn,
)
from dfo_apis.datasets.serving.builds.share_holds import (
    PASS_BATCH,
    ShareHold,
    holder_holds,
    holder_slot,
    live_slot_pass_enabled,
    lock_slot,
    pass_batch,
    slot_digest,
    slot_holder,
    slot_pass_keeps,
)
from dfo_apis.datasets.serving.operations.jobs import (
    Job,
    JobStore,
    advance_pass,
    complete_job,
    fence_job,
    insert_pass_job,
    pass_cursor,
)
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
from dfo_apis.presentation.config import PresentationSettings
from dfo_apis.presentation.reads.live import LiveFrames, build_live_frame_store
from dfo_apis.presentation.reads.vocabulary import LiveVocabularySource
from dfo_apis.presentation.store.provider import close_shared_pool as close_presentation_pool
from dfo_apis.presentation.store.provider import shared_pool as presentation_shared_pool
from dfo_apis.presentation.store.revisions import SeesWithdrawn, SlotRevisionStore
from dfo_apis.presentation.store.shares import (
    LiveShareStore,
    ShareCard,
    ShareNotFound,
    ShareStore,
    SlotCheck,
)
from dfo_apis.presentation.wire.drawing_refusal import drawing_refusal_fields
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.provider import close_shared_pool as close_dataset_pool
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore, Transaction
from dfo_data_tools.assembler.catalogue import BakedReleaseRegistry
from dfo_data_tools.assembler.core.ports import (
    FrameRef,
    FrameStore,
    ReleaseRegistry,
    RevisionStore,
    VocabularySource,
)
from dfo_data_tools.assembler.pipeline.render import render_component
from dfo_data_tools.assembler.pipeline.stored_revision import read_stored_revision
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from dfo_data_tools.platform.telemetry.job_output import key_digest

__all__ = [
    "BATCH_SECONDS",
    "DRAW_TIMEOUT_S",
    "LiveSlotPass",
    "PassDeps",
    "PassRun",
    "SlotDeps",
    "Switch",
    "repair_slot",
    "run_pass_job",
    "settle_locked_slot",
    "settle_slot",
    "switch_slot",
    "unservable",
]

logger = logging.getLogger(__name__)

DRAW_TIMEOUT_S = 10.0
"""How long one draw of a card on the target may take before it counts as a failed draw. The
first draw on a version reads its labels from the graph, which can take seconds."""

BATCH_SECONDS = 60.0
"""How long a batch may switch slots before it ends early, which leaves the last switch's two
draws and its copy the rest of the job's lease (`jobs.JOB_LEASE_SECONDS`)."""

# The draws of one pass at a time. A draw that timed out keeps its thread until it returns.
_DRAW_THREADS = 4

# The keep refusals that leave a slot where it is.
_KEEP_REFUSALS = (VersionUnknown, VersionExpired, VersionWithdrawn, KeepUnfinished)


def _utc_now() -> datetime:
    return datetime.now(UTC)


class Switch(StrEnum):
    """What `switch_slot` did with one slot."""

    SWITCHED = "switched"
    """The check moved to the target, which the slot keeps alone."""
    CURRENT = "current"
    """The check was on the target already. The slot's other `hold` rows ended."""
    FAILED = "failed"
    """The card cannot be drawn on the target, or the target cannot be kept. The slot keeps
    its frame and `hold` row."""
    MOVED = "moved"
    """The target is not the dataset's head, read before the keep or after it. The slot keeps
    its frame, and a `hold` row the switch placed on the target has ended."""
    GONE = "gone"
    """The slot is no live slot over a frame: its share was taken down or made a snapshot,
    or the slot is empty or shows a note."""
    RACED = "raced"
    """The card or the check changed under both tries."""


@dataclass(frozen=True)
class SlotDeps:
    """What `settle_slot`, `repair_slot` and `switch_slot` run on: the dataset store and the
    copies a keep makes (`keeping`), the share store, and the clock a check is dated by.
    `locks` is a second dataset store over the same pool, whose transaction keeps a slot's lock
    while the steps run in transactions of `keeping.store`, since a store runs one transaction
    per thread."""

    keeping: KeepingDeps
    locks: DatasetStore
    share_store: ShareStore
    now: Callable[[], datetime] = field(default=_utc_now)

    @classmethod
    def over(cls, keeping: KeepingDeps, share_store: ShareStore) -> SlotDeps:
        """The deps over `keeping`, whose store is a `LiveDatasetStore`, with `locks` a second
        store over its pool."""
        store = keeping.store
        assert isinstance(store, LiveDatasetStore)
        return cls(
            keeping=keeping,
            locks=LiveDatasetStore(connections=store.connections),
            share_store=share_store,
        )


@dataclass(frozen=True)
class PassDeps:
    """What `switch_slot` and `run_pass_job` run on: `slots`, and what a draw of a card on the
    target reads. `draws` runs each draw within `DRAW_TIMEOUT_S`, and `None` draws in the
    caller's thread with no timeout. `batch` is how many `hold` rows the pass reads at a
    time."""

    slots: SlotDeps
    revision_store: RevisionStore
    frame_store: FrameStore
    release_registry: ReleaseRegistry
    vocabulary_source: VocabularySource | None = None
    draws: Executor | None = None
    batch: int = PASS_BATCH


@dataclass(frozen=True)
class PassRun:
    """What one `run_pass_job` call did, by `Switch` outcome, and whether it completed the job."""

    outcomes: dict[Switch, int]
    completed: bool


@dataclass(frozen=True)
class _Slot:
    """A live slot as one read found it: its card, which draws a frame, and its check."""

    card: ShareCard
    frame: FrameRef
    check: SlotCheck | None

    @property
    def on(self) -> FrameRef:
        """The frame the slot serves: its check's, else its card's."""
        return self.check.frame if self.check is not None else self.frame

    def same(self, other: _Slot) -> bool:
        return (
            self.card == other.card
            and self.on == other.on
            and (self.check is None) == (other.check is None)
        )


def _read_card(share_id: str, slot: int, share_store: ShareStore) -> ShareCard | None:
    """The card a live slot shows, which draws a frame, or `None` for a share taken down or a
    snapshot, an empty slot or a note."""
    try:
        share = share_store.read_share(share_id=share_id)
    except ShareNotFound:
        return None
    if share.mode != "live" or not 1 <= slot <= len(share.slots):
        return None
    card = share.slots[slot - 1].card
    if card is None or card.frame is None:
        return None
    return card


def _read_slot(share_id: str, slot: int, share_store: ShareStore) -> _Slot | None:
    """The live slot with its check, or `None` where `_read_card` gives none."""
    card = _read_card(share_id, slot, share_store)
    if card is None or card.frame is None:
        return None
    check = share_store.slot_check(share_id=share_id, slot=slot, card=card)
    return _Slot(card=card, frame=card.frame, check=check)


def _end_other_holds(holder: Holder, *, kept: str | None, deps: SlotDeps) -> int:
    """End `holder`'s `hold` rows on every version but `kept`. Returns how many ended."""
    store = deps.keeping.store
    with store.transaction() as tx:
        holds = holder_holds(tx, holder.id)
    ended = 0
    for hold in holds:
        if hold.version_id != kept:
            ended += keeping.release(store, version_id=hold.version_id, holder=holder)
    return ended


def _draw_failure(card: ShareCard, target: FrameRef, deps: PassDeps) -> Exception | None:
    """Why `card` cannot be drawn on `target`, or `None` when it can. A draw past
    `DRAW_TIMEOUT_S` fails with `TimeoutError`."""

    def draw() -> None:
        render_component(
            component_id=card.component_id,
            revision=card.revision,
            target_frame=target,
            frame_store=deps.frame_store,
            revision_store=deps.revision_store,
            release_registry=deps.release_registry,
            vocabulary_source=deps.vocabulary_source,
        )

    try:
        if deps.draws is None:
            draw()
        else:
            # The draw thread reads the catalogue and release the caller has bound.
            context = contextvars.copy_context()
            deps.draws.submit(context.run, draw).result(timeout=DRAW_TIMEOUT_S)
    except DrawTimeout:
        return TimeoutError(f"drawing the card on {target} took over {DRAW_TIMEOUT_S:g} s")
    except Exception as exc:
        return exc
    return None


def unservable(tx: Transaction, held: Mapping[str, str]) -> set[str]:
    """The holders of `held`, a version id by slot holder id, that may not commit their slot on
    their version, read in `tx`, which keeps what it locks until it ends. It takes the retention
    lock shared (`v2_versions.lock_retention`), then the versions' rows `FOR SHARE` in id order.
    A version with no row or with a withdrawal, or on which its holder has no live `hold` row,
    is not servable. Takedown takes the retention lock exclusive, so no withdrawal commits
    while `tx` is open, and a slot committed in it never lands on a withdrawn version."""
    v2_versions.lock_retention(tx)
    versions = sorted(set(held.values()))
    present = set(v2_versions.lock_input_versions(tx, versions))
    withdrawn = {withdrawal.version_id for withdrawal in v2_versions.withdrawals_of(tx, versions)}
    refused: set[str] = set()
    for holder_id, version_id in held.items():
        if (
            version_id not in present
            or version_id in withdrawn
            or not any(hold.version_id == version_id for hold in holder_holds(tx, holder_id))
        ):
            refused.add(holder_id)
    return refused


def _fence_head(tx: Transaction, *, dataset_id: str, version_id: str) -> bool:
    """Whether `version_id` is the head of `dataset_id`, read with the dataset row locked
    `FOR SHARE` until `tx` ends. The lock conflicts with the `FOR NO KEY UPDATE` lock
    `v2_versions.observe_head` takes, so no head move commits while `tx` is open."""
    row = tx.fetch_one(
        "SELECT latest_version FROM datasets.v2_dataset WHERE dataset_id = %s FOR SHARE",
        (dataset_id,),
    )
    return row is not None and row["latest_version"] == version_id


def switch_slot(share_id: str, slot: int, target: str, deps: PassDeps) -> Switch:
    """Move slot `slot` of share `share_id` to the version `target` of its card's dataset, by
    the steps of the module docstring.

    Raises:
        Whatever a store raises. The slot is left where the step before the failure left it,
        which keeps the rule of the module docstring.
    """
    holder = slot_holder(share_id, slot)
    store = deps.slots.keeping.store
    share_store = deps.slots.share_store
    for _ in range(2):
        read = _read_slot(share_id, slot, share_store)
        if read is None:
            return Switch.GONE
        target_frame = FrameRef(spec_id=read.frame.spec_id, content_version=target)
        failure = None if read.on == target_frame else _draw_failure(read.card, target_frame, deps)
        with deps.slots.locks.transaction() as lock_tx:
            lock_slot(lock_tx, holder.id)
            dataset = v2_versions.get_dataset(lock_tx, read.frame.spec_id)
            if dataset is None or dataset.latest_version != target:
                return Switch.MOVED
            again = _read_slot(share_id, slot, share_store)
            if again is None:
                return Switch.GONE
            if not again.same(read):
                continue
            if read.on == target_frame:
                _end_other_holds(holder, kept=target, deps=deps.slots)
                return Switch.CURRENT
            now = deps.slots.now()
            if failure is not None:
                with store.transaction() as fence_tx:
                    if unservable(fence_tx, {holder.id: read.on.content_version}):
                        logger.warning(
                            "Share digest %s slot %s: %s was withdrawn or is no longer held; "
                            "its stale check is not written",
                            key_digest("share", share_id),
                            slot,
                            read.on,
                        )
                    else:
                        share_store.set_slot_check(
                            share_id=share_id,
                            slot=slot,
                            card=read.card,
                            check=SlotCheck(
                                frame=read.on,
                                freshness="stale",
                                checked_at=now,
                                next_check_at=now,
                            ),
                            read=read.check.frame if read.check is not None else None,
                        )
                logger.warning(
                    "Share digest %s slot %s cannot draw %s on %s; it stays on %s",
                    key_digest("share", share_id),
                    slot,
                    key_digest("component", read.card.component_id),
                    target_frame,
                    read.on,
                    exc_info=failure,
                    extra={JSON_FIELDS_ATTR: drawing_refusal_fields(failure)},
                )
                return Switch.FAILED
            try:
                keeping.keep(store, deps.slots.keeping.copies, version_id=target, holder=holder)
            except _KEEP_REFUSALS:
                logger.warning(
                    "Share digest %s slot %s cannot keep %s; it stays on %s",
                    key_digest("share", share_id),
                    slot,
                    target_frame,
                    read.on,
                    exc_info=True,
                )
                return Switch.FAILED
            record = read_stored_revision(
                component_id=read.card.component_id,
                revision=read.card.revision,
                revision_store=deps.revision_store,
            )
            switched: bool | None = None
            with store.transaction() as fence_tx:
                refused: Switch | None = None
                if unservable(fence_tx, {holder.id: target}):
                    refused = Switch.FAILED
                elif not _fence_head(fence_tx, dataset_id=read.frame.spec_id, version_id=target):
                    refused = Switch.MOVED
                else:
                    switched = share_store.switch_slot_check(
                        share_id=share_id,
                        slot=slot,
                        card=read.card,
                        read=read.check.frame if read.check is not None else None,
                        check=SlotCheck(
                            frame=target_frame,
                            freshness="current",
                            checked_at=now,
                            next_check_at=now,
                        ),
                        rendering=record.frame_rendering,
                    )
            if refused is not None:
                keeping.release(store, version_id=target, holder=holder)
                if refused is Switch.FAILED:
                    logger.warning(
                        "Share digest %s slot %s cannot commit %s, withdrawn or no longer held; "
                        "it stays on %s",
                        key_digest("share", share_id),
                        slot,
                        target_frame,
                        read.on,
                    )
                return refused
            assert switched is not None
            if switched:
                _end_other_holds(holder, kept=target, deps=deps.slots)
                return Switch.SWITCHED
            held = share_store.slot_check(share_id=share_id, slot=slot, card=read.card)
            if held is None or held.frame != target_frame:
                keeping.release(store, version_id=target, holder=holder)
    return Switch.RACED


def _settled_version(share_id: str, slot: int, deps: SlotDeps) -> tuple[_Slot, str] | None:
    """The slot and the version it keeps, or `None` when it keeps none, by the rule of the
    module docstring."""
    if not live_slot_pass_enabled():
        return None
    card = _read_card(share_id, slot, deps.share_store)
    if (
        card is None
        or card.frame is None
        or not slot_pass_keeps(
            deps.keeping.store,
            dataset_id=card.frame.spec_id,
            version_id=card.frame.content_version,
        )
    ):
        return None
    # The share store's check is read only for a slot the pass keeps, so a write of a slot
    # over a v1 frame reads what it read with the setting off.
    read = _read_slot(share_id, slot, deps.share_store)
    if read is None or read.card != card:
        return None
    return read, read.on.content_version


def _check_current(share_id: str, slot: int, read: _Slot, deps: SlotDeps) -> None:
    """Write the check of a slot on its dataset's head `current`, unless it is. A read-time
    check that failed or waited before the setting went on, or a failed switch to a head since
    replaced, leaves another word there, and a pass visits no slot that is on the head already.
    The caller holds the slot's lock."""
    if read.check is not None and read.check.freshness == "current":
        return
    holder = slot_holder(share_id, slot)
    version = read.on.content_version
    with deps.keeping.store.transaction() as tx:
        # The fence: a takedown or a head move commits before these reads or after the write.
        if unservable(tx, {holder.id: version}):
            logger.warning(
                "Share digest %s slot %s: %s was withdrawn or is no longer held; no check is "
                "written",
                key_digest("share", share_id),
                slot,
                version,
            )
        elif _fence_head(tx, dataset_id=read.frame.spec_id, version_id=version):
            now = deps.now()
            deps.share_store.set_slot_check(
                share_id=share_id,
                slot=slot,
                card=read.card,
                check=SlotCheck(
                    frame=read.on, freshness="current", checked_at=now, next_check_at=now
                ),
                read=read.check.frame if read.check is not None else None,
            )


def settle_slot(share_id: str, slot: int, deps: SlotDeps) -> Job | None:
    """Bring the `hold` rows of slot `slot` of share `share_id` in line with the share, by the
    rule of the module docstring. Returns the pass job it inserted, for the caller to
    dispatch, else `None`. A version that cannot be kept is logged and leaves the slot's `hold`
    rows as they were.

    Raises:
        Whatever a store raises.
    """
    with deps.locks.transaction() as lock_tx:
        lock_slot(lock_tx, slot_holder(share_id, slot).id)
        return settle_locked_slot(share_id, slot, deps)


def settle_locked_slot(share_id: str, slot: int, deps: SlotDeps) -> Job | None:
    """`settle_slot` for a caller that holds the slot's lock (`share_holds.lock_slot`) in a
    transaction of `deps.locks`, so it can read or pin the slot under the same lock.

    Raises:
        Whatever a store raises.
    """
    holder = slot_holder(share_id, slot)
    store = deps.keeping.store
    settled = _settled_version(share_id, slot, deps)
    if settled is None:
        _end_other_holds(holder, kept=None, deps=deps)
        return None
    read, version = settled
    try:
        keeping.keep(store, deps.keeping.copies, version_id=version, holder=holder)
    except _KEEP_REFUSALS:
        logger.warning(
            "Share digest %s slot %s cannot keep %s; it keeps no other version",
            key_digest("share", share_id),
            slot,
            version,
            exc_info=True,
        )
        _end_other_holds(holder, kept=version, deps=deps)
        return None
    _end_other_holds(holder, kept=version, deps=deps)
    with store.transaction() as tx:
        dataset = v2_versions.get_dataset(tx, read.frame.spec_id)
        if dataset is None or dataset.latest_version is None:
            return None
        if dataset.latest_version != version:
            kept = min(hold.hold_id for hold in holder_holds(tx, holder.id))
            return insert_pass_job(
                tx,
                dataset=read.frame.spec_id,
                version_id=dataset.latest_version,
                rewind_to=kept - 1,
            )
    _check_current(share_id, slot, read, deps)
    return None


def repair_slot(holder_id: str, deps: SlotDeps) -> int:
    """End the `hold` rows of `holder_id` on every version but its check's, by the rule of the
    module docstring. Returns how many ended.

    Raises:
        Whatever a store raises.
    """
    parsed = holder_slot(holder_id)
    if parsed is None:
        logger.error(
            "Share holder digest %s names no share slot; its holds are left",
            slot_digest(holder_id),
        )
        return 0
    share_id, slot = parsed
    holder = slot_holder(share_id, slot)
    store = deps.keeping.store
    with deps.locks.transaction() as lock_tx:
        lock_slot(lock_tx, holder.id)
        read = _read_slot(share_id, slot, deps.share_store)
        if read is None:
            return 0
        version = read.on.content_version
        with store.transaction() as tx:
            holds = holder_holds(tx, holder.id)
        if not any(hold.version_id == version for hold in holds):
            logger.error(
                "Share digest %s slot %s has no hold on %s, the version its check names; its "
                "holds on %s are left",
                key_digest("share", share_id),
                slot,
                version,
                sorted({hold.version_id for hold in holds}),
            )
            return 0
        return _end_other_holds(holder, kept=version, deps=deps)


def run_pass_job(*, job: Job, job_store: JobStore, deps: PassDeps) -> PassRun:
    """Run a claimed `pass` job, by the steps of the module docstring.

    Raises:
        Whatever a store raises outside one slot's switch. The lease then lapses, and the next
        attempt resumes at the job's cursor.
    """
    target = job.pass_version
    assert target is not None, f"job {job.id!r} is no pass job"
    outcomes = dict.fromkeys(Switch, 0)
    store = deps.slots.keeping.store
    if not live_slot_pass_enabled():
        job_store.complete(job.id, attempt=job.attempt_count, version_id=target)
        return PassRun(outcomes=outcomes, completed=True)
    while True:
        with store.transaction() as tx:
            # The job row stays locked until the batch is read and, when it is empty, the job
            # completes, so an insert that joins the job waits and then finds it terminal.
            if fence_job(tx, job_id=job.id, attempt=job.attempt_count) is None:
                return _lost(job, outcomes)
            cursor = pass_cursor(tx, job.id)
            dataset = v2_versions.get_dataset(tx, job.dataset)
            batch = (
                pass_batch(
                    tx, dataset_id=job.dataset, target=target, after=cursor, limit=deps.batch
                )
                if dataset is not None and dataset.latest_version == target
                else []
            )
            if not batch:
                complete_job(tx, job_id=job.id, attempt=job.attempt_count, version_id=target)
        if not batch:
            logger.info(
                "Datasets job %r: the pass to %s finished",
                job.id,
                target,
                extra={JSON_FIELDS_ATTR: {str(key): value for key, value in outcomes.items()}},
            )
            return PassRun(outcomes=outcomes, completed=True)
        ends_at = time.monotonic() + BATCH_SECONDS
        for visited, hold in enumerate(batch, start=1):
            if time.monotonic() >= ends_at:
                batch = batch[: visited - 1]
                break
            parsed = holder_slot(hold.holder_id)
            if parsed is None:
                logger.error(
                    "Share holder digest %s names no share slot", slot_digest(hold.holder_id)
                )
                outcomes[Switch.FAILED] += 1
                continue
            try:
                outcomes[switch_slot(*parsed, target, deps)] += 1
            except Exception:
                logger.exception(
                    "Datasets job %r: switching holder digest %s to %s failed",
                    job.id,
                    slot_digest(hold.holder_id),
                    target,
                )
                outcomes[Switch.FAILED] += 1
        with store.transaction() as tx:
            advanced = advance_pass(
                tx,
                job_id=job.id,
                attempt=job.attempt_count,
                expected=cursor,
                cursor=batch[-1].hold_id,
            )
            missed = None if advanced is None else _missed(tx, job, batch, after=cursor)
            if advanced is not None and missed is not None and missed - 1 < advanced:
                advanced = advance_pass(
                    tx,
                    job_id=job.id,
                    attempt=job.attempt_count,
                    expected=advanced,
                    cursor=missed - 1,
                )
        if advanced is None:
            return _lost(job, outcomes)


def _missed(tx: Transaction, job: Job, batch: list[ShareHold], *, after: int) -> int | None:
    """The lowest id of a live `hold` row the pass has to visit that lies within the batch's
    span, above `after` and up to its last id, and is not in `batch`: a row whose insert
    committed after the batch was read. Read after `advance_pass` locked the job row, so a
    settle that commits such a row later rewinds the cursor behind it (`insert_pass_job`).
    Every row of `batch` still live is a slot whose switch failed, so the first
    `len(batch) + 1` rows include any such row."""
    assert job.pass_version is not None
    visited = {hold.hold_id for hold in batch}
    rows = share_holds.pass_batch(
        tx, dataset_id=job.dataset, target=job.pass_version, after=after, limit=len(batch) + 1
    )
    return next(
        (
            hold.hold_id
            for hold in rows
            if hold.hold_id <= batch[-1].hold_id and hold.hold_id not in visited
        ),
        None,
    )


def _lost(job: Job, outcomes: dict[Switch, int]) -> PassRun:
    logger.warning(
        "Datasets job %r: attempt %d lost the pass to another attempt; it stops here",
        job.id,
        job.attempt_count,
    )
    return PassRun(outcomes=outcomes, completed=False)


class LiveSlotPass:
    """The worker's entry point for a `pass` job (`doors.worker.v2_jobs.JobRunner`). Its first
    job opens the Presentation pool, for the share and revision stores, and a live frame store
    over the dataset pool (`build_live_frame_store`), whose keeping deps the switches keep
    through, and draws under the baked release registry and the live vocabulary. `close`
    closes what it opened."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._deps: PassDeps | None = None
        self._frames: LiveFrames | None = None
        self._draws: ThreadPoolExecutor | None = None
        self._presentation_open = False

    def __call__(
        self, *, job: Job, job_store: JobStore, deps: DefinitionDeps, services: BuildServices
    ) -> None:
        run_pass_job(job=job, job_store=job_store, deps=self._pass_deps())

    def _pass_deps(self) -> PassDeps:
        with self._lock:
            if self._deps is None:
                self._deps = self._open()
            return self._deps

    def _open(self) -> PassDeps:
        presentation = LiveDatasetStore(connections=presentation_shared_pool())
        self._presentation_open = True
        self._frames = build_live_frame_store(
            settings=PresentationSettings.from_env(), allowances=None
        )
        keeping_deps = self._frames.keeping
        assert keeping_deps is not None
        self._draws = ThreadPoolExecutor(_DRAW_THREADS, thread_name_prefix="slot-draw")
        return PassDeps(
            slots=SlotDeps.over(keeping_deps, LiveShareStore(store=presentation)),
            revision_store=SlotRevisionStore(store=presentation, check=SeesWithdrawn.SLOT),
            frame_store=self._frames.frame_store,
            release_registry=BakedReleaseRegistry(),
            vocabulary_source=LiveVocabularySource(),
            draws=self._draws,
        )

    def close(self) -> None:
        """Close the pools, graph client and draw threads the first job opened."""
        with self._lock:
            if self._draws is not None:
                self._draws.shutdown(wait=False, cancel_futures=True)
                self._draws = None
            if self._frames is not None:
                self._frames.graph.close()
                close_dataset_pool()
                self._frames = None
            if self._presentation_open:
                close_presentation_pool()
                self._presentation_open = False
            self._deps = None
