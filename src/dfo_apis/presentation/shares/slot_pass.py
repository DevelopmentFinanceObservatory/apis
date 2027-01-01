"""The live slot pass: a live share slot over a v2 frame keeps the version it draws, and a job moves
the slot to each new head of its dataset.

The invariant: the version a slot's check names always has a live `hold` row from that slot, so a
keep is acknowledged before the check names it and the old row ends after the check leaves. Every
writer of a slot's rows or check takes `share_holds.lock_slot`, and each write of a check runs
inside a transaction fenced by `unservable`, held open across the Presentation commit.
"""

from __future__ import annotations

import contextvars
import logging
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import Executor, ThreadPoolExecutor
from concurrent.futures import TimeoutError as DrawTimeout
from dataclasses import dataclass, field, replace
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
    "SettledSlot",
    "SlotDeps",
    "Switch",
    "run_pass_job",
    "settle_slot",
    "switch_slot",
    "unservable",
]

logger = logging.getLogger(__name__)

DRAW_TIMEOUT_S = 10.0
"""The first draw on a version reads its labels from the graph, which can take seconds."""

BATCH_SECONDS = 60.0
"""Leaves the last switch's two draws and its copy the rest of the job's lease."""

# A draw that timed out keeps its thread until it returns.
_DRAW_THREADS = 4

_KEEP_REFUSALS = (VersionUnknown, VersionExpired, VersionWithdrawn, KeepUnfinished)


def _utc_now() -> datetime:
    return datetime.now(UTC)


class Switch(StrEnum):
    """What `switch_slot` did with one slot."""

    SWITCHED = "switched"
    CURRENT = "current"
    FAILED = "failed"
    """The slot keeps its frame and `hold` row."""
    MOVED = "moved"
    """The target is not the dataset's head. A `hold` row placed on it has ended."""
    GONE = "gone"
    RACED = "raced"


@dataclass(frozen=True)
class SlotDeps:
    """`locks` is a second store over the same pool, since a store runs one transaction per thread
    and the slot's lock is held while steps run in others.
    """

    keeping: KeepingDeps
    locks: DatasetStore
    share_store: ShareStore
    now: Callable[[], datetime] = field(default=_utc_now)

    @classmethod
    def over(cls, keeping: KeepingDeps, share_store: ShareStore) -> SlotDeps:
        store = keeping.store
        assert isinstance(store, LiveDatasetStore)
        return cls(
            keeping=keeping,
            locks=LiveDatasetStore(connections=store.connections),
            share_store=share_store,
        )


@dataclass(frozen=True)
class PassDeps:
    """`draws` of `None` draws in the caller's thread with no timeout."""

    slots: SlotDeps
    revision_store: RevisionStore
    frame_store: FrameStore
    release_registry: ReleaseRegistry
    vocabulary_source: VocabularySource | None = None
    draws: Executor | None = None
    batch: int = PASS_BATCH


@dataclass(frozen=True)
class PassRun:
    outcomes: dict[Switch, int]
    completed: bool


@dataclass(frozen=True)
class _Slot:
    card: ShareCard
    frame: FrameRef
    check: SlotCheck | None

    @property
    def on(self) -> FrameRef:
        return self.check.frame if self.check is not None else self.frame

    def same(self, other: _Slot) -> bool:
        return (
            self.card == other.card
            and self.on == other.on
            and (self.check is None) == (other.check is None)
        )


def _read_card(share_id: str, slot: int, share_store: ShareStore) -> ShareCard | None:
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
    card = _read_card(share_id, slot, share_store)
    if card is None or card.frame is None:
        return None
    check = share_store.slot_check(share_id=share_id, slot=slot, card=card)
    return _Slot(card=card, frame=card.frame, check=check)


def _settle_holds(holder: Holder, *, needs: str | None, deps: SlotDeps) -> keeping.SettledHolds:
    with deps.keeping.store.transaction() as tx:
        return keeping.settle_holds(tx, {holder: () if needs is None else (needs,)})


def _draw_failure(card: ShareCard, target: FrameRef, deps: PassDeps) -> Exception | None:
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
    """The holders in `held` (version id by holder id) that may not commit on their version.

    Takes the retention lock shared, then version rows `FOR SHARE` in id order. Takedown takes it
    exclusive, so no withdrawal commits while `tx` is open.
    """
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
    """Whether `version_id` is the head. The `FOR SHARE` lock conflicts with `observe_head`'s, so no
    head move commits while `tx` is open.
    """
    row = tx.fetch_one(
        "SELECT latest_version FROM datasets.v2_dataset WHERE dataset_id = %s FOR SHARE",
        (dataset_id,),
    )
    return row is not None and row["latest_version"] == version_id


def switch_slot(share_id: str, slot: int, target: str, deps: PassDeps) -> Switch:
    """Move a slot to `target`, which the slot pass does only while it is the dataset's head.

    A failed draw or keep leaves the frame and `hold` row. A store failure leaves the slot where the
    last step did, with its check still held.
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
                _settle_holds(holder, needs=target, deps=deps.slots)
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
            # No spend: the card's pin was charged, and the pass has no caller to bill.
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
                _settle_holds(holder, needs=target, deps=deps.slots)
                return Switch.SWITCHED
            held = share_store.slot_check(share_id=share_id, slot=slot, card=read.card)
            if held is None or held.frame != target_frame:
                keeping.release(store, version_id=target, holder=holder)
    return Switch.RACED


def _settled_version(share_id: str, slot: int, deps: SlotDeps) -> tuple[_Slot, str] | None:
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
    read = _read_slot(share_id, slot, deps.share_store)
    if read is None or read.card != card:
        return None
    return read, read.on.content_version


def _check_current(share_id: str, slot: int, read: _Slot, deps: SlotDeps) -> None:
    """A failed switch to a head since replaced leaves another word there, and a pass visits no slot
    already on the head. The caller has the slot's lock.
    """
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


@dataclass(frozen=True)
class SettledSlot:
    placed: int = 0
    ended: int = 0
    job: Job | None = None


def settle_slot(share_id: str, slot: int, deps: SlotDeps) -> SettledSlot:
    """Bring a slot's `hold` rows in line with its share, and return the pass job inserted for the
    caller to dispatch.
    """
    with deps.locks.transaction() as lock_tx:
        lock_slot(lock_tx, slot_holder(share_id, slot).id)
        return settle_locked_slot(share_id, slot, deps)


def settle_locked_slot(share_id: str, slot: int, deps: SlotDeps) -> SettledSlot:
    """The caller has the slot's lock in a transaction of `deps.locks`."""
    holder = slot_holder(share_id, slot)
    store = deps.keeping.store
    settled = _settled_version(share_id, slot, deps)
    if settled is None:
        return SettledSlot(ended=_settle_holds(holder, needs=None, deps=deps).ended)
    read, version = settled
    try:
        kept = keeping.keep(store, deps.keeping.copies, version_id=version, holder=holder)
    except _KEEP_REFUSALS:
        logger.warning(
            "Share digest %s slot %s cannot keep %s; it keeps no other version",
            key_digest("share", share_id),
            slot,
            version,
            exc_info=True,
        )
        return SettledSlot(ended=_settle_holds(holder, needs=version, deps=deps).ended)
    done = SettledSlot(
        placed=int(kept.placed), ended=_settle_holds(holder, needs=version, deps=deps).ended
    )
    # The `hold` row is committed before the job is inserted, so a running pass reads the row or the
    # insert waits for it to finish and adds a new job.
    with store.transaction() as tx:
        dataset = v2_versions.get_dataset(tx, read.frame.spec_id)
        if dataset is None or dataset.latest_version is None:
            return done
        if dataset.latest_version != version:
            placed = min(hold.hold_id for hold in holder_holds(tx, holder.id))
            job = insert_pass_job(
                tx,
                dataset=read.frame.spec_id,
                version_id=dataset.latest_version,
                rewind_to=placed - 1,
            )
            return replace(done, job=job)
    _check_current(share_id, slot, read, deps)
    return done


def run_pass_job(*, job: Job, job_store: JobStore, deps: PassDeps) -> PassRun:
    """Run a claimed `pass` job. A slot that fails stays behind the cursor and the job succeeds.

    Raises:
        Whatever a store raises outside one slot's switch. The next attempt resumes at the cursor.
    """
    target = job.pass_version
    assert target is not None, f"job {job.id!r} is no pass job"
    outcomes = dict.fromkeys(Switch, 0)
    store = deps.slots.keeping.store
    while True:
        with store.transaction() as tx:
            # The job row stays locked until the batch is read and, when empty, the job completes,
            # so an insert that joins it waits and finds it terminal.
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
    """The lowest live `hold` id within the batch's span that committed after the batch was read.

    Read after `advance_pass` locked the job row, so a later commit rewinds the cursor itself. Rows
    of `batch` still live are failed switches, so `len(batch) + 1` rows include any such row.
    """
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
    """Opens its pools at the first job; `close` closes them."""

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
