"""`admin backfill-cited-frames`: bring every frame pair that a pin, a live reference or a
conversation cites to `kept`, the class the cutover gate passes, where apis can.

Each pair is classed by the gate's judgement before and after its action, so both commands end it in
the same class. `ai`'s frame bucket is never written to. A share slot's `hold` row is written only
by settling the slot under its lock, and every other `hold` placed has a holder that can end it.
Rows must mint the old `cv_` before they are kept or imported. A dataset with a block is not
imported or restored unless the operator accepts the pair. A rerun writes nothing for a pair that
passes.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Collection, Generator, Iterable, Mapping, Sequence
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import StrEnum
from functools import partial
from typing import TYPE_CHECKING

from pydantic import ValidationError

from dfo_apis.datasets.render.renditions import is_canonical_frame_rendering
from dfo_apis.datasets.runtime.config import DatasetsConfigError
from dfo_apis.datasets.serving.builds import keeping
from dfo_apis.datasets.serving.builds.keeping import Holder
from dfo_apis.datasets.serving.builds.publication import fenced_withdrawal
from dfo_apis.datasets.serving.builds.share_holds import holder_holds, holder_slot
from dfo_apis.datasets.serving.operations.dispatch import dispatch_job_if_due
from dfo_apis.datasets.serving.operations.jobs import Job, LiveJobStore
from dfo_apis.datasets.serving.operations.task_client import (
    TaskClientSettings,
    build_live_task_client,
)
from dfo_apis.maintenance import pin_migration
from dfo_apis.maintenance.cited_gate import (
    AI_FRAME_PREFIX,
    EXCLUDED,
    FAILING,
    PASSING,
    RECOVERABLE,
    Accepted,
    AcceptEntry,
    CitingReference,
    FramePair,
    GateClass,
    Judged,
    Sources,
    accept_map,
    accepted_among,
    baseline_refusals,
    blocks,
    cited_sources,
    classify,
    emit_accepts,
    holder_label,
    missing_objects,
    pairs_outcome,
    unmatched_among,
)
from dfo_apis.maintenance.cited_gate import ai_frame_object_name as _ai_frame_name
from dfo_apis.maintenance.conversation_export import (
    ConversationExport,
    ExportRefused,
    bucket_reads,
    read_conversation_export,
)
from dfo_apis.maintenance.pin_migration import (
    BlockAccepts,
    KeepInFlight,
    KeptFileDiffers,
    Pin,
    PinBasis,
    PinSkipped,
    WorkingWrites,
    blocked_accepts,
    component_ids,
    keep_planned,
    kept_files,
    live_pins,
    map_pair,
    pin_basis,
    pinned_frame,
    place_kept_files,
    planned_keep,
    proven_rows,
    record_basis,
    recorded_kept_files,
    register_working,
)
from dfo_apis.maintenance.run_outcome import RunOutcome, shortfall_codes, summary_severity
from dfo_apis.maintenance.served_release import bind_served_release
from dfo_apis.maintenance.upkeep import MaintenanceSettings
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.artifacts.named import (
    NamedCopies,
    NamedReads,
    ObjectMissing,
)
from dfo_apis.stores.artifacts.store import LiveArtifactStore, Tier
from dfo_apis.stores.database import pinned_map, v2_versions
from dfo_apis.stores.database.pinned_map import PinnedMapping
from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore
from dfo_apis.stores.database.version_id import base_version_id
from dfo_apis.stores.dataset_records.snapshot import (
    NO_FACTS,
    LiveSnapshotReader,
    SnapshotReader,
    StoredArtifactLocation,
    working_tier_expired,
)
from dfo_data_tools.assembler.core.ports import FrameRef
from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.telemetry.job_output import failure_text

if TYPE_CHECKING:
    from dfo_apis.presentation.reads.live import LiveFrames
    from dfo_apis.presentation.shares.slot_pass import SlotDeps

logger = logging.getLogger(__name__)


class Action(StrEnum):
    """What the backfill did, or would do, for one pair: nothing, a write, or the refusal that
    stopped the write."""

    NONE = "none"
    BACKFILLED = "backfilled"
    KEPT = "kept"
    IMPORTED = "imported"
    PLACED_AGAIN = "placed_again"
    PINNED = "pinned"
    PINNED_IN_APIS = "pinned_in_apis"
    DERIVED_FRAME = "derived_frame"
    DERIVED_RENDERING = "derived_rendering"
    NO_MANIFEST_FACTS = "no_manifest_facts"
    REVOKED = "revoked"
    DATASET_UNMAPPED = "dataset_unmapped"
    HOLDER_GONE = "holder_gone"
    OBJECTS_MISSING = "objects_missing"
    FRAME1_ONLY = "frame1_only"
    ROWS_UNPROVEN = "rows_unproven"
    WITHDRAWN = "withdrawn"
    DATASET_BLOCKED = "dataset_blocked"
    MAPPING_CONFLICT = "mapping_conflict"
    KEPT_EXPIRED = "kept_expired"
    KEEP_FAILED = "keep_failed"
    KEEP_IN_FLIGHT = "keep_in_flight"
    ERROR = "error"


WRITES = frozenset(
    {Action.BACKFILLED, Action.KEPT, Action.IMPORTED, Action.PLACED_AGAIN, Action.PINNED}
)
REFUSALS = frozenset(Action) - WRITES - {Action.NONE}
"""The actions that stopped before their write, with nothing or part of it written."""

_KEPT_FOR_PINS = frozenset(
    {
        GateClass.UNRESOLVED,
        GateClass.OBJECTS_MISSING,
        GateClass.KEPT_EXPIRED,
        GateClass.EXPIRED,
        GateClass.ROWS_UNPROVEN,
    }
)
_IMPORTED = frozenset(
    {
        GateClass.UNRESOLVED,
        GateClass.PINNED_IN_APIS,
        GateClass.EXPIRED,
        GateClass.OBJECTS_MISSING,
        GateClass.ROWS_UNPROVEN,
    }
)


@dataclass(frozen=True)
class BackfilledPair:
    """`judged` is the pair's class after the action."""

    judged: Judged
    action: Action
    action_detail: str
    blocked: Mapping[str, object] | None = None


@dataclass
class CitedFrameBackfill:
    pairs: list[BackfilledPair] = field(default_factory=list)
    holds_placed: int = 0
    holders_gone: int = 0
    accepts: Mapping[FramePair, str] = field(default_factory=dict)
    refusals: tuple[str, ...] = ()
    accepted_shortfalls: frozenset[str] = frozenset()

    @property
    def classes(self) -> dict[GateClass, int]:
        counts = dict.fromkeys(GateClass, 0)
        for pair in self.pairs:
            counts[pair.judged.gate_class] += 1
        return counts

    @property
    def actions(self) -> dict[Action, int]:
        counts = dict.fromkeys(Action, 0)
        for pair in self.pairs:
            counts[pair.action] += 1
        return counts

    @property
    def failed(self) -> int:
        return sum(
            1
            for pair in self.pairs
            if blocks(pair.judged, self.accepts, self.accepted_shortfalls)
            or pair.action is Action.ERROR
        )

    @property
    def outcome(self) -> RunOutcome:
        return pairs_outcome(
            "backfill-cited-frames",
            ((pair.judged, pair.action is Action.ERROR) for pair in self.pairs),
            accepts=self.accepts,
            refusals=self.refusals,
            accepted_shortfalls=self.accepted_shortfalls,
        )

    @property
    def accepted(self) -> list[Accepted]:
        return accepted_among((pair.judged for pair in self.pairs), self.accepts)

    @property
    def unmatched_accepts(self) -> list[tuple[FramePair, str]]:
        """A stale accept list fails the run, as it fails the gate."""
        return unmatched_among((pair.judged for pair in self.pairs), self.accepts)


class _Refused(Exception):
    def __init__(
        self, action: Action, detail: str, *, blocked: Mapping[str, object] | None = None
    ) -> None:
        super().__init__(detail)
        self.blocked = blocked
        self.action = action
        self.detail = detail


def ai_frame_object_name(pin: Pin) -> str:
    return _ai_frame_name(pin.subject_id, pin.content_version)


def backfill_cited_frames(
    store: DatasetStore,
    *,
    snapshots: SnapshotReader,
    pinned: NamedReads,
    ai_frames: NamedReads,
    copies: NamedCopies,
    working: NamedReads,
    working_writes: WorkingWrites,
    missing_components: Callable[[Sequence[str]], Collection[str]],
    inventory: Iterable[CitingReference | FramePair] = (),
    export: ConversationExport | None = None,
    dry_run: bool = False,
    dispatch: Callable[[Job], object] | None = None,
    settle: Callable[[Holder], Job | None] | None = None,
    pin_shown: Callable[[FramePair], object] | None = None,
    accepts: Mapping[FramePair, str] | None = None,
    accept_shortfalls: Collection[str] = (),
    accept_blocked: Mapping[FramePair, str] | None = None,
) -> CitedFrameBackfill:
    """Class each pair of the inventory, act on it and class it again.

    `dispatch` creates the task of a file job after its keep commits, and `settle` settles a share
    slot under its lock. With `dry_run` nothing is written.

    Raises:
        ValueError: `accept_shortfalls` names a code that cannot be accepted.
    """
    accepted_shortfalls = shortfall_codes(accept_shortfalls)
    pins = live_pins(store)
    gone = frozenset(missing_components(component_ids(pins)))
    held = {(pin.subject_id, pin.content_version): pin for pin in pins}
    sources = cited_sources(
        pins,
        gone=gone,
        references=inventory,
        exported=() if export is None else export.pairs,
    )
    classify_pair = partial(
        classify,
        store,
        snapshots=snapshots,
        pinned=pinned,
        working=working,
        ai_frames=ai_frames,
    )
    keep_stored = partial(
        _keep_stored, store, copies=copies, dry_run=dry_run, dispatch=dispatch, settle=settle
    )
    settle_slots = partial(_settle_slots, store, settle=settle, dispatch=dispatch)
    backfill = CitedFrameBackfill(
        accepts=dict(accepts or {}), accepted_shortfalls=accepted_shortfalls
    )
    accepts_blocked = BlockAccepts("backfill-cited-frames", accept_blocked or {}, dry_run=dry_run)
    for pair, named in sources.items():
        judged = classify_pair(pair, named)
        action, detail = Action.NONE, ""
        blocked: Mapping[str, object] | None = None
        try:
            if judged.kept and judged.gate_class is GateClass.OBJECTS_MISSING:
                detail = (
                    "its version is kept and lost an object, which the backfill does not "
                    "restore; the gate fails it by name"
                )
            elif judged.gate_class in RECOVERABLE:
                action, detail, placed = keep_stored(pair, named)
                backfill.holds_placed += placed
            elif named.held_pin and judged.gate_class in _KEPT_FOR_PINS:
                basis = pin_basis(store, held[pair], snapshots=snapshots, gone=gone)
                basis = replace(basis, holders=_kept_holders(named))
                action, placed, source = _backfill(
                    store,
                    held[pair],
                    basis,
                    snapshots=snapshots,
                    pinned=pinned,
                    working=working,
                    working_writes=working_writes,
                    ai_frames=ai_frames,
                    copies=copies,
                    dry_run=dry_run,
                    accepts=accepts_blocked,
                )
                backfill.holds_placed += placed
                if action is Action.BACKFILLED:
                    backfill.holders_gone += basis.holders_gone
                    detail = f"kept from {source}"
                if action is Action.BACKFILLED and not dry_run:
                    backfill.holds_placed += settle_slots(named)
            elif not named.held_pin and judged.gate_class is GateClass.KEPT_EXPIRED:
                spec_id, old_id = pair
                basis = replace(
                    record_basis(
                        store, subject_id=spec_id, content_version=old_id, snapshots=snapshots
                    ),
                    holders=_kept_holders(named),
                )
                action, placed, source = _backfill(
                    store,
                    Pin(subject_id=spec_id, content_version=old_id, references=()),
                    basis,
                    snapshots=snapshots,
                    pinned=pinned,
                    working=working,
                    working_writes=working_writes,
                    ai_frames=ai_frames,
                    copies=copies,
                    dry_run=dry_run,
                    accepts=accepts_blocked,
                    from_apis=True,
                )
                backfill.holds_placed += placed
                if action is Action.BACKFILLED and not dry_run:
                    backfill.holds_placed += settle_slots(named)
                if action is Action.BACKFILLED:
                    detail = f"kept from {source}"
            elif not named.held_pin and judged.gate_class in _IMPORTED:
                action, detail, version_id = _import(
                    store,
                    pair,
                    snapshots=snapshots,
                    pinned=pinned,
                    working=working,
                    working_writes=working_writes,
                    ai_frames=ai_frames,
                    dry_run=dry_run,
                    accepts=accepts_blocked,
                )
                if action in WRITES:
                    _, kept, placed = keep_stored(pair, named, version_id=version_id)
                    backfill.holds_placed += placed
                    detail = f"{detail}; then {kept}"
        except PinSkipped as skip:
            action, detail, blocked = _action(skip.outcome), skip.detail, skip.blocked
        except _Refused as refused:
            action, detail, blocked = refused.action, refused.detail, refused.blocked
        except Exception as exc:
            logger.exception("backfilling the cited frame %s@%s raised", *pair)
            action, detail = Action.ERROR, failure_text(exc)
        if action is not Action.NONE and not dry_run:
            judged = classify_pair(pair, named)
        if judged.gate_class is GateClass.LIVE_UNPINNED and pin_shown is not None:
            try:
                if not dry_run:
                    pin_shown(pair)
                    judged = classify_pair(pair, named)
                if action is Action.NONE:
                    action = Action.PINNED
                else:
                    detail = f"{detail}; then {Action.PINNED}"
            except Exception as exc:
                logger.exception("pinning the shown frame %s@%s raised", *pair)
                action, detail = Action.ERROR, failure_text(exc)
        backfill.pairs.append(BackfilledPair(judged, action, detail, blocked))
    accepts_blocked.emit_unmatched()
    backfill.refusals = baseline_refusals(store, [pair.judged for pair in backfill.pairs])
    return backfill


def _keep_stored(
    store: DatasetStore,
    pair: FramePair,
    named: Sources,
    *,
    copies: NamedCopies,
    dry_run: bool,
    dispatch: Callable[[Job], object] | None = None,
    settle: Callable[[Holder], Job | None] | None = None,
    version_id: str | None = None,
) -> tuple[Action, str, int]:
    """Keep the version that serves `pair` from its stored objects, for each holder its live citers
    need.

    Raises:
        _Refused: `withdrawn`, `objects_missing` or `keep_failed`.
    """
    spec_id, old_id = pair
    if version_id is None:
        with store.transaction() as tx:
            mapped = pinned_map.get_pinned_mapping(tx, spec_id, old_id)
        version_id = old_id if mapped is None else mapped.new_version
    holders = sorted(named.required_holders())
    listed = ", ".join(holder_label(holder) for holder in holders)
    if dry_run:
        return Action.KEPT, f"{version_id} is kept for {listed}", 0
    placed = 0
    try:
        for holder in _kept_holders(named):
            kept = keeping.keep(store, copies, version_id=version_id, holder=holder)
            placed += kept.placed
            if dispatch is not None:
                for job in kept.file_jobs:
                    dispatch(job)
    except keeping.VersionWithdrawn:
        raise _Refused(Action.WITHDRAWN, f"{version_id} is withdrawn") from None
    except keeping.VersionExpired as exc:
        raise _Refused(Action.OBJECTS_MISSING, failure_text(exc)) from None
    except (keeping.KeepUnfinished, keeping.VersionUnknown) as exc:
        logger.warning("keeping %s failed", version_id, exc_info=True)
        raise _Refused(Action.KEEP_FAILED, failure_text(exc)) from None
    placed += _settle_slots(store, named, settle=settle, dispatch=dispatch)
    return Action.KEPT, f"{version_id} is kept for {listed}", placed


def _kept_holders(named: Sources) -> tuple[Holder, ...]:
    """A share slot's `hold` row is written only by its settle, so slot holders are left out."""
    return tuple(holder for holder in sorted(named.required_holders()) if holder.kind != "share")


def _settle_slots(
    store: DatasetStore,
    named: Sources,
    *,
    settle: Callable[[Holder], Job | None] | None,
    dispatch: Callable[[Job], object] | None,
) -> int:
    """Raises:
    ValueError: A share holder is needed and `settle` is `None`.
    """
    slots = [holder for holder in sorted(named.required_holders()) if holder.kind == "share"]
    if not slots:
        return 0
    if settle is None:
        raise ValueError("a share slot's hold is placed by its settle, and no settle is given")
    placed = 0
    for holder in slots:
        before = _held_by(store, holder)
        job = settle(holder)
        if job is not None and dispatch is not None:
            dispatch(job)
        placed += len(_held_by(store, holder) - before)
    return placed


def settle_share_holder(holder: Holder, *, slots: SlotDeps) -> Job | None:
    """Raises:
    ValueError: `holder` names no share slot.
    """
    # Presentation is another surface's package, so its modules load for this call alone.
    from dfo_apis.presentation.shares.slot_pass import settle_slot

    named = holder_slot(holder.id)
    if named is None:
        raise ValueError(f"{holder_label(holder)} names no share slot")
    return settle_slot(*named, slots).job


@contextmanager
def shown_pins() -> Generator[Callable[[FramePair], object]]:
    """Built at the first pin and spends no limit, since an operator runs it."""
    from dfo_apis.presentation.config import PresentationSettings
    from dfo_apis.presentation.reads.live import build_live_frame_store

    live: LiveFrames | None = None

    def pin(pair: FramePair) -> object:
        nonlocal live
        if live is None:
            live = build_live_frame_store(settings=PresentationSettings.from_env(), allowances=None)
        return live.frame_store.keep_shown(
            frame_ref=FrameRef(spec_id=pair[0], content_version=pair[1])
        )

    try:
        yield pin
    finally:
        if live is not None:
            live.graph.close()
            close_shared_pool()


def _held_by(store: DatasetStore, holder: Holder) -> set[str]:
    with store.transaction() as tx:
        return {hold.version_id for hold in holder_holds(tx, holder.id)}


def _import(
    store: DatasetStore,
    pair: FramePair,
    *,
    snapshots: SnapshotReader,
    pinned: NamedReads,
    working: NamedReads,
    working_writes: WorkingWrites,
    ai_frames: NamedReads,
    dry_run: bool,
    accepts: BlockAccepts | None = None,
) -> tuple[Action, str, str | None]:
    """Import `pair` as an unkept version, or place again the objects its import lost.

    Raises:
        PinSkipped: a check of the v1 record or the rows failed.
        _Refused: the pair cannot be imported.
    """
    spec_id, old_id = pair
    with store.transaction() as tx:
        mapped = pinned_map.get_pinned_mapping(tx, spec_id, old_id)
        target = None if mapped is None else v2_versions.get_version(tx, mapped.new_version)
        now = v2_versions.database_now(tx)
    if target is not None and target.kept_at is not None:
        return (
            Action.NONE,
            f"{target.version_id} is kept, and only a holder's keep restores it",
            None,
        )
    basis = record_basis(store, subject_id=spec_id, content_version=old_id, snapshots=snapshots)
    servable = [
        location
        for location in snapshots.read_artifact_locations(spec_id, old_id)
        if location.tier == Tier.pinned.value
        or not working_tier_expired(location.stored_at, now=now)
    ]
    source, data = _servable_frame(
        spec_id, old_id, servable, ai_frames=ai_frames, pinned=pinned, working=working
    )
    frame, rows_sha256 = proven_rows(data, stored=basis.stored, source=source)
    pin = Pin(subject_id=spec_id, content_version=old_id, references=())
    version_id = base_version_id(dataset_id=basis.dataset_id, rows_sha256=rows_sha256)
    encoded = kept_files(frame)
    files = recorded_kept_files(version_id, encoded)
    planned = planned_keep(pin, basis, frame, rows_sha256=rows_sha256, files=files)
    version, mapping = planned.version, planned.mapping
    with store.transaction() as tx:
        # Read before the withdrawal, as `pin_migration.keep_planned` does.
        refusal = keeping.import_refusal(
            tx, version.dataset_id, sources=keeping.sources_read(version)
        )
        row = v2_versions.get_version(tx, version_id)
        withdrawal = v2_versions.get_withdrawal(tx, version_id)
        held = row is not None and bool(v2_versions.live_holds(tx, version_id))
        mapped = pinned_map.get_pinned_mapping(tx, spec_id, old_id)
        now = v2_versions.database_now(tx)
    if withdrawal is not None:
        if not dry_run:
            _map_withdrawn(store, mapping)
        raise _Refused(Action.WITHDRAWN, f"{version_id} is withdrawn")
    serves = v2_versions.serves_cited(row, withdrawn=False, held=held, now=now)
    if row is not None and row.kept_at is not None and not serves:
        raise _Refused(
            Action.KEPT_EXPIRED, f"{version_id} is kept with no live hold past its expiry"
        )
    if mapped is not None and mapped != mapping:
        raise _Refused(
            Action.MAPPING_CONFLICT,
            f"the pinned map has {spec_id}@{old_id} as {mapped.new_version}",
        )
    complete = (
        row is not None and serves and (row.kept_at is not None or not _missing(working, row))
    )
    accepted_blocks: Collection[tuple[str, str]] = ()
    if refusal is not None and not complete:
        if accepts is None or not accepts.take(mapping, refusal):
            raise _Refused(Action.DATASET_BLOCKED, failure_text(refusal), blocked=refusal.fields)
        accepted_blocks = refusal.pairs
    if row is not None and serves and not complete:
        action, detail = Action.PLACED_AGAIN, f"{version_id} lost a working object"
    else:
        action, detail = Action.IMPORTED, f"{source} is stored as {version_id}"
    if dry_run:
        return action, detail, version_id
    try:
        if not complete:
            grant = register_working(store, working_writes, version_id, files)
            place_kept_files(working, working_writes, files, encoded, grant)
        # A row that lost an object takes the names of the files placed again, which differ when the
        # encoder writes other bytes.
        lost = row.files if row is not None and serves and not complete else None
        keeping.store_in_place(
            store,
            version=version,
            mapping=mapping,
            lost=lost,
            accepted_blocks=accepted_blocks,
        )
        with store.transaction() as tx:
            stored = v2_versions.get_version(tx, version_id)
        if stored is not None and stored.kept_at is None and (missing := _missing(working, stored)):
            raise _Refused(
                Action.OBJECTS_MISSING,
                f"gs://{working.bucket} has no object {', '.join(missing)}",
            )
    except keeping.VersionWithdrawn:
        # `store_in_place` writes the map row and the revocation itself. The registration and a
        # staging tombstone come before it.
        _map_withdrawn(store, mapping)
        raise _Refused(Action.WITHDRAWN, f"{version_id} is withdrawn") from None
    except keeping.PairRevoked as exc:
        raise _Refused(Action.REVOKED, failure_text(exc)) from None
    except keeping.DatasetBlocked as exc:
        raise _Refused(Action.DATASET_BLOCKED, failure_text(exc), blocked=exc.fields) from None
    except keeping.MappingConflict:
        raise _Refused(
            Action.MAPPING_CONFLICT, f"the pinned map has {spec_id}@{old_id} elsewhere"
        ) from None
    except KeepInFlight as exc:
        raise _Refused(Action.KEEP_IN_FLIGHT, failure_text(exc)) from None
    except (keeping.VersionExpired, keeping.DatasetUnregistered, KeptFileDiffers) as exc:
        if isinstance(exc, KeptFileDiffers) and fenced_withdrawal(store, version_id) is not None:
            _map_withdrawn(store, mapping)
            raise _Refused(Action.WITHDRAWN, f"{version_id} is withdrawn") from None
        logger.warning("importing %s failed", version_id, exc_info=True)
        raise _Refused(Action.KEEP_FAILED, failure_text(exc)) from None
    return action, detail, version_id


def _map_withdrawn(store: DatasetStore, mapping: PinnedMapping) -> None:
    """So v1 stops serving it. A map row naming another version keeps governing the pair."""
    with suppress(keeping.MappingConflict, keeping.VersionWithdrawn):
        map_pair(store, mapping)


def _missing(working: NamedReads, row: v2_versions.Version) -> list[str]:
    return missing_objects(row, working)


def _servable_frame(
    spec_id: str,
    old_id: str,
    servable: Sequence[StoredArtifactLocation],
    *,
    ai_frames: NamedReads,
    pinned: NamedReads,
    working: NamedReads,
    apis_only: bool = False,
) -> tuple[str, bytes]:
    """Raises:
    _Refused: `objects_missing` when neither copy is there.
    """
    source = f"{AI_FRAME_PREFIX}/{spec_id}/{old_id}.parquet"
    if not apis_only:
        try:
            return f"gs://{ai_frames.bucket}/{source}", ai_frames.read(source)
        except ObjectMissing:
            pass
    reads = {Tier.pinned.value: pinned, Tier.working.value: working}
    for location in servable:
        if not is_canonical_frame_rendering(location.rendering):
            continue
        tier = reads[location.tier]
        try:
            data = tier.read(location.object_name)
        except ObjectMissing:
            continue
        if "sha256:" + hashlib.sha256(data).hexdigest() == location.artifact_digest:
            return f"gs://{tier.bucket}/{location.object_name}", data
    raise _Refused(
        Action.OBJECTS_MISSING,
        f"gs://{ai_frames.bucket}/{source} does not exist and apis holds no servable copy",
    )


def _action(outcome: pin_migration.Outcome) -> Action:
    if outcome is pin_migration.Outcome.MIGRATED:
        return Action.BACKFILLED
    if outcome is pin_migration.Outcome.ALREADY_MIGRATED:
        return Action.NONE
    return Action(outcome.value)


def _backfill(
    store: DatasetStore,
    pin: Pin,
    basis: PinBasis,
    *,
    snapshots: SnapshotReader,
    pinned: NamedReads,
    working: NamedReads,
    working_writes: WorkingWrites,
    ai_frames: NamedReads,
    copies: NamedCopies,
    dry_run: bool,
    accepts: BlockAccepts,
    from_apis: bool = False,
) -> tuple[Action, int, str]:
    """A frame in apis' pinned bucket is left to `migrate-pins`, unless `from_apis`, for a pair that
    `migrate-pins` never keeps.

    Raises:
        PinSkipped: a check of the pin migration failed.
        _Refused: `pinned_in_apis` or `objects_missing`.
    """
    locations = snapshots.read_artifact_locations(pin.subject_id, pin.content_version)
    if from_apis:
        frame_of = partial(
            _servable_frame,
            pin.subject_id,
            pin.content_version,
            [location for location in locations if location.tier == Tier.pinned.value],
            ai_frames=ai_frames,
            pinned=pinned,
            working=pinned,
        )
        source, data = frame_of()
        try:
            proven_rows(data, stored=basis.stored, source=source)
        except PinSkipped as unproven:
            if not source.startswith(f"gs://{ai_frames.bucket}/"):
                raise
            try:
                source, data = frame_of(apis_only=True)
            except _Refused:
                raise unproven from None
    else:
        try:
            location, held = pinned_frame(locations, pinned)
            proven_rows(
                held,
                stored=basis.stored,
                source=f"gs://{pinned.bucket}/{location.object_name}",
            )
        except PinSkipped:
            # No frame in apis' pinned bucket proves the rows, so `ai`'s copy is the other source.
            pass
        else:
            raise _Refused(
                Action.PINNED_IN_APIS,
                f"gs://{pinned.bucket}/{location.object_name} has its canonical frame",
            )
        name = ai_frame_object_name(pin)
        source = f"gs://{ai_frames.bucket}/{name}"
        try:
            data = ai_frames.read(name)
        except ObjectMissing:
            raise _Refused(Action.OBJECTS_MISSING, f"{source} does not exist") from None
    frame, rows_sha256 = proven_rows(data, stored=basis.stored, source=source)
    version_id = base_version_id(dataset_id=basis.dataset_id, rows_sha256=rows_sha256)
    encoded = kept_files(frame)
    files = recorded_kept_files(version_id, encoded)
    planned = planned_keep(pin, basis, frame, rows_sha256=rows_sha256, files=files)
    outcome, placed = keep_planned(
        store,
        planned,
        copies=copies,
        dry_run=dry_run,
        working=working,
        working_writes=working_writes,
        accepts=accepts,
        stage_files=partial(place_kept_files, working, working_writes, files, encoded),
    )
    return _action(outcome), placed, source


def backfill_cited_frames_command(
    *,
    ai_bucket: str,
    conversation_export: str,
    sha256: str,
    dry_run: bool,
    inventory: Callable[[DatasetStore, DatasetStore], Iterable[CitingReference | FramePair]],
    accepts: Sequence[AcceptEntry] | None = None,
    accept_shortfalls: Sequence[str] | None = None,
    accept_blocked: Sequence[AcceptEntry] | None = None,
) -> int:
    """Exits 1 for unreadable inputs, a final class that fails the gate, a raised action, a stale
    accept entry or a refusal.
    """
    # Presentation is another surface's store, so its modules load for this task alone.
    from dfo_apis.presentation.reads.withdrawn import refusing_withdrawn
    from dfo_apis.presentation.shares.slot_pass import SlotDeps
    from dfo_apis.presentation.store import provider as presentation_provider
    from dfo_apis.presentation.store.revisions import LivePresentationStore
    from dfo_apis.presentation.store.shares import LiveShareStore

    try:
        accepted = accept_map(accepts or ())
        settings = MaintenanceSettings()
        tasks = TaskClientSettings.from_env()
        shortfalls = shortfall_codes(accept_shortfalls or ())
    except (ValidationError, ValueError, DatasetsConfigError) as exc:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="backfill-cited-frames",
            error=failure_text(exc),
        )
        return 1
    with ExitStack() as stores:
        if not bind_served_release(stores, task="backfill-cited-frames"):
            return 1
        try:
            ai_frames = stores.enter_context(bucket_reads(ai_bucket))
            export = read_conversation_export(
                ai_frames, conversation_export, sha256=sha256, now=datetime.now(UTC)
            )
        except ExportRefused as exc:
            emit(
                "datasets_maintenance_failed",
                severity="ERROR",
                task="backfill-cited-frames",
                reason=exc.reason.value,
                error=failure_text(exc),
            )
            return 1
        store = LiveDatasetStore(connections=shared_pool())
        stores.callback(close_shared_pool)
        task_client = build_live_task_client(
            queue=tasks.tasks_queue,
            background_queue=tasks.tasks_background_queue,
            worker_url=tasks.worker_url,
            worker_invoker_service_account=tasks.worker_invoker_service_account,
        )
        stores.callback(task_client.close)
        jobs = LiveJobStore(store=store)
        presentation_rows = LiveDatasetStore(connections=presentation_provider.shared_pool())
        presentation = LivePresentationStore(
            store=presentation_rows, check=refusing_withdrawn(store)
        )
        stores.callback(presentation_provider.close_shared_pool)
        artifacts = LiveArtifactStore(
            buckets={
                Tier.working: settings.artifact_bucket_working,
                Tier.pinned: settings.artifact_bucket_pinned,
            },
            inventory=LiveArtifactInventory(store=store),
        )
        pinned = artifacts.named_objects(Tier.pinned)
        working = artifacts.named_objects(Tier.working)
        copies = artifacts.named_copies(source=Tier.working, target=Tier.pinned)
        slots = SlotDeps.over(
            keeping.KeepingDeps(store=store, copies=copies, objects={}),
            LiveShareStore(store=presentation_rows),
        )
        settle = partial(settle_share_holder, slots=slots)
        pin_shown = stores.enter_context(shown_pins())
        try:
            backfill = backfill_cited_frames(
                store,
                snapshots=LiveSnapshotReader(store=store, facts_stamp=NO_FACTS),
                pinned=pinned,
                ai_frames=ai_frames,
                copies=copies,
                missing_components=lambda ids: presentation.list_orphaned_presentation_references(
                    referenced_component_ids=ids
                ),
                inventory=inventory(presentation_rows, store),
                working=working,
                working_writes=working,
                export=export,
                dry_run=dry_run,
                dispatch=lambda job: dispatch_job_if_due(
                    job, job_store=jobs, task_client=task_client
                ),
                settle=settle,
                pin_shown=pin_shown,
                accepts=accepted,
                accept_shortfalls=shortfalls,
                accept_blocked=blocked_accepts(accept_blocked),
            )
        except Exception as exc:
            logger.exception("reading the backfill's inventory failed")
            emit(
                "datasets_maintenance_failed",
                severity="ERROR",
                task="backfill-cited-frames",
                error=failure_text(exc),
            )
            return 1
    return report_backfill(
        backfill, dry_run=dry_run, ai_bucket=ai_bucket, conversation_export=conversation_export
    )


def report_backfill(
    backfill: CitedFrameBackfill, *, dry_run: bool, ai_bucket: str, conversation_export: str
) -> int:
    for done in backfill.pairs:
        if done.judged.gate_class not in FAILING and done.action not in REFUSALS:
            continue
        emit(
            "datasets_cited_frame_skipped",
            severity="WARNING",
            subject_id=done.judged.spec_id,
            content_version=done.judged.content_version,
            action=done.action.value,
            action_detail=done.action_detail,
            gate_class=done.judged.gate_class.value,
            detail=done.judged.detail,
            **({} if done.blocked is None else done.blocked),
        )
    emit_accepts(backfill.accepted, backfill.unmatched_accepts)
    outcome = backfill.outcome
    outcome.emit_shortfalls()
    classes = backfill.classes
    emit(
        "datasets_cited_frames_backfilled",
        severity=summary_severity(outcome),
        dry_run=dry_run,
        ai_bucket=ai_bucket,
        conversation_export=conversation_export,
        holds_placed=backfill.holds_placed,
        holders_gone=backfill.holders_gone,
        passed=sum(classes[gate_class] for gate_class in PASSING),
        excluded=sum(classes[gate_class] for gate_class in EXCLUDED),
        accepted=len(backfill.accepted),
        accepts_unmatched=len(backfill.unmatched_accepts),
        failed=backfill.failed,
        actions={action.value: count for action, count in backfill.actions.items()},
        **{gate_class.value: count for gate_class, count in classes.items()},
        **outcome.summary_fields(),
    )
    return outcome.exit_code


__all__ = [
    "AI_FRAME_PREFIX",
    "REFUSALS",
    "WRITES",
    "Action",
    "BackfilledPair",
    "CitedFrameBackfill",
    "ai_frame_object_name",
    "backfill_cited_frames",
    "backfill_cited_frames_command",
    "report_backfill",
    "settle_share_holder",
    "shown_pins",
]
