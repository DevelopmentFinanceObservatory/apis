"""`datasets-maintenance admin backfill-cited-frames`: every frame pair a pin, a live reference
or a conversation cites is brought to `kept`, the one class the cutover gate passes, where apis
can.

The run takes the gate's inventory (`cited_gate.cited_sources`): the live pins `admin
migrate-pins` reads (`pin_migration.live_pins`), the live references
(`references.reference_citers`: card heads and live share slots, with their own holders), and
`ai`'s conversation export (`conversation_export`). Each pair is classed by the gate's judgement (`cited_gate.classify`)
first. A pair whose class the backfill cannot change, or that needs nothing, is left alone. A
pair it can repair takes one action, and is classed again right after, so the class the run
reports for a pair is the class `admin cited-frames-gate` gives it. Each pair is reported with
its `Action` and its final `GateClass`, and the command exits 1 exactly when a final class
fails the gate or an action raised (`error`).

`ai`'s frame bucket keeps the canonical frame of each apis pair a `get_data` mint registered,
under `frames/v5/{spec_id}/{content_version}.parquet` (`AI_FRAME_PREFIX`), and registers it only
when its rows mint that `cv_`. Its object has `ai`'s Parquet layout and `ai`'s trace in its
key-value metadata. The bucket has no derived frame: apis' analysis runner computes and stores
those, with their recipes. Nothing is ever written to it.

Every pair a live citer names is kept for the holders its live citers need, the union
`cited_gate.Sources.required_holders` gives: each live-holder pin's holders, a live reference's
own holder (a `component` holder, a share slot's holder), and `CITED_FRAMES_HOLDER` only for a
conversation role other than `requested` or a reference that names no holder, as a slot the slot
pass does not keep does. So every `hold` row the run places on a reference's behalf is one its
owner ends: the component's release, the slot's next switch or the share's delete. The run
writes no slot's `hold` row itself: it settles the slot (`slot_pass.settle_slot`), which under
the slot's lock reads the slot again and keeps the version it serves then. A pair no live citer
names is excluded by the gate (`holder_gone`, `requested_only`) and is left untouched. A kept
version whose pinned bucket lost an object its `files` record, a prepared xlsx or bundle
included, stays unrestored: the pair ends `none` with the class `objects_missing`, and the gate
fails it naming each object. A pair whose class is one of `cited_gate.RECOVERABLE` has a
servable version already (an import, an unkept v2 version of its own dataset, or a kept version
a needed holder does not hold), and is kept from that version's stored objects through
`keeping.keep` for each needed holder, which copies a working object to the pinned bucket and
leaves `ai`'s bucket unread. The action is `kept`. A keep that finds an object gone ends its
`hold` rows (`objects_missing`), and a rerun takes the pair by the class it then has. A keep
that finds a prepared xlsx or bundle gone writes its file job again (`keeping.Kept.file_jobs`),
and the run dispatches it once the keep commits, so the worker prepares the file without waiting
for the `recover` task.

A pair a pin with a live holder cites and whose class is `unresolved`, `objects_missing` (of
an unkept version), `expired` or `kept_expired` is kept from `ai`'s copy, as `migrate-pins`
keeps it, for every holder its live citers need. One whose class is `pinned_in_apis` is left to
`migrate-pins`, which keeps it with no byte moved. A pin `migrate-pins` skips before it reads
bytes (an `ops_` subject, a rendering, no manifest facts, a revoked version, an unmapped
dataset, or holders all gone) is refused the same way (`pin_migration.pin_basis`). A pin whose canonical
frame is in apis' pinned bucket with the bytes of its digest is refused as `pinned_in_apis`.
Otherwise the frame is read from `ai`'s bucket through a read-only `NamedReads`. An absent
object is refused as `objects_missing`. Its rows must read as a canonical frame and mint the old
`cv_` (`pin_migration.proven_rows`), or the action is refused as `rows_unproven`.

The kept version is the one `migrate-pins` writes for the same rows
(`pin_migration.planned_keep`): the `cv_` a v2 build of those rows mints under the pin's dataset,
facts from the rows and the v1 record, a `hold` row for each holder, a `pinned_version_map` row
with support `rows_equal` from the v1 pair, and a file job for its xlsx and its bundle. Its files
are the ones `migrate-pins` writes for the same rows (`pin_migration.kept_files`): the canonical
Parquet and the CSV, by the writers a v2 build uses, under `{cv}/kept/`
(`pin_migration.recorded_kept_files`), written create-only to the pinned bucket after
`keeping.claim_in_place` commits the version's `hold` rows and before `keeping.keep_in_place`
sets `kept_at` (`pin_migration.place_kept_files`). An object an earlier run placed there with
the same bytes is kept, so a run that stopped between the claim and the keep is finished by the
next, and one with other bytes refuses the action as `keep_failed`. A v2
build of the same `cv_` is kept from its files through `keeping.keep`, and nothing is written
from `ai`'s copy, unless the build is past its expiry or its objects have gone: then `ai`'s
proven copy replaces its build (`pin_migration.keep_planned`). The action is `backfilled`.

Any other pair (one only the export, a live reference or a pin with no live holder cites) whose
class is `kept_expired` is kept the same way, for the holders its live citers need, from `ai`'s
copy, else from the canonical frame of its v1 record in apis' pinned bucket, since
`migrate-pins` keeps only pins with a live holder. One whose class is `unresolved`, `pinned_in_apis`, `expired` or `objects_missing` (of an
unkept version) is imported, then kept from the imported objects as a `RECOVERABLE` pair is; the action is the
import's, or the keep's refusal. A version of the pair's own dataset past its expiry with no v1
record fails as `v2_expired` and is left: no copy restores it, and only the gate's accept list
passes it. The export's exclusions reach every pair no live pin or live reference names,
so a pair a live reference names is imported whatever the export says of it, its rows from
`ai`'s copy alone when no v1 location is servable. A pair whose map row points to a kept version
is left alone: a kept version is never stored again unkept, so only a holder's keep restores
it. The record's checks are the pin migration's (`pin_migration.record_basis`), and a pair they
refuse, one with no v1 record among them, takes that refusal. The rows are `ai`'s copy, else
apis' servable canonical frame with the bytes of its digest (`objects_missing` when neither
is there), and must mint the old `cv_`. They are imported as an unkept v2 version
(`keeping.store_in_place`): the canonical Parquet and the CSV are written create-only to the
working bucket under `{cv}/kept/`, under a grant of those names in the working tier
(`write_grants.register`), then one transaction writes the version row with `expires_at`
`VERSION_LIFETIME` on, capped at `keeping.IMPORTED_OBJECT_LIFETIME` after the names' earliest
registration so the row expires before the bucket's lifecycle deletes an object, its file jobs
and the pinned map row from the v1 pair. A version of the same `cv_` already servable takes only
the map row. The action is `imported`. An imported version past its expiry is imported again:
the objects under names registered `keeping.IMPORTED_OBJECT_LIFETIME` or more ago are deleted
under the version's write lock and written afresh, and the row takes a fresh `expires_at`. A
version with a live `hold` row under that lock has a keep copying its objects, so nothing is
deleted or written, and the action is refused as `keep_in_flight` until a rerun finds the keep
finished or ended. An unexpired imported version missing an object, a tombstone reading as
missing, has its files placed again the same way and keeps its `expires_at`, which the names'
registrations already bound. The action is `placed_again`.

A pair the run cannot keep ends in a failing class, so the gate fails the cutover on it.

An action that raises anything else is logged with its traceback and reported as `error`, and
the run goes on to the next pair. A rerun takes it again.

`--dry-run` reads the same rows and objects, writes nothing, and names the action each pair
would take beside its current class, an import with the keep that follows it. A rerun writes nothing for a pair that passes.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import StrEnum
from functools import partial
from typing import Protocol

from google.cloud import storage
from pydantic import ValidationError

from dfo_apis.datasets.render.renditions import is_canonical_frame_rendering
from dfo_apis.datasets.runtime.config import DatasetsConfigError
from dfo_apis.datasets.serving.builds import keeping
from dfo_apis.datasets.serving.builds.keeping import Holder
from dfo_apis.datasets.serving.builds.publication import fenced_withdrawal
from dfo_apis.datasets.serving.builds.share_holds import holder_holds, holder_slot
from dfo_apis.datasets.serving.builds.version_id import base_version_id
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
    cited_sources,
    classify,
    emit_accepts,
    is_accepted,
    missing_objects,
    unmatched_among,
)
from dfo_apis.maintenance.cited_gate import ai_frame_object_name as _ai_frame_name
from dfo_apis.maintenance.conversation_export import (
    ConversationExport,
    ExportRefused,
    read_conversation_export,
)
from dfo_apis.maintenance.pin_migration import (
    KeptFileDiffers,
    Pin,
    PinBasis,
    PinSkipped,
    component_ids,
    keep_planned,
    kept_files,
    live_pins,
    pin_basis,
    pinned_frame,
    place_kept_files,
    planned_keep,
    proven_rows,
    record_basis,
    recorded_kept_files,
)
from dfo_apis.maintenance.upkeep import MaintenanceSettings
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.artifacts.named import (
    GcsNamedObjects,
    NamedCopies,
    NamedDeletes,
    NamedObjects,
    NamedReads,
    ObjectMissing,
)
from dfo_apis.stores.artifacts.store import LiveArtifactStore, Tier
from dfo_apis.stores.database import pinned_map, v2_versions, write_grants
from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore
from dfo_apis.stores.database.v2_versions import FileFormat, RecordedFile
from dfo_apis.stores.database.write_grants import WriteGrant
from dfo_apis.stores.dataset_records.snapshot import (
    NO_FACTS,
    LiveSnapshotReader,
    SnapshotReader,
    StoredArtifactLocation,
    working_tier_expired,
)
from dfo_apis.stores.specs.runtime import mint_version
from dfo_data_tools.platform.publication.jobs import emit

logger = logging.getLogger(__name__)


class Action(StrEnum):
    """What the backfill did, or would do, for one pair: nothing, a write, or the refusal that
    stopped the write."""

    NONE = "none"
    BACKFILLED = "backfilled"
    KEPT = "kept"
    IMPORTED = "imported"
    PLACED_AGAIN = "placed_again"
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
    MAPPING_CONFLICT = "mapping_conflict"
    KEPT_EXPIRED = "kept_expired"
    KEEP_FAILED = "keep_failed"
    KEEP_IN_FLIGHT = "keep_in_flight"
    ERROR = "error"


WRITES = frozenset({Action.BACKFILLED, Action.KEPT, Action.IMPORTED, Action.PLACED_AGAIN})
"""The actions that write: a keep from `ai`'s copy, a keep of a stored version, an import, and
a placement again."""

REFUSALS = frozenset(Action) - WRITES - {Action.NONE}
"""The actions that stopped before their write, with nothing or part of it written."""

_KEPT_FOR_PINS = frozenset(
    {
        GateClass.UNRESOLVED,
        GateClass.OBJECTS_MISSING,
        GateClass.KEPT_EXPIRED,
        GateClass.EXPIRED,
    }
)
"""The classes of a pair a live holder's pin cites that the backfill keeps from `ai`'s copy."""

_IMPORTED = frozenset(
    {
        GateClass.UNRESOLVED,
        GateClass.PINNED_IN_APIS,
        GateClass.EXPIRED,
        GateClass.OBJECTS_MISSING,
    }
)
"""The classes of any other pair that the backfill imports."""


@dataclass(frozen=True)
class BackfilledPair:
    """One pair: the action taken, or that would be taken, with its evidence, and the pair's
    class after it (`judged`)."""

    judged: Judged
    action: Action
    action_detail: str


@dataclass
class CitedFrameBackfill:
    """What one run did: each pair in inventory order, the `hold` rows it placed, the holders
    it found gone beside a live one, and the operator's accept entries, as the gate takes them
    (`cited_gate.accept_map`)."""

    pairs: list[BackfilledPair] = field(default_factory=list)
    holds_placed: int = 0
    holders_gone: int = 0
    accepts: Mapping[FramePair, str] = field(default_factory=dict)

    @property
    def classes(self) -> dict[GateClass, int]:
        """The pairs per final class, every class listed."""
        counts = dict.fromkeys(GateClass, 0)
        for pair in self.pairs:
            counts[pair.judged.gate_class] += 1
        return counts

    @property
    def actions(self) -> dict[Action, int]:
        """The pairs per action, every action listed."""
        counts = dict.fromkeys(Action, 0)
        for pair in self.pairs:
            counts[pair.action] += 1
        return counts

    @property
    def failed(self) -> int:
        """The pairs whose final class fails the gate, and no accept entry passes
        (`cited_gate.is_accepted`), or whose action raised."""
        return sum(
            1
            for pair in self.pairs
            if (pair.judged.gate_class in FAILING and not is_accepted(pair.judged, self.accepts))
            or pair.action is Action.ERROR
        )

    @property
    def accepted(self) -> list[Accepted]:
        """The pairs whose final class an accept entry passes, each with its reason."""
        return accepted_among((pair.judged for pair in self.pairs), self.accepts)

    @property
    def unmatched_accepts(self) -> list[tuple[FramePair, str]]:
        """The accept entries that pass no pair's final class: a stale list, which fails the
        run as it fails the gate."""
        return unmatched_among((pair.judged for pair in self.pairs), self.accepts)


class _Refused(Exception):
    def __init__(self, action: Action, detail: str) -> None:
        super().__init__(detail)
        self.action = action
        self.detail = detail


def ai_frame_object_name(pin: Pin) -> str:
    """The name under which `ai`'s frame bucket keeps the frame `pin` names."""
    return _ai_frame_name(pin.subject_id, pin.content_version)


def backfill_cited_frames(
    store: DatasetStore,
    *,
    snapshots: SnapshotReader,
    pinned: NamedReads,
    pinned_writes: NamedObjects,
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
    accepts: Mapping[FramePair, str] | None = None,
) -> CitedFrameBackfill:
    """Class each pair of the gate's inventory, act on it, and class it again, as the module
    docstring states. `snapshots` reads the v1 records, `pinned` and `pinned_writes` read and
    write the pinned bucket, `working` and `working_writes` the working bucket, `ai_frames`
    reads `ai`'s frame bucket, `copies` copies a built version's objects for `keep`,
    `missing_components` names the component ids Presentation has no row of, `inventory` lists
    the pairs live references name, and `export` is the verified conversation export.
    `dispatch` creates the task of each file job a keep wrote again for a prepared file whose
    object had gone (`keeping.Kept.file_jobs`), after the keep commits; with `None` the
    `recover` task dispatches them. `settle` settles the share slot a `share` holder names
    (`slot_pass.settle_slot`), so a slot's `hold` row is written only under the slot's lock, on
    the version the slot serves then; a pass job it inserts goes to `dispatch`. `accepts` maps
    each pair the operator accepts to its reason. With `dry_run` nothing is written, and each
    pair keeps the class it has."""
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
    backfill = CitedFrameBackfill(accepts=dict(accepts or {}))
    for pair, named in sources.items():
        judged = classify_pair(pair, named)
        action, detail = Action.NONE, ""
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
                    pinned_writes=pinned_writes,
                    ai_frames=ai_frames,
                    copies=copies,
                    dry_run=dry_run,
                )
                backfill.holds_placed += placed
                if action is Action.BACKFILLED:
                    backfill.holders_gone += basis.holders_gone
                    backfill.holds_placed += settle_slots(named)
                    detail = f"kept from {source}"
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
                    pinned_writes=pinned_writes,
                    ai_frames=ai_frames,
                    copies=copies,
                    dry_run=dry_run,
                    from_apis=True,
                )
                backfill.holds_placed += placed
                if action is Action.BACKFILLED:
                    backfill.holds_placed += settle_slots(named)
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
                )
                if action in WRITES:
                    _, kept, placed = keep_stored(pair, named, version_id=version_id)
                    backfill.holds_placed += placed
                    detail = f"{detail}; then {kept}"
        except PinSkipped as skip:
            action, detail = _action(skip.outcome), skip.detail
        except _Refused as refused:
            action, detail = refused.action, refused.detail
        except Exception as exc:
            logger.exception("backfilling the cited frame %s@%s raised", *pair)
            action, detail = Action.ERROR, f"{type(exc).__name__}: {exc}"
        if action is not Action.NONE and not dry_run:
            judged = classify_pair(pair, named)
        backfill.pairs.append(BackfilledPair(judged, action, detail))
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
    """Keep the version that serves `pair` (`version_id`, else its pinned map row's target,
    else the pair's own version) from its stored objects for each holder its live citers need
    (`Sources.required_holders`): a `share` holder by settling its slot (`_settle_slots`),
    every other holder through `keeping.keep`. With `dry_run` it only names them. Each file
    job a keep wrote again goes to `dispatch` after that keep commits. Return the action, its
    evidence and how many `hold` rows it placed.

    Raises:
        _Refused: `withdrawn`, `objects_missing` when the keep found an object gone or the
            version past its expiry (its `hold` rows end, and a rerun takes the pair by its
            class then), and `keep_failed` for any other unfinished keep.
    """
    spec_id, old_id = pair
    if version_id is None:
        with store.transaction() as tx:
            mapped = pinned_map.get_pinned_mapping(tx, spec_id, old_id)
        version_id = old_id if mapped is None else mapped.new_version
    holders = sorted(named.required_holders())
    listed = ", ".join(f"{holder.kind}:{holder.id}" for holder in holders)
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
        raise _Refused(Action.OBJECTS_MISSING, str(exc)) from None
    except (keeping.KeepUnfinished, keeping.VersionUnknown) as exc:
        logger.warning("keeping %s failed", version_id, exc_info=True)
        raise _Refused(Action.KEEP_FAILED, f"{type(exc).__name__}: {exc}") from None
    placed += _settle_slots(store, named, settle=settle, dispatch=dispatch)
    return Action.KEPT, f"{version_id} is kept for {listed}", placed


def _kept_holders(named: Sources) -> tuple[Holder, ...]:
    """The holders `named`'s live citers need that a keep places directly: every one but a
    share slot's, whose `hold` row only its settle writes (`_settle_slots`)."""
    return tuple(holder for holder in sorted(named.required_holders()) if holder.kind != "share")


def _settle_slots(
    store: DatasetStore,
    named: Sources,
    *,
    settle: Callable[[Holder], Job | None] | None,
    dispatch: Callable[[Job], object] | None,
) -> int:
    """Settle each share slot whose holder `named`'s live citers need, through `settle`
    (`slot_pass.settle_slot`): under the slot's lock it reads the slot again and keeps the
    version the slot serves then, ending the holder's others, so the backfill writes no `hold`
    row of a slot itself. A pass job a settle inserts goes to `dispatch`. Return how many
    versions the holders hold now that they did not before.

    Raises:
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
) -> tuple[Action, str, str | None]:
    """Import `pair` as an unkept version, or place again the objects its unexpired import
    lost, or with `dry_run` only judge which, as the module docstring states. Return the action,
    its evidence and the imported `cv_` (`None` when nothing is imported).

    Raises:
        PinSkipped: An outcome the pin migration's checks give for the v1 record or the rows.
        _Refused: `objects_missing`, `withdrawn`, `mapping_conflict`, `kept_expired`,
            `keep_in_flight` or `keep_failed`.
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
    frame, rows_sha256 = proven_rows(data, old_id=old_id, source=source)
    pin = Pin(subject_id=spec_id, content_version=old_id, references=())
    version_id = base_version_id(dataset_id=basis.dataset_id, rows_sha256=rows_sha256)
    encoded = kept_files(frame)
    files = recorded_kept_files(version_id, encoded)
    planned = planned_keep(pin, basis, frame, rows_sha256=rows_sha256, files=files)
    version, mapping = planned.version, planned.mapping
    with store.transaction() as tx:
        row = v2_versions.get_version(tx, version_id)
        withdrawal = v2_versions.get_withdrawal(tx, version_id)
        held = row is not None and bool(v2_versions.live_holds(tx, version_id))
        mapped = pinned_map.get_pinned_mapping(tx, spec_id, old_id)
        now = v2_versions.database_now(tx)
    if withdrawal is not None:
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
    if row is not None and serves and not complete:
        action, detail = Action.PLACED_AGAIN, f"{version_id} lost a working object"
    else:
        action, detail = Action.IMPORTED, f"{source} is stored as {version_id}"
    if dry_run:
        return action, detail, version_id
    try:
        if not complete:
            grant = _register_fresh(store, working_writes, version_id, files)
            place_kept_files(working, working_writes, files, encoded, grant)
        keeping.store_in_place(store, version=version, mapping=mapping)
        with store.transaction() as tx:
            stored = v2_versions.get_version(tx, version_id)
        if stored is not None and stored.kept_at is None and (missing := _missing(working, stored)):
            raise _Refused(
                Action.OBJECTS_MISSING,
                f"gs://{working.bucket} has no object {', '.join(missing)}",
            )
    except keeping.VersionWithdrawn:
        raise _Refused(Action.WITHDRAWN, f"{version_id} is withdrawn") from None
    except keeping.MappingConflict:
        raise _Refused(
            Action.MAPPING_CONFLICT, f"the pinned map has {spec_id}@{old_id} elsewhere"
        ) from None
    except (keeping.VersionExpired, keeping.DatasetUnregistered, KeptFileDiffers) as exc:
        if isinstance(exc, KeptFileDiffers) and fenced_withdrawal(store, version_id) is not None:
            raise _Refused(Action.WITHDRAWN, f"{version_id} is withdrawn") from None
        logger.warning("importing %s failed", version_id, exc_info=True)
        raise _Refused(Action.KEEP_FAILED, f"{type(exc).__name__}: {exc}") from None
    return action, detail, version_id


class WorkingWrites(NamedObjects, NamedDeletes, Protocol):
    """The working bucket's creates and deletes."""


def _register_fresh(
    store: DatasetStore,
    working_writes: WorkingWrites,
    version_id: str,
    files: Mapping[FileFormat, RecordedFile],
) -> WriteGrant:
    """Register the working-tier names of `files` and return the grant. The registration
    commits in a transaction of its own, which takes the retention lock shared. A second
    transaction takes only the version's write lock (`write_grants.lock_version_writes`),
    which a takedown takes before it writes a withdrawal, reads the withdrawal again, and
    deletes the objects under each name registered `keeping.IMPORTED_OBJECT_LIFETIME` or more
    ago and renews its registration (`write_grants.renew_stale`), so the next placement creates
    them afresh and `keeping.store_in_place` gives them a full `expires_at`. No object call runs
    under the retention lock. No tombstone is under such a name, since the version has no
    withdrawal. A version with a live `hold` row has a keep copying its working objects, so
    nothing is renewed or deleted under it.

    Raises:
        _Refused: `withdrawn`, when the registration meets the version's withdrawal, and
            `keep_in_flight`, when the version has a live `hold` row.
    """
    names = [recorded.object_name for recorded in files.values()]
    with store.transaction() as tx:
        grant = write_grants.register(tx, version_id, "working", names)
    if isinstance(grant, v2_versions.Withdrawal):
        raise _Refused(Action.WITHDRAWN, f"{version_id} is withdrawn")
    with store.transaction() as tx:
        write_grants.lock_version_writes(tx, [version_id])
        if v2_versions.get_withdrawal(tx, version_id) is not None:
            raise _Refused(Action.WITHDRAWN, f"{version_id} is withdrawn")
        if v2_versions.live_holds(tx, version_id):
            raise _Refused(
                Action.KEEP_IN_FLIGHT,
                f"a keep of {version_id} is copying its working objects; a rerun takes it",
            )
        for name in write_grants.renew_stale(
            tx, version_id, "working", names, older_than=keeping.IMPORTED_OBJECT_LIFETIME
        ):
            working_writes.delete(name)
    return grant


def _missing(working: NamedReads, row: v2_versions.Version) -> list[str]:
    """The names of the files a read of `row` needs that the working bucket has no object
    under, as the gate reads them (`cited_gate.missing_objects`)."""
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
    """The source and bytes of the pair's frame: `ai`'s copy, unless `apis_only`, else the
    servable canonical frame apis stores, checked against its digest.

    Raises:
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
    """The backfill's action for the pin migration's `outcome`."""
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
    pinned_writes: NamedObjects,
    ai_frames: NamedReads,
    copies: NamedCopies,
    dry_run: bool,
    from_apis: bool = False,
) -> tuple[Action, int, str]:
    """Keep `pin`'s frame from `ai`'s copy, or with `dry_run` only judge it, and return the
    action, how many `hold` rows the keep placed, and the frame's source. A frame apis' pinned
    bucket holds is left to `migrate-pins` (`pinned_in_apis`), unless `from_apis`: then it is
    read when `ai`'s bucket has no copy or its copy's rows do not mint the old `cv_`, so a pair
    no live-holder pin cites, which `migrate-pins` never keeps, is kept from it.

    Raises:
        PinSkipped: an outcome the pin migration's checks give, `keep_failed` for a placed
            object with other bytes among them.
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
            proven_rows(data, old_id=pin.content_version, source=source)
        except PinSkipped as unproven:
            # `ai`'s copy does not prove the rows: apis' own frame is the other source.
            if not source.startswith(f"gs://{ai_frames.bucket}/"):
                raise
            try:
                source, data = frame_of(apis_only=True)
            except _Refused:
                raise unproven from None
    else:
        try:
            location, _ = pinned_frame(locations, pinned)
        except PinSkipped:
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
    frame, rows_sha256 = proven_rows(data, old_id=pin.content_version, source=source)
    version_id = base_version_id(dataset_id=basis.dataset_id, rows_sha256=rows_sha256)
    encoded = kept_files(frame)
    files = recorded_kept_files(version_id, encoded)
    planned = planned_keep(pin, basis, frame, rows_sha256=rows_sha256, files=files)
    place = partial(place_kept_files, pinned, pinned_writes, files, encoded)
    outcome, placed = keep_planned(
        store,
        planned,
        copies=copies,
        dry_run=dry_run,
        place_files=place,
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
) -> int:
    """Run `backfill_cited_frames` over the runtime store, the two artefact buckets, `ai`'s
    frame bucket `ai_bucket`, the conversation export `conversation_export` in that bucket,
    verified against `sha256` (`conversation_export.read_conversation_export`), and
    Presentation's components. `inventory` reads the pairs live references name from
    Presentation's store and the runtime store (`references.reference_citers`, which the CLI
    passes). A share slot's holder is settled through `slot_pass.settle_slot`. `accepts` are the
    operator's accept entries, as the gate takes them. Writes one `datasets_cited_frame_skipped`
    `WARNING` line per pair whose final class fails the gate or whose action was refused, with
    the action, the final class and the evidence for each, the accepted and unmatched accept
    lines the gate writes (`cited_gate.emit_accepts`), then one
    `datasets_cited_frames_backfilled` line with the count of each final class, the count of
    each action under `actions`, the `passed`, `excluded`, `accepted`, `accepts_unmatched` and
    `failed` totals and `dry_run`. Exits 1 for unreadable settings, identity version 2 off, a
    pair accepted twice, a refused export, or a failed read of pins or references, with one
    `datasets_maintenance_failed` line, and, after the summary line, when any final class fails
    the gate and no accept entry passes it, any action raised, or an accept entry passed no
    pair."""
    # Presentation is another surface's store, so its modules load for this task alone.
    from dfo_apis.presentation.shares.slot_pass import SlotDeps, settle_slot
    from dfo_apis.presentation.store import provider as presentation_provider
    from dfo_apis.presentation.store.revisions import LivePresentationStore
    from dfo_apis.presentation.store.shares import LiveShareStore

    try:
        accepted = accept_map(accepts or ())
        settings = MaintenanceSettings()
        tasks = TaskClientSettings.from_env()
        if mint_version() != 2:
            raise ValueError("identity version 2 is off, so no cited frame has a v2 dataset")
    except (ValidationError, ValueError, DatasetsConfigError) as exc:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="backfill-cited-frames",
            error=str(exc),
        )
        return 1
    with ExitStack() as stores:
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
        presentation = LivePresentationStore(store=presentation_rows)
        stores.callback(presentation_provider.close_shared_pool)
        artifacts = LiveArtifactStore(
            buckets={
                Tier.working: settings.artifact_bucket_working,
                Tier.pinned: settings.artifact_bucket_pinned,
            },
            inventory=LiveArtifactInventory(store=store),
        )
        client = storage.Client()
        stores.callback(client.close)
        pinned = artifacts.named_objects(Tier.pinned)
        working = artifacts.named_objects(Tier.working)
        ai_frames = GcsNamedObjects(client=client, bucket=ai_bucket)
        copies = artifacts.named_copies(source=Tier.working, target=Tier.pinned)
        slots = SlotDeps.over(
            keeping.KeepingDeps(store=store, copies=copies, objects={}),
            LiveShareStore(store=presentation_rows),
        )

        def settle(holder: Holder) -> Job | None:
            named = holder_slot(holder.id)
            if named is None:
                raise ValueError(f"{holder.id} names no share slot")
            return settle_slot(*named, slots)

        try:
            export = read_conversation_export(
                ai_frames, conversation_export, sha256=sha256, now=datetime.now(UTC)
            )
        except ExportRefused as exc:
            emit(
                "datasets_maintenance_failed",
                severity="ERROR",
                task="backfill-cited-frames",
                reason=exc.reason.value,
                error=str(exc),
            )
            return 1
        try:
            backfill = backfill_cited_frames(
                store,
                snapshots=LiveSnapshotReader(store=store, facts_stamp=NO_FACTS),
                pinned=pinned,
                pinned_writes=pinned,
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
                accepts=accepted,
            )
        except Exception as exc:
            logger.exception("reading the backfill's inventory failed")
            emit(
                "datasets_maintenance_failed",
                severity="ERROR",
                task="backfill-cited-frames",
                error=f"{type(exc).__name__}: {exc}",
            )
            return 1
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
        )
    emit_accepts(backfill.accepted, backfill.unmatched_accepts)
    classes = backfill.classes
    failed = bool(backfill.failed or backfill.unmatched_accepts)
    emit(
        "datasets_cited_frames_backfilled",
        severity="ERROR" if failed else "INFO",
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
    )
    return 1 if failed else 0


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
]
