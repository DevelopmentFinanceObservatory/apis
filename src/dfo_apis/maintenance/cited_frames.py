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
its `Action` and its final `GateClass`. The run ends with the gate's `RunOutcome` over the
final classes (`CitedFrameBackfill.outcome`), and the command exits 1 when a final class
fails the gate and `--accept-shortfall` does not name it, an action raised (`error`), or a
refusal the gate makes stands (`inventory_empty`, `id_map_empty`, `nothing_proven`). The flag
takes the list the gate takes (`run_outcome.ACCEPTABLE_SHORTFALLS`), and no flag accepts a
refusal.

`ai`'s frame bucket keeps the canonical frame of each apis pair a `get_data` mint registered,
under `frames/v5/{spec_id}/{content_version}.parquet` (`AI_FRAME_PREFIX`), and registers it only
when its rows mint that `cv_`. Its object has `ai`'s Parquet layout and `ai`'s trace in its
key-value metadata. The bucket has no derived frame: apis' analysis runner computes and stores
those, with their recipes. Nothing is ever written to it.

Every pair a live citer names is kept for the holders its live citers need, the union
`cited_gate.Sources.required_holders` gives: each live-holder pin's holders, a live reference's
own holder (a `component` holder, a share slot's holder), and `CITED_FRAMES_HOLDER` only for a
conversation role other than `requested` or a reference that names no holder, as a slot the slot
pass does not keep does. So every `hold` row the run places on a reference's behalf has an end:
a component's ends through `pins.release_pin`, a slot's at the slot's next switch or the share's
delete. The run writes no slot's `hold` row itself: it settles the slot
(`slot_pass.settle_slot`), which under the slot's lock reads the slot again and keeps the
version it serves then. A pair no live citer names is excluded by the gate (`holder_gone`,
`requested_only`) and is left untouched. A kept version whose pinned bucket lost an object its
`files` record, a prepared xlsx or bundle included, stays unrestored: the pair ends `none` with
the class `objects_missing`, and the gate fails it naming each object. A pair whose class is one
of `cited_gate.RECOVERABLE` has a servable version already (an import, an unkept v2 version of
its own dataset, or a kept version a needed holder does not hold), and is kept from that
version's stored objects through `keeping.keep` for each needed holder, which copies a working
object to the pinned bucket and leaves `ai`'s bucket unread. The action is `kept`. A keep that
finds an object gone ends its `hold` rows (`objects_missing`), and a rerun takes the pair by the
class it then has. A keep that finds a prepared xlsx or bundle gone writes its file job again
(`keeping.Kept.file_jobs`), and the run dispatches it once the keep commits, so the worker
prepares the file without waiting for the `recover` task.

A pair a pin with a live holder cites and whose class is `unresolved`, `objects_missing` (of
an unkept version), `expired`, `kept_expired` or `rows_unproven` is kept from `ai`'s copy, as
`migrate-pins` keeps it, for every holder its live citers need. One whose class is
`pinned_in_apis` is left to `migrate-pins`, which keeps it with no byte moved. A pin
`migrate-pins` skips before it reads bytes (an `ops_` subject, a rendering, no manifest facts,
a revoked version, an unmapped dataset, or holders all gone) is refused the same way
(`pin_migration.pin_basis`). A pin whose canonical frame is in apis' pinned bucket with the
bytes of its digest and rows that mint the old `cv_` is refused as `pinned_in_apis`.
Otherwise the frame is read from `ai`'s bucket through a read-only `NamedReads`. An absent
object is refused as `objects_missing`. Its rows must read as a canonical frame and mint the old
`cv_` under one of the two rules v1 has named versions by (`pin_migration.proven_rows`), or the
action is refused as `rows_unproven`.

The kept version is the one `migrate-pins` writes for the same rows
(`pin_migration.planned_keep`): the `cv_` a v2 build of those rows mints under the pin's dataset,
facts from the rows and the v1 record, a `hold` row for each holder, a `pinned_version_map` row
with support `rows_equal` from the v1 pair, and a file job for its xlsx and its bundle. Its files
are the ones `migrate-pins` writes for the same rows (`pin_migration.kept_files`): the canonical
Parquet and the CSV, by the writers a v2 build uses, under `{cv}/kept/{sha}/`
(`pin_migration.recorded_kept_files`), staged create-only in the working bucket
(`pin_migration.place_kept_files`), stored unkept with the map row (`keeping.store_in_place`),
then copied to the pinned bucket by `keeping.keep` for each holder. An object an earlier run
staged with the same bytes is kept, and one with other bytes refuses the action as
`keep_failed`. A run that stopped between the steps leaves a stored row that expires, or a
pending keep the `recover` task finishes. A v2 build of the same `cv_` is kept from its files
through `keeping.keep`, and nothing is written from `ai`'s copy, unless the build is past its
expiry or its working objects have gone: then `ai`'s proven copy replaces its build
(`pin_migration.keep_planned`). The action is `backfilled`.

Any other pair (one only the export, a live reference or a pin with no live holder cites) whose
class is `kept_expired` is kept the same way, for the holders its live citers need, from `ai`'s
copy, else from the canonical frame of its v1 record in apis' pinned bucket, since
`migrate-pins` keeps only pins with a live holder. One whose class is `unresolved`,
`pinned_in_apis`, `rows_unproven`, `expired` or `objects_missing` (of an
unkept version) is imported, then kept from the imported objects as a `RECOVERABLE` pair is; the action is the
import's, or the keep's refusal. A version of the pair's own dataset past its expiry with no v1
record fails as `v2_expired` and is left: no copy restores it, and only the gate's accept list
passes it. The export's exclusions `requested_only` and `never_served` reach only a pair no live
pin or live reference names, so a pair a live reference names is imported whatever the export
says of it, its rows from `ai`'s copy alone when no v1 location is servable. A pair only card
heads and conversations name, with no servable frame in either place, is `aged_out` and is left
alone: there is nothing to import. A pair whose map row points to a kept version
is left alone: a kept version is never stored again unkept, so only a holder's keep restores
it. The record's checks are the pin migration's (`pin_migration.record_basis`), and a pair they
refuse, one with no v1 record among them, takes that refusal. The rows are `ai`'s copy, else
apis' servable canonical frame with the bytes of its digest (`objects_missing` when neither
is there), and must mint the old `cv_`. They are imported as an unkept v2 version
(`keeping.store_in_place`): the canonical Parquet and the CSV are written create-only to the
working bucket under `{cv}/kept/{sha}/`, under a grant of those names in the working tier
(`write_grants.register`), then one transaction writes the version row with `expires_at`
`VERSION_LIFETIME` on, capped at `keeping.IMPORTED_OBJECT_LIFETIME` after the names' earliest
registration so the row expires before the bucket's lifecycle deletes an object, its file jobs
and the pinned map row from the v1 pair. A version of the same `cv_` already servable takes only
the map row. The action is `imported`. Rows that mint a withdrawn `cv_` are refused as
`withdrawn`, and outside a dry run the pair first gets its map row and v1 revocation
(`pin_migration.map_pair`), so v1 stops serving it. An imported version past its expiry is
imported again:
the objects under names registered `keeping.IMPORTED_OBJECT_LIFETIME` or more ago are deleted
under the version's write lock and written afresh, and the row takes a fresh `expires_at`. A
version with a live `hold` row under that lock has a keep copying its objects, so nothing is
deleted or written, and the action is refused as `keep_in_flight` until a rerun finds the keep
finished or ended. An unexpired imported version missing an object, a tombstone reading as
missing, has its files placed again the same way and keeps its `expires_at`, which the names'
registrations already bound. The action is `placed_again`. Where the dataset has
a block, one that stands or a lifted one (`dataset_ids.import_blocks`), nothing is imported,
placed again or kept from `ai`'s copy, and the action is refused as `dataset_blocked`: a corrected
source does not correct the frame. `--accept-blocked` takes one such pair by name, once its values
are compared with the withdrawn ones.

A pair a live share slot serves that no v2 version can stand for (`live_unpinned`) is pinned on
`/api` for the component of the slot's card, without the versions it was computed from: the slot
draws the frame alone. The action is `pinned`.

A pair the run cannot keep ends in a failing class, so the gate fails the cutover on it.

An action that raises anything else is logged with its traceback and reported as `error`, and
the run goes on to the next pair. A rerun takes it again.

`--dry-run` reads the same rows and objects, writes nothing, and names the action each pair
would take beside its current class, an import with the keep that follows it. A rerun writes nothing for a pair that passes.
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
from dfo_data_tools.platform.telemetry.job_output import failure_text, key_digest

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
"""The actions that write: a keep from `ai`'s copy, a keep of a stored version, an import, a
placement again, and a pin on `/api`."""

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
"""The classes of a pair a live holder's pin cites that the backfill keeps from `ai`'s copy."""

_IMPORTED = frozenset(
    {
        GateClass.UNRESOLVED,
        GateClass.PINNED_IN_APIS,
        GateClass.EXPIRED,
        GateClass.OBJECTS_MISSING,
        GateClass.ROWS_UNPROVEN,
    }
)
"""The classes of any other pair that the backfill imports."""


@dataclass(frozen=True)
class BackfilledPair:
    """One pair: the action taken, or that would be taken, with its evidence, the pair's class
    after it (`judged`), and what refused the action when that was a block of the dataset."""

    judged: Judged
    action: Action
    action_detail: str
    blocked: Mapping[str, object] | None = None


@dataclass
class CitedFrameBackfill:
    """What one run did: each pair in inventory order, the `hold` rows it placed, the holders
    it found gone beside a live one, the operator's accept entries, as the gate takes them
    (`cited_gate.accept_map`), the baselines the run could not establish
    (`cited_gate.baseline_refusals`), and the shortfall codes the operator accepted."""

    pairs: list[BackfilledPair] = field(default_factory=list)
    holds_placed: int = 0
    holders_gone: int = 0
    accepts: Mapping[FramePair, str] = field(default_factory=dict)
    refusals: tuple[str, ...] = ()
    accepted_shortfalls: frozenset[str] = frozenset()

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
        """The pairs whose final class fails the gate, and no accept entry or accepted
        shortfall passes (`cited_gate.blocks`), or whose action raised."""
        return sum(
            1
            for pair in self.pairs
            if blocks(pair.judged, self.accepts, self.accepted_shortfalls)
            or pair.action is Action.ERROR
        )

    @property
    def outcome(self) -> RunOutcome:
        """The run's `RunOutcome` over each pair's final class (`cited_gate.pairs_outcome`),
        with a pair whose action raised left as `error`."""
        return pairs_outcome(
            "backfill-cited-frames",
            ((pair.judged, pair.action is Action.ERROR) for pair in self.pairs),
            accepts=self.accepts,
            refusals=self.refusals,
            accepted_shortfalls=self.accepted_shortfalls,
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
    def __init__(
        self, action: Action, detail: str, *, blocked: Mapping[str, object] | None = None
    ) -> None:
        super().__init__(detail)
        self.blocked = blocked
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
    pin_shown: Callable[[FramePair, str], object] | None = None,
    accepts: Mapping[FramePair, str] | None = None,
    accept_shortfalls: Collection[str] = (),
    accept_blocked: Mapping[FramePair, str] | None = None,
) -> CitedFrameBackfill:
    """Class each pair of the gate's inventory, act on it, and class it again, as the module
    docstring states. `snapshots` reads the v1 records, `pinned` reads the pinned bucket,
    `working` and `working_writes` the working bucket, `ai_frames`
    reads `ai`'s frame bucket, `copies` copies a built version's objects for `keep`,
    `missing_components` names the component ids Presentation has no row of, `inventory` lists
    the pairs live references name, and `export` is the verified conversation export.
    `dispatch` creates the task of each file job a keep wrote again for a prepared file whose
    object had gone (`keeping.Kept.file_jobs`), after the keep commits; with `None` the
    `recover` task dispatches them. `settle` settles the share slot a `share` holder names
    (`slot_pass.settle_slot`), so a slot's `hold` row is written only under the slot's lock, on
    the version the slot serves then; a pass job it inserts goes to `dispatch`. `pin_shown` pins a
    `live_unpinned` pair for a component, and `None` leaves it failing. `accepts` maps
    each pair the operator accepts to its reason, and `accept_shortfalls` names the classes
    the operator accepts (`run_outcome.shortfall_codes`). The run records the baselines it
    could not establish over the final classes (`cited_gate.baseline_refusals`). `accept_blocked`
    maps each pair an operator takes in spite of a block of its dataset to the reason. With
    `dry_run` nothing is written, and each pair keeps the class it has.

    Raises:
        ValueError: `accept_shortfalls` names a code outside `run_outcome.ACCEPTABLE_SHORTFALLS`.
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
            elif judged.gate_class is GateClass.LIVE_UNPINNED:
                if pin_shown is not None:
                    components = sorted(named.shown_by)
                    if not dry_run:
                        for component_id in components:
                            pin_shown(pair, component_id)
                            named.pin_holders |= {Holder(kind="component", id=component_id)}
                    listed = ", ".join(key_digest("component", each) for each in components)
                    action, detail = Action.PINNED, f"pinned for component digest {listed}"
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


def settle_share_holder(holder: Holder, *, slots: SlotDeps) -> Job | None:
    """Settle the share slot `holder` names (`slot_pass.settle_slot` over `slots`): the
    backfill's `settle`, which the command passes. Return the pass job the settle inserts.

    Raises:
        ValueError: `holder` names no share slot.
    """
    # Presentation is another surface's package, so its modules load for this call alone.
    from dfo_apis.presentation.shares.slot_pass import settle_slot

    named = holder_slot(holder.id)
    if named is None:
        raise ValueError(f"{holder_label(holder)} names no share slot")
    return settle_slot(*named, slots)


@contextmanager
def shown_pins() -> Generator[Callable[[FramePair, str], object]]:
    """The backfill's `pin_shown`, over a frame store that is built at the first pin and spends no
    limit, since an operator runs it."""
    from dfo_apis.presentation.config import PresentationSettings
    from dfo_apis.presentation.reads.live import build_live_frame_store

    live: LiveFrames | None = None

    def pin(pair: FramePair, component_id: str) -> object:
        nonlocal live
        if live is None:
            live = build_live_frame_store(settings=PresentationSettings.from_env(), allowances=None)
        return live.unmetered_frame_store.pin(
            frame_ref=FrameRef(spec_id=pair[0], content_version=pair[1]),
            component_id=component_id,
            with_roots=False,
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
    """Import `pair` as an unkept version, or place again the objects its unexpired import
    lost, or with `dry_run` only judge which, as the module docstring states. Return the action,
    its evidence and the imported `cv_` (`None` when nothing is imported).

    Raises:
        PinSkipped: An outcome the pin migration's checks give for the v1 record or the rows.
        _Refused: `objects_missing`, `withdrawn`, `dataset_blocked`, `mapping_conflict`,
            `kept_expired`, `keep_in_flight` or `keep_failed`.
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
        # A row that lost an object takes the files placed again in place of the ones it
        # names, which differ when the encoder writes other bytes.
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
        # `store_in_place` writes the map row and the revocation itself; the registration and
        # a staging tombstone come before it.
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
    """Write the map row of a pair whose version is withdrawn, with the pair's v1 revocation
    (`pin_migration.map_pair`), so v1 stops serving it. A map row naming another version
    leaves that version's mapping to govern the pair."""
    with suppress(keeping.MappingConflict, keeping.VersionWithdrawn):
        map_pair(store, mapping)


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
    working: NamedReads,
    working_writes: WorkingWrites,
    ai_frames: NamedReads,
    copies: NamedCopies,
    dry_run: bool,
    accepts: BlockAccepts,
    from_apis: bool = False,
) -> tuple[Action, int, str]:
    """Keep `pin`'s frame from `ai`'s copy, staged in the working bucket through `working` and
    `working_writes`, or with `dry_run` only judge it, and return the action, how many `hold`
    rows the keep placed, and the frame's source. A frame apis' pinned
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
            proven_rows(data, stored=basis.stored, source=source)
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
            location, held = pinned_frame(locations, pinned)
            proven_rows(
                held,
                stored=basis.stored,
                source=f"gs://{pinned.bucket}/{location.object_name}",
            )
        except PinSkipped:
            # No frame in apis' pinned bucket proves the rows, so `migrate-pins` cannot keep
            # the pin. `ai`'s copy is the other source.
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
    """Run `backfill_cited_frames` over the runtime store, the two artefact buckets, `ai`'s
    frame bucket `ai_bucket`, the conversation export `conversation_export` in that bucket,
    verified against `sha256` (`conversation_export.read_conversation_export`), and
    Presentation's components. `inventory` reads the pairs live references name from
    Presentation's store and the runtime store (`references.reference_citers`, which the CLI
    passes). A share slot's holder is settled through `slot_pass.settle_slot`. The whole run
    reads the one graph release the process serves when it starts
    (`served_release.bind_served_release`). `accepts` are the operator's accept entries, and
    `accept_shortfalls` the classes the operator accepts, as the gate takes them. `accept_blocked`
    names the pairs taken in spite of a block of their dataset, each with the operator's reason, and
    gets the lines of `pin_migration.BlockAccepts`. Writes one
    `datasets_cited_frame_skipped` `WARNING` line per pair whose final class fails the gate or
    whose action was refused, with the action, the final class and the evidence for each, the accepted and unmatched accept
    lines the gate writes (`cited_gate.emit_accepts`), the accepted and refused lines of its
    `RunOutcome` (`RunOutcome.emit_shortfalls`), then one `datasets_cited_frames_backfilled`
    line with the count of each final class, the count of each action under `actions`, the
    `passed`, `excluded`, `accepted`, `accepts_unmatched` and `failed` totals, `dry_run` and
    the outcome's fields. Exits 1 for unreadable settings, a
    pair accepted twice, an `accept_shortfalls` code outside
    `run_outcome.ACCEPTABLE_SHORTFALLS`, no graph release to open
    (`served_release.RELEASE_UNAVAILABLE`), a refused export, or a failed read of pins or
    references, with one `datasets_maintenance_failed` line, and, after the summary line, when
    any final class fails the gate and no accept entry or accepted class passes it, any action
    raised, an accept entry passed no pair, or a refusal stands (`inventory_empty`,
    `id_map_empty`, `nothing_proven`)."""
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
    """Write the lines `backfill_cited_frames_command` writes after a run, and return its exit
    code (`RunOutcome.exit_code`). The summary line is `ERROR` when the run exits 1, `WARNING`
    when an accepted class covered a pair, and `INFO` otherwise."""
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
