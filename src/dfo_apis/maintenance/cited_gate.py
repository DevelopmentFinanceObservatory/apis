"""`datasets-maintenance admin cited-frames-gate`: whether every frame pair a pin, a live
reference or a conversation cites has a servable v2 version, the check a cutover to v2 ids
waits on. It writes nothing.

The inventory is the union of three sources (`cited_sources`): the live pins `admin migrate-pins`
reads (`pin_migration.live_pins`), the live references with the holders of their own `hold`
rows (`references.reference_citers`: card heads and live share slots), and `ai`'s conversation
export (`conversation_export.read_conversation_export`). Each pair ends in one `GateClass`, judged from
the stores alone (`classify`). `admin backfill-cited-frames` (`cited_frames`) classes each pair by
the same function before and after it acts, so a pair the backfill never took fails like one it
could not keep, and the two commands end every pair in the same class.

A live citer is a pin with a live holder, a live reference, or a conversation role other than
`requested` (`Sources.live`). A card head cites the pair its latest revision draws, under its
`component` holder. A live share slot cites the pair it serves, its check's or else its card's,
under the slot's holder while the slot pass keeps the slot (`share_holds.slot_pass_keeps`) and
under no holder of its own otherwise; a slot serving another frame also cites its card's frame,
which a read draws `stale`, under the card's `component` holder (`references.reference_citers`).
A pair no live citer names is excluded, after the derived and revoked checks and before any
version row is read, as `requested_only` or `holder_gone`. Any other pair is judged by its
version: the version its pinned map row names, else the pair itself when it is a
`datasets.v2_version` row of its dataset. It must be a kept version that each live citer holds,
the union of `Sources.required_holders`: a pin with a live holder needs a `hold` row of each of
those holders. A live reference needs the `hold` row of its own holder: a `component` holder's,
which `component_retention` ends, or a share slot's `share_holds.slot_holder`, which the slot's
next switch or the share's delete ends. A conversation role other than `requested`, and a
reference that names no holder of its own, need the `hold` row of `CITED_FRAMES_HOLDER`, a `pin`
holder no door releases: neither a conversation nor a slot the slot pass does not keep has a
lifecycle that would end a hold, since a settle of such a slot ends every hold of its holder. A
kept version needs every object its `files` record in the pinned bucket, the xlsx and the bundle
included, and the gate fails it by naming each one gone. An unkept version needs the objects a
read needs in the working bucket: those of the canonical Parquet, the named Parquet, the CSV and
the codebook its `files` record (`READ_FORMATS`). A recorded xlsx or bundle of an unkept version
whose object has gone is not one of them, since the keep drops it from `files` and writes its file
job again (`keeping.keep`).

A pair passes only as:

- `kept`: its version has `kept_at`, no withdrawal (`v2_versions.get_withdrawal`), a live
  `hold` row of every holder its citers need, and every object its
  `files` record in the pinned bucket. A read of it succeeds today, and no expiry pass deletes it.

A pair the backfill can keep fails the gate as one of `RECOVERABLE`:

- `imported`: its pinned map row records an unkept version without a withdrawal and not past
  `expires_at` (`keeping.store_in_place`), with every object a read needs in the working
  bucket.
- `v2_version`: the pair is an unkept version of its dataset with no withdrawal, not past
  `expires_at`, with every object a read needs in the working bucket.
- `kept_unheld`: its version is kept and servable as for `kept`, and a holder its citers need
  has no live `hold` row on it.

It also repairs `live_unpinned`: a live share slot serves the pair, whose v1 frame is in the
working bucket alone. A share that stays on its v1 page reads that frame, a kept v2 version or
not, and falls back to the figures its card was made with once the copy is past
`WORKING_TIER_RETENTION`. A pair is judged so once its other class is `kept`, `derived_frame` or
`dataset_unmapped`.

A pair is excluded, by rule, as:

- `derived_frame`: an `ops_` (or any non-`spec_`) subject, or a v1 rendering derived from a
  base version, served under its v1 id.
- `revoked`: its v1 record is revoked.
- `requested_only`: no live citer names it, and the export lists it only as the pair a card's
  write asked for while the platform served another (a pin whose holders are all gone cites
  nothing).
- `holder_gone`: no live citer names it, and every component that made its pins is gone.
- `never_served`: of the live citers only the export lists it, and apis has no v1 record or
  v2 version of it.
- `aged_out`: nothing that promises to keep it names it (`Sources.promised`) and no frame of it
  exists, whether or not its dataset is mapped. A pin with a live holder and a live share slot
  promise their pair. A card head and the export do not: v1 keeps the frame of a card that was
  never shared for `WORKING_TIER_RETENTION` alone, and the card stays on its v1 page with the
  figures it saved. No frame exists when no canonical or frame1 rendering of its v1 record has a
  servable location (pinned, or working inside `WORKING_TIER_RETENTION`), and `ai`'s frame
  bucket has no frame of it (`ai_frame_object_name`). A pinned CSV of an export is no frame. A
  promised pair with no version and no frame fails as `unresolved`.

Every other pair fails: `objects_missing` (a kept version lacks an object its `files` record,
or an unkept one an object a read needs, a tombstone reading as gone; the backfill does not
restore a kept version's lost object, and places an unkept one's again), `kept_expired` (a kept version with no live `hold` past its
`expires_at`, which the expiry passes mark and delete), `mapping_conflict` (a map row whose
target has no version row), `withdrawn` (its version withdrawn while the pair is not revoked),
`expired` (its version unkept and past its expiry), `pinned_in_apis` (no map row, while the
pinned bucket has the frame and its rows mint the old `cv_` under one of the two rules v1 has
named versions by (`pin_migration.proven_rows`), so `migrate-pins` keeps it),
`rows_unproven` (no map row, while the pinned bucket's frame has the bytes of its digest but
its rows do not read as a canonical frame or mint another `cv_` under both rules),
`dataset_unmapped` (its old id has no `spec_v1` mapping and no identity version 2 registration, so no v2 dataset can keep
it), `unresolved` (no version and none of the above), `v2_expired`
(the pair is a version of its own dataset past its expiry, kept or not, with no v1 record: route
10 answers `410` for it, and no backfill can restore it, since a fresh route 8 build can give
other rows and another id), and `error` (judging the pair raised).

An operator may accept a `v2_expired` pair by name (`ACCEPTABLE`): the gate's `accepts` map each
accepted `(dataset_id, version_id)` to the reason the operator records. An accepted pair does
not fail; the gate names it with its reason (`CitedGate.accepted`). An accept entry that
matches no `v2_expired` pair of the inventory is a stale list and fails the gate
(`CitedGate.unmatched_accepts`). The operator may accept `dataset_unmapped` as a whole with
`--accept-shortfall dataset_unmapped`, the one failing class on the list the gate, the backfill
and `migrate-pins` share (`run_outcome.ACCEPTABLE_SHORTFALLS`), and the run counts the pairs it
covered. No other class can be accepted. Each other failing class is one the backfill repairs
or a defect to fix, `objects_missing` and `rows_unproven` among them.

The run ends with a `RunOutcome` (`CitedGate.outcome`). Every pair is found, completed as
`kept` or accepted, or left under its class, with the excluded classes out of scope. A gate
over a missing baseline would pass what it cannot judge, so it refuses. An inventory with no
pair refuses as `inventory_empty`, and a pair classed `dataset_unmapped` while the id map has
no `spec_v1` row, such as before `admin load-id-map` has run, refuses as `id_map_empty`. A run that
passes no pair while `--accept-shortfall` covers one refuses as `nothing_proven`. No flag
accepts a refusal, and the run names what it accepted.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import NamedTuple

from pydantic import ValidationError

from dfo_apis.datasets.render.renditions import (
    is_canonical_frame_rendering,
    is_frame1_rendering,
    servable_frame_location,
)
from dfo_apis.datasets.serving.builds.keeping import Holder
from dfo_apis.datasets.serving.builds.share_holds import slot_digest
from dfo_apis.maintenance import pin_migration
from dfo_apis.maintenance.conversation_export import (
    ConversationExport,
    ExportedPair,
    ExportRefused,
    Role,
    bucket_reads,
    read_conversation_export,
)
from dfo_apis.maintenance.pin_migration import (
    CITED_FRAMES_HOLDER,
    ID_MAP_EMPTY,
    READ_FORMATS,
    Pin,
    PinSkipped,
    component_ids,
    live_pins,
    missing_objects,
    pin_holders,
    pinned_frame,
    proven_rows,
    record_basis,
    spec_v1_mappings,
)
from dfo_apis.maintenance.run_outcome import RunOutcome, shortfall_codes, summary_severity
from dfo_apis.maintenance.upkeep import MaintenanceSettings, revoking_ids
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.artifacts.named import NamedReads
from dfo_apis.stores.artifacts.store import LiveArtifactStore, Tier
from dfo_apis.stores.database import pinned_map, v2_versions
from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore, Transaction
from dfo_apis.stores.database.v2_versions import FileFormat
from dfo_apis.stores.dataset_records.snapshot import (
    NO_FACTS,
    LiveSnapshotReader,
    SnapshotInputsUnknown,
    SnapshotNotFound,
    SnapshotReader,
    SnapshotRevoked,
    StoredArtifactLocation,
    read_servable_version,
    working_tier_expired,
)
from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.telemetry.job_output import JobRefusal, failure_text, key_digest

logger = logging.getLogger(__name__)

type FramePair = tuple[str, str]

AI_FRAME_PREFIX = "frames/v5"
"""The prefix under which `ai`'s frame bucket keeps a frame, as `{spec_id}/{content_version}.parquet`."""


def ai_frame_object_name(spec_id: str, content_version: str) -> str:
    """The name under which `ai`'s frame bucket keeps the frame of `spec_id@content_version`."""
    return f"{AI_FRAME_PREFIX}/{spec_id}/{content_version}.parquet"


def holder_label(holder: Holder) -> str:
    """How a report names `holder`: `pin:cited-frames` as it is, and any other by its kind and
    the digest of its id, since a share's or a component's id opens it and a pin's names its
    caller. A share slot is the digest of the share's id and the slot."""
    if holder == CITED_FRAMES_HOLDER:
        return f"{holder.kind}:{holder.id}"
    if holder.kind == "share":
        return f"share digest {slot_digest(holder.id)}"
    return f"{holder.kind} digest {key_digest(holder.kind, holder.id)}"


class GateClass(StrEnum):
    """Where one inventory pair ends, as the module docstring states."""

    KEPT = "kept"
    IMPORTED = "imported"
    V2_VERSION = "v2_version"
    KEPT_UNHELD = "kept_unheld"
    LIVE_UNPINNED = "live_unpinned"
    DERIVED_FRAME = "derived_frame"
    REVOKED = "revoked"
    DATASET_UNMAPPED = "dataset_unmapped"
    AGED_OUT = "aged_out"
    HOLDER_GONE = "holder_gone"
    REQUESTED_ONLY = "requested_only"
    NEVER_SERVED = "never_served"
    OBJECTS_MISSING = "objects_missing"
    KEPT_EXPIRED = "kept_expired"
    MAPPING_CONFLICT = "mapping_conflict"
    WITHDRAWN = "withdrawn"
    EXPIRED = "expired"
    PINNED_IN_APIS = "pinned_in_apis"
    ROWS_UNPROVEN = "rows_unproven"
    UNRESOLVED = "unresolved"
    V2_EXPIRED = "v2_expired"
    ERROR = "error"


PASSING = frozenset({GateClass.KEPT})
RECOVERABLE = frozenset({GateClass.IMPORTED, GateClass.V2_VERSION, GateClass.KEPT_UNHELD})
"""The failing classes of a servable version the backfill keeps for the pair's citers."""
EXCLUDED = frozenset(
    {
        GateClass.DERIVED_FRAME,
        GateClass.REVOKED,
        GateClass.AGED_OUT,
        GateClass.HOLDER_GONE,
        GateClass.REQUESTED_ONLY,
        GateClass.NEVER_SERVED,
    }
)
FAILING = frozenset(GateClass) - PASSING - EXCLUDED
ACCEPTABLE = frozenset({GateClass.V2_EXPIRED})
"""The failing classes an operator may accept by name: a version of its own dataset past its
expiry, which no backfill can restore."""

INVENTORY_EMPTY = "inventory_empty"
"""The refusal of a gate whose inventory has no pair: no live pin, no live reference and an
export with no pair."""

ACCEPT_UNMATCHED = "accept_unmatched"
"""The refusal of a gate given an accept entry that matches no `v2_expired` pair, a stale list."""

type AcceptEntry = tuple[str, str, str]
"""An operator's accept entry: the dataset id, the version id and the reason."""


class CitingReference(NamedTuple):
    """A live reference: the pair it draws and the holder of its own `hold` row, the card's
    `component` holder for a card head and the slot's holder (`share_holds.slot_holder`) for a
    live share slot. `None` names no holder. `shown` says that a live share slot serves the pair."""

    pair: FramePair
    holder: Holder | None = None
    shown: bool = False


@dataclass
class Sources:
    """Which sources name a pair: a pin with a live holder, a pin with none, the live
    references, the roles the export gives it, the live holders of its pins, and whether a live
    share slot serves it (`CitingReference.shown`)."""

    held_pin: bool = False
    orphan_pin: bool = False
    referenced: bool = False
    roles: frozenset[Role] = frozenset()
    pin_holders: frozenset[Holder] = frozenset()
    reference_holders: tuple[Holder | None, ...] = ()
    shown: bool = False

    @property
    def live(self) -> bool:
        """Whether a live citer names the pair: a pin with a live holder, a live reference,
        or a conversation role other than `requested`."""
        return self.held_pin or self.referenced or bool(self.roles - {Role.REQUESTED})

    def required_holders(self) -> frozenset[Holder]:
        """The holders whose live `hold` rows keep the pair for each live citer: each
        live-holder pin's holders, each live reference's own holder, and `CITED_FRAMES_HOLDER`
        for a reference that names none or a conversation role other than `requested`."""
        required = set(self.pin_holders) if self.held_pin else set()
        for own in self.reference_holders:
            required.add(CITED_FRAMES_HOLDER if own is None else own)
        if self.roles - {Role.REQUESTED}:
            required.add(CITED_FRAMES_HOLDER)
        return frozenset(required)

    @property
    def promised(self) -> bool:
        """Whether a live citer promises to keep the pair's frame: a pin with a live holder, or
        a live reference other than a card's. A `component` holder is a card's, whose head
        names a frame v1 keeps for `WORKING_TIER_RETENTION` unless a pin holds it, as a share's
        write pins each frame its card records. Any other reference is a live share slot's,
        one that names no holder of its own included."""
        return self.held_pin or any(
            holder is None or holder.kind != "component" for holder in self.reference_holders
        )

    @property
    def export_only(self) -> bool:
        """The export names the pair and no live citer does: no pin with a live holder and no
        live reference. A pin whose holders are all gone cites nothing."""
        return bool(self.roles) and not (self.held_pin or self.referenced)


@dataclass(frozen=True)
class Judged:
    """One pair's class, the evidence for it, and whether the version that judges it has
    `kept_at`."""

    spec_id: str
    content_version: str
    gate_class: GateClass
    detail: str
    kept: bool = False


@dataclass(frozen=True)
class Accepted:
    """A failing pair the operator accepted, with the reason the accept entry records."""

    judged: Judged
    reason: str


@dataclass
class CitedGate:
    """What one gate run found: each pair's class, in inventory order, the operator's accept
    entries, each `(dataset_id, version_id)` with its reason, the baselines the run could not
    establish (`INVENTORY_EMPTY`, `ID_MAP_EMPTY`), and the classes the operator accepted by
    `--accept-shortfall`."""

    judged: list[Judged] = field(default_factory=list)
    accepts: Mapping[FramePair, str] = field(default_factory=dict)
    refusals: tuple[str, ...] = ()
    accepted_shortfalls: frozenset[str] = frozenset()

    @property
    def classes(self) -> dict[GateClass, int]:
        """The pairs per class, every class listed."""
        counts = dict.fromkeys(GateClass, 0)
        for judged in self.judged:
            counts[judged.gate_class] += 1
        return counts

    @property
    def failing(self) -> list[Judged]:
        """The pairs in a failing class that no accept entry and no accepted shortfall
        passes (`blocks`)."""
        return [
            judged
            for judged in self.judged
            if blocks(judged, self.accepts, self.accepted_shortfalls)
        ]

    @property
    def accepted(self) -> list[Accepted]:
        """The pairs in an `ACCEPTABLE` class an accept entry names, with its reason."""
        return accepted_among(self.judged, self.accepts)

    @property
    def unmatched_accepts(self) -> list[tuple[FramePair, str]]:
        """The accept entries that name no pair of the inventory in an `ACCEPTABLE` class, in
        the order given: a stale list, which fails the gate."""
        return unmatched_among(self.judged, self.accepts)

    @property
    def passed(self) -> int:
        return sum(1 for judged in self.judged if judged.gate_class in PASSING)

    @property
    def excluded(self) -> int:
        return sum(1 for judged in self.judged if judged.gate_class in EXCLUDED)

    @property
    def failed(self) -> int:
        return len(self.failing)

    @property
    def outcome(self) -> RunOutcome:
        """The run's `RunOutcome` (`pairs_outcome`)."""
        return pairs_outcome(
            "cited-frames-gate",
            ((judged, False) for judged in self.judged),
            accepts=self.accepts,
            refusals=self.refusals,
            accepted_shortfalls=self.accepted_shortfalls,
        )

    @property
    def passes(self) -> bool:
        """Whether no pair fails, every accept entry matched a pair, and no refusal stands
        (`RunOutcome.exit_code`)."""
        return self.outcome.exit_code == 0


def accept_map(entries: Iterable[AcceptEntry]) -> dict[FramePair, str]:
    """The operator's accept entries as a map from each `(dataset_id, version_id)` to its
    reason, in the order given.

    Raises:
        ValueError: An entry names a pair another entry names.
    """
    accepts: dict[FramePair, str] = {}
    for dataset_id, version_id, reason in entries:
        if (dataset_id, version_id) in accepts:
            raise JobRefusal(f"--accept names {dataset_id}@{version_id} twice")
        accepts[(dataset_id, version_id)] = reason
    return accepts


def blocks(
    judged: Judged, accepts: Mapping[FramePair, str], accepted_shortfalls: Collection[str]
) -> bool:
    """Whether `judged` fails the run: its class is failing, no accept entry passes it
    (`is_accepted`), and the operator did not accept its class (`accepted_shortfalls`)."""
    return (
        judged.gate_class in FAILING
        and not is_accepted(judged, accepts)
        and judged.gate_class.value not in accepted_shortfalls
    )


def pairs_outcome(
    task: str,
    pairs: Iterable[tuple[Judged, bool]],
    *,
    accepts: Mapping[FramePair, str],
    refusals: Sequence[str],
    accepted_shortfalls: Collection[str],
) -> RunOutcome:
    """The `RunOutcome` of a run of `task` over `pairs`, each a judged pair and whether an
    action on it raised: a `kept` or accepted pair is completed, a pair whose action raised is
    left as `error`, and any other pair is left under its class, with the `EXCLUDED` classes
    out of scope. `refusals` are the run's baseline refusals (`baseline_refusals`), and an
    accept entry that matched no pair adds `ACCEPT_UNMATCHED`. `accepted_shortfalls` are the
    classes the operator accepted.

    Raises:
        ValueError: `accepted_shortfalls` names a code outside
            `run_outcome.ACCEPTABLE_SHORTFALLS`.
    """
    judged = list(pairs)
    left = dict.fromkeys((gate_class.value for gate_class in GateClass), 0)
    completed = 0
    for one, raised in judged:
        if raised:
            left[GateClass.ERROR.value] += 1
        elif one.gate_class in PASSING or is_accepted(one, accepts):
            completed += 1
        else:
            left[one.gate_class.value] += 1
    unmatched = unmatched_among((one for one, _ in judged), accepts)
    return RunOutcome(
        task=task,
        found=len(judged),
        completed=completed,
        left=left,
        out_of_scope=frozenset(gate_class.value for gate_class in EXCLUDED),
        refusals=(*refusals, *((ACCEPT_UNMATCHED,) if unmatched else ())),
        accepted=shortfall_codes(accepted_shortfalls),
    )


def baseline_refusals(store: DatasetStore, judged: Sequence[Judged]) -> tuple[str, ...]:
    """The baselines a run over `judged` could not establish: `INVENTORY_EMPTY` for an
    inventory with no pair, and `ID_MAP_EMPTY` for a pair classed `dataset_unmapped` while the
    id map has no `spec_v1` row, which classes every v1 pair so."""
    refusals: list[str] = []
    if not judged:
        refusals.append(INVENTORY_EMPTY)
    if any(one.gate_class is GateClass.DATASET_UNMAPPED for one in judged) and not (
        spec_v1_mappings(store)
    ):
        refusals.append(ID_MAP_EMPTY)
    return tuple(refusals)


def is_accepted(judged: Judged, accepts: Mapping[FramePair, str]) -> bool:
    """Whether an accept entry passes `judged`: its class is `ACCEPTABLE` and an entry names
    its pair."""
    return judged.gate_class in ACCEPTABLE and (judged.spec_id, judged.content_version) in accepts


def accepted_among(judged: Iterable[Judged], accepts: Mapping[FramePair, str]) -> list[Accepted]:
    """The pairs of `judged` an accept entry passes (`is_accepted`), each with its reason."""
    return [
        Accepted(one, accepts[(one.spec_id, one.content_version)])
        for one in judged
        if is_accepted(one, accepts)
    ]


def unmatched_among(
    judged: Iterable[Judged], accepts: Mapping[FramePair, str]
) -> list[tuple[FramePair, str]]:
    """The entries of `accepts` that pass no pair of `judged`, in the order given."""
    matched = {
        (a.judged.spec_id, a.judged.content_version) for a in accepted_among(judged, accepts)
    }
    return [(pair, reason) for pair, reason in accepts.items() if pair not in matched]


def emit_accepts(accepted: Iterable[Accepted], unmatched: Iterable[tuple[FramePair, str]]) -> None:
    """Write one `datasets_cited_frame_accepted` `WARNING` line per accepted pair, with its
    class, evidence and reason, and one `datasets_cited_frame_accept_unmatched` `ERROR` line per
    entry that passed no pair."""
    for accepted_pair in accepted:
        emit(
            "datasets_cited_frame_accepted",
            severity="WARNING",
            subject_id=accepted_pair.judged.spec_id,
            content_version=accepted_pair.judged.content_version,
            gate_class=accepted_pair.judged.gate_class.value,
            detail=accepted_pair.judged.detail,
            reason=accepted_pair.reason,
        )
    for (dataset_id, version_id), reason in unmatched:
        emit(
            "datasets_cited_frame_accept_unmatched",
            severity="ERROR",
            subject_id=dataset_id,
            content_version=version_id,
            reason=reason,
        )


class _Classed(Exception):
    def __init__(self, gate_class: GateClass, detail: str) -> None:
        super().__init__(detail)
        self.gate_class = gate_class
        self.detail = detail


def cited_sources(
    pins: Iterable[Pin],
    *,
    gone: Collection[str],
    references: Iterable[CitingReference | FramePair],
    exported: Iterable[ExportedPair],
) -> dict[FramePair, Sources]:
    """The inventory: each pair `pins`, `references` or `exported` names, in that order, with
    its `Sources`. A pin whose components are all in `gone` keeps its pair for no one. A bare
    pair among `references` names no holder of its own."""
    sources: dict[FramePair, Sources] = {}
    for pin in pins:
        named = sources.setdefault((pin.subject_id, pin.content_version), Sources())
        holders, _ = pin_holders(pin, gone=gone)
        if holders:
            named.held_pin = True
            named.pin_holders = named.pin_holders | frozenset(holders)
        else:
            named.orphan_pin = True
    for reference in references:
        cited = reference if isinstance(reference, CitingReference) else CitingReference(reference)
        named = sources.setdefault(cited.pair, Sources())
        named.referenced = True
        named.reference_holders = (*named.reference_holders, cited.holder)
        named.shown = named.shown or cited.shown
    for pair in exported:
        named = sources.setdefault(pair.pair, Sources())
        named.roles = named.roles | pair.roles
    return sources


def classify(
    store: DatasetStore,
    pair: FramePair,
    named: Sources,
    *,
    snapshots: SnapshotReader,
    pinned: NamedReads,
    working: NamedReads,
    ai_frames: NamedReads,
) -> Judged:
    """The class of `pair`, which `named` sources cite, as the module docstring states.
    `snapshots` reads the v1 records, `pinned` the pinned bucket, `working` the working
    bucket and `ai_frames` `ai`'s frame bucket. A judgement that raises is logged and classed
    `error`."""
    spec_id, content_version = pair
    kept = False
    try:
        gate_class, detail, kept = _judge(
            store,
            spec_id,
            content_version,
            named,
            snapshots=snapshots,
            pinned=pinned,
            working=working,
            ai_frames=ai_frames,
        )
    except _Classed as classed:
        gate_class, detail = classed.gate_class, classed.detail
    except Exception as exc:
        logger.exception("judging %s@%s raised", spec_id, content_version)
        gate_class, detail = GateClass.ERROR, failure_text(exc)
    if named.shown and gate_class in _V1_READ:
        try:
            if _shown_unpinned(store, pair, gate_class, snapshots=snapshots, working=working):
                gate_class = GateClass.LIVE_UNPINNED
                detail = "a live share shows its v1 frame, and only the working bucket has it"
        except Exception as exc:
            logger.exception("judging the shown frame %s@%s raised", spec_id, content_version)
            gate_class, detail = GateClass.ERROR, failure_text(exc)
    return Judged(spec_id, content_version, gate_class, detail, kept)


def cited_frames_gate(
    store: DatasetStore,
    *,
    snapshots: SnapshotReader,
    pinned: NamedReads,
    working: NamedReads,
    ai_frames: NamedReads,
    missing_components: Callable[[Sequence[str]], Collection[str]],
    references: Iterable[CitingReference | FramePair],
    export: ConversationExport,
    accepts: Mapping[FramePair, str] | None = None,
    accept_shortfalls: Collection[str] = (),
) -> CitedGate:
    """Class every pair of the inventory (`classify`) and record the baselines the run could
    not establish (`baseline_refusals`). `accept_shortfalls` names the classes the operator
    accepts (`run_outcome.shortfall_codes`). `snapshots` reads the v1 records, `pinned` the
    pinned bucket, `working` the working bucket, `ai_frames` `ai`'s frame bucket,
    `missing_components` names the component ids Presentation has no row of, `references`
    lists the pairs live references name, `export` is the verified conversation export, and
    `accepts` maps each pair the operator accepts to its reason. A pair whose judgement raises
    is classed `error`, and the run goes on.

    Raises:
        ValueError: `accept_shortfalls` names a code outside `run_outcome.ACCEPTABLE_SHORTFALLS`.
    """
    accepted_shortfalls = shortfall_codes(accept_shortfalls)
    pins = live_pins(store)
    sources = cited_sources(
        pins,
        gone=frozenset(missing_components(component_ids(pins))),
        references=references,
        exported=export.pairs,
    )
    judged = [
        classify(
            store,
            pair,
            named,
            snapshots=snapshots,
            pinned=pinned,
            working=working,
            ai_frames=ai_frames,
        )
        for pair, named in sources.items()
    ]
    return CitedGate(
        judged=judged,
        accepts=dict(accepts or {}),
        refusals=baseline_refusals(store, judged),
        accepted_shortfalls=accepted_shortfalls,
    )


def _judge(
    store: DatasetStore,
    spec_id: str,
    old_id: str,
    named: Sources,
    *,
    snapshots: SnapshotReader,
    pinned: NamedReads,
    working: NamedReads,
    ai_frames: NamedReads,
) -> tuple[GateClass, str, bool]:
    """The class of one pair, its evidence, and whether the version that judges it is kept
    (`False` when no version does). A pair no live citer names is excluded before any version row is read.

    Raises:
        _Classed: The class, found before the last step.
    """
    if not spec_id.startswith("spec_"):
        return GateClass.DERIVED_FRAME, f"{spec_id} is not a dataset spec_ id", False
    if snapshots.read_revocation(spec_id, old_id) is not None:
        return GateClass.REVOKED, "the v1 version is revoked", False
    if not named.live:
        if Role.REQUESTED in named.roles:
            return GateClass.REQUESTED_ONLY, "only a card's write names it", False
        return (
            GateClass.HOLDER_GONE,
            "every component that made its pins is gone",
            False,
        )
    with store.transaction() as tx:
        now = v2_versions.database_now(tx)
        mapped = pinned_map.get_pinned_mapping(tx, spec_id, old_id)
        target = None if mapped is None else v2_versions.get_version(tx, mapped.new_version)
        target_withdrawal = (
            None if mapped is None else v2_versions.get_withdrawal(tx, mapped.new_version)
        )
        target_holds = frozenset() if mapped is None else _live_holders(tx, mapped.new_version)
        own = v2_versions.get_version(tx, old_id)
        own_withdrawal = None if own is None else v2_versions.get_withdrawal(tx, old_id)
        own_holds = frozenset() if own is None else _live_holders(tx, old_id)
    judging = (
        target
        if mapped is not None
        else own
        if own is not None and own.dataset_id == spec_id
        else None
    )
    gate_class, detail = _judge_read(
        spec_id,
        old_id,
        named,
        mapped=mapped,
        target=target,
        target_withdrawal=target_withdrawal,
        target_holds=target_holds,
        own=own,
        own_withdrawal=own_withdrawal,
        own_holds=own_holds,
        now=now,
        store=store,
        snapshots=snapshots,
        pinned=pinned,
        working=working,
        ai_frames=ai_frames,
    )
    return gate_class, detail, judging is not None and judging.kept_at is not None


def _judge_read(
    spec_id: str,
    old_id: str,
    named: Sources,
    *,
    mapped: pinned_map.PinnedMapping | None,
    target: v2_versions.Version | None,
    target_withdrawal: v2_versions.Withdrawal | None,
    target_holds: frozenset[Holder],
    own: v2_versions.Version | None,
    own_withdrawal: v2_versions.Withdrawal | None,
    own_holds: frozenset[Holder],
    now: datetime,
    store: DatasetStore,
    snapshots: SnapshotReader,
    pinned: NamedReads,
    working: NamedReads,
    ai_frames: NamedReads,
) -> tuple[GateClass, str]:
    """The class of one pair and its evidence, from the rows `_judge` read in one transaction.

    Raises:
        _Classed: The class, found before the last step.
    """
    if mapped is not None:
        return _mapped(
            mapped.new_version,
            target,
            target_withdrawal,
            holds=target_holds,
            required=named.required_holders(),
            pinned=pinned,
            working=working,
            now=now,
        )
    if own is not None and own.dataset_id == spec_id:
        gate_class, detail = _mapped(
            old_id,
            own,
            own_withdrawal,
            holds=own_holds,
            required=named.required_holders(),
            pinned=pinned,
            working=working,
            now=now,
            unkept=GateClass.V2_VERSION,
        )
        if (
            gate_class in (GateClass.EXPIRED, GateClass.KEPT_EXPIRED)
            and snapshots.read_version(spec_id, old_id) is None
        ):
            return (
                GateClass.V2_EXPIRED,
                f"{detail}; it has no v1 record, so route 8 builds it again",
            )
        return gate_class, detail
    if snapshots.read_version(spec_id, old_id) is None:
        if named.export_only:
            return GateClass.NEVER_SERVED, "apis has no v1 record and no v2 version of it"
        return GateClass.UNRESOLVED, "a live pin or reference cites a pair apis has no record of"
    try:
        basis = record_basis(store, subject_id=spec_id, content_version=old_id, snapshots=snapshots)
    except PinSkipped as skip:
        if skip.outcome is pin_migration.Outcome.DATASET_UNMAPPED and not named.promised:
            locations = snapshots.read_artifact_locations(spec_id, old_id)
            if _aged_out(spec_id, old_id, locations, ai_frames=ai_frames, now=now):
                return GateClass.AGED_OUT, f"{_aged_out_detail(ai_frames)}, and {skip.detail}"
        raise _Classed(_record_class(skip.outcome), skip.detail) from None
    locations = snapshots.read_artifact_locations(spec_id, old_id)
    if not named.promised and _aged_out(spec_id, old_id, locations, ai_frames=ai_frames, now=now):
        return GateClass.AGED_OUT, _aged_out_detail(ai_frames)
    try:
        location, data = pinned_frame(locations, pinned)
    except PinSkipped:
        return GateClass.UNRESOLVED, "no pinned map row, and the pinned bucket has no frame of it"
    try:
        proven_rows(
            data, stored=basis.stored, source=f"gs://{pinned.bucket}/{location.object_name}"
        )
    except PinSkipped as skip:
        return GateClass.ROWS_UNPROVEN, skip.detail
    return (
        GateClass.PINNED_IN_APIS,
        f"gs://{pinned.bucket}/{location.object_name} has its frame and it has no map row",
    )


_V1_READ = frozenset({GateClass.KEPT, GateClass.DERIVED_FRAME, GateClass.DATASET_UNMAPPED})
"""The classes the backfill leaves a pair in while a share on its v1 page can still show it."""


def _shown_unpinned(
    store: DatasetStore,
    pair: FramePair,
    gate_class: GateClass,
    *,
    snapshots: SnapshotReader,
    working: NamedReads,
) -> bool:
    """Whether a live share slot can draw the v1 frame of `pair`, which the working bucket alone
    has. A frame that is withdrawn, has expired or has lost its object is drawn by no slot."""
    # An empty id map says nothing of what v2 can keep (`baseline_refusals`).
    if gate_class is GateClass.DATASET_UNMAPPED and not spec_v1_mappings(store):
        return False
    spec_id, content_version = pair
    if (revoked_under := revoking_ids(store, spec_id)) is None:
        return False
    now = datetime.now(UTC)
    try:
        found = read_servable_version(
            snapshots,
            subject_id=spec_id,
            content_version=content_version,
            now=now,
            revoked_under=revoked_under,
        )
    except (SnapshotNotFound, SnapshotInputsUnknown, SnapshotRevoked):
        return False
    frame = servable_frame_location(found.servable, now=now)
    return (
        frame is not None and frame.tier != Tier.pinned.value and working.exists(frame.object_name)
    )


def _aged_out(
    spec_id: str,
    old_id: str,
    locations: Sequence[StoredArtifactLocation],
    *,
    ai_frames: NamedReads,
    now: datetime,
) -> bool:
    """Whether no frame of `spec_id@old_id` exists: no canonical or frame1 rendering among the
    `locations` of its v1 record is servable at `now` (none pinned, every working one expired),
    and `ai_frames` has no frame of it."""
    return not any(
        (
            is_canonical_frame_rendering(location.rendering)
            or is_frame1_rendering(location.rendering)
        )
        and (
            location.tier == Tier.pinned.value
            or not working_tier_expired(location.stored_at, now=now)
        )
        for location in locations
    ) and not ai_frames.exists(ai_frame_object_name(spec_id, old_id))


def _aged_out_detail(ai_frames: NamedReads) -> str:
    return (
        f"no frame of its v1 record is servable today and gs://{ai_frames.bucket} has "
        "no frame of it"
    )


def _mapped(
    version_id: str,
    row: v2_versions.Version | None,
    withdrawal: v2_versions.Withdrawal | None,
    *,
    holds: frozenset[Holder],
    required: frozenset[Holder],
    pinned: NamedReads,
    working: NamedReads,
    now: datetime,
    unkept: GateClass = GateClass.IMPORTED,
) -> tuple[GateClass, str]:
    """The class of a pair judged by the version `version_id`, with its row, its withdrawal,
    the holders of its live `hold` rows and the holders the pair's citers need.
    An unkept servable version is `unkept`: `imported` for a pinned map row's target,
    `v2_version` for the pair's own version."""
    if withdrawal is not None:
        return GateClass.WITHDRAWN, f"{version_id} is withdrawn"
    if row is None:
        return GateClass.MAPPING_CONFLICT, f"the pinned map names {version_id}, which has no row"
    if not v2_versions.serves_cited(row, withdrawn=False, held=bool(holds), now=now):
        if row.kept_at is not None:
            return (
                GateClass.KEPT_EXPIRED,
                f"{version_id} is kept with no live hold and past its expiry",
            )
        return GateClass.EXPIRED, f"{version_id} is unkept and past its expiry"
    if row.kept_at is None:
        return _objects_present(row, working, READ_FORMATS) or (
            unkept,
            f"{version_id} is stored unkept",
        )
    if missing := _objects_present(row, pinned, frozenset(row.files)):
        return missing
    if lacking := sorted(holder_label(holder) for holder in required - holds):
        return (
            GateClass.KEPT_UNHELD,
            f"{version_id} is kept with no live hold of {', '.join(lacking)}",
        )
    return GateClass.KEPT, f"{version_id} is kept"


def _live_holders(tx: Transaction, version_id: str) -> frozenset[Holder]:
    return frozenset(
        Holder(kind=hold.holder_kind, id=hold.holder_id)
        for hold in v2_versions.live_holds(tx, version_id)
    )


def _objects_present(
    row: v2_versions.Version, bucket: NamedReads, formats: Collection[FileFormat]
) -> tuple[GateClass, str] | None:
    """`objects_missing` with the names when `bucket` lacks an object `row` records under
    `formats` (`missing_objects`), else `None`."""
    missing = missing_objects(row, bucket, formats)
    if not missing:
        return None
    return GateClass.OBJECTS_MISSING, f"gs://{bucket.bucket} has no object {', '.join(missing)}"


def _record_class(outcome: pin_migration.Outcome) -> GateClass:
    """The gate's class for an outcome of the v1 record's checks."""
    if outcome in (pin_migration.Outcome.DERIVED_FRAME, pin_migration.Outcome.DERIVED_RENDERING):
        return GateClass.DERIVED_FRAME
    if outcome is pin_migration.Outcome.REVOKED:
        return GateClass.REVOKED
    if outcome is pin_migration.Outcome.DATASET_UNMAPPED:
        return GateClass.DATASET_UNMAPPED
    return GateClass.UNRESOLVED


def cited_frames_gate_command(
    *,
    ai_bucket: str,
    conversation_export: str,
    sha256: str,
    references: Callable[[DatasetStore, DatasetStore], Iterable[CitingReference | FramePair]],
    accepts: Sequence[AcceptEntry] | None = None,
    accept_shortfalls: Sequence[str] | None = None,
) -> int:
    """Run `cited_frames_gate` over the runtime store, the two artefact buckets, `ai`'s frame
    bucket `ai_bucket`, the conversation export `conversation_export` in that bucket, verified
    against `sha256`,
    and Presentation's store, from which `references` reads the live references
    (`references.reference_citers` over it and the runtime store, which the CLI passes), with
    the operator's `accepts`, each
    a `(dataset_id, version_id, reason)` the CLI reads from an `--accept` flag, and the refusal
    codes `accept_shortfalls` the CLI reads from `--accept-shortfall` flags. Writes one
    `datasets_cited_frame_failing` `WARNING` line per failing pair with its class and evidence,
    one `datasets_cited_frame_accepted` `WARNING` line per accepted pair with its class,
    evidence and reason, one `datasets_cited_frame_accept_unmatched` `ERROR` line per accept
    entry that matched no `v2_expired` pair, the accepted and refused lines of its `RunOutcome`
    (`RunOutcome.emit_shortfalls`), then one `datasets_cited_frames_gate` line with the count
    of each class, the `passed`, `excluded`, `accepted`, `accepts_unmatched` and `failed` totals
    and the outcome's fields. Exits 1 when an input cannot be read (unreadable settings,
    a pair accepted twice, an `accept_shortfalls` code outside
    `run_outcome.ACCEPTABLE_SHORTFALLS`, a refused export, or a failed read of pins or
    references), with one `datasets_maintenance_failed` line, and, after the summary line, when
    any pair failed or could not be judged, an accept entry matched none, or a refusal
    (`INVENTORY_EMPTY`, `ID_MAP_EMPTY`, `run_outcome.NOTHING_PROVEN`) stands. Exits 0 only with
    every pair passing, excluded or accepted, and no refusal."""
    # Presentation is another surface's store, so its modules load for this task alone.
    from dfo_apis.presentation.reads.withdrawn import refusing_withdrawn
    from dfo_apis.presentation.store import provider as presentation_provider
    from dfo_apis.presentation.store.revisions import LivePresentationStore

    try:
        accepted = accept_map(accepts or ())
    except ValueError as exc:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="cited-frames-gate",
            error=failure_text(exc),
        )
        return 1
    try:
        settings = MaintenanceSettings()
        shortfalls = shortfall_codes(accept_shortfalls or ())
    except (ValidationError, ValueError) as exc:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="cited-frames-gate",
            error=failure_text(exc),
        )
        return 1
    with ExitStack() as stores:
        try:
            ai_frames = stores.enter_context(bucket_reads(ai_bucket))
            export = read_conversation_export(
                ai_frames, conversation_export, sha256=sha256, now=datetime.now(UTC)
            )
        except ExportRefused as exc:
            emit(
                "datasets_maintenance_failed",
                severity="ERROR",
                task="cited-frames-gate",
                reason=exc.reason.value,
                error=failure_text(exc),
            )
            return 1
        store = LiveDatasetStore(connections=shared_pool())
        stores.callback(close_shared_pool)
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
        try:
            referenced = list(references(presentation_rows, store))
            gate = cited_frames_gate(
                store,
                snapshots=LiveSnapshotReader(store=store, facts_stamp=NO_FACTS),
                pinned=artifacts.named_objects(Tier.pinned),
                working=artifacts.named_objects(Tier.working),
                ai_frames=ai_frames,
                missing_components=lambda ids: presentation.list_orphaned_presentation_references(
                    referenced_component_ids=ids
                ),
                references=referenced,
                export=export,
                accepts=accepted,
                accept_shortfalls=shortfalls,
            )
        except Exception as exc:
            logger.exception("reading the gate's inventory failed")
            emit(
                "datasets_maintenance_failed",
                severity="ERROR",
                task="cited-frames-gate",
                error=failure_text(exc),
            )
            return 1
    return report_gate(gate, conversation_export=conversation_export)


def report_gate(gate: CitedGate, *, conversation_export: str) -> int:
    """Write the lines `cited_frames_gate_command` writes after a run over the export
    `conversation_export`, and return its exit code (`RunOutcome.exit_code`). The summary line
    is `ERROR` when the run exits 1, `WARNING` when an accepted class covered a pair, and
    `INFO` otherwise."""
    for judged in gate.failing:
        emit(
            "datasets_cited_frame_failing",
            severity="WARNING",
            subject_id=judged.spec_id,
            content_version=judged.content_version,
            gate_class=judged.gate_class.value,
            detail=judged.detail,
        )
    emit_accepts(gate.accepted, gate.unmatched_accepts)
    outcome = gate.outcome
    outcome.emit_shortfalls()
    emit(
        "datasets_cited_frames_gate",
        severity=summary_severity(outcome),
        conversation_export=conversation_export,
        passed=gate.passed,
        excluded=gate.excluded,
        accepted=len(gate.accepted),
        accepts_unmatched=len(gate.unmatched_accepts),
        failed=gate.failed,
        **{gate_class.value: count for gate_class, count in gate.classes.items()},
        **outcome.summary_fields(),
    )
    return outcome.exit_code


__all__ = [
    "ACCEPTABLE",
    "ACCEPT_UNMATCHED",
    "AI_FRAME_PREFIX",
    "CITED_FRAMES_HOLDER",
    "EXCLUDED",
    "FAILING",
    "INVENTORY_EMPTY",
    "PASSING",
    "READ_FORMATS",
    "RECOVERABLE",
    "AcceptEntry",
    "Accepted",
    "CitedGate",
    "CitingReference",
    "FramePair",
    "GateClass",
    "Judged",
    "Sources",
    "accept_map",
    "accepted_among",
    "ai_frame_object_name",
    "baseline_refusals",
    "blocks",
    "cited_frames_gate",
    "cited_frames_gate_command",
    "cited_sources",
    "classify",
    "emit_accepts",
    "holder_label",
    "is_accepted",
    "missing_objects",
    "pairs_outcome",
    "report_gate",
    "unmatched_among",
]
