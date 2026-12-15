"""`datasets-maintenance admin cited-frames-gate`: whether every frame pair a pin, a live
reference or a conversation cites has a servable v2 version, the check a cutover to v2 ids
waits on. It writes nothing.

The inventory is the union of three sources (`cited_sources`): the live pins `admin migrate-pins`
reads (`pin_migration.live_pins`), the pairs live references name (`references.reference_pairs`:
card heads and live share slots), and `ai`'s conversation export
(`conversation_export.read_conversation_export`). Each pair ends in one `GateClass`, judged from
the stores alone (`classify`). `admin backfill-cited-frames` (`cited_frames`) classes each pair by
the same function before and after it acts, so a pair the backfill never took fails like one it
could not keep, and the two commands end every pair in the same class.

A pair passes as:

- `kept`: its pinned map row maps it to a version row with `kept_at` and no withdrawal, a live
  `hold` row or no past `expires_at`, and every object the row's `files` record is in the
  pinned bucket.
- `imported`: its pinned map row maps it to an unkept version row with no withdrawal and not
  past `expires_at` (`keeping.store_in_place`), and every object the row's `files` record is
  in the working bucket.
- `v2_version`: the pair is a `datasets.v2_version` row of its dataset with no withdrawal.

A pair is excluded, by rule, as:

- `derived_frame`: an `ops_` (or any non-`spec_`) subject, or a v1 rendering derived from a
  base version, served under its v1 id.
- `revoked`: its v1 record is revoked.
- `dataset_unmapped`: its old id has no `spec_v1` mapping and no identity version 2
  registration, so its identity stays v1.
- `holder_gone`: only pins cite it, and every component that made them is gone.
- `requested_only`: of the live citers only the export lists it (a pin whose holders are all
  gone cites nothing), and only as the pair a card's write asked for
  while the platform served another.
- `never_served`: of the live citers only the export lists it, and apis has no v1 record or v2 version of it.
- `aged_out`: of the live citers only the export lists it, and no location of its v1 record is servable today
  (pinned, or working inside `WORKING_TIER_RETENTION`). A pin with a live holder or a live
  reference cites its pair whatever its v1 locations, so such a pair with no map row fails as `unresolved`.

Every other pair fails: `objects_missing` (a kept or imported version whose object has gone,
a tombstone reading as gone), `kept_expired` (a kept version with no live `hold` past its
`expires_at`, which the expiry passes mark and delete),
`mapping_conflict` (a map row whose target has no version row), `withdrawn` (a map row, or the
pair's own v2 version, withdrawn while the pair is not revoked), `expired` (a map row whose
target is unkept and past its expiry), `pinned_in_apis` (no map row, while the pinned bucket
has the frame), `unresolved` (no map row and none of the above), and `error` (judging the pair
raised).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Iterable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum

from google.cloud import storage
from pydantic import ValidationError

from dfo_apis.maintenance import pin_migration
from dfo_apis.maintenance.conversation_export import (
    ConversationExport,
    ExportedPair,
    ExportRefused,
    Role,
    read_conversation_export,
)
from dfo_apis.maintenance.pin_migration import (
    Pin,
    PinSkipped,
    component_ids,
    live_pins,
    pin_holders,
    pinned_frame,
    record_basis,
)
from dfo_apis.maintenance.upkeep import MaintenanceSettings
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.artifacts.named import GcsNamedObjects, NamedReads
from dfo_apis.stores.artifacts.store import LiveArtifactStore, Tier
from dfo_apis.stores.database import pinned_map, v2_versions
from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore
from dfo_apis.stores.dataset_records.snapshot import (
    NO_FACTS,
    LiveSnapshotReader,
    SnapshotReader,
    working_tier_expired,
)
from dfo_data_tools.platform.publication.jobs import emit

logger = logging.getLogger(__name__)

type FramePair = tuple[str, str]


class GateClass(StrEnum):
    """Where one inventory pair ends, as the module docstring states."""

    KEPT = "kept"
    IMPORTED = "imported"
    V2_VERSION = "v2_version"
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
    UNRESOLVED = "unresolved"
    ERROR = "error"


PASSING = frozenset({GateClass.KEPT, GateClass.IMPORTED, GateClass.V2_VERSION})
EXCLUDED = frozenset(
    {
        GateClass.DERIVED_FRAME,
        GateClass.REVOKED,
        GateClass.DATASET_UNMAPPED,
        GateClass.AGED_OUT,
        GateClass.HOLDER_GONE,
        GateClass.REQUESTED_ONLY,
        GateClass.NEVER_SERVED,
    }
)
FAILING = frozenset(GateClass) - PASSING - EXCLUDED


@dataclass
class Sources:
    """Which sources name a pair: a pin with a live holder, a pin with none, a live reference,
    and the roles the export gives it."""

    held_pin: bool = False
    orphan_pin: bool = False
    referenced: bool = False
    roles: frozenset[Role] = frozenset()

    @property
    def export_only(self) -> bool:
        """The export names the pair and no live citer does: no pin with a live holder and no
        live reference. A pin whose holders are all gone cites nothing."""
        return bool(self.roles) and not (self.held_pin or self.referenced)


@dataclass(frozen=True)
class Judged:
    """One pair's class and the evidence for it."""

    spec_id: str
    content_version: str
    gate_class: GateClass
    detail: str


@dataclass
class CitedGate:
    """What one gate run found: each pair's class, in inventory order."""

    judged: list[Judged] = field(default_factory=list)

    @property
    def classes(self) -> dict[GateClass, int]:
        """The pairs per class, every class listed."""
        counts = dict.fromkeys(GateClass, 0)
        for judged in self.judged:
            counts[judged.gate_class] += 1
        return counts

    @property
    def failing(self) -> list[Judged]:
        return [judged for judged in self.judged if judged.gate_class in FAILING]

    @property
    def passed(self) -> int:
        return sum(1 for judged in self.judged if judged.gate_class in PASSING)

    @property
    def excluded(self) -> int:
        return sum(1 for judged in self.judged if judged.gate_class in EXCLUDED)

    @property
    def failed(self) -> int:
        return len(self.failing)


class _Classed(Exception):
    def __init__(self, gate_class: GateClass, detail: str) -> None:
        super().__init__(detail)
        self.gate_class = gate_class
        self.detail = detail


def cited_sources(
    pins: Iterable[Pin],
    *,
    gone: Collection[str],
    references: Iterable[FramePair],
    exported: Iterable[ExportedPair],
) -> dict[FramePair, Sources]:
    """The inventory: each pair `pins`, `references` or `exported` names, in that order, with
    its `Sources`. A pin whose components are all in `gone` holds its pair for no one."""
    sources: dict[FramePair, Sources] = {}
    for pin in pins:
        named = sources.setdefault((pin.subject_id, pin.content_version), Sources())
        holders, _ = pin_holders(pin, gone=gone)
        if holders:
            named.held_pin = True
        else:
            named.orphan_pin = True
    for pair in references:
        sources.setdefault(pair, Sources()).referenced = True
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
) -> Judged:
    """The class of `pair`, which `named` sources cite, as the module docstring states.
    `snapshots` reads the v1 records, `pinned` the pinned bucket and `working` the working
    bucket. A judgement that raises is logged and classed `error`."""
    spec_id, content_version = pair
    try:
        gate_class, detail = _judge(
            store,
            spec_id,
            content_version,
            named,
            snapshots=snapshots,
            pinned=pinned,
            working=working,
        )
    except _Classed as classed:
        gate_class, detail = classed.gate_class, classed.detail
    except Exception as exc:
        logger.exception("judging %s@%s raised", spec_id, content_version)
        gate_class, detail = GateClass.ERROR, f"{type(exc).__name__}: {exc}"
    return Judged(spec_id, content_version, gate_class, detail)


def cited_frames_gate(
    store: DatasetStore,
    *,
    snapshots: SnapshotReader,
    pinned: NamedReads,
    working: NamedReads,
    missing_components: Callable[[Sequence[str]], Collection[str]],
    references: Iterable[FramePair],
    export: ConversationExport,
) -> CitedGate:
    """Class every pair of the inventory (`classify`). `snapshots` reads the v1 records,
    `pinned` the pinned bucket, `working` the working bucket, `missing_components` names the
    component ids Presentation has no row of, `references` lists the pairs live references
    name, and `export` is the verified conversation export. A pair whose judgement raises is
    classed `error`, and the run goes on."""
    pins = live_pins(store)
    sources = cited_sources(
        pins,
        gone=frozenset(missing_components(component_ids(pins))),
        references=references,
        exported=export.pairs,
    )
    return CitedGate(
        judged=[
            classify(store, pair, named, snapshots=snapshots, pinned=pinned, working=working)
            for pair, named in sources.items()
        ]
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
) -> tuple[GateClass, str]:
    """The class of one pair and its evidence.

    Raises:
        _Classed: The class, found before the last step.
    """
    if not spec_id.startswith("spec_"):
        return GateClass.DERIVED_FRAME, f"{spec_id} is not a dataset spec_ id"
    with store.transaction() as tx:
        now = v2_versions.database_now(tx)
        mapped = pinned_map.get_pinned_mapping(tx, spec_id, old_id)
        target = None if mapped is None else v2_versions.get_version(tx, mapped.new_version)
        target_withdrawal = (
            None if mapped is None else v2_versions.get_withdrawal(tx, mapped.new_version)
        )
        target_held = mapped is not None and bool(v2_versions.live_holds(tx, mapped.new_version))
        own = v2_versions.get_version(tx, old_id)
        own_withdrawal = None if own is None else v2_versions.get_withdrawal(tx, old_id)
    if snapshots.read_revocation(spec_id, old_id) is not None:
        return GateClass.REVOKED, "the v1 version is revoked"
    if mapped is not None:
        return _mapped(
            mapped.new_version,
            target,
            target_withdrawal,
            held=target_held,
            pinned=pinned,
            working=working,
            now=now,
        )
    if own is not None and own.dataset_id == spec_id:
        if own_withdrawal is not None:
            return GateClass.WITHDRAWN, f"{old_id} is withdrawn"
        return GateClass.V2_VERSION, f"{old_id} is a version of {spec_id}"
    if named.export_only and named.roles == {Role.REQUESTED}:
        return GateClass.REQUESTED_ONLY, "only a card's write names it"
    if snapshots.read_version(spec_id, old_id) is None:
        if named.export_only:
            return GateClass.NEVER_SERVED, "apis has no v1 record and no v2 version of it"
        return GateClass.UNRESOLVED, "a live pin or reference cites a pair apis has no record of"
    try:
        record_basis(store, subject_id=spec_id, content_version=old_id, snapshots=snapshots)
    except PinSkipped as skip:
        raise _Classed(_record_class(skip.outcome), skip.detail) from None
    if named.orphan_pin and not (named.held_pin or named.referenced or named.roles):
        return GateClass.HOLDER_GONE, "every component that made its pins is gone"
    locations = snapshots.read_artifact_locations(spec_id, old_id)
    if named.export_only and not any(
        location.tier == Tier.pinned.value or not working_tier_expired(location.stored_at, now=now)
        for location in locations
    ):
        return GateClass.AGED_OUT, "no location of its v1 record is servable today"
    try:
        location, _ = pinned_frame(locations, pinned)
    except PinSkipped:
        return GateClass.UNRESOLVED, "no pinned map row, and the pinned bucket has no frame of it"
    return (
        GateClass.PINNED_IN_APIS,
        f"gs://{pinned.bucket}/{location.object_name} has its frame and it has no map row",
    )


def _mapped(
    version_id: str,
    row: v2_versions.Version | None,
    withdrawal: v2_versions.Withdrawal | None,
    *,
    held: bool,
    pinned: NamedReads,
    working: NamedReads,
    now: datetime,
) -> tuple[GateClass, str]:
    """The class of a pair whose pinned map row names `version_id`, with its row, withdrawal
    and whether it has a live `hold` row."""
    if row is None:
        return GateClass.MAPPING_CONFLICT, f"the pinned map names {version_id}, which has no row"
    if withdrawal is not None:
        return GateClass.WITHDRAWN, f"{version_id} is withdrawn"
    if not v2_versions.serves_cited(row, withdrawn=False, held=held, now=now):
        if row.kept_at is not None:
            return (
                GateClass.KEPT_EXPIRED,
                f"{version_id} is kept with no live hold and past its expiry",
            )
        return GateClass.EXPIRED, f"{version_id} is unkept and past its expiry"
    if row.kept_at is not None:
        return _objects_present(row, pinned) or (GateClass.KEPT, f"{version_id} is kept")
    return _objects_present(row, working) or (
        GateClass.IMPORTED,
        f"{version_id} is stored unkept",
    )


def _objects_present(row: v2_versions.Version, bucket: NamedReads) -> tuple[GateClass, str] | None:
    """`objects_missing` with the names when `bucket` lacks an object `row.files` records,
    a tombstone reading as absent, else `None`."""
    missing = sorted(
        recorded.object_name
        for recorded in row.files.values()
        if not bucket.exists(recorded.object_name)
    )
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
    references: Callable[[DatasetStore], Iterable[FramePair]],
) -> int:
    """Run `cited_frames_gate` over the runtime store, the pinned bucket, the conversation
    export `conversation_export` in `ai`'s frame bucket `ai_bucket`, verified against `sha256`,
    and Presentation's store, from which `references` reads the pairs of live references
    (`references.reference_pairs`, which the CLI passes). Writes one
    `datasets_cited_frame_failing` `WARNING` line per failing pair with its class and evidence,
    then one `datasets_cited_frames_gate` line with the count of each class and the `passed`,
    `excluded` and `failed` totals. Exits 1 when an input cannot be read (unreadable settings,
    a refused export, or a failed read of pins or references), with one
    `datasets_maintenance_failed` line, and, after the summary line, when any pair failed or
    could not be judged. Exits 0 only with every pair passing or excluded."""
    # Presentation is another surface's store, so its modules load for this task alone.
    from dfo_apis.presentation.store import provider as presentation_provider
    from dfo_apis.presentation.store.revisions import LivePresentationStore

    try:
        settings = MaintenanceSettings()
    except ValidationError as exc:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="cited-frames-gate",
            error=str(exc),
        )
        return 1
    with ExitStack() as stores:
        store = LiveDatasetStore(connections=shared_pool())
        stores.callback(close_shared_pool)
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
        try:
            export = read_conversation_export(
                GcsNamedObjects(client=client, bucket=ai_bucket),
                conversation_export,
                sha256=sha256,
                now=datetime.now(UTC),
            )
            referenced = list(references(presentation_rows))
            gate = cited_frames_gate(
                store,
                snapshots=LiveSnapshotReader(store=store, facts_stamp=NO_FACTS),
                pinned=artifacts.named_objects(Tier.pinned),
                working=artifacts.named_objects(Tier.working),
                missing_components=lambda ids: presentation.list_orphaned_presentation_references(
                    referenced_component_ids=ids
                ),
                references=referenced,
                export=export,
            )
        except ExportRefused as exc:
            emit(
                "datasets_maintenance_failed",
                severity="ERROR",
                task="cited-frames-gate",
                reason=exc.reason.value,
                error=str(exc),
            )
            return 1
        except Exception as exc:
            logger.exception("reading the gate's inventory failed")
            emit(
                "datasets_maintenance_failed",
                severity="ERROR",
                task="cited-frames-gate",
                error=f"{type(exc).__name__}: {exc}",
            )
            return 1
    for judged in gate.failing:
        emit(
            "datasets_cited_frame_failing",
            severity="WARNING",
            subject_id=judged.spec_id,
            content_version=judged.content_version,
            gate_class=judged.gate_class.value,
            detail=judged.detail,
        )
    emit(
        "datasets_cited_frames_gate",
        severity="ERROR" if gate.failed else "INFO",
        conversation_export=conversation_export,
        passed=gate.passed,
        excluded=gate.excluded,
        failed=gate.failed,
        **{gate_class.value: count for gate_class, count in gate.classes.items()},
    )
    return 1 if gate.failed else 0


__all__ = [
    "EXCLUDED",
    "FAILING",
    "PASSING",
    "CitedGate",
    "FramePair",
    "GateClass",
    "Judged",
    "Sources",
    "cited_frames_gate",
    "cited_frames_gate_command",
    "cited_sources",
    "classify",
]
