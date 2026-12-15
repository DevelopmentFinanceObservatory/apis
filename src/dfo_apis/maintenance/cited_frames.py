"""`datasets-maintenance admin backfill-cited-frames`: a cited frame whose pinned copy apis lost
becomes a kept v2 version from the copy in `ai`'s frame bucket.

A frame is cited by the live pin references `admin migrate-pins` reads
(`pin_migration.live_pins`): a Presentation component's `presentation_draft` reference, which
`ai`'s components and Studio cards make through apis' component routes, and a datasets pin. `ai`'s
frame bucket keeps the canonical frame of each apis pair a `get_data` mint registered, under
`frames/v5/{spec_id}/{content_version}.parquet` (`AI_FRAME_PREFIX`), and registers it only when its
rows mint that `cv_`. Its object has `ai`'s Parquet layout and `ai`'s trace in its key-value
metadata. The bucket has no derived frame: apis' analysis runner computes and stores those, with
their recipes.

Each pin takes one `Outcome`. A pin `migrate-pins` kept, whose pair's `pinned_version_map` row
points to a kept version with a `hold` row for each of its holders, is `already_kept` before any
object is read.
A pin `migrate-pins` skips before it reads bytes (an `ops_` subject, a rendering, no manifest
facts, a revoked version, an unmapped dataset, or holders all gone) is skipped the same way
(`pin_migration.pin_basis`). A pin whose canonical frame is in apis' pinned bucket with the
bytes of its digest is `pinned_in_apis`, left to `migrate-pins`, which keeps it with no byte moved.
Otherwise the frame is read from `ai`'s bucket through a read-only `NamedReads`. An absent object is
`objects_missing`. Its rows must read as a canonical frame and mint the old `cv_`
(`pin_migration.proven_rows`), or the frame is `rows_unproven`.

The kept version is the one `migrate-pins` writes for the same rows (`pin_migration.planned_keep`):
the `cv_` a v2 build of those rows mints under the pin's dataset, facts from the rows and the v1
record, a `hold` row for each holder, a `pinned_version_map` row with support `rows_equal` from
the v1 pair, and a file job for its xlsx and its bundle. Its files are the
ones `migrate-pins` writes for the same rows (`pin_migration.kept_files`): the canonical Parquet
and the CSV, by the writers a v2 build uses, under `{cv}/kept/`
(`pin_migration.recorded_kept_files`), written create-only to the pinned bucket before
`keeping.keep_in_place` writes the rows (`pin_migration.place_kept_files`). An object an earlier
run placed there with the same bytes is kept, so a run that stopped between the writes and the
keep is finished by the next, and one with other bytes counts the frame as `keep_failed`. A v2
build of the same `cv_` is kept from its files through `keeping.keep`, and nothing is written
from `ai`'s copy, unless the build is past its expiry or its objects have gone: then `ai`'s
proven copy replaces its build (`pin_migration.keep_planned`).

A frame whose backfill raises anything else is logged with its traceback and counted as
`error`, and the run goes on to the next frame; a rerun takes it again.

The run then reconciles its pins with the inventory of live references
(`references.reference_pairs`: card heads and live share slots). A pair the inventory names
that is no pin, or whose pin was skipped as `holder_gone` or `dataset_unmapped`
(`REJUDGED`), is judged by its own record, read in strict mode (`frame_record.resolve_frame`):
an `ops_` pair is `derived_frame`, a pair whose map row points to a kept version that serves
it is `already_kept`, a version `datasets.v2_version` records under the pair's dataset is
`v2_version`, and any other is `unreached`. A keyed read that fails stops the run, naming the
pair (`InventoryUnreadable`).

A mapped version serves a cited pair by the rule the gate applies (`v2_versions.serves_cited`):
it has no withdrawal, and is kept with a live `hold` row or is not past its `expires_at`. A
pair whose map row points to a kept version with no live `hold` past its `expires_at` is
`kept_expired`, which fails the run as it fails the gate: the expiry passes mark and delete
such a version, the backfill places `hold` rows for pins alone, and a kept version is never
stored again unkept, so only a holder's keep serves the pair again.

The run then takes each pair of `ai`'s conversation export (`conversation_export`) that no
kept pin covers. No pin holds such a pair, so it cannot be kept; the run imports it instead, so
a later chart write can keep it. A pair the inventory names as well is imported the same way
when the inventory judges it `unreached`, and takes none of the export's exclusions below: with
no v1 record it stays `unreached`, and with no servable location its rows come from `ai`'s copy
alone. A pair whose pinned map row
names an unkept version not yet past its expiry, with every object its files record in the
working bucket, is `imported` already, and one the inventory
judgement passes (`already_kept`, `v2_version`, `derived_frame`) ends there. A pair only a card's
write named, with the platform serving another, is `requested_only`; one with no v1 record is
`never_served`; one whose v1 record no location can serve today (pinned, or a working location
inside `WORKING_TIER_RETENTION`) is `aged_out`. The record's checks are the pin migration's
(`pin_migration.record_basis`). The rows are `ai`'s copy, else apis' own servable canonical
frame with the bytes of its digest (`objects_missing` when neither is there), and must mint the
old `cv_`. They are imported as an unkept v2 version (`keeping.store_in_place`): the canonical
Parquet and the CSV are written create-only to the working bucket under `{cv}/kept/`, under a
grant of those names in the working tier (`write_grants.register`), then one transaction writes
the version row with `expires_at` `VERSION_LIFETIME` on, capped at
`keeping.IMPORTED_OBJECT_LIFETIME` after the names' earliest registration so the row expires
before the bucket's lifecycle deletes an object, its file jobs and the pinned map row from the
v1 pair. A version of the same `cv_` already servable takes only the map row. An imported version
past its expiry is imported again: the objects under names registered
`keeping.IMPORTED_OBJECT_LIFETIME` or more ago are deleted under the version's write lock and
written afresh, and the row takes a fresh `expires_at`. A version with a live `hold` row under
that lock has a keep copying its objects, so nothing is deleted or written, and the pair is
`keep_in_flight` until a rerun finds the keep finished or ended. An unexpired imported version missing an
object, a tombstone reading as missing, has its files placed again the same way and keeps its
`expires_at`, which the names' registrations already bound. The outcome is `imported`, or
`objects_missing` when an object its row records is still absent. `requested_only`, `never_served` and `aged_out` are exclusions and fail
nothing.

An eligible pair is unresolved while it ends `objects_missing`, `rows_unproven`,
`mapping_conflict`, `pinned_in_apis` (which `migrate-pins` has not kept yet), `keep_failed`,
`error`, `unreached`, `kept_expired`, `keep_in_flight` or `withdrawn` (a version taken down
while its v1 record is not revoked, which the gate fails too) (`UNRESOLVED`). The command exits 1 while any pair is unresolved: the
gate a cutover waits on.

`--dry-run` reads the same rows and objects, writes nothing, and counts the same outcomes. A rerun
writes nothing for a kept pin. Nothing is ever written to `ai`'s bucket.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from functools import partial
from typing import Protocol

from google.cloud import storage
from pydantic import ValidationError

from dfo_apis.datasets.render.renditions import is_canonical_frame_rendering
from dfo_apis.datasets.serving.builds import frame_record, keeping
from dfo_apis.datasets.serving.builds.keeping import Holder
from dfo_apis.datasets.serving.builds.publication import fenced_withdrawal
from dfo_apis.datasets.serving.builds.version_id import base_version_id
from dfo_apis.maintenance import pin_migration
from dfo_apis.maintenance.conversation_export import (
    ConversationExport,
    ExportedPair,
    ExportRefused,
    Role,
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
    SnapshotNotFound,
    SnapshotReader,
    StoredArtifactLocation,
    VersionFactsMissing,
    working_tier_expired,
)
from dfo_apis.stores.specs.runtime import mint_version
from dfo_data_tools.platform.publication.jobs import emit

logger = logging.getLogger(__name__)

AI_FRAME_PREFIX = "frames/v5"
"""The prefix under which `ai`'s frame bucket keeps a frame, as `{spec_id}/{content_version}.parquet`."""


class Outcome(StrEnum):
    """What the backfill did, or would do, with one cited frame."""

    BACKFILLED = "backfilled"
    ALREADY_KEPT = "already_kept"
    PINNED_IN_APIS = "pinned_in_apis"
    DERIVED_FRAME = "derived_frame"
    DERIVED_RENDERING = "derived_rendering"
    NO_MANIFEST_FACTS = "no_manifest_facts"
    REVOKED = "revoked"
    DATASET_UNMAPPED = "dataset_unmapped"
    HOLDER_GONE = "holder_gone"
    OBJECTS_MISSING = "objects_missing"
    ROWS_UNPROVEN = "rows_unproven"
    WITHDRAWN = "withdrawn"
    MAPPING_CONFLICT = "mapping_conflict"
    KEEP_FAILED = "keep_failed"
    ERROR = "error"
    V2_VERSION = "v2_version"
    UNREACHED = "unreached"
    IMPORTED = "imported"
    AGED_OUT = "aged_out"
    REQUESTED_ONLY = "requested_only"
    NEVER_SERVED = "never_served"
    KEPT_EXPIRED = "kept_expired"
    KEEP_IN_FLIGHT = "keep_in_flight"


UNRESOLVED = frozenset(
    {
        Outcome.OBJECTS_MISSING,
        Outcome.ROWS_UNPROVEN,
        Outcome.MAPPING_CONFLICT,
        Outcome.PINNED_IN_APIS,
        Outcome.KEEP_FAILED,
        Outcome.ERROR,
        Outcome.UNREACHED,
        Outcome.KEPT_EXPIRED,
        Outcome.KEEP_IN_FLIGHT,
        Outcome.WITHDRAWN,
    }
)
"""The outcomes that leave an eligible pair with no servable v2 version. Any of them fails the
run."""

REJUDGED = frozenset({Outcome.HOLDER_GONE, Outcome.DATASET_UNMAPPED})
"""The pin outcomes that say nothing of a live reference's frame: a pair the inventory names
whose pin ended in one is judged as a pair no pin names."""

type FramePair = tuple[str, str]
"""A frame pair, `(spec_id, content_version)`."""


class InventoryUnreadable(Exception):
    """The keyed `datasets.v2_version` read of a pair the inventory names failed."""

    def __init__(self, spec_id: str, content_version: str, *, detail: str) -> None:
        super().__init__(f"judging {spec_id}@{content_version} failed: {detail}")
        self.spec_id = spec_id
        self.content_version = content_version


@dataclass(frozen=True)
class Skipped:
    """A cited frame the backfill wrote nothing for, with the evidence for its outcome."""

    subject_id: str
    content_version: str
    outcome: Outcome
    detail: str


@dataclass
class CitedFrameBackfill:
    """What one run did: the cited frames per outcome, the `hold` rows it placed, the holders
    it found gone beside a live one, and each frame it skipped."""

    outcomes: dict[Outcome, int] = field(default_factory=lambda: dict.fromkeys(Outcome, 0))
    holds_placed: int = 0
    holders_gone: int = 0
    skipped: list[Skipped] = field(default_factory=list)

    @property
    def failed(self) -> int:
        """The frames a run should have kept and did not: a keep that failed, and a frame whose
        backfill raised."""
        return self.outcomes[Outcome.KEEP_FAILED] + self.outcomes[Outcome.ERROR]

    @property
    def unresolved(self) -> int:
        """The eligible pairs left with no servable v2 version (`UNRESOLVED`)."""
        return sum(self.outcomes[outcome] for outcome in UNRESOLVED)


class _Skip(Exception):
    def __init__(self, outcome: Outcome, detail: str) -> None:
        super().__init__(detail)
        self.outcome = outcome
        self.detail = detail


def ai_frame_object_name(pin: Pin) -> str:
    """The name under which `ai`'s frame bucket keeps the frame `pin` names."""
    return f"{AI_FRAME_PREFIX}/{pin.subject_id}/{pin.content_version}.parquet"


def backfill_cited_frames(
    store: DatasetStore,
    *,
    snapshots: SnapshotReader,
    pinned: NamedReads,
    pinned_writes: NamedObjects,
    ai_frames: NamedReads,
    copies: NamedCopies,
    missing_components: Callable[[Sequence[str]], Collection[str]],
    inventory: Iterable[FramePair] = (),
    working: NamedReads | None = None,
    working_writes: WorkingWrites | None = None,
    export: ConversationExport | None = None,
    dry_run: bool = False,
) -> CitedFrameBackfill:
    """Keep every cited frame apis lost from `ai`'s copy, as the module docstring states, and
    count each frame's outcome, then judge each pair of `inventory` no pin names or whose pin
    was skipped as one of `REJUDGED`. `snapshots` reads the v1 records, `pinned` and `pinned_writes`
    read and write the pinned bucket, `ai_frames` reads `ai`'s frame bucket, `copies` copies a
    built version's objects for `keep`, and `missing_components` names the component ids
    Presentation has no row of. Each pair of `export` that no kept pin covers is judged, and
    imported when the API can serve it, through `working` and `working_writes`, which read and
    write the working bucket (`_conversation_pair`). A frame whose backfill raises anything but
    a skip is logged with its traceback, counted as `error`, and the run goes on to the next
    frame. With `dry_run` nothing is written.

    Raises:
        InventoryUnreadable: The keyed read of an inventory pair failed.
    """
    pins = live_pins(store)
    gone = frozenset(missing_components(component_ids(pins)))
    backfill = CitedFrameBackfill()
    for pin in pins:
        try:
            basis = pin_basis(store, pin, snapshots=snapshots, gone=gone)
            outcome, placed = _backfill(
                store,
                pin,
                basis,
                snapshots=snapshots,
                pinned=pinned,
                pinned_writes=pinned_writes,
                ai_frames=ai_frames,
                copies=copies,
                dry_run=dry_run,
            )
        except PinSkipped as skip:
            _skipped(backfill, pin, _outcome(skip.outcome), skip.detail)
            continue
        except _Skip as skip:
            _skipped(backfill, pin, skip.outcome, skip.detail)
            continue
        except Exception as exc:
            logger.exception(
                "backfilling the cited frame %s@%s raised", pin.subject_id, pin.content_version
            )
            _skipped(backfill, pin, Outcome.ERROR, f"{type(exc).__name__}: {exc}")
            continue
        backfill.outcomes[outcome] += 1
        backfill.holds_placed += placed
        if outcome is Outcome.BACKFILLED:
            backfill.holders_gone += basis.holders_gone
    rejudged = {
        (skip.subject_id, skip.content_version)
        for skip in backfill.skipped
        if skip.outcome in REJUDGED
    }
    pinned_pairs = {(pin.subject_id, pin.content_version) for pin in pins} - rejudged
    exported = {} if export is None else {pair.pair: pair for pair in export.pairs}
    if exported and (working is None or working_writes is None):
        raise ValueError("a conversation export needs the working bucket's reads and writes")
    referenced = list(dict.fromkeys(inventory))
    # The export's exclusions reach only the pairs the export alone names.
    inventoried = set(referenced)
    for spec_id, content_version in dict.fromkeys([*referenced, *exported]):
        if (spec_id, content_version) in pinned_pairs:
            continue
        cited = exported.get((spec_id, content_version))
        if cited is not None:
            assert working is not None and working_writes is not None
            try:
                outcome = _conversation_pair(
                    store,
                    cited,
                    referenced=(spec_id, content_version) in inventoried,
                    snapshots=snapshots,
                    pinned=pinned,
                    working=working,
                    working_writes=working_writes,
                    ai_frames=ai_frames,
                    dry_run=dry_run,
                )
            except PinSkipped as skip:
                _skipped_pair(backfill, cited.pair, _outcome(skip.outcome), skip.detail)
                continue
            except _Skip as skip:
                _skipped_pair(backfill, cited.pair, skip.outcome, skip.detail)
                continue
            except InventoryUnreadable:
                raise
            except Exception as exc:
                logger.exception("importing the cited frame %s@%s raised", spec_id, content_version)
                _skipped_pair(backfill, cited.pair, Outcome.ERROR, f"{type(exc).__name__}: {exc}")
                continue
            backfill.outcomes[outcome] += 1
            continue
        outcome = _inventory_outcome(store, snapshots, spec_id, content_version)
        backfill.outcomes[outcome] += 1
        if outcome in _INVENTORY_FAILURES:
            backfill.skipped.append(
                Skipped(spec_id, content_version, outcome, _INVENTORY_FAILURES[outcome])
            )
    return backfill


_INVENTORY_FAILURES = {
    Outcome.UNREACHED: "a live reference names it, and it has no kept pin, map row or v2 version",
    Outcome.KEPT_EXPIRED: "its map row names a kept version with no live hold past its expiry",
}


def _inventory_outcome(
    store: DatasetStore, snapshots: SnapshotReader, spec_id: str, content_version: str
) -> Outcome:
    """The outcome of a pair the inventory names and no pin does, as the module docstring
    states.

    Raises:
        InventoryUnreadable: The keyed read failed.
    """
    if not spec_id.startswith("spec_"):
        return Outcome.DERIVED_FRAME
    with store.transaction() as tx:
        mapped = pinned_map.get_pinned_mapping(tx, spec_id, content_version)
        kept = None if mapped is None else v2_versions.get_version(tx, mapped.new_version)
        withdrawn = kept is not None and v2_versions.get_withdrawal(tx, kept.version_id) is not None
        held = kept is not None and bool(v2_versions.live_holds(tx, kept.version_id))
        now = v2_versions.database_now(tx)
    if kept is not None and kept.kept_at is not None and not withdrawn:
        if v2_versions.serves_cited(kept, withdrawn=False, held=held, now=now):
            return Outcome.ALREADY_KEPT
        return Outcome.KEPT_EXPIRED

    def read_v1() -> None:
        try:
            found = snapshots.read_version(spec_id, content_version)
        except VersionFactsMissing:
            return
        if found is None:
            raise SnapshotNotFound(id=spec_id, content_version=content_version)

    try:
        found = frame_record.resolve_frame(
            read_v1,
            store,
            version_id=content_version,
            dataset_ids=(spec_id,),
            strict=True,
        )
    except SnapshotNotFound:
        return Outcome.UNREACHED
    except frame_record.V2RecordUnreadable as exc:
        raise InventoryUnreadable(spec_id, content_version, detail=str(exc)) from exc
    return Outcome.V2_VERSION if isinstance(found, frame_record.V2Frame) else Outcome.UNREACHED


def _skipped(backfill: CitedFrameBackfill, pin: Pin, outcome: Outcome, detail: str) -> None:
    _skipped_pair(backfill, (pin.subject_id, pin.content_version), outcome, detail)


def _skipped_pair(
    backfill: CitedFrameBackfill, pair: FramePair, outcome: Outcome, detail: str
) -> None:
    backfill.outcomes[outcome] += 1
    backfill.skipped.append(Skipped(pair[0], pair[1], outcome, detail))


def _conversation_pair(
    store: DatasetStore,
    cited: ExportedPair,
    *,
    referenced: bool,
    snapshots: SnapshotReader,
    pinned: NamedReads,
    working: NamedReads,
    working_writes: WorkingWrites,
    ai_frames: NamedReads,
    dry_run: bool,
) -> Outcome:
    """Judge a pair the conversation export names and no kept pin covers, and import it when
    the API can serve it today, as the module docstring states. Return its outcome. A pair a
    live reference names (`referenced`) takes none of the export's exclusions: one with no v1
    record is `unreached`, and one with no servable location is read from `ai`'s copy alone.

    Raises:
        PinSkipped: An outcome the pin migration's checks give for the v1 record or the rows.
        _Skip: `requested_only`, `never_served`, `aged_out`, `unreached`, `objects_missing`,
            `withdrawn`, `mapping_conflict`, `kept_expired`, `keep_in_flight` or `keep_failed`.
        InventoryUnreadable: The keyed v2 read of the pair failed.
    """
    spec_id, old_id = cited.pair
    if _imported_already(store, working, spec_id, old_id):
        return Outcome.IMPORTED
    judged = _inventory_outcome(store, snapshots, spec_id, old_id)
    if judged is Outcome.KEPT_EXPIRED:
        raise _Skip(judged, _INVENTORY_FAILURES[judged])
    if judged is not Outcome.UNREACHED:
        return judged
    if not referenced and cited.roles == {Role.REQUESTED}:
        raise _Skip(Outcome.REQUESTED_ONLY, "only a card's write names it; no card was served it")
    if snapshots.read_version(spec_id, old_id) is None:
        if referenced:
            raise _Skip(Outcome.UNREACHED, _INVENTORY_FAILURES[Outcome.UNREACHED])
        raise _Skip(Outcome.NEVER_SERVED, "apis has no v1 record and no v2 version of it")
    basis = record_basis(store, subject_id=spec_id, content_version=old_id, snapshots=snapshots)
    with store.transaction() as tx:
        now = v2_versions.database_now(tx)
    servable = [
        location
        for location in snapshots.read_artifact_locations(spec_id, old_id)
        if location.tier == Tier.pinned.value
        or not working_tier_expired(location.stored_at, now=now)
    ]
    if not servable and not referenced:
        raise _Skip(Outcome.AGED_OUT, "no location of its v1 record is servable today")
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
        raise _Skip(Outcome.WITHDRAWN, f"{version_id} is withdrawn")
    serves = v2_versions.serves_cited(row, withdrawn=False, held=held, now=now)
    if row is not None and row.kept_at is not None and not serves:
        raise _Skip(Outcome.KEPT_EXPIRED, f"{version_id} is kept with no live hold past its expiry")
    if mapped is not None and mapped != mapping:
        raise _Skip(
            Outcome.MAPPING_CONFLICT,
            f"the pinned map has {spec_id}@{old_id} as {mapped.new_version}",
        )
    if dry_run:
        return Outcome.IMPORTED
    servable_row = (
        row is not None and serves and (row.kept_at is not None or not _missing(working, row))
    )
    try:
        if not servable_row:
            grant = _register_fresh(store, working_writes, version_id, files)
            place_kept_files(working, working_writes, files, encoded, grant)
        keeping.store_in_place(store, version=version, mapping=mapping)
        with store.transaction() as tx:
            stored = v2_versions.get_version(tx, version_id)
        if stored is not None and stored.kept_at is None and (missing := _missing(working, stored)):
            raise _Skip(
                Outcome.OBJECTS_MISSING,
                f"gs://{working.bucket} has no object {', '.join(missing)}",
            )
    except keeping.VersionWithdrawn:
        raise _Skip(Outcome.WITHDRAWN, f"{version_id} is withdrawn") from None
    except keeping.MappingConflict:
        raise _Skip(
            Outcome.MAPPING_CONFLICT, f"the pinned map has {spec_id}@{old_id} elsewhere"
        ) from None
    except (keeping.VersionExpired, keeping.DatasetUnregistered, KeptFileDiffers) as exc:
        if isinstance(exc, KeptFileDiffers) and fenced_withdrawal(store, version_id) is not None:
            raise _Skip(Outcome.WITHDRAWN, f"{version_id} is withdrawn") from None
        logger.warning("importing %s failed", version_id, exc_info=True)
        raise _Skip(Outcome.KEEP_FAILED, f"{type(exc).__name__}: {exc}") from None
    return Outcome.IMPORTED


class WorkingWrites(NamedObjects, NamedDeletes, Protocol):
    """The working bucket's creates and deletes."""


def _register_fresh(
    store: DatasetStore,
    working_writes: WorkingWrites,
    version_id: str,
    files: Mapping[FileFormat, RecordedFile],
) -> WriteGrant:
    """Register the working-tier names of `files` and return the grant. Under the version's
    advisory lock, which a takedown takes before it writes a withdrawal, delete the objects
    under each name registered `keeping.IMPORTED_OBJECT_LIFETIME` or more ago and renew its
    registration (`write_grants.renew_stale`), so the next placement creates them afresh and
    `keeping.store_in_place` gives them a full `expires_at`. No tombstone is under such a name,
    since the version has no withdrawal. A version with a live `hold` row has a keep copying
    its working objects, so nothing is renewed or deleted under it.

    Raises:
        _Skip: `withdrawn`, when the registration meets the version's withdrawal, and
            `keep_in_flight`, when the version has a live `hold` row.
    """
    names = [recorded.object_name for recorded in files.values()]
    with store.transaction() as tx:
        grant = write_grants.register(tx, version_id, "working", names)
        if isinstance(grant, v2_versions.Withdrawal):
            raise _Skip(Outcome.WITHDRAWN, f"{version_id} is withdrawn")
        if v2_versions.live_holds(tx, version_id):
            raise _Skip(
                Outcome.KEEP_IN_FLIGHT,
                f"a keep of {version_id} is copying its working objects; a rerun takes it",
            )
        for name in write_grants.renew_stale(
            tx, version_id, "working", names, older_than=keeping.IMPORTED_OBJECT_LIFETIME
        ):
            working_writes.delete(name)
    return grant


def _missing(working: NamedReads, row: v2_versions.Version) -> list[str]:
    """The names `row.files` records that the working bucket has no object under, a
    tombstone reading as none, as the gate reads them."""
    return sorted(
        recorded.object_name
        for recorded in row.files.values()
        if not working.exists(recorded.object_name)
    )


def _imported_already(store: DatasetStore, working: NamedReads, spec_id: str, old_id: str) -> bool:
    """Whether the pinned map has the pair, naming an unkept version not yet past its
    `expires_at`, not withdrawn, and with every object its `files` record in the working
    bucket."""
    with store.transaction() as tx:
        mapped = pinned_map.get_pinned_mapping(tx, spec_id, old_id)
        if mapped is None:
            return False
        row = v2_versions.get_version(tx, mapped.new_version)
        withdrawal = v2_versions.get_withdrawal(tx, mapped.new_version)
        now = v2_versions.database_now(tx)
    return (
        row is not None
        and row.kept_at is None
        and v2_versions.serves_cited(row, withdrawn=withdrawal is not None, held=False, now=now)
        and not _missing(working, row)
    )


def _servable_frame(
    spec_id: str,
    old_id: str,
    servable: Sequence[StoredArtifactLocation],
    *,
    ai_frames: NamedReads,
    pinned: NamedReads,
    working: NamedReads,
) -> tuple[str, bytes]:
    """The source and bytes of the pair's frame: `ai`'s copy, else the servable canonical frame
    apis stores, checked against its digest.

    Raises:
        _Skip: `objects_missing` when neither copy is there.
    """
    source = f"{AI_FRAME_PREFIX}/{spec_id}/{old_id}.parquet"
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
    raise _Skip(
        Outcome.OBJECTS_MISSING,
        f"gs://{ai_frames.bucket}/{source} does not exist and apis holds no servable copy",
    )


def _outcome(outcome: pin_migration.Outcome) -> Outcome:
    """The backfill's outcome for the pin migration's `outcome`."""
    if outcome is pin_migration.Outcome.MIGRATED:
        return Outcome.BACKFILLED
    if outcome is pin_migration.Outcome.ALREADY_MIGRATED:
        return Outcome.ALREADY_KEPT
    return Outcome(outcome.value)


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
) -> tuple[Outcome, int]:
    """Keep `pin`'s frame from `ai`'s copy, or with `dry_run` only judge it, and return its
    outcome and how many `hold` rows the keep placed.

    Raises:
        PinSkipped: an outcome the pin migration's checks give, `keep_failed` for a placed
            object with other bytes among them.
        _Skip: `pinned_in_apis` or `objects_missing`.
    """
    if _kept_already(store, pin, basis.holders):
        return Outcome.ALREADY_KEPT, 0
    locations = snapshots.read_artifact_locations(pin.subject_id, pin.content_version)
    try:
        location, _ = pinned_frame(locations, pinned)
    except PinSkipped:
        pass
    else:
        raise _Skip(
            Outcome.PINNED_IN_APIS,
            f"gs://{pinned.bucket}/{location.object_name} has its canonical frame",
        )
    source = ai_frame_object_name(pin)
    try:
        data = ai_frames.read(source)
    except ObjectMissing:
        raise _Skip(
            Outcome.OBJECTS_MISSING, f"gs://{ai_frames.bucket}/{source} does not exist"
        ) from None
    frame, rows_sha256 = proven_rows(
        data, old_id=pin.content_version, source=f"gs://{ai_frames.bucket}/{source}"
    )
    version_id = base_version_id(dataset_id=basis.dataset_id, rows_sha256=rows_sha256)
    encoded = kept_files(frame)
    files = recorded_kept_files(version_id, encoded)
    planned = planned_keep(pin, basis, frame, rows_sha256=rows_sha256, files=files)
    place = partial(place_kept_files, pinned, pinned_writes, files, encoded)
    outcome, placed = keep_planned(
        store, planned, copies=copies, dry_run=dry_run, place_files=place
    )
    return _outcome(outcome), placed


def _kept_already(store: DatasetStore, pin: Pin, holders: Collection[Holder]) -> bool:
    """Whether `pin`'s pair has a `pinned_version_map` row naming a kept version on which every
    one of `holders` has a live `hold` row."""
    with store.transaction() as tx:
        mapped = pinned_map.get_pinned_mapping(tx, pin.subject_id, pin.content_version)
        if mapped is None:
            return False
        row = v2_versions.get_version(tx, mapped.new_version)
        held = {
            Holder(kind=hold.holder_kind, id=hold.holder_id)
            for hold in v2_versions.live_holds(tx, mapped.new_version)
        }
    return row is not None and row.kept_at is not None and held.issuperset(holders)


def backfill_cited_frames_command(
    *,
    ai_bucket: str,
    conversation_export: str,
    sha256: str,
    dry_run: bool,
    inventory: Callable[[DatasetStore], Iterable[FramePair]],
) -> int:
    """Run `backfill_cited_frames` over the runtime store, the two artifact buckets, `ai`'s
    frame bucket `ai_bucket`, the conversation export `conversation_export` in that bucket,
    verified against `sha256` (`conversation_export.read_conversation_export`), and
    Presentation's components. Writes one `datasets_cited_frame_skipped` `WARNING` line per
    skipped frame with its outcome and evidence, then one `datasets_cited_frames_backfilled`
    line with the counts, `unresolved`, `conflicts` and `dry_run`. `inventory` reads the pairs
    live references name from Presentation's store (`references.reference_pairs`, which the
    CLI passes).
    Exits 1 for unreadable settings, identity version 2 off, a refused export, or an inventory
    pair whose keyed read failed, with one `datasets_maintenance_failed` line naming it, and,
    after the summary line, while any pair is unresolved (`UNRESOLVED`)."""
    # Presentation is another surface's store, so its modules load for this task alone.
    from dfo_apis.presentation.store import provider as presentation_provider
    from dfo_apis.presentation.store.revisions import LivePresentationStore

    try:
        settings = MaintenanceSettings()
        if mint_version() != 2:
            raise ValueError("identity version 2 is off, so no cited frame has a v2 dataset")
    except (ValidationError, ValueError) as exc:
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
                copies=artifacts.named_copies(source=Tier.working, target=Tier.pinned),
                missing_components=lambda ids: presentation.list_orphaned_presentation_references(
                    referenced_component_ids=ids
                ),
                inventory=inventory(presentation_rows),
                working=working,
                working_writes=working,
                export=export,
                dry_run=dry_run,
            )
        except InventoryUnreadable as exc:
            emit(
                "datasets_maintenance_failed",
                severity="ERROR",
                task="backfill-cited-frames",
                spec_id=exc.spec_id,
                content_version=exc.content_version,
                error=str(exc),
            )
            return 1
    for skipped in backfill.skipped:
        emit(
            "datasets_cited_frame_skipped",
            severity="WARNING",
            subject_id=skipped.subject_id,
            content_version=skipped.content_version,
            outcome=skipped.outcome.value,
            detail=skipped.detail,
        )
    emit(
        "datasets_cited_frames_backfilled",
        severity="ERROR" if backfill.unresolved else "INFO",
        dry_run=dry_run,
        ai_bucket=ai_bucket,
        conversation_export=conversation_export,
        holds_placed=backfill.holds_placed,
        holders_gone=backfill.holders_gone,
        unresolved=backfill.unresolved,
        conflicts=backfill.outcomes[Outcome.MAPPING_CONFLICT],
        **{outcome.value: count for outcome, count in backfill.outcomes.items()},
    )
    return 1 if backfill.unresolved else 0


__all__ = [
    "AI_FRAME_PREFIX",
    "REJUDGED",
    "UNRESOLVED",
    "CitedFrameBackfill",
    "InventoryUnreadable",
    "Outcome",
    "Skipped",
    "ai_frame_object_name",
    "backfill_cited_frames",
    "backfill_cited_frames_command",
]
