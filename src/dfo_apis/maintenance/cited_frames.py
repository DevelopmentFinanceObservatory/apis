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

Each pin takes one `Outcome`. A pin `migrate-pins` kept, whose `pinned_cv` row points to a kept
version with a `hold` row for each of its holders, is `already_kept` before any object is read.
A pin `migrate-pins` skips before it reads bytes (an `ops_` subject, a rendering, no manifest
facts, a revoked version, an unmapped dataset, or holders all gone) is skipped the same way
(`pin_migration.pin_basis`). A pin whose canonical frame is in apis' pinned bucket with the
bytes of its digest is `pinned_in_apis`, left to `migrate-pins`, which keeps it with no byte moved.
Otherwise the frame is read from `ai`'s bucket through a read-only `NamedReads`. An absent object is
`objects_missing`. Its rows must read as a canonical frame and mint the old `cv_`
(`pin_migration.proven_rows`), or the frame is `rows_unproven`.

The kept version is the one `migrate-pins` writes for the same rows (`pin_migration.planned_keep`):
the `cv_` a v2 build of those rows mints under the pin's dataset, facts from the rows and the v1
record, a `hold` row for each holder, and an id map row of kind `pinned_cv` and support
`rows_equal` from the old `cv_`. Its one file is the rows as apis writes a canonical Parquet
(`formats.write_canonical_frame`, row groups of `files.PARQUET_ROW_GROUP_ROWS`), written create-only
to the pinned bucket under `{cv}/cited/canonical.parquet` before `keeping.keep_in_place` writes
the rows. An object an earlier run placed there is reused when it has the same rows, so a run
that stopped between the write and the keep is finished by the next. A v2 build of the same `cv_`
is kept from its files through `keeping.keep`, and nothing is written from `ai`'s copy.

`--dry-run` reads the same rows and objects, writes nothing, and counts the same outcomes. A rerun
writes nothing for a kept pin. Nothing is ever written to `ai`'s bucket.
"""

from __future__ import annotations

import hashlib
import io
from collections.abc import Callable, Collection, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from enum import StrEnum
from functools import partial

from dfo_frame_grammar import Frame, frame_sha256
from dfo_frame_grammar.grammar import FrameError
from google.cloud import storage
from pyarrow import ArrowException
from pydantic import ValidationError

from dfo_apis.datasets.serving.builds.files import PARQUET_FILE, PARQUET_ROW_GROUP_ROWS
from dfo_apis.datasets.serving.builds.keeping import Holder
from dfo_apis.datasets.serving.builds.version_id import base_version_id
from dfo_apis.maintenance import pin_migration
from dfo_apis.maintenance.pin_migration import (
    Pin,
    PinBasis,
    PinSkipped,
    component_ids,
    keep_planned,
    live_pins,
    pin_basis,
    pinned_frame,
    planned_keep,
    proven_rows,
)
from dfo_apis.maintenance.upkeep import MaintenanceSettings
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.artifacts.named import (
    GcsNamedObjects,
    NamedCopies,
    NamedObjects,
    NamedReads,
    ObjectMissing,
    ObjectNameTaken,
)
from dfo_apis.stores.artifacts.store import LiveArtifactStore, Tier
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore
from dfo_apis.stores.database.v2_versions import RecordedFile
from dfo_apis.stores.dataset_records.snapshot import NO_FACTS, LiveSnapshotReader, SnapshotReader
from dfo_apis.stores.specs.runtime import mint_version
from dfo_data_tools.materialise.output.formats import (
    CANONICAL_FRAME_MEDIA_TYPE,
    read_canonical_frame,
    write_canonical_frame,
)
from dfo_data_tools.platform.publication.jobs import emit

AI_FRAME_PREFIX = "frames/v5"
"""The prefix under which `ai`'s frame bucket keeps a frame, as `{spec_id}/{content_version}.parquet`."""

CITED_FRAME_DIRECTORY = "cited"
"""The directory under a kept `cv_` that holds the Parquet this command writes."""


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
        """The frames a run should have kept and did not."""
        return self.outcomes[Outcome.KEEP_FAILED]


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
    dry_run: bool = False,
) -> CitedFrameBackfill:
    """Keep every cited frame apis lost from `ai`'s copy, as the module docstring states, and
    count each frame's outcome. `snapshots` reads the v1 records, `pinned` and `pinned_writes`
    read and write the pinned bucket, `ai_frames` reads `ai`'s frame bucket, `copies` copies a
    built version's objects for `keep`, and `missing_components` names the component ids
    Presentation has no row of. With `dry_run` nothing is written."""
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
        backfill.outcomes[outcome] += 1
        backfill.holds_placed += placed
        if outcome is Outcome.BACKFILLED:
            backfill.holders_gone += basis.holders_gone
    return backfill


def _skipped(backfill: CitedFrameBackfill, pin: Pin, outcome: Outcome, detail: str) -> None:
    backfill.outcomes[outcome] += 1
    backfill.skipped.append(Skipped(pin.subject_id, pin.content_version, outcome, detail))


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
        PinSkipped: an outcome the pin migration's checks give.
        _Skip: `pinned_in_apis`, `objects_missing`, or `keep_failed` for a placed object
            with other rows.
    """
    if _kept_already(store, pin.content_version, basis.holders):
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
    object_name = f"{version_id}/{CITED_FRAME_DIRECTORY}/{PARQUET_FILE}"
    recorded, unplaced = _kept_file(pinned, object_name, frame, rows_sha256=rows_sha256)
    planned = planned_keep(pin, basis, frame, rows_sha256=rows_sha256, files={"parquet": recorded})
    place = None if unplaced is None else partial(_place, pinned_writes, object_name, unplaced)
    outcome, placed = keep_planned(
        store, planned, copies=copies, dry_run=dry_run, place_files=place
    )
    return _outcome(outcome), placed


def _kept_already(store: DatasetStore, old_id: str, holders: Collection[Holder]) -> bool:
    """Whether `old_id` has a `pinned_cv` row naming a kept version on which every one of
    `holders` has a live `hold` row."""
    with store.transaction() as tx:
        mapped = v2_versions.get_id_mapping(tx, old_id)
        if mapped is None or mapped.kind != "pinned_cv":
            return False
        row = v2_versions.get_version(tx, mapped.new_id)
        held = {
            Holder(kind=hold.holder_kind, id=hold.holder_id)
            for hold in v2_versions.live_holds(tx, mapped.new_id)
        }
    return row is not None and row.kept_at is not None and held.issuperset(holders)


def _kept_file(
    pinned: NamedReads, object_name: str, frame: Frame, *, rows_sha256: str
) -> tuple[RecordedFile, bytes | None]:
    """The record of the kept version's Parquet under `object_name`, and its bytes when they
    are yet to be placed: the object an earlier run placed when it has the same rows, else
    the canonical Parquet of `frame`.

    Raises:
        _Skip: `keep_failed` for an object under the name with other rows.
    """
    try:
        placed = pinned.read(object_name)
    except ObjectMissing:
        encoded = canonical_parquet(frame)
        return _recorded(object_name, encoded), encoded
    try:
        same = frame_sha256(read_canonical_frame(placed)) == rows_sha256
    except (FrameError, ArrowException, OSError):
        same = False
    if not same:
        raise _Skip(Outcome.KEEP_FAILED, f"gs://{pinned.bucket}/{object_name} has other rows")
    return _recorded(object_name, placed), None


def canonical_parquet(frame: Frame) -> bytes:
    """`frame`'s rows as a v2 build writes its canonical Parquet."""
    sink = io.BytesIO()
    write_canonical_frame([frame], sink=sink, row_group_rows=PARQUET_ROW_GROUP_ROWS)
    return sink.getvalue()


def _recorded(object_name: str, data: bytes) -> RecordedFile:
    return RecordedFile(
        object_name=object_name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()
    )


def _place(pinned_writes: NamedObjects, object_name: str, data: bytes) -> None:
    """Write `data` to the pinned bucket under `object_name`, create-only.

    Raises:
        _Skip: `keep_failed` when another writer placed an object under the name first.
    """
    try:
        with pinned_writes.create(object_name, content_type=CANONICAL_FRAME_MEDIA_TYPE) as sink:
            sink.write(data)
    except ObjectNameTaken:
        raise _Skip(
            Outcome.KEEP_FAILED,
            f"gs://{pinned_writes.bucket}/{object_name} was written by another run",
        ) from None


def backfill_cited_frames_command(*, ai_bucket: str, dry_run: bool) -> int:
    """Run `backfill_cited_frames` over the runtime store, the pinned bucket, `ai`'s frame
    bucket `ai_bucket` and Presentation's components. Writes one `datasets_cited_frame_skipped`
    `WARNING` line per skipped frame with its outcome and evidence, then one
    `datasets_cited_frames_backfilled` line with the counts and `dry_run`. Exits 1 for
    unreadable settings, identity version 2 off, or a keep that failed."""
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
        presentation = LivePresentationStore(
            store=LiveDatasetStore(connections=presentation_provider.shared_pool())
        )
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
        backfill = backfill_cited_frames(
            store,
            snapshots=LiveSnapshotReader(store=store, facts_stamp=NO_FACTS),
            pinned=pinned,
            pinned_writes=pinned,
            ai_frames=GcsNamedObjects(client=client, bucket=ai_bucket),
            copies=artifacts.named_copies(source=Tier.working, target=Tier.pinned),
            missing_components=lambda ids: presentation.list_orphaned_presentation_references(
                referenced_component_ids=ids
            ),
            dry_run=dry_run,
        )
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
        severity="ERROR" if backfill.failed else "INFO",
        dry_run=dry_run,
        ai_bucket=ai_bucket,
        holds_placed=backfill.holds_placed,
        holders_gone=backfill.holders_gone,
        **{outcome.value: count for outcome, count in backfill.outcomes.items()},
    )
    return 1 if backfill.failed else 0


__all__ = [
    "AI_FRAME_PREFIX",
    "CITED_FRAME_DIRECTORY",
    "CitedFrameBackfill",
    "Outcome",
    "Skipped",
    "ai_frame_object_name",
    "backfill_cited_frames",
    "backfill_cited_frames_command",
    "canonical_parquet",
]
