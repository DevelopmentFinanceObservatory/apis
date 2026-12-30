"""Keeping a v2 version: one function for every holder.

`keep` runs in three steps. A first transaction locks the version row, refuses a withdrawn or
replaced version (`VersionWithdrawn`) and a version past its `expires_at` (`VersionExpired`),
and inserts the holder's `hold` row. Then the names the version's `files` record are
registered in the pinned tier (`write_grants.register`), under the advisory locks of the
version and its inputs, and every object is copied from the working bucket to the pinned bucket
under the same name, create-only (`NamedCopies.copy`), so a repeat finds each copy and moves no
bytes. Up to `_COPIES_AT_ONCE` objects are copied side by side, and every copy ends before the keep
goes on or raises (`_copy_files`). A registration that meets a withdrawal of the version or an
input, or a copy whose name a takedown's tombstone took, ends the version's unkept `hold` rows and
raises `VersionWithdrawn`. A last
transaction sets `kept_at`, clears `delete_marked_at`, so a keep placed between the two passes
of the pinned delete wins (`expiry`), and, while a `hold` row is live, clears `expires_at` and
`released_at` (`v2_versions.mark_kept`). The keep is acknowledged only when `keep` returns, after the objects
are in the pinned bucket and `kept_at` is set. A version kept before skips the copy.
The first transaction pays for the keep through its caller's `spend` (the pin budgets, through
`retention_admission.spend_keep_units`) when it inserts the holder's `hold` row on a version with
no `kept_at`, and records what it spent on that row as its charge (`v2_versions.charge_hold`).
The `hold_live` unique index admits one live row per holder and version, so one call pays and
the charge commits with the row: a retry by the same holder, and a keep of a version kept
already, pay nothing. The charge stands once the version is kept. Every transaction that ends a
`hold` row on a version still unkept refunds the row's charge as it ends it
(`v2_versions.release_unkept_holds`, `v2_versions.release_hold`): a copy that finds the version
gone or withdrawn, the `recover` task, takedown and a holder's `release`. A refund so depends on
no process staying alive between the spend and the outcome, and a `hold` row ends once, so its units
come back once.

Each transaction reads the version's withdrawal under its row lock (`v2_versions.lock_version`),
the lock takedown takes while it writes the withdrawal. A last transaction that finds one
records nothing: it ends the version's unkept `hold` rows and raises `VersionWithdrawn`. The
objects the copy placed in the pinned bucket stay for takedown's reconcile to delete. When the
keep commits first, takedown finds the version kept and deletes its objects from both buckets.

A process that dies between the steps leaves a `hold` row on a version with no `kept_at`. The
`recover` task (`recover_keeps`) finishes such a keep once its oldest `hold` row is
`KEEP_RETRY_AFTER` old. A source object that has gone, or a source or pinned object whose bytes
differ from what `files` records (`CopyDiffers`, logged at ERROR), answers `VersionExpired`, and
the `hold` rows waiting on that version end, so no keep of it is ever acknowledged. A prepared
xlsx or bundle whose source has gone is the exception: a read of the frame needs neither, so the
keep drops it from `files` and writes its file job again. Any other copy
failure leaves the `hold` row for the `recover` task (`KeepUnfinished`). The `recover` task leaves
a withdrawn version alone, so it copies nothing of it. Both outcomes of the copy take the row
only while its `files` are the ones the keep read. A build or `admin write-names` that gave the row
other files during the copy, and a file job that recorded one, answer `KeepUnfinished` and end no
`hold` row, whether the copy finished or found an object gone, and the `recover` task copies the
row's files. A keep whose holder released it during the copy leaves the version kept with no live
`hold` row, so the same transaction starts its expiry as `release` does. That release refunded the
holder's charge, so the copy stands unpaid.

`release` ends a holder's `hold` row. When the last live `hold` row of a kept version ends, the version's
`released_at` is set, its `expires_at` is `VERSION_LIFETIME` on unless it is cited, and its
dataset's `last_used_at` is set (`v2_versions.end_keep`). A withdrawn version's `hold` rows end
and nothing else changes. A `pin` `hold` row, which the datasets pin
door places for a principal (`dfo_apis.datasets.doors.stored.pin`), is permanent until takedown
or the pin migration, as the v1 pin reference it stands for is: no door releases it, so a
version with one does not get an `expires_at` when its other `hold` rows end.

`settle_holds` is how a holder gives up a version. The caller states every version each holder
needs, and the one call ends the holders' other `hold` rows, with their refunds and the expiry of
a version nothing else keeps, and places a missing row on a version that is kept already. Each
caller works out what its holders need from what it stores: a component from its last draw and the
writes still reserved (`component_retention`), a live share's slot from its check
(`dfo_apis.presentation.shares.slot_pass`), and a snapshot of an answer from the versions its
parts name (`dfo_apis.presentation.shares.operations`). It copies nothing, so a version not kept
yet goes through `keep` first. `release` ends the one row that a caller placed and undoes.

A kept version's files are read from the pinned bucket under the names `files` records
(`file_location`), and an unkept version's from the working bucket.

`store_in_place` stores a version whose objects its caller staged in the working bucket under
the names its `files` record, unkept, and writes the pinned map row from the v1 pair, in one
transaction that takes the locks `pin_migration.map_pair` takes: the retention lock shared, the
version's write lock and its row. A withdrawn `cv_` gets the map row and the v1 revocation of
the pair (`pinned_map.revoke_pinned_pairs`), which commit before `VersionWithdrawn` is raised. A
pair that v1 withdrew by itself writes nothing and raises `PairRevoked`.
A new row has `expires_at` `VERSION_LIFETIME` on, capped at `IMPORTED_OBJECT_LIFETIME` after
the earliest registration of the names, so the row expires before the bucket's lifecycle
deletes an object of it, and a `pending` file job for each prepared file. A row past its
`expires_at` with no live `hold`, kept or not, takes the staged build and that `expires_at`
(`v2_versions.refresh_expired_version`), which leaves it unkept and marks a row that was kept,
so the delete removes its old build's pinned objects unless a keep comes first. An unexpired,
unkept row whose `files` are the ones the caller found an object of gone takes the staged
build in place (`v2_versions.replace_build`). Either way its source rows go, since no release
built the staged files, its live file jobs, which read the replaced CSV, fail with
`jobs.FILES_REPLACED`, and its file jobs are written again. Any other unexpired row takes only
the map row.

A keep of the stored row then copies its files to the pinned bucket as for a build (`keep`),
so every pending keep is a live `hold` on an unkept row whose files are working objects, which
the `recover` task finishes or ends. `datasets-maintenance admin migrate-pins` and `admin
backfill-cited-frames` keep v1 pairs this way (`dfo_apis.maintenance.pin_migration`,
`dfo_apis.maintenance.cited_frames`).

`DFO_V2_KEEPING` (`v2_serving.keeping_enabled`, default off) sends Presentation's v1 pin and share doors
through `keep` for a v2 version (`dfo_apis.presentation.frames.pins`), read on each pin. On a
v1 miss (`dfo_apis.datasets.serving.builds.frame_record.resolve_frame`), Presentation's frame
loads read a v2 version from its row and files (`dfo_apis.presentation.frames.locate`) and its
releases of a v2 version go through `release`, with the setting on or off, so a v2 frame stays
readable and its `hold` rows end after the setting is turned off.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Collection, Mapping, Sequence
from concurrent.futures import wait
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import NamedTuple, cast

from dfo_apis.datasets.identities.dataset_ids import import_blocks
from dfo_apis.datasets.serving.builds.publication import (
    VERSION_LIFETIME,
    WORKING_OBJECT_LIFETIME,
)
from dfo_apis.datasets.serving.operations.jobs import (
    FILE_KINDS,
    FILES_REPLACED,
    KEEP_RETRY_AFTER,
    FileKind,
    Job,
    fail_live_file_jobs,
    insert_file_job,
    insert_file_jobs,
)
from dfo_apis.stores.artifacts.named import (
    CopyDiffers,
    NamedCopies,
    NamedReads,
    ObjectNameTaken,
    SourceObjectMissing,
)
from dfo_apis.stores.artifacts.store import Tier, file_location
from dfo_apis.stores.database import pinned_map, v2_versions, write_grants
from dfo_apis.stores.database.dataset_blocks import DatasetBlock
from dfo_apis.stores.database.pinned_map import PinnedMapping
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.database.v2_versions import (
    FileFormat,
    HoldCharge,
    HolderKind,
    RecordedFile,
    Version,
)
from dfo_apis.stores.dataset_records.trace_sources import source_refs_of
from dfo_data_tools.platform.runtime.executor import ContextCarryingExecutor
from dfo_data_tools.platform.telemetry.timings import phase

logger = logging.getLogger(__name__)

# The most objects one keep copies at once.
_COPIES_AT_ONCE = 4
# The most versions one `recover` run finishes.
RECOVER_BATCH = 100

# How long after a working-tier name's registration a version stored unkept from the object
# under it may serve, as for a published version (`publication.WORKING_OBJECT_LIFETIME`).
IMPORTED_OBJECT_LIFETIME = WORKING_OBJECT_LIFETIME


class Holder(NamedTuple):
    """What keeps a version: a component, page, share, principal's pin or kept derived
    version, by id. A `pin` `hold` row is permanent until takedown or the pin migration."""

    kind: HolderKind
    id: str


class VersionUnknown(LookupError):
    """No v2 version row has the id."""

    def __init__(self, version_id: str) -> None:
        super().__init__(f"no v2 version {version_id!r}")
        self.version_id = version_id


class VersionExpired(Exception):
    """The version cannot be kept: its row is past `expires_at`, or an object its `files`
    names has gone from the working bucket. No keep of it is acknowledged. Each door maps it to
    its refusal: Presentation's frame pins to `FrameUnavailable(reason="expired")`."""

    def __init__(self, version_id: str, *, detail: str) -> None:
        super().__init__(f"version {version_id!r} expired: {detail}")
        self.version_id = version_id
        self.detail = detail


class VersionWithdrawn(Exception):
    """The version is withdrawn or replaced (`datasets.withdrawal`), so no keep of it is made."""

    def __init__(
        self, version_id: str, replaced_by: str | None, *, reason: str | None = None
    ) -> None:
        super().__init__(f"version {version_id!r} is withdrawn")
        self.version_id = version_id
        self.replaced_by = replaced_by
        self.reason = reason


class PairRevoked(Exception):
    """The v1 pair, or the version it groups or cuts, is withdrawn, and the v2 version it would
    map to is not. Mapped to it, the pair's rows would be served again under that version."""

    def __init__(self, mapping: PinnedMapping) -> None:
        super().__init__(f"{mapping.old_dataset}@{mapping.old_version} is revoked")
        self.mapping = mapping


def refuse_revoked(tx: Transaction, mapping: PinnedMapping) -> None:
    """Raise `PairRevoked` when the v1 pair of `mapping` is withdrawn
    (`pinned_map.withdrawn_references`). The caller holds the retention lock, so a takedown of
    the pair commits wholly before this read or wholly after the mapping."""
    if pinned_map.withdrawn_references(tx, {(mapping.old_dataset, mapping.old_version)}):
        raise PairRevoked(mapping)


class DatasetBlocked(Exception):
    """Takedowns blocked the dataset, one it is derived from, or one of the same content, so an
    import of a new version of it writes nothing (`dataset_ids.import_blocks`), whether a block stands or was lifted.
    `blocks` has every one, since the frame may hold the figures of any of the versions taken
    down."""

    def __init__(self, dataset_id: str, blocks: Sequence[DatasetBlock]) -> None:
        self.dataset_id = dataset_id
        self.blocks = tuple(blocks)
        named = ", ".join(
            f"{block.version_id} of {block.dataset_id} "
            f"({'stands' if block.lifted_at is None else 'lifted'})"
            for block in self.blocks
        )
        super().__init__(f"dataset {dataset_id} is blocked by the takedown of {named}")

    @property
    def pairs(self) -> frozenset[tuple[str, str]]:
        """The (dataset, version) pair of each block."""
        return frozenset((block.dataset_id, block.version_id) for block in self.blocks)

    @property
    def fields(self) -> dict[str, object]:
        """The blocks in a log line of the import they refuse."""
        return {
            "dataset": self.dataset_id,
            "blocked_by": [
                {
                    "dataset": block.dataset_id,
                    "version": block.version_id,
                    "block": "stands" if block.lifted_at is None else "lifted",
                }
                for block in self.blocks
            ],
        }


def import_refusal(
    tx: Transaction,
    dataset_id: str,
    *,
    sources: Collection[str],
    accepted: Collection[tuple[str, str]] = (),
) -> DatasetBlocked | None:
    """What refuses an import of a new version of `dataset_id`, read from `sources`: its blocks and
    those of the same content under another id (`dataset_ids.import_blocks`), or `None` when
    `accepted` has the pair of each."""
    refusal = DatasetBlocked(dataset_id, import_blocks(tx, dataset_id, sources=sources))
    return refusal if refusal.pairs.difference(accepted) else None


def sources_read(version: Version) -> list[str]:
    """The sources `version` was read from, by its manifest, none where it records no trace."""
    trace = (version.manifest or {}).get("trace")
    return [] if trace is None else source_refs_of(cast("Mapping[str, object]", trace))


class DatasetUnregistered(LookupError):
    """`spec_registry` does not record the dataset a version would be kept under."""

    def __init__(self, dataset_id: str) -> None:
        super().__init__(f"no registered dataset {dataset_id!r}")
        self.dataset_id = dataset_id


class VersionRebuilt(Exception):
    """The version's `files` changed after the caller read the row it passed to `keep` as `built`: a
    build or `admin write-names` replaced them, or a file job added one. No `hold` row is placed and
    nothing is copied, so the caller can check the rewritten row and keep again."""

    def __init__(self, version_id: str) -> None:
        super().__init__(f"the files of version {version_id!r} changed since it was read")
        self.version_id = version_id


class MappingConflict(Exception):
    """The pinned map has the v1 pair with another target or support."""

    def __init__(self, mapping: PinnedMapping) -> None:
        super().__init__(
            f"the pinned map has {mapping.old_dataset}@{mapping.old_version} "
            "with another target or support"
        )
        self.mapping = mapping


class KeepUnfinished(RuntimeError):
    """A copy failed for a reason other than a missing source. The `hold` row stays, and the
    `recover` task or a repeat of the keep finishes it."""

    def __init__(self, version_id: str) -> None:
        super().__init__(f"the keep of version {version_id!r} did not finish")
        self.version_id = version_id


@dataclass(frozen=True)
class KeepingDeps:
    """What `keep` and `release` run on: the dataset store and the copies from the working
    bucket to the pinned bucket (`LiveArtifactStore.named_copies`), with the reads by object
    name of each bucket (`LiveArtifactStore.named_objects`), which a load of a v2 version reads
    its files through at the tier `file_location` gives."""

    store: DatasetStore
    copies: NamedCopies
    objects: Mapping[Tier, NamedReads]


@dataclass(frozen=True)
class Kept:
    """An acknowledged keep. `placed` says whether this call wrote the holder's `hold` row,
    `copied` how many objects this call copied to the pinned bucket, and `file_jobs` the live
    file jobs of the prepared files whose objects the keep found gone. `admin
    backfill-cited-frames` dispatches them after the commit. Every other caller leaves them to
    the `recover` task."""

    version_id: str
    placed: bool
    copied: int
    file_jobs: tuple[Job, ...] = ()


@dataclass(frozen=True)
class RecoveredKeeps:
    """What a `recover_keeps` run did: keeps finished, versions whose `hold` rows ended because
    an object had gone, and keeps left for the next run."""

    finished: int
    expired: int
    failed: int


def is_v2_version(store: DatasetStore, *, dataset_id: str, version_id: str) -> bool:
    """Whether `datasets.v2_version` has `version_id` as a version of `dataset_id`."""
    with store.transaction() as tx:
        version = v2_versions.get_version(tx, version_id)
    return version is not None and version.dataset_id == dataset_id


def keep(
    store: DatasetStore,
    copies: NamedCopies,
    *,
    version_id: str,
    holder: Holder,
    spend: Callable[[Transaction], HoldCharge | None] | None = None,
    built: Version | None = None,
    before_hold: Callable[[Transaction], None] | None = None,
) -> Kept:
    """Keep `version_id` for `holder`, by the steps the module docstring states, and return
    once the keep is acknowledged.

    `built` is the row the caller read and checked, when it checked one: the first
    transaction locks the row and compares its `files` with `built`'s, so a keep of a row whose
    files changed since places no `hold` row and copies nothing.

    `before_hold` acquires any caller locks and validates its reservation in the
    `hold` transaction, before the version lock. A refusal does not write a `hold` row.

    `spend` pays for the keep in the first transaction, when that transaction inserts the
    holder's `hold` row on a version with no `kept_at`, and returns the charge, which the same
    transaction records on the row. The payment commits with the `hold` row, and a refusal or
    store failure of that transaction rolls both back. The charge is refunded by whichever
    transaction ends the row while the version is unkept, and stands once the version is
    kept.

    A keep the request's deadline cuts raises `DeadlinePassed` and leaves the `hold` row for the
    `recover` task.

    Raises:
        VersionUnknown: No v2 version row has the id.
        VersionRebuilt: `built` is given and the row's `files` changed since.
        VersionWithdrawn: The version is withdrawn or replaced, before or during the copy.
        VersionExpired: The version is past `expires_at`, or an object a read needs has gone.
        KeepUnfinished: A copy failed otherwise. The `hold` row stays for the `recover` task.
        Exception: Whatever `spend` raises, nothing kept, or a store failure of the keep.
    """
    with store.transaction() as tx:
        if before_hold is not None:
            before_hold(tx)
        version, withdrawal = v2_versions.lock_version(tx, version_id)
        if built is not None and version is not None and version.files != built.files:
            raise VersionRebuilt(version_id)
        if version is None:
            raise VersionUnknown(version_id)
        if withdrawal is not None:
            raise VersionWithdrawn(version_id, withdrawal.replaced_by, reason=withdrawal.reason)
        now = v2_versions.database_now(tx)
        if version.expires_at is not None and version.expires_at <= now:
            raise VersionExpired(version_id, detail=f"it expired at {version.expires_at}")
        placed = v2_versions.insert_hold(
            tx, version_id=version_id, holder_kind=holder.kind, holder_id=holder.id
        )
        if version.kept_at is not None:
            v2_versions.mark_kept(tx, version_id)
            return Kept(version_id=version_id, placed=placed, copied=0)
        charge = spend(tx) if spend is not None and placed else None
        if charge is not None:
            v2_versions.charge_hold(
                tx,
                version_id=version_id,
                holder_kind=holder.kind,
                holder_id=holder.id,
                charge=charge,
            )
    copied, file_jobs = _finish(store, copies, version)
    return Kept(version_id=version_id, placed=placed, copied=copied, file_jobs=file_jobs)


@dataclass(frozen=True)
class StoredInPlace:
    """What one `store_in_place` call wrote: the version row or not, the pinned map row or
    not, and how many file jobs."""

    written: bool
    mapped: bool
    file_jobs: int = 0


def store_in_place(
    store: DatasetStore,
    *,
    version: Version,
    mapping: PinnedMapping,
    lost: Mapping[FileFormat, RecordedFile] | None = None,
    accepted_blocks: Collection[tuple[str, str]] = (),
) -> StoredInPlace:
    """Store `version`, whose objects are in the working bucket under the names its `files`
    record, unkept, and write `mapping`, in one transaction, as the module docstring states.
    No object is copied or read. `lost` is the `files` of the row in which the caller found
    an object gone. `accepted_blocks` has the (dataset, version) pair of each block the run showed
    the operator who took the frame, so one that a takedown set since then refuses it. Every write
    inserts when absent, so a rerun writes nothing.

    Raises:
        VersionWithdrawn: The `cv_` is withdrawn or replaced. The map row and the pair's v1
            revocation are written first.
        PairRevoked: The v1 pair is withdrawn and the `cv_` is not. Nothing is written.
        DatasetBlocked: The dataset has a block, lifted or not, that is not in
            `accepted_blocks`, and the call would insert, refresh or repair the row. Nothing is
            written.
        VersionExpired: The `cv_` has a row past its `expires_at` with a live `hold`, a name of
            `version.files` has no working-tier registration, or the objects under them are
            too old to give an `expires_at` after the database clock.
        DatasetUnregistered: `spec_registry` does not record `version.dataset_id`.
        MappingConflict: The pinned map has the v1 pair with another target or support.
    """
    version_id = version.version_id
    names = [recorded.object_name for recorded in version.files.values()]
    with store.transaction() as tx:
        v2_versions.lock_retention(tx)
        write_grants.lock_version_writes(tx, [version_id])
        row, withdrawal = v2_versions.lock_version(tx, version_id)
        mapped = pinned_map.insert_pinned_mapping(tx, mapping)
        if (
            not mapped
            and pinned_map.get_pinned_mapping(tx, mapping.old_dataset, mapping.old_version)
            != mapping
        ):
            raise MappingConflict(mapping)
        written = False
        file_jobs = 0
        if withdrawal is not None:
            pinned_map.revoke_pinned_pairs(tx, version_id, reason=withdrawal.reason)
        else:
            refuse_revoked(tx, mapping)
            now = v2_versions.database_now(tx)
            if (
                row is None
                or (row.expires_at is not None and row.expires_at <= now)
                or (lost is not None and row.files == lost)
            ):
                refusal = import_refusal(
                    tx,
                    version.dataset_id,
                    sources=sources_read(version),
                    accepted=accepted_blocks,
                )
                if refusal is not None:
                    raise refusal
            if row is None:
                identity_version = v2_versions.registered_identity_version(tx, version.dataset_id)
                if identity_version is None:
                    raise DatasetUnregistered(version.dataset_id)
                v2_versions.insert_dataset(
                    tx, dataset_id=version.dataset_id, identity_version=identity_version
                )
                written = v2_versions.insert_version(
                    tx, _unkept(version, _stored_expiry(tx, version, names, now=now))
                )
                if not written:
                    row = v2_versions.lock_version(tx, version_id).row
            if row is not None and row.expires_at is not None and row.expires_at <= now:
                if v2_versions.live_holds(tx, version_id):
                    raise VersionExpired(
                        version_id, detail="it is past expires_at with a live hold"
                    )
                stored = _unkept(version, _stored_expiry(tx, version, names, now=now))
                written = v2_versions.refresh_expired_version(tx, stored, expired_by=now)
                if written and row.kept_at is not None:
                    _log_left_behind(row, version)
            elif row is not None and lost is not None and row.kept_at is None and row.files == lost:
                written = v2_versions.replace_build(tx, version, expected=lost)
            if written and row is not None:
                v2_versions.record_version_sources(tx, version_id, [])
                fail_live_file_jobs(tx, version_id=version_id, problem=FILES_REPLACED)
            if written:
                file_jobs = len(
                    insert_file_jobs(tx, dataset=version.dataset_id, version_id=version_id)
                )
    if withdrawal is not None:
        raise VersionWithdrawn(version_id, withdrawal.replaced_by, reason=withdrawal.reason)
    return StoredInPlace(written=written, mapped=mapped, file_jobs=file_jobs)


def _unkept(version: Version, expires_at: datetime) -> Version:
    """`version` as `store_in_place` stores it: unkept, unmarked, expiring at `expires_at`."""
    return replace(
        version, kept_at=None, expires_at=expires_at, released_at=None, delete_marked_at=None
    )


def _stored_expiry(
    tx: Transaction, version: Version, names: Sequence[str], *, now: datetime
) -> datetime:
    """The `expires_at` of `version` stored unkept from working objects under `names`: one
    `VERSION_LIFETIME` on from `now`, capped at `IMPORTED_OBJECT_LIFETIME` after the earliest
    registration of the names.

    Raises:
        VersionExpired: A name has no registration, or the cap is not after `now`.
    """
    registered = write_grants.earliest_registration(tx, version.version_id, "working", names)
    if registered is None:
        raise VersionExpired(
            version.version_id, detail="a working object of its files has no registration"
        )
    expires_at = min(now + VERSION_LIFETIME, registered + IMPORTED_OBJECT_LIFETIME)
    if expires_at <= now:
        raise VersionExpired(
            version.version_id,
            detail=f"its working objects, registered at {registered.isoformat()}, are due for "
            "deletion",
        )
    return expires_at


def _log_left_behind(row: Version, version: Version) -> None:
    """Log at ERROR each pinned object of the kept `row` that `version`'s `files` omit: the
    mark the refresh set deletes it unless a keep clears the mark first."""
    names = {recorded.object_name for recorded in version.files.values()}
    for recorded in row.files.values():
        if recorded.object_name not in names:
            logger.error(
                "storing %s in place leaves %s in the pinned bucket with no row naming it",
                row.version_id,
                recorded.object_name,
            )


def release(store: DatasetStore, *, version_id: str, holder: Holder) -> bool:
    """End `holder`'s `hold` row on `version_id`, and when it was the kept version's last live
    one, start the version's expiry (`v2_versions.end_keep`) unless the version is withdrawn.
    A row ended on a version not yet kept refunds its charge (`v2_versions.release_hold`).
    Return whether the holder had a live `hold` row."""
    with store.transaction() as tx:
        version, withdrawal = v2_versions.lock_version(tx, version_id)
        if version is None:
            return False
        released = v2_versions.release_hold(
            tx, version_id=version_id, holder_kind=holder.kind, holder_id=holder.id
        )
        if released and withdrawal is None:
            v2_versions.end_keep(tx, version_id, lifetime=VERSION_LIFETIME)
    return released


@dataclass(frozen=True)
class HeldVersion:
    """A live `hold` row: its id, its version and its holder."""

    hold_id: int
    version_id: str
    holder: Holder


@dataclass(frozen=True)
class SettledHolds:
    """What one `settle_holds` call did: the `hold` rows it placed and ended, and the versions a
    holder needs that did not get a row because they are unkept, expired or gone. A withdrawn version is
    not among them, since nothing keeps one."""

    placed: int = 0
    ended: int = 0
    refused: tuple[str, ...] = ()


def held_versions(tx: Transaction, holders: Collection[Holder]) -> list[HeldVersion]:
    """The live `hold` rows of `holders`, in the order they were placed."""
    return [
        HeldVersion(hold_id, version_id, Holder(kind, holder_id))
        for hold_id, version_id, kind, holder_id in v2_versions.live_hold_rows(tx, holders)
    ]


def settle_holds(
    tx: Transaction,
    needs: Mapping[Holder, Collection[str]],
    *,
    held: Sequence[HeldVersion] | None = None,
) -> SettledHolds:
    """Bring the live `hold` rows of each holder in `needs` in line with the versions it needs. The
    rows of a holder that `needs` leaves out are not touched.

    A row on a version its holder does not need ends. On a version not yet kept it refunds its
    charge, and a kept version whose last row ends starts its expiry (`v2_versions.end_keeps`). A
    needed version with no row gets one when it is kept, unexpired and not withdrawn, as `keep`
    would place it with nothing to copy.

    `held` is what `held_versions` gave the caller before it locked the versions. Only those rows
    end, so a row placed since stays. Without it this reads the rows before its locks. The version
    rows of both are locked in id order, so a caller that goes on to lock dataset rows locks the
    versions it passes first (`v2_versions.lock_versions`)."""
    rows = held_versions(tx, needs.keys()) if held is None else held
    needed = {holder: frozenset(versions) for holder, versions in needs.items()}
    ending = [
        row for row in rows if row.holder in needed and row.version_id not in needed[row.holder]
    ]
    live = {(row.holder, row.version_id) for row in rows}
    missing = sorted(
        (version_id, holder)
        for holder, versions in needed.items()
        for version_id in versions
        if (holder, version_id) not in live
    )
    if not ending and not missing:
        return SettledHolds()
    v2_versions.lock_versions(
        tx, [*(row.version_id for row in ending), *(version_id for version_id, _ in missing)]
    )
    placed = 0
    refused: list[str] = []
    if missing:
        wanted = sorted({version_id for version_id, _ in missing})
        found = v2_versions.get_versions(tx, wanted)
        withdrawn = {each.version_id for each in v2_versions.withdrawals_of(tx, wanted)}
        now = v2_versions.database_now(tx)
        for version_id, holder in missing:
            if version_id in withdrawn:
                continue
            version = found.get(version_id)
            if (
                version is None
                or version.kept_at is None
                or (version.expires_at is not None and version.expires_at <= now)
            ):
                refused.append(version_id)
                continue
            placed += v2_versions.insert_hold(
                tx, version_id=version_id, holder_kind=holder.kind, holder_id=holder.id
            )
            v2_versions.mark_kept(tx, version_id)
    ended = v2_versions.end_hold_rows(tx, [row.hold_id for row in ending])
    v2_versions.end_keeps(tx, sorted({row.version_id for row in ending}), lifetime=VERSION_LIFETIME)
    return SettledHolds(placed=placed, ended=ended, refused=tuple(dict.fromkeys(refused)))


def recover_keeps(
    store: DatasetStore,
    copies: NamedCopies,
    *,
    older_than: timedelta = KEEP_RETRY_AFTER,
    limit: int = RECOVER_BATCH,
) -> RecoveredKeeps:
    """Finish the keeps of up to `limit` versions with a live `hold` row written more than
    `older_than` ago and no `kept_at`, for the `recover` task. A withdrawn version is left
    alone."""
    with store.transaction() as tx:
        pending = v2_versions.unkept_versions(tx, older_than=older_than, limit=limit)
    finished = expired = failed = 0
    for version_id in pending:
        with store.transaction() as tx:
            version, withdrawal = v2_versions.lock_version(tx, version_id)
        if version is None or withdrawal is not None:
            continue
        try:
            # The file jobs a finished keep wrote again are pending with no dispatch, so a later
            # `recover` run dispatches them once their `updated_at` is older than
            # `dispatch.ENQUEUE_RECOVERY_SECONDS` (`LiveJobStore.recoverable_jobs`).
            _finish(store, copies, version)
        except VersionExpired:
            expired += 1
        except VersionWithdrawn:
            continue
        except KeepUnfinished:
            logger.warning("the keep of version %s failed again", version_id, exc_info=True)
            failed += 1
        else:
            finished += 1
    return RecoveredKeeps(finished=finished, expired=expired, failed=failed)


def lost_files(
    store: DatasetStore, reads: Mapping[Tier, NamedReads], version_id: str
) -> Mapping[FileFormat, RecordedFile] | None:
    """The `files` of the unexpired row a build of `version_id` meets, when an object they name
    is missing from the bucket it is read from (`file_location`), else `None`. Publication then
    replaces them (`publication.publish_version`). It costs one metadata read for each recorded
    file, and none for a version with no row. A tier with no `reads` checks nothing. A failed
    lookup raises, and the build fails as for any other error."""
    with store.transaction() as tx:
        row = v2_versions.get_version(tx, version_id)
        now = v2_versions.database_now(tx)
    if row is None or (row.expires_at is not None and row.expires_at <= now):
        return None
    for file_format in row.files:
        tier, object_name = file_location(row, file_format)
        bucket = reads.get(tier)
        if bucket is not None and not bucket.exists(object_name):
            logger.warning(
                "Datasets version %s: its %s object %s is missing; this build replaces its files",
                version_id,
                file_format,
                object_name,
            )
            return row.files
    return None


def _finish(
    store: DatasetStore, copies: NamedCopies, version: Version
) -> tuple[int, tuple[Job, ...]]:
    """Copy the version's files to the pinned bucket and set `kept_at`. Return how many objects this
    call copied and the live file jobs it wrote again. A prepared file (`jobs.FILE_KINDS`, the xlsx
    and the bundle) whose source object has gone is not copied: the transaction that sets `kept_at`
    removes it from `files` (`v2_versions.forget_file`) and writes its file job again
    (`jobs.insert_file_job`), whose worker copies the file it prepares to the pinned bucket
    (`later_files.record_later_file`). Any other missing source, or an object whose bytes differ
    from `files`, ends the version's live `hold` rows and raises `VersionExpired`. A withdrawal
    found under the last lock ends the version's unkept `hold` rows and raises `VersionWithdrawn`. A
    row whose `files` changed during the copy ends nothing and raises `KeepUnfinished`, as does any
    other failure. With no live `hold` row left, the version's expiry starts
    (`v2_versions.end_keep`). The names are registered in the pinned tier first: a withdrawal of the
    version or an input, met there or as a tombstone under a name, ends the version's unkept `hold`
    rows and raises `VersionWithdrawn`."""
    inputs = sorted(set(version.inputs.values()))
    with store.transaction() as tx:
        grant = write_grants.register(
            tx,
            version.version_id,
            "pinned",
            [recorded.object_name for recorded in version.files.values()],
            inputs=inputs,
        )
        if isinstance(grant, v2_versions.Withdrawal):
            v2_versions.lock_version(tx, version.version_id)
            v2_versions.release_unkept_holds(tx, version.version_id)
    if isinstance(grant, v2_versions.Withdrawal):
        raise _withdrawn(version.version_id, grant)
    try:
        copied, lost = _copy_files(copies, version, grant=grant)
    except (ObjectNameTaken, SourceObjectMissing, CopyDiffers) as exc:
        # A takedown's tombstones take the names of its version's working and pinned objects. A row
        # whose files changed since is judged by its own withdrawal alone: its inputs may have
        # changed with them.
        with store.transaction() as tx:
            row, withdrawal = v2_versions.lock_version(tx, version.version_id)
            moved = row is not None and row.files != version.files
            if withdrawal is None and not moved:
                withdrawal = next(iter(v2_versions.withdrawals_of(tx, inputs)), None)
            unfinished = withdrawal is None and (moved or isinstance(exc, ObjectNameTaken))
            if not unfinished:
                v2_versions.release_unkept_holds(tx, version.version_id)
        if withdrawal is not None:
            raise _withdrawn(version.version_id, withdrawal) from exc
        if unfinished:
            raise KeepUnfinished(version.version_id) from exc
        if isinstance(exc, CopyDiffers):
            logger.error(
                "the keep of version %s found gs://%s/%s holding other bytes than its files "
                "record; its holds end",
                version.version_id,
                exc.bucket,
                exc.object_name,
            )
            detail = f"its object {exc.object_name!r} differs from its recorded size or SHA-256"
        else:
            detail = f"its object {exc.object_name!r} has gone"
        raise VersionExpired(version.version_id, detail=detail) from exc
    except Exception as exc:
        raise KeepUnfinished(version.version_id) from exc
    with store.transaction() as tx:
        row, withdrawal = v2_versions.lock_version(tx, version.version_id)
        if withdrawal is not None:
            v2_versions.release_unkept_holds(tx, version.version_id)
        elif row is not None and row.files == version.files:
            file_jobs: list[Job] = []
            for kind, recorded in lost.items():
                if v2_versions.forget_file(
                    tx, version_id=version.version_id, file_format=kind, file=recorded
                ):
                    job = insert_file_job(
                        tx, dataset=version.dataset_id, version_id=version.version_id, kind=kind
                    )
                    if job is not None:
                        file_jobs.append(job)
            v2_versions.mark_kept(tx, version.version_id)
            v2_versions.end_keep(tx, version.version_id, lifetime=VERSION_LIFETIME)
            return copied, tuple(file_jobs)
    if withdrawal is not None:
        raise VersionWithdrawn(version.version_id, withdrawal.replaced_by, reason=withdrawal.reason)
    # The row's files changed during the copy.
    raise KeepUnfinished(version.version_id)


def _copy_files(
    copies: NamedCopies, version: Version, *, grant: write_grants.WriteGrant
) -> tuple[int, dict[FileKind, RecordedFile]]:
    """Copy the version's files to the pinned bucket through `grant`, up to `_COPIES_AT_ONCE` at
    once, each under a copy of the caller's context, and the prepared files (`jobs.FILE_KINDS`)
    last. Return how many objects this call copied, and the prepared files whose source object has
    gone.

    A failed copy or an interrupt lets none start after it, and every copy that runs ends before
    this returns or raises. The failure raised is an `ObjectNameTaken` where there is one, since
    `_finish` leaves such a keep to `recover` and ends the holds of one that failed otherwise.
    Without one it is the first failure in file order. The phase `copy_files` times the
    copies."""
    stopped = threading.Event()

    def copy(format_: str, recorded: RecordedFile) -> bool:
        if stopped.is_set():
            return False
        try:
            return copies.copy(
                recorded.object_name, grant=grant, size=recorded.bytes, sha256=recorded.sha256
            )
        except BaseException as failed:
            if not _is_lost(format_, failed):
                stopped.set()
            raise

    required_first = sorted(version.files.items(), key=lambda file: file[0] in FILE_KINDS)
    # Leaving the pool's block waits for the copies that run.
    with (
        phase("copy_files"),
        ContextCarryingExecutor(
            max_workers=_COPIES_AT_ONCE, thread_name_prefix="copy-files"
        ) as pool,
    ):
        try:
            copying = {
                format_: pool.submit(copy, format_, recorded)
                for format_, recorded in required_first
            }
            wait(copying.values())
        except BaseException:
            stopped.set()
            raise
    copied = 0
    lost: dict[FileKind, RecordedFile] = {}
    failures: list[BaseException] = []
    for format_, recorded in version.files.items():
        failed = copying[format_].exception()
        if failed is None:
            copied += copying[format_].result()
        elif _is_lost(format_, failed):
            lost[cast("FileKind", format_)] = recorded
        else:
            logger.warning("Copying %s failed", recorded.object_name, exc_info=failed)
            failures.append(failed)
    if failures:
        taken = (failure for failure in failures if isinstance(failure, ObjectNameTaken))
        raise next(taken, failures[0])
    return copied, lost


def _is_lost(format_: str, failed: BaseException) -> bool:
    """Whether `failed` says that the source object of a prepared file has gone, which a keep goes
    on without."""
    return format_ in FILE_KINDS and isinstance(failed, SourceObjectMissing)


def _withdrawn(version_id: str, withdrawal: v2_versions.Withdrawal) -> VersionWithdrawn:
    """`VersionWithdrawn` for `version_id` under `withdrawal`, the version's or an input's. Only the
    version's names a replacement."""
    own = withdrawal.version_id == version_id
    return VersionWithdrawn(
        version_id, withdrawal.replaced_by if own else None, reason=withdrawal.reason
    )


__all__ = [
    "IMPORTED_OBJECT_LIFETIME",
    "RECOVER_BATCH",
    "DatasetBlocked",
    "DatasetUnregistered",
    "HeldVersion",
    "Holder",
    "KeepUnfinished",
    "KeepingDeps",
    "Kept",
    "MappingConflict",
    "PairRevoked",
    "RecoveredKeeps",
    "SettledHolds",
    "StoredInPlace",
    "VersionExpired",
    "VersionRebuilt",
    "VersionUnknown",
    "VersionWithdrawn",
    "file_location",
    "held_versions",
    "import_refusal",
    "is_v2_version",
    "keep",
    "lost_files",
    "recover_keeps",
    "refuse_revoked",
    "release",
    "settle_holds",
    "sources_read",
    "store_in_place",
]
