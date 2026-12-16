"""Keeping a v2 version: one function for every holder.

`keep` runs in three steps. A first transaction locks the version row, refuses a withdrawn or
replaced version (`VersionWithdrawn`) and a version past its `expires_at` (`VersionExpired`),
and inserts the holder's `hold` row. Then the names the version's `files` record are
registered in the pinned tier (`write_grants.register`), under the advisory locks of the
version and its inputs, and every object is copied from the working bucket to the pinned bucket
under the same name, create-only (`NamedCopies.copy`), so a repeat finds each copy and moves no
bytes. A registration that meets a withdrawal of the version or an input, or a copy whose name a
takedown's tombstone took, ends the version's unkept `hold` rows and raises `VersionWithdrawn`. A last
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
only while it records the canonical Parquet the keep read (`v2_versions.lock_built`). A
rebuild that gave the row new files during the copy answers `KeepUnfinished` and ends no `hold`
row, whether the copy finished or found an object gone, and the `recover` task copies the new
ones. The last transaction also marks the version kept only while its `files` are the ones this
keep copied, so a file recorded during the copy is copied by the next keep. A keep whose holder released it during the copy leaves the version kept with no live
`hold` row, so the same transaction starts its expiry as `release` does. That release refunded
the holder's charge, so the copy stands unpaid.

`release` ends a holder's `hold` row. When the last live `hold` row of a kept version ends, the version's
`released_at` is set, its `expires_at` is `VERSION_LIFETIME` on unless it is cited, and its
dataset's `last_used_at` is set (`v2_versions.end_keep`). A withdrawn version's `hold` rows end
and nothing else changes. A `pin` `hold` row, which the datasets pin
door places for a principal (`dfo_apis.datasets.doors.stored.pin`), is permanent until takedown
or the pin migration, as the v1 pin reference it stands for is: no door releases it, so a
version with one does not get an `expires_at` when its other `hold` rows end.

A kept version's files are read from the pinned bucket under the names `files` records
(`file_location`), and an unkept version's from the working bucket.

An in-place keep keeps a version whose files its caller writes to the pinned bucket itself,
under the names its `files` record, so no object is copied. It runs in three steps, and the
claim comes before any object. `claim_in_place` locks the version row, refuses a withdrawn
`cv_`, writes the dataset row when absent and the version row unkept, marked and expired
(`v2_versions.claim_unkept`), and places a `hold` row for each holder, so the delete of the
pinned prefix waits on the row lock and then finds a live `hold` (`expiry`). A kept row with
the same files and no past `expires_at` takes only the `hold` rows. The caller then registers
the names in the pinned tier and writes or verifies each file. `keep_in_place` last sets
`kept_at` (`v2_versions.mark_kept`) while a `hold` row the claim saw is still live, since a
`hold` row that ended once never comes back: no delete ran in between, and every file the
caller placed is there. It writes the pinned map row from the v1 pair when given one
(`pinned_map`) and a `pending` file job for the xlsx and the bundle of a row the claim wrote
or replaced (`jobs.insert_file_jobs`), which the `recover` task dispatches. A claim whose
`hold` rows all ended answers `KeepUnfinished`, and a rerun claims and places again. A rerun
of a finished keep writes nothing. A row of the `cv_` that records other files or no
`kept_at` is kept by `keep`, and `claim_in_place` refuses it, unless the row is past
`expires_at` or the caller found an object of its `files` gone. Then the proven files replace
the row's build (`v2_versions.replace_build`, compared against the files read under the lock),
its source rows go, and its live file jobs fail with `jobs.FILES_REPLACED`. A process that
dies between the steps leaves an unkept, marked, expired row with live `hold` rows: the
`recover` task leaves it, since no working object backs its files, a rerun of the command
finishes it, and once its `hold` rows end the delete removes what was placed.
`datasets-maintenance admin migrate-pins` keeps today's pins through it
(`dfo_apis.maintenance.pin_migration`).

`store_in_place` stores a version whose objects are in the working bucket already, unkept,
with `expires_at` `VERSION_LIFETIME` on, capped at `IMPORTED_OBJECT_LIFETIME` after the
earliest registration of their names, so the row expires before the bucket's lifecycle deletes
an object of it, its file jobs and the pinned map row from the v1 pair,
so a v1 pair a conversation alone cites maps to a v2 version that a later `keep` keeps.
`datasets-maintenance admin backfill-cited-frames` imports such pairs through it
(`dfo_apis.maintenance.cited_frames`).

`DFO_V2_KEEPING` (`keeping_enabled`, default off) sends Presentation's v1 pin and share doors
through `keep` for a v2 version (`dfo_apis.presentation.frames.pins`), read on each pin. On a
v1 miss (`dfo_apis.datasets.serving.builds.frame_record.resolve_frame`), Presentation's frame
loads read a v2 version from its row and files (`dfo_apis.presentation.frames.locate`) and its
releases of a v2 version go through `release`, with the setting on or off, so a v2 frame stays
readable and its `hold` rows end after the setting is turned off.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import NamedTuple

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from dfo_apis.datasets.serving.builds.publication import (
    VERSION_LIFETIME,
    WORKING_OBJECT_LIFETIME,
    fenced_withdrawal,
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
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import pinned_map, v2_versions, write_grants
from dfo_apis.stores.database.pinned_map import PinnedMapping
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.database.v2_versions import (
    FileFormat,
    HoldCharge,
    HolderKind,
    RecordedFile,
    Version,
)
from dfo_data_tools.platform.runtime.flags import lenient_bool

logger = logging.getLogger(__name__)

# The most versions one `recover` run finishes.
RECOVER_BATCH = 100

# How long after a working-tier name's registration a version stored unkept from the object
# under it may serve, as for a published version (`publication.WORKING_OBJECT_LIFETIME`).
IMPORTED_OBJECT_LIFETIME = WORKING_OBJECT_LIFETIME


class _KeepingSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DFO_")

    v2_keeping: bool = False

    @field_validator("v2_keeping", mode="before")
    @classmethod
    def _parse_flag(cls, value: object) -> object:
        return lenient_bool(truthy=frozenset({"1", "true"}), strip=True)(value)


def keeping_enabled() -> bool:
    """Whether `DFO_V2_KEEPING` is on, read on each call. Only `1` and `true` turn it on."""
    return _KeepingSettings().v2_keeping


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


class DatasetUnregistered(LookupError):
    """`spec_registry` does not record the dataset a version would be kept under."""

    def __init__(self, dataset_id: str) -> None:
        super().__init__(f"no registered dataset {dataset_id!r}")
        self.dataset_id = dataset_id


class VersionRebuilt(Exception):
    """A build rewrote the version's build columns after the caller read the row it passed to
    `keep` as `built`: its `build_token` is another. No `hold` row is placed and nothing is
    copied, so the caller can check the rewritten row and keep again."""

    def __init__(self, version_id: str) -> None:
        super().__init__(f"version {version_id!r} was rebuilt since it was read")
        self.version_id = version_id


class VersionStoredOtherwise(Exception):
    """The `cv_` has a row recording other files, or no `kept_at`. `keep` keeps that row from
    its objects."""

    def __init__(self, version_id: str) -> None:
        super().__init__(f"version {version_id!r} is stored with other files or unkept")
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
class Claim:
    """An in-place claim (`claim_in_place`): the version as the caller will keep it, its
    holders, the ids of their live `hold` rows when it committed, the ids of those the claim
    placed, and whether it wrote the version row or replaced the row's build."""

    version: Version
    holders: frozenset[Holder]
    hold_ids: frozenset[int]
    placed_ids: frozenset[int]
    written: bool
    replaced: bool


@dataclass(frozen=True)
class KeptInPlace:
    """What one `keep_in_place` call wrote: the version row or not, how many `hold` rows, the
    pinned map row or not, how many file jobs, and whether it replaced an existing row's
    build."""

    written: bool
    placed: int
    mapped: bool
    file_jobs: int = 0
    replaced: bool = False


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
) -> Kept:
    """Keep `version_id` for `holder`, by the steps the module docstring states, and return
    once the keep is acknowledged.

    `built` is the row the caller read and checked, when it checked one: the first
    transaction locks the row through `v2_versions.lock_built` with its `build_token`, so a keep
    whose row a build rewrote since places no `hold` row and copies nothing.

    `spend` pays for the keep in the first transaction, when that transaction inserts the
    holder's `hold` row on a version with no `kept_at`, and returns the charge, which the same
    transaction records on the row. The payment commits with the `hold` row, and a refusal or
    store failure of that transaction rolls both back. The charge is refunded by whichever
    transaction ends the row while the version is unkept, and stands once the version is
    kept.

    Raises:
        VersionUnknown: No v2 version row has the id.
        VersionRebuilt: `built` is given and a build rewrote the row since.
        VersionWithdrawn: The version is withdrawn or replaced, before or during the copy.
        VersionExpired: The version is past `expires_at`, or an object a read needs has gone.
        KeepUnfinished: A copy failed otherwise. The `hold` row stays for the `recover` task.
        Exception: Whatever `spend` raises, nothing kept, or a store failure of the keep.
    """
    with store.transaction() as tx:
        locked = (
            v2_versions.lock_version(tx, version_id)
            if built is None
            else v2_versions.lock_built(tx, version_id, built.build_token)
        )
        if isinstance(locked, v2_versions.Moved):
            raise VersionRebuilt(version_id)
        version, withdrawal = locked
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


def claim_in_place(
    store: DatasetStore,
    *,
    version: Version,
    holders: Sequence[Holder],
    lost: Mapping[FileFormat, RecordedFile] | None = None,
) -> Claim:
    """Claim `version` for an in-place keep, in one transaction under the version's row lock,
    before any of its files is placed in the pinned bucket, and return the claim. A missing row
    is written with the dataset row when absent, unkept, marked and expired
    (`v2_versions.claim_unkept`), and a `hold` row is placed for each of `holders`. A kept row
    with the same files and no past `expires_at` keeps its `kept_at` and takes the `hold` rows
    (`v2_versions.mark_kept`). Any other row of the `cv_` is unkept, marked and expired the
    same way; one with other files or no `kept_at` first takes `version`'s build when it is past
    `expires_at` by the database clock, or when its `files` are still `lost`, the files in
    which the caller found an object gone (`_replace_lost`).

    Raises:
        ValueError: `holders` is empty, since a kept version with no `hold` would never expire.
        VersionWithdrawn: The `cv_` is withdrawn or replaced.
        VersionStoredOtherwise: The `cv_` has an unexpired row recording other files, or no
            `kept_at`, and its files are not `lost`.
        DatasetUnregistered: `spec_registry` does not record `version.dataset_id`.
    """
    if not holders:
        raise ValueError(f"keeping {version.version_id!r} in place names no holder")
    with store.transaction() as tx:
        row, withdrawal = v2_versions.lock_version(tx, version.version_id)
        if withdrawal is not None:
            raise VersionWithdrawn(
                version.version_id, withdrawal.replaced_by, reason=withdrawal.reason
            )
        now = v2_versions.database_now(tx)
        written = replaced = False
        if row is None:
            identity_version = v2_versions.registered_identity_version(tx, version.dataset_id)
            if identity_version is None:
                raise DatasetUnregistered(version.dataset_id)
            v2_versions.insert_dataset(
                tx, dataset_id=version.dataset_id, identity_version=identity_version
            )
            claimed = replace(
                version, kept_at=None, expires_at=now, released_at=None, delete_marked_at=now
            )
            written = v2_versions.insert_version(tx, claimed)
            if not written:
                row = v2_versions.lock_version(tx, version.version_id).row
        if not written and (row is None or row.kept_at is None or row.files != version.files):
            if row is None or not _replace_lost(tx, row, version, lost=lost):
                raise VersionStoredOtherwise(version.version_id)
            replaced = True
        kept = (
            row is not None
            and not replaced
            and row.kept_at is not None
            and (row.expires_at is None or row.expires_at > now)
        )
        before = _hold_ids(tx, version.version_id, holders)
        for holder in holders:
            v2_versions.insert_hold(
                tx, version_id=version.version_id, holder_kind=holder.kind, holder_id=holder.id
            )
        if kept:
            v2_versions.mark_kept(tx, version.version_id)
        else:
            v2_versions.claim_unkept(tx, version.version_id)
        hold_ids = _hold_ids(tx, version.version_id, holders)
    return Claim(
        version=version,
        holders=frozenset(holders),
        hold_ids=hold_ids,
        placed_ids=hold_ids - before,
        written=written,
        replaced=replaced,
    )


def _hold_ids(tx: Transaction, version_id: str, holders: Sequence[Holder]) -> frozenset[int]:
    """The ids of the live `hold` rows `holders` have on the version."""
    wanted = set(holders)
    return frozenset(
        hold.hold_id
        for hold in v2_versions.live_holds(tx, version_id)
        if Holder(kind=hold.holder_kind, id=hold.holder_id) in wanted
    )


def end_claim(store: DatasetStore, claim: Claim) -> int:
    """End `claim`, for a caller whose placement failed for good, and return how many `hold`
    rows it ended. On a row the claim left unkept (`v2_versions.is_claimed`), every live `hold`
    of the claim's holders ends, an earlier interrupted claim's included, so the delete removes
    what the placements wrote. On a kept row only the `hold` rows this claim placed end, and
    when none is left the version's expiry starts again (`v2_versions.end_keep`), as
    `release` does."""
    version_id = claim.version.version_id
    with store.transaction() as tx:
        if v2_versions.lock_version(tx, version_id).row is None:
            return 0
        if v2_versions.is_claimed(tx, version_id):
            return v2_versions.release_holds(tx, _hold_ids(tx, version_id, tuple(claim.holders)))
        ended = v2_versions.release_holds(tx, claim.placed_ids)
        v2_versions.end_keep(tx, version_id, lifetime=VERSION_LIFETIME)
        return ended


def release_claims(store: DatasetStore, version_id: str, holders: Collection[Holder]) -> int:
    """End the live `hold` rows of `holders` on a version an in-place claim still holds
    (`v2_versions.is_claimed`), for holders that no longer need it, and return how many it
    ended. A version kept since, or no longer claimed, stays as it is."""
    with store.transaction() as tx:
        if v2_versions.lock_version(tx, version_id).row is None:
            return 0
        if not v2_versions.is_claimed(tx, version_id):
            return 0
        return v2_versions.release_holds(tx, _hold_ids(tx, version_id, tuple(holders)))


def keep_in_place(
    store: DatasetStore, *, claim: Claim, mapping: PinnedMapping | None = None
) -> KeptInPlace:
    """Finish the in-place keep `claim` started, once the caller has written or verified each
    of its files in the pinned bucket, in one transaction: set `kept_at` and clear the mark
    (`v2_versions.mark_kept`), write `mapping`, and write a `pending` file job for the xlsx and
    the bundle of a row the claim wrote or replaced (`jobs.insert_file_jobs`). It does so only
    while one `hold` row the claim saw is still live: that row was live from the claim on, so
    no delete of the pinned prefix ran since (`v2_versions._DELETABLE`). A rerun writes
    nothing.

    Raises:
        VersionWithdrawn: The `cv_` was withdrawn since the claim. Its unkept `hold` rows end.
        KeepUnfinished: Every `hold` row the claim saw has ended, or the row records other
            files. A rerun claims and places again.
        MappingConflict: The pinned map has the v1 pair with another target or support.
    """
    version = claim.version
    with store.transaction() as tx:
        row, withdrawal = v2_versions.lock_version(tx, version.version_id)
        if withdrawal is not None:
            v2_versions.release_unkept_holds(tx, version.version_id)
        else:
            live = {hold.hold_id for hold in v2_versions.live_holds(tx, version.version_id)}
            if row is None or row.files != version.files or not claim.hold_ids & live:
                raise KeepUnfinished(version.version_id)
            v2_versions.mark_kept(tx, version.version_id)
            file_jobs = 0
            if claim.written or claim.replaced:
                file_jobs = len(
                    insert_file_jobs(tx, dataset=version.dataset_id, version_id=version.version_id)
                )
            mapped = mapping is not None and pinned_map.insert_pinned_mapping(tx, mapping)
            if (
                mapping is not None
                and not mapped
                and pinned_map.get_pinned_mapping(tx, mapping.old_dataset, mapping.old_version)
                != mapping
            ):
                raise MappingConflict(mapping)
    if withdrawal is not None:
        raise VersionWithdrawn(version.version_id, withdrawal.replaced_by, reason=withdrawal.reason)
    return KeptInPlace(
        written=claim.written,
        placed=len(claim.placed_ids),
        mapped=mapped,
        file_jobs=file_jobs,
        replaced=claim.replaced,
    )


@dataclass(frozen=True)
class StoredInPlace:
    """What one `store_in_place` call wrote: the version row or not, the pinned map row or
    not, and how many file jobs."""

    written: bool
    mapped: bool
    file_jobs: int = 0


def store_in_place(
    store: DatasetStore, *, version: Version, mapping: PinnedMapping
) -> StoredInPlace:
    """Store `version`, whose objects are in the working bucket under the names its `files`
    record, unkept, and write `mapping`, in one transaction. No object is copied or read. The
    dataset row is written when absent, and the version row as given with no `kept_at` and
    `expires_at` `VERSION_LIFETIME` on by the database clock, with a `pending` file job for
    each prepared file (`jobs.insert_file_jobs`), so a later `keep` copies it to the pinned
    bucket as it copies a build. The working bucket's lifecycle deletes an object
    `expiry.WORKING_LIFECYCLE_AGE` after its creation, so `expires_at` is at most
    `IMPORTED_OBJECT_LIFETIME` after the earliest registration of those names in the working
    tier (`write_grants.earliest_registration`), which no object under them predates. An
    unkept row of the same `cv_` past its `expires_at`, with no live `hold`, takes `version`'s
    build and a fresh `expires_at` the same way (`_replace_lost`). An unexpired row of the same
    `cv_`, kept or not, takes only the map row. Every write inserts when absent, so a rerun
    writes nothing.

    Raises:
        VersionWithdrawn: The `cv_` is withdrawn or replaced.
        VersionExpired: The `cv_` has an unkept row past its `expires_at` with a live `hold`,
            a name of `version.files` has no working-tier registration, or the objects under
            them are too old to give an `expires_at` after the database clock.
        DatasetUnregistered: `spec_registry` does not record `version.dataset_id`.
        MappingConflict: The pinned map has the v1 pair with another target or support.
    """
    names = [recorded.object_name for recorded in version.files.values()]
    with store.transaction() as tx:
        row, withdrawal = v2_versions.lock_version(tx, version.version_id)
        if withdrawal is not None:
            raise VersionWithdrawn(
                version.version_id, withdrawal.replaced_by, reason=withdrawal.reason
            )
        now = v2_versions.database_now(tx)
        written = False
        file_jobs = 0
        if row is None or _unkept_and_expired(row, now=now):
            expires_at = _stored_expiry(tx, version, names, now=now)
            stored = replace(
                version,
                kept_at=None,
                expires_at=expires_at,
                released_at=None,
                delete_marked_at=None,
            )
        if row is None:
            identity_version = v2_versions.registered_identity_version(tx, version.dataset_id)
            if identity_version is None:
                raise DatasetUnregistered(version.dataset_id)
            v2_versions.insert_dataset(
                tx, dataset_id=version.dataset_id, identity_version=identity_version
            )
            written = v2_versions.insert_version(tx, stored)
            if written:
                file_jobs = len(
                    insert_file_jobs(tx, dataset=version.dataset_id, version_id=version.version_id)
                )
            else:
                row = v2_versions.lock_version(tx, version.version_id).row
        if not written and row is not None and _unkept_and_expired(row, now=now):
            if v2_versions.live_holds(tx, version.version_id) or not _replace_lost(
                tx, row, stored, lost=None
            ):
                raise VersionExpired(version.version_id, detail="its unkept row is past expires_at")
            v2_versions.set_unkept_expiry(tx, version.version_id, expires_at)
            written = True
            file_jobs = len(
                insert_file_jobs(tx, dataset=version.dataset_id, version_id=version.version_id)
            )
        mapped = pinned_map.insert_pinned_mapping(tx, mapping)
        if (
            not mapped
            and pinned_map.get_pinned_mapping(tx, mapping.old_dataset, mapping.old_version)
            != mapping
        ):
            raise MappingConflict(mapping)
    return StoredInPlace(written=written, mapped=mapped, file_jobs=file_jobs)


def _unkept_and_expired(row: Version, *, now: datetime) -> bool:
    return row.kept_at is None and row.expires_at is not None and row.expires_at <= now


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


def _replace_lost(
    tx: Transaction,
    row: Version,
    version: Version,
    *,
    lost: Mapping[FileFormat, RecordedFile] | None,
) -> bool:
    """Write `version`'s build onto the locked `row` of the same `cv_` when the row is past
    `expires_at` or its `files` are still `lost`, compared and set in one statement
    (`v2_versions.replace_build`). Its source rows go, since no release built the proven
    files, and its live file jobs, which read the replaced CSV, fail with
    `jobs.FILES_REPLACED`. A kept row's objects that its new `files` omit are logged at
    ERROR. Return whether it did."""
    now = v2_versions.database_now(tx)
    expired = row.expires_at is not None and row.expires_at <= now
    if not expired and (lost is None or row.files != lost):
        return False
    if not v2_versions.replace_build(tx, version, expected=row.files, expired=True):
        return False
    v2_versions.record_version_sources(tx, version.version_id, [])
    fail_live_file_jobs(tx, version_id=version.version_id, problem=FILES_REPLACED)
    if row.kept_at is not None:
        names = {recorded.object_name for recorded in version.files.values()}
        for recorded in row.files.values():
            if recorded.object_name not in names:
                logger.error(
                    "keeping %s in place leaves %s in the pinned bucket with no row naming it",
                    row.version_id,
                    recorded.object_name,
                )
    return True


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


def file_location(version: Version, format_: FileFormat) -> tuple[Tier, str]:
    """The bucket tier and object name to read the version's `format_` file from: the pinned
    bucket for a kept version, else the working bucket, under the name `files` records.

    Raises:
        KeyError: The version has no `format_` file.
    """
    tier = Tier.pinned if version.kept_at is not None else Tier.working
    return tier, version.files[format_].object_name


def _finish(
    store: DatasetStore, copies: NamedCopies, version: Version
) -> tuple[int, tuple[Job, ...]]:
    """Copy the version's files to the pinned bucket and set `kept_at`. Return how many objects
    this call copied and the live file jobs it wrote again. A prepared file (`jobs.FILE_KINDS`, the xlsx and the bundle) whose source
    object has gone is not copied: the transaction that sets `kept_at` removes it from `files`
    (`v2_versions.forget_file`) and writes its file job again (`jobs.insert_file_job`), whose
    worker copies the file it prepares to the pinned bucket (`later_files.record_later_file`).
    Any other missing source, or an object whose bytes differ from `files`, ends the version's
    live `hold` rows and raises `VersionExpired`. A withdrawal found under the last lock ends the
    version's unkept `hold` rows and raises `VersionWithdrawn`. A row whose build
    another build replaced during the copy (`v2_versions.lock_built`) ends nothing and raises
    `KeepUnfinished`, as do a row whose `files` changed otherwise and any other failure. With
    no live `hold` row left, the version's expiry starts (`v2_versions.end_keep`). The names are
    registered in the pinned tier first: a withdrawal of the version or an input, met there or
    as a tombstone under a name, ends the version's unkept `hold` rows and raises
    `VersionWithdrawn`."""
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
            v2_versions.release_unkept_holds(tx, version.version_id)
    if isinstance(grant, v2_versions.Withdrawal):
        raise _withdrawn(version.version_id, grant)
    copied = 0
    lost: dict[FileKind, RecordedFile] = {}
    try:
        for format_, recorded in version.files.items():
            try:
                copied += copies.copy(
                    recorded.object_name, grant=grant, size=recorded.bytes, sha256=recorded.sha256
                )
            except SourceObjectMissing:
                if format_ not in FILE_KINDS:
                    raise
                lost[format_] = recorded
    except ObjectNameTaken as exc:
        withdrawal = fenced_withdrawal(store, version.version_id, inputs=inputs)
        if withdrawal is None:
            raise KeepUnfinished(version.version_id) from exc
        with store.transaction() as tx:
            v2_versions.release_unkept_holds(tx, version.version_id)
        raise _withdrawn(version.version_id, withdrawal) from exc
    except (SourceObjectMissing, CopyDiffers) as exc:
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
        with store.transaction() as tx:
            locked = v2_versions.lock_built(tx, version.version_id, version.build_token)
            moved = isinstance(locked, v2_versions.Moved)
            if not moved and locked.row is not None:
                v2_versions.release_unkept_holds(tx, version.version_id)
        if moved:
            raise KeepUnfinished(version.version_id) from exc
        raise VersionExpired(version.version_id, detail=detail) from exc
    except Exception as exc:
        raise KeepUnfinished(version.version_id) from exc
    with store.transaction() as tx:
        locked = v2_versions.lock_built(tx, version.version_id, version.build_token)
        withdrawal = locked.withdrawal
        if withdrawal is not None:
            v2_versions.release_unkept_holds(tx, version.version_id)
        elif (
            not isinstance(locked, v2_versions.Moved)
            and locked.row is not None
            and locked.row.files == version.files
        ):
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
    # A rebuild gave the expired row other files during the copy.
    raise KeepUnfinished(version.version_id)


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
    "Claim",
    "DatasetUnregistered",
    "Holder",
    "KeepUnfinished",
    "KeepingDeps",
    "Kept",
    "KeptInPlace",
    "MappingConflict",
    "RecoveredKeeps",
    "StoredInPlace",
    "VersionExpired",
    "VersionRebuilt",
    "VersionStoredOtherwise",
    "VersionUnknown",
    "VersionWithdrawn",
    "claim_in_place",
    "end_claim",
    "file_location",
    "is_v2_version",
    "keep",
    "keep_in_place",
    "keeping_enabled",
    "recover_keeps",
    "release",
    "release_claims",
    "store_in_place",
]
