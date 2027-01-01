"""Keeping a v2 version: one function for every holder.

`keep` places a `hold` row, copies the version's files from the working bucket to the pinned bucket,
then sets `kept_at`. It is acknowledged only when it returns. The `recover` task finishes a keep
whose process died between the steps. Each transaction reads the withdrawal under the version's row
lock, which takedown takes while it writes one.

A holder pays when its `hold` row is inserted on an unkept version, and whatever transaction ends
the row while the version is unkept refunds it, so no refund depends on a live process. A `pin`
`hold` row is permanent until takedown or the pin migration.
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
    log_orphaned_pinned,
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

_COPIES_AT_ONCE = 4
RECOVER_BATCH = 100

# As for a published version.
IMPORTED_OBJECT_LIFETIME = WORKING_OBJECT_LIFETIME


class Holder(NamedTuple):
    """What keeps a version."""

    kind: HolderKind
    id: str


class VersionUnknown(LookupError):
    def __init__(self, version_id: str) -> None:
        super().__init__(f"no v2 version {version_id!r}")
        self.version_id = version_id


class VersionExpired(Exception):
    """The version cannot be kept: it is past `expires_at`, or an object its `files` names has gone
    from the working bucket.
    """

    def __init__(self, version_id: str, *, detail: str) -> None:
        super().__init__(f"version {version_id!r} expired: {detail}")
        self.version_id = version_id
        self.detail = detail


class VersionWithdrawn(Exception):
    """The version is withdrawn or replaced, so no keep of it is made."""

    def __init__(
        self, version_id: str, replaced_by: str | None, *, reason: str | None = None
    ) -> None:
        super().__init__(f"version {version_id!r} is withdrawn")
        self.version_id = version_id
        self.replaced_by = replaced_by
        self.reason = reason


class PairRevoked(Exception):
    """The v1 pair is withdrawn and its v2 version is not, so mapping it would serve the pair's rows
    again.
    """

    def __init__(self, mapping: PinnedMapping) -> None:
        super().__init__(f"{mapping.old_dataset}@{mapping.old_version} is revoked")
        self.mapping = mapping


def refuse_revoked(tx: Transaction, mapping: PinnedMapping) -> None:
    """Raise `PairRevoked` when the v1 pair is withdrawn. The caller must hold the retention lock,
    so that a takedown commits wholly before or after.
    """
    if pinned_map.withdrawn_references(tx, {(mapping.old_dataset, mapping.old_version)}):
        raise PairRevoked(mapping)


class DatasetBlocked(Exception):
    """Takedowns blocked the dataset, one it derives from or one of the same content, so an import
    of a new version writes nothing. A lifted block counts too. `blocks` has every one.
    """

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
        return frozenset((block.dataset_id, block.version_id) for block in self.blocks)

    @property
    def fields(self) -> dict[str, object]:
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
    """What refuses an import of a new version of `dataset_id`, `None` when `accepted` has the pair
    of every block.
    """
    refusal = DatasetBlocked(dataset_id, import_blocks(tx, dataset_id, sources=sources))
    return refusal if refusal.pairs.difference(accepted) else None


def sources_read(version: Version) -> list[str]:
    trace = version.record.trace
    return [] if trace is None else source_refs_of(trace)


class DatasetUnregistered(LookupError):
    def __init__(self, dataset_id: str) -> None:
        super().__init__(f"no registered dataset {dataset_id!r}")
        self.dataset_id = dataset_id


class VersionRebuilt(Exception):
    """The row's `files` changed since the caller read it. Nothing is held or copied, so the caller
    can check the new row and keep again.
    """

    def __init__(self, version_id: str) -> None:
        super().__init__(f"the files of version {version_id!r} changed since it was read")
        self.version_id = version_id


class MappingConflict(Exception):
    def __init__(self, mapping: PinnedMapping) -> None:
        super().__init__(
            f"the pinned map has {mapping.old_dataset}@{mapping.old_version} "
            "with another target or support"
        )
        self.mapping = mapping


class KeepUnfinished(RuntimeError):
    """A copy failed for a reason other than a missing source. The `hold` row stays for a retry."""

    def __init__(self, version_id: str) -> None:
        super().__init__(f"the keep of version {version_id!r} did not finish")
        self.version_id = version_id


@dataclass(frozen=True)
class KeepingDeps:
    """What `keep` and `release` run on."""

    store: DatasetStore
    copies: NamedCopies
    objects: Mapping[Tier, NamedReads]


@dataclass(frozen=True)
class Kept:
    """An acknowledged keep. `file_jobs` are the jobs written for prepared files found gone, which
    the caller or the `recover` task must dispatch.
    """

    version_id: str
    placed: bool
    copied: int
    file_jobs: tuple[Job, ...] = ()


@dataclass(frozen=True)
class RecoveredKeeps:
    finished: int
    expired: int
    failed: int


def is_v2_version(store: DatasetStore, *, dataset_id: str, version_id: str) -> bool:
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
    """Keep `version_id` for `holder` and return once the keep is acknowledged.

    `built` is the row the caller checked. `before_hold` must take any caller locks before the
    version lock. A keep cut by the request's deadline leaves the `hold` row for `recover`.

    Raises VersionUnknown, VersionRebuilt, VersionWithdrawn, VersionExpired, KeepUnfinished,
    `DeadlinePassed`, and whatever `spend` raises.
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
    """Store `version`, staged in the working bucket, unkept and write `mapping`, in one
    transaction. Writes insert when absent, so a rerun writes nothing. `accepted_blocks` is what
    the operator was shown, so a block set since then refuses the frame.

    Raises:
        VersionWithdrawn: the map row and the pair's v1 revocation are written first.
        PairRevoked, DatasetBlocked, VersionExpired, DatasetUnregistered, MappingConflict:
            nothing is written.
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
                    log_orphaned_pinned(row, kept=version.files)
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
    return replace(
        version, kept_at=None, expires_at=expires_at, released_at=None, delete_marked_at=None
    )


def _stored_expiry(
    tx: Transaction, version: Version, names: Sequence[str], *, now: datetime
) -> datetime:
    """`expires_at` for a version stored unkept, capped so that the row expires before the bucket's
    lifecycle deletes an object of it.

    Raises:
        VersionExpired: a name has no registration, or the cap is not after `now`.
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


def release(store: DatasetStore, *, version_id: str, holder: Holder) -> bool:
    """End `holder`'s `hold` row and return whether it had a live one. The last one to end on a kept
    version starts its expiry.
    """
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
    hold_id: int
    version_id: str
    holder: Holder


@dataclass(frozen=True)
class SettledHolds:
    """What one `settle_holds` call did. `refused` versions got no row as they are unkept, expired
    or gone; withdrawn ones are left out.
    """

    placed: int = 0
    ended: int = 0
    refused: tuple[str, ...] = ()


def held_versions(tx: Transaction, holders: Collection[Holder]) -> list[HeldVersion]:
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
    """Bring the `hold` rows of each holder in `needs` in line with the versions it needs. It copies
    nothing, so only a kept version gets a new row.

    `held` is what the caller read before locking versions: only those rows end, so one placed since
    stays. Version rows are locked in id order, so a caller that goes on to lock dataset rows must
    lock its versions first.
    """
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
    """Finish stale keeps that have a live `hold` row and no `kept_at`. A withdrawn version is left
    alone.
    """
    with store.transaction() as tx:
        pending = v2_versions.unkept_versions(tx, older_than=older_than, limit=limit)
    finished = expired = failed = 0
    for version_id in pending:
        with store.transaction() as tx:
            version, withdrawal = v2_versions.lock_version(tx, version_id)
        if version is None or withdrawal is not None:
            continue
        try:
            # A later run dispatches the file jobs that a finished keep wrote again.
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
    """The `files` of an unexpired row when an object they name is missing from its bucket, so that
    publication replaces them.
    """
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
    """Copy the version's files to the pinned bucket and set `kept_at`. Return how many were copied
    and the file jobs written again.

    A prepared file whose source has gone is dropped and its job written again, as reading the frame
    does not need it. Any other missing or differing object ends the `hold` rows and raises
    `VersionExpired`; other failures raise `KeepUnfinished`. Names are registered first, so a
    withdrawal is met there or as a tombstone.
    """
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
        # A row whose files changed since is judged by its own withdrawal alone, as its inputs may
        # have changed with them.
        with store.transaction() as tx:
            row, withdrawal = v2_versions.lock_version(tx, version.version_id)
            moved = row is not None and row.files != version.files
            if withdrawal is None and not moved:
                withdrawal = next(iter(v2_versions.withdrawals_of(tx, inputs)), None)
            unfinished = withdrawal is None and isinstance(exc, ObjectNameTaken)
            again = row if moved and withdrawal is None else None
            if again is None and not unfinished:
                v2_versions.release_unkept_holds(tx, version.version_id)
        if withdrawal is not None:
            raise _withdrawn(version.version_id, withdrawal) from exc
        if again is not None:
            return _finish(store, copies, again)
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
    if row is None:
        raise KeepUnfinished(version.version_id)
    more, file_jobs_again = _finish(store, copies, row)
    return copied + more, file_jobs_again


def _copy_files(
    copies: NamedCopies, version: Version, *, grant: write_grants.WriteGrant
) -> tuple[int, dict[FileKind, RecordedFile]]:
    """Copy the version's files, the prepared files last.

    Every running copy ends before this returns or raises. An `ObjectNameTaken` is raised first,
    since `_finish` leaves that keep to `recover` and ends the holds of any other failure.
    """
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
    return format_ in FILE_KINDS and isinstance(failed, SourceObjectMissing)


def _withdrawn(version_id: str, withdrawal: v2_versions.Withdrawal) -> VersionWithdrawn:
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
