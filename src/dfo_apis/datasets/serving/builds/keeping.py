"""Keeping a v2 version: one function for every holder.

`keep` runs in three steps. A first transaction locks the version row, refuses a withdrawn or
replaced version (`VersionWithdrawn`) and a version past its `expires_at` (`VersionExpired`),
and inserts the holder's `hold` row. Then every object the
version's `files` names is copied from the working bucket to the pinned bucket under the same
name, create-only (`NamedCopies.copy`), so a repeat finds each copy and moves no bytes. A last
transaction sets `kept_at`, clears `delete_marked_at`, so a keep placed between the two passes
of the pinned delete wins (`expiry`), and, while a `hold` row is live, clears `expires_at` and
`released_at` (`v2_versions.mark_kept`). The keep is acknowledged only when `keep` returns, after the objects
are in the pinned bucket and `kept_at` is set. A version kept before skips the copy.
The first transaction pays for the keep through its caller's `spend` (the pin budgets, through
`retention_admission.spend_keep_units`) when it inserts the holder's `hold` row on a version with
no `kept_at`. The `hold_live` unique index admits one live row per holder and version, so one
call pays and the charge commits with the row: a retry by the same holder, and a keep of a
version kept already, pay nothing. The paying call gives the payment back when its copy finds
the version gone (`VersionExpired`) or withdrawn (`VersionWithdrawn`).

Each transaction reads the version's withdrawal under its row lock (`v2_versions.lock_version`),
the lock takedown takes while it writes the withdrawal. A last transaction that finds one
records nothing: it ends the version's unkept `hold` rows and raises `VersionWithdrawn`. The
objects the copy placed in the pinned bucket stay for takedown's reconcile to delete. When the
keep commits first, takedown finds the version kept and deletes its objects from both buckets.

A process that dies between the steps leaves a `hold` row on a version with no `kept_at`. The
`recover` task (`recover_keeps`) finishes such a keep once its oldest `hold` row is
`KEEP_RETRY_AFTER` old. A source object that has gone, or a source or pinned object whose bytes
differ from what `files` records (`CopyDiffers`, logged at ERROR), answers `VersionExpired`, and
the `hold` rows waiting on that version end, so no keep of it is ever acknowledged. Any other copy
failure leaves the `hold` row for the `recover` task (`KeepUnfinished`). The `recover` task leaves
a withdrawn version alone, so it copies nothing of it. The last transaction marks the version
kept only while its row still records the files this keep copied: a rebuild that gave the
expired row new files during the copy answers `KeepUnfinished`, and the `recover` task copies the
new ones. A keep whose holder released it during the copy leaves the version kept with no live
`hold` row, so the same transaction starts its expiry as `release` does.

`release` ends a holder's `hold` row. When the last live `hold` row of a kept version ends, the version's
`released_at` is set, its `expires_at` is `VERSION_LIFETIME` on unless it is cited, and its
dataset's `last_used_at` is set (`v2_versions.end_keep`). A withdrawn version's `hold` rows end
and nothing else changes. A `pin` `hold` row, which the datasets pin
door places for a principal (`dfo_apis.datasets.doors.stored.pin`), is permanent until takedown
or the pin migration, as the v1 pin reference it stands for is: no door releases it, so a
version with one does not get an `expires_at` when its other `hold` rows end.

A kept version's files are read from the pinned bucket under the names `files` records
(`file_location`), and an unkept version's from the working bucket.

`DFO_V2_KEEPING` (`keeping_enabled`, default off) sends Presentation's v1 pin and share doors
through `keep` for a v2 version (`dfo_apis.presentation.frames.pins`), read on each pin. Once any
v2 version exists (`dfo_apis.stores.database.v2_state.v2_state_exists`), Presentation's frame
loads read a v2 version from its row and files (`dfo_apis.presentation.frames.locate`) and its
releases of a v2 version go through `release`, with the setting on or off, so a v2 frame stays
readable and its `hold` rows end after the setting is turned off.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import timedelta
from typing import NamedTuple

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from dfo_apis.datasets.serving.builds.publication import VERSION_LIFETIME
from dfo_apis.datasets.serving.operations.jobs import KEEP_RETRY_AFTER
from dfo_apis.stores.artifacts.named import (
    CopyDiffers,
    NamedCopies,
    NamedReads,
    SourceObjectMissing,
)
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.database.v2_versions import FileFormat, HolderKind, Version
from dfo_data_tools.platform.runtime.flags import lenient_bool

logger = logging.getLogger(__name__)

# The most versions one `recover` run finishes.
RECOVER_BATCH = 100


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
    """An acknowledged keep. `placed` says whether this call wrote the holder's `hold` row, and
    `copied` how many objects this call copied to the pinned bucket."""

    version_id: str
    placed: bool
    copied: int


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
    spend: Callable[[Transaction], Callable[[], None]] | None = None,
) -> Kept:
    """Keep `version_id` for `holder`, by the steps the module docstring states, and return
    once the keep is acknowledged.

    `spend` pays for the keep in the first transaction, when that transaction inserts the
    holder's `hold` row on a version with no `kept_at`, and returns the function that gives the
    payment back. The payment commits with the `hold` row, and a refusal or store failure of
    that transaction rolls both back. The payment comes back only when the copy then finds the
    version gone or withdrawn, and stays when the keep finishes or is left unfinished for the
    `recover` task.

    Raises:
        VersionUnknown: No v2 version row has the id.
        VersionWithdrawn: The version is withdrawn or replaced, before or during the copy.
        VersionExpired: The version is past `expires_at`, or an object it names has gone.
        KeepUnfinished: A copy failed otherwise. The `hold` row stays for the `recover` task.
        Exception: Whatever `spend` raises, nothing kept, or a store failure of the keep.
    """
    with store.transaction() as tx:
        version, withdrawal = v2_versions.lock_version(tx, version_id)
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
        refund = spend(tx) if spend is not None and placed else None
    try:
        copied = _finish(store, copies, version)
    except (VersionExpired, VersionWithdrawn):
        if refund is not None:
            refund()
        raise
    return Kept(version_id=version_id, placed=placed, copied=copied)


def release(store: DatasetStore, *, version_id: str, holder: Holder) -> bool:
    """End `holder`'s `hold` row on `version_id`, and when it was the kept version's last live
    one, start the version's expiry (`v2_versions.end_keep`) unless the version is withdrawn.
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


def _finish(store: DatasetStore, copies: NamedCopies, version: Version) -> int:
    """Copy the version's files to the pinned bucket and set `kept_at`. Return how many objects
    this call copied. A missing source, or an object whose bytes differ from `files`, ends the
    version's live `hold` rows and raises `VersionExpired`. A withdrawal found under the last lock
    ends the version's unkept `hold` rows and raises `VersionWithdrawn`. A row whose `files`
    changed during the copy, and any other failure, raise `KeepUnfinished`. With no live `hold`
    row left, the version's expiry starts (`v2_versions.end_keep`)."""
    copied = 0
    try:
        for recorded in version.files.values():
            copied += copies.copy(recorded.object_name, size=recorded.bytes, sha256=recorded.sha256)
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
            if v2_versions.lock_version(tx, version.version_id).row is not None:
                v2_versions.release_unkept_holds(tx, version.version_id)
        raise VersionExpired(version.version_id, detail=detail) from exc
    except Exception as exc:
        raise KeepUnfinished(version.version_id) from exc
    with store.transaction() as tx:
        current, withdrawal = v2_versions.lock_version(tx, version.version_id)
        if withdrawal is not None:
            v2_versions.release_unkept_holds(tx, version.version_id)
        elif current is not None and current.files == version.files:
            v2_versions.mark_kept(tx, version.version_id)
            v2_versions.end_keep(tx, version.version_id, lifetime=VERSION_LIFETIME)
            return copied
    if withdrawal is not None:
        raise VersionWithdrawn(version.version_id, withdrawal.replaced_by, reason=withdrawal.reason)
    # A rebuild gave the expired row other files during the copy.
    raise KeepUnfinished(version.version_id)


__all__ = [
    "RECOVER_BATCH",
    "Holder",
    "KeepUnfinished",
    "KeepingDeps",
    "Kept",
    "RecoveredKeeps",
    "VersionExpired",
    "VersionUnknown",
    "VersionWithdrawn",
    "file_location",
    "is_v2_version",
    "keep",
    "keeping_enabled",
    "recover_keeps",
    "release",
]
