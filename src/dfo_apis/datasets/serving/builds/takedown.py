"""Taking a v2 version down, and every version derived from it (`datasets-maintenance admin
takedown`), completing a takedown cut short, and proving a version's objects are tombstones
(`recover`).

`take_down` runs in two parts.

1. The walk, one transaction per version, so each keeps that version's locks alone and none
   can join a lock cycle with a publication, which locks its inputs in id order and then
   its row. Each transaction takes the version's write lock (`write_grants.lock_version_writes`),
   the advisory lock every writer takes to register the names it writes, then its row lock
   (`v2_versions.lock_version`), and inserts the `withdrawal` row. A registration that
   committed first is one the second part finds. One that comes second reads the withdrawal
   and registers nothing. So the names a withdrawn version can ever have are closed when its
   withdrawal commits.

   The named version's transaction decides: when the insert wrote nothing, the run
   goes on only when the stored `replaced_by` equals the run's, and refuses (`TakedownRefused`)
   naming the stored one otherwise. A concurrent run waits on the locks or the unique key and
   compares against the committed row. The run that inserts the row checks the replacement,
   locked `FOR SHARE`: it must have a version row, no withdrawal, and not be derived from the
   named version, since each would send `next` to a `404` or a `410`. A run that finds the row
   stored skips that check, so a replacement withdrawn since does not block a rerun. A `cv_`
   with neither a version row nor a withdrawal is refused, and a refused run writes nothing.

   Each transaction writes the version's `withdrawal` row (with `replaced_by` on the named
   version alone), marks stale every dataset whose `latest_version` it is when the row is new,
   writes the v1 revocation of each v1 pair the pinned map maps to the version
   (`pinned_map.revoke_pinned_pairs`), ends every live `hold` row of a version with no
   `kept_at`, so no keep of it finishes, and fails every live file job of the version with the
   `410` a build of it fails with (`jobs.fail_live_file_jobs`). It then reads the versions
   whose `inputs` name it, which the walk visits next, each in a separate transaction. Under READ
   COMMITTED a derived publication that took `FOR SHARE` on the input first has committed and
   is found, and one that comes later waits and reads the withdrawal. `latest_version` stays:
   route 8 builds a stale dataset again, and a build of the same bytes is refused and clears
   the mark (`publication.publish_version`). Whether a version is kept or permanent plays no
   part.

   The walk is the physical side of one logical fence: from the commit of the named version's
   withdrawal, every version in whose input lineage it lies reads as withdrawn
   (`v2_versions.get_withdrawal`), to reads, keeps, file jobs, name registration and
   publication alike, before the walk reaches it. The walk writes each version's own row,
   which the purge and the retention passes read.

   A walk cut short between two versions leaves a version with a withdrawn input and no
   withdrawal row of its `cv_`. Publication refuses a build with a withdrawn input, so no new
   such version appears, and `complete_withdrawals`, which `recover` runs, withdraws each one left
   (`withdrawals.withdrawn_inputs`) as the walk would, with `withdrawn_by` `recover` and a
   reason naming the input. A rerun of `admin takedown` finishes the walk as well.
2. The objects (`reconcile_withdrawn`). For every version the walk reached, each name
   registered for it, or for a derived build that named it as an input
   (`write_grants.registered_writes`), and each name a listing of those versions' `{cv}/`
   prefixes finds, gets a tombstone (`NamedDeletes.tombstone`): zero bytes, marked
   `dfo-withdrawn`, created where the name is free and written over the object where it is
   not. Every write under a version's prefix is create-only, so an upload or copy still in
   flight, from a live writer or a restarted one, fails when it finalises. A version is
   `purged`, with a `withdrawal_purge` row, once a second pass finds every registered and
   listed name a tombstone in both buckets. That stays true once true, so no clock is read.
   A listing or a tombstone write that fails is listed in `failed`, and a second run writes
   what is left. Writing over an object in the pinned bucket leaves its old generation in
   soft delete; `Takedown.soft_deleted` names those, which the operator removes.

Purge needs both buckets: `take_down` and `reconcile_withdrawn` refuse a bucket map without
every tier. A second takedown of the same `cv_` and `replaced_by` writes no row, marks nothing
stale and tombstones only what landed under its versions' prefixes since the first.
Components and pages drawn on a withdrawn version, and cached copies at the edge, are outside
this walk.

`recover` checks: it writes the purge row of a withdrawal whose names are all tombstones, and
lists again each version purged in the last `RELIST_AFTER_PURGE`. A writer of an image older
than the write grants registers nothing, so a live object found under a purged version is
reported as late. The relisting detects it and prevents nothing.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from google.api_core.exceptions import GoogleAPICallError

from dfo_apis.datasets.serving.builds.publication import job_withdrawal_problem
from dfo_apis.datasets.serving.operations.jobs import fail_live_file_jobs
from dfo_apis.stores.artifacts.named import NamedDeletes
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import pinned_map, v2_versions, withdrawals, write_grants
from dfo_apis.stores.database.store import DatasetStore, Transaction

logger = logging.getLogger(__name__)

VERSION_ID = re.compile(r"cv_[0-9a-f]{32}")

# How long `recover` lists a purged version's prefixes again, to detect a write by an instance
# of an image older than the write grants during a deploy. Detection only: a purge row never
# waits on it.
RELIST_AFTER_PURGE = timedelta(hours=24)


class TakedownRefused(ValueError):
    """The takedown checks refused the run before it wrote anything."""


@dataclass
class Reconciled:
    """What `reconcile_withdrawn` found, each object as `tier:name`. `tombstoned` the
    tombstones it wrote and `overwritten` those that replaced an object, and `found` each object
    that was not a tombstone under a version with no purge row, after any write; `late` each
    such object under a purged version; `failed` each listing (`tier:{cv}/`), read or write
    that failed. `purged` names the versions it wrote a purge row for and `unpurged` those it
    left without one."""

    tombstoned: list[str] = field(default_factory=list)
    overwritten: list[str] = field(default_factory=list)
    found: list[str] = field(default_factory=list)
    late: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    purged: list[str] = field(default_factory=list)
    unpurged: list[str] = field(default_factory=list)


@dataclass
class Takedown:
    """What one takedown did. `withdrawn` lists the versions this run withdrew, `already` those
    withdrawn before, `stale` the datasets it marked stale, `revoked` the v1 pairs it revoked,
    `tombstoned` the tombstones it wrote as `tier:name`, `soft_deleted` the pinned objects a
    tombstone replaced, whose old generation the operator removes, and `failed` each listing,
    read or write that failed. `withdrawing` lists the versions the walk reached that have no
    purge row. The rest are `purged`."""

    version_id: str
    replaced_by: str | None = None
    withdrawn: list[str] = field(default_factory=list)
    already: list[str] = field(default_factory=list)
    stale: list[str] = field(default_factory=list)
    revoked: list[pinned_map.PinnedPair] = field(default_factory=list)
    tombstoned: list[str] = field(default_factory=list)
    soft_deleted: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    withdrawing: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Completed:
    """A withdrawal `complete_withdrawals` wrote: the version, the withdrawn input it was
    derived from, the datasets it marked stale and the v1 pairs it revoked."""

    version_id: str
    input_id: str
    stale: tuple[str, ...] = ()
    revoked: tuple[pinned_map.PinnedPair, ...] = ()


def take_down(
    store: DatasetStore,
    buckets: Mapping[Tier, NamedDeletes],
    *,
    version_id: str,
    reason: str,
    withdrawn_by: str,
    replaced_by: str | None = None,
) -> Takedown:
    """Withdraw `version_id` and every version derived from it, and tombstone their objects in
    `buckets`, as the module docstring describes.

    Raises:
        ValueError: `version_id` or `replaced_by` is not a `cv_` id, they are the same id,
            `reason` or `withdrawn_by` is empty, or `buckets` lacks a tier.
        TakedownRefused: the named version's transaction refused the run, and wrote nothing.
    """
    for value in (version_id, replaced_by):
        if value is not None and VERSION_ID.fullmatch(value) is None:
            raise ValueError(f"{value!r} is not a cv_ id")
    if replaced_by == version_id:
        raise ValueError("a version cannot replace itself")
    if not reason.strip() or not withdrawn_by.strip():
        raise ValueError("a takedown needs a reason and who took it down")
    _require_every_tier(buckets)
    outcome = Takedown(version_id=version_id, replaced_by=replaced_by)
    reached = _walk(store, outcome, reason=reason, withdrawn_by=withdrawn_by)
    reconciled = reconcile_withdrawn(
        store, buckets, tombstone=True, verified_by="admin takedown", versions=reached
    )
    outcome.tombstoned = reconciled.tombstoned
    outcome.soft_deleted = [
        entry for entry in reconciled.overwritten if entry.startswith(f"{Tier.pinned.value}:")
    ]
    outcome.failed = reconciled.failed
    with store.transaction() as tx:
        outcome.withdrawing = [row.version_id for row in withdrawals.unpurged(tx, reached)]
    return outcome


def _walk(store: DatasetStore, outcome: Takedown, *, reason: str, withdrawn_by: str) -> list[str]:
    """Run the module docstring's first part, one transaction per version, recording into
    `outcome`, and return the versions it reached, the named one first."""
    root = outcome.version_id
    reached: list[str] = []
    queue, seen = [root], {root}
    while queue:
        current = queue.pop(0)
        reached.append(current)
        with store.transaction() as tx:
            children = _withdraw_version(
                tx,
                current,
                outcome=outcome,
                root=current == root,
                reason=reason,
                withdrawn_by=withdrawn_by,
            )
        for child in children:
            if child not in seen:
                seen.add(child)
                queue.append(child)
    return reached


def _withdraw_version(
    tx: Transaction,
    version_id: str,
    *,
    outcome: Takedown,
    root: bool,
    reason: str,
    withdrawn_by: str,
) -> list[str]:
    """Withdraw one version in `tx`, keeping its locks alone, record into `outcome`, and
    return the versions derived from it."""
    # The lock every writer takes to register a name, then the row lock, in that order.
    write_grants.lock_version_writes(tx, [version_id])
    locked = v2_versions.lock_version(tx, version_id)
    if root and locked.row is None and v2_versions.own_withdrawal(tx, version_id) is None:
        raise TakedownRefused(f"{version_id} has no version row and no withdrawal")
    inserted = v2_versions.insert_withdrawal(
        tx,
        version_id=version_id,
        withdrawn_by=withdrawn_by,
        reason=reason,
        replaced_by=outcome.replaced_by if root else None,
    )
    withdrawal = v2_versions.own_withdrawal(tx, version_id)
    assert withdrawal is not None
    if root:
        _decide(tx, outcome, stored=withdrawal, inserted=inserted)
    if inserted:
        outcome.withdrawn.append(version_id)
        outcome.stale += v2_versions.mark_stale_where_latest(tx, version_id)
    else:
        outcome.already.append(version_id)
    outcome.revoked += pinned_map.revoke_pinned_pairs(tx, version_id, reason=reason)
    v2_versions.release_unkept_holds(tx, version_id)
    fail_live_file_jobs(
        tx,
        version_id=version_id,
        problem=job_withdrawal_problem(tx, withdrawal, subject=version_id),
    )
    return v2_versions.derived_versions(tx, version_id)


def _decide(
    tx: Transaction, outcome: Takedown, *, stored: v2_versions.Withdrawal, inserted: bool
) -> None:
    """Check the run against the stored withdrawal of the named version: refuse a
    `replaced_by` other than the stored one, and check the replacement only when this run
    inserted the row."""
    root, replaced_by = outcome.version_id, outcome.replaced_by
    if not inserted:
        if stored.replaced_by != replaced_by:
            raise TakedownRefused(
                f"{root} was withdrawn with replaced_by={stored.replaced_by}, and a "
                "withdrawal is kept as written"
            )
        return
    if replaced_by is None:
        return
    if not v2_versions.lock_input_versions(tx, [replaced_by]):
        raise TakedownRefused(f"replacement {replaced_by} has no version row")
    # A replacement derived from the named version reads as withdrawn once this transaction
    # has inserted the named version's row, so the lineage check comes first.
    queue, seen = [root], {root}
    while queue:
        for child in v2_versions.derived_versions(tx, queue.pop()):
            if child == replaced_by:
                raise TakedownRefused(
                    f"replacement {replaced_by} is derived from {root}, so this takedown "
                    "withdraws it"
                )
            if child not in seen:
                seen.add(child)
                queue.append(child)
    if v2_versions.get_withdrawal(tx, replaced_by) is not None:
        raise TakedownRefused(f"replacement {replaced_by} is withdrawn")


def complete_withdrawals(
    store: DatasetStore, *, into: list[Completed] | None = None
) -> list[Completed]:
    """Withdraw every version with a row derived from a withdrawn version that has no
    withdrawal (`withdrawals.withdrawn_inputs`), each in a separate transaction as the walk does,
    with `withdrawn_by` `recover` and a reason naming the input, until none is left. Return
    the withdrawals it wrote, each appended to `into` as it commits, so a caller that catches
    a later failure still has them. It writes no tombstone: `admin takedown` of each version
    does."""
    completed: list[Completed] = [] if into is None else into
    while True:
        with store.transaction() as tx:
            missing = withdrawals.withdrawn_inputs(tx)
        progressed = False
        for found in missing:
            outcome = Takedown(version_id=found.version_id)
            with store.transaction() as tx:
                _withdraw_version(
                    tx,
                    found.version_id,
                    outcome=outcome,
                    root=False,
                    reason=f"input {found.input_id} is withdrawn",
                    withdrawn_by="recover",
                )
            if outcome.withdrawn:
                completed.append(
                    Completed(
                        found.version_id,
                        found.input_id,
                        stale=tuple(outcome.stale),
                        revoked=tuple(outcome.revoked),
                    )
                )
                progressed = True
        if not progressed:
            return completed


def reconcile_withdrawn(
    store: DatasetStore,
    buckets: Mapping[Tier, NamedDeletes],
    *,
    tombstone: bool,
    verified_by: str,
    versions: Sequence[str] | None = None,
) -> Reconciled:
    """Bring the objects of withdrawn versions to tombstones, or check them, and write each
    version's purge row (`withdrawals.insert_purge`, naming `verified_by`) once a pass finds
    every registered and listed name in both buckets a tombstone. `versions` names the versions
    to look at, each withdrawn one of them purged or not; `None` means every withdrawal with no
    purge row and every version purged in the last `RELIST_AFTER_PURGE`. It reads no version
    row, so a version whose row is gone is covered. A listing, read or write that fails is
    logged and listed in `failed`.

    With `tombstone` set it writes a tombstone under every name first, then checks. Without,
    it is `recover`'s check: it writes no object, and reports each name that is not a
    tombstone.

    Raises:
        ValueError: `buckets` lacks a tier, so no purge can be proven.
    """
    _require_every_tier(buckets)
    with store.transaction() as tx:
        unpurged = {row.version_id: row for row in withdrawals.unpurged(tx, versions)}
        if versions is None:
            purged = withdrawals.purged_within(tx, RELIST_AFTER_PURGE)
        else:
            purged = [
                row.version_id
                for row in v2_versions.own_withdrawals(tx, sorted(set(versions)))
                if row.version_id not in unpurged
            ]
    outcome = Reconciled()
    for version_id in sorted(set(unpurged) | set(purged)):
        if tombstone:
            _pass(store, buckets, version_id, tombstone=True, into=outcome)
        live: list[str] = []
        listed_at, clean = _pass(
            store, buckets, version_id, tombstone=False, into=outcome, live=live
        )
        row = unpurged.get(version_id)
        if row is None:
            outcome.late += live
            continue
        outcome.found += live
        if not clean:
            outcome.unpurged.append(version_id)
            continue
        with store.transaction() as tx:
            withdrawals.insert_purge(
                tx,
                version_id=version_id,
                withdrawn_at=row.withdrawn_at,
                listed_at=listed_at,
                verified_by=verified_by,
            )
        outcome.purged.append(version_id)
    return outcome


def _require_every_tier(buckets: Mapping[Tier, NamedDeletes]) -> None:
    missing = sorted(tier.value for tier in Tier if tier not in buckets)
    if missing:
        raise ValueError(f"a purge needs every bucket, and {', '.join(missing)} is missing")


def _pass(
    store: DatasetStore,
    buckets: Mapping[Tier, NamedDeletes],
    version_id: str,
    *,
    tombstone: bool,
    into: Reconciled,
    live: list[str] | None = None,
) -> tuple[datetime, bool]:
    """One pass over the version's names: those registered for it or for a build derived from
    it, and those a listing of those versions' prefixes finds, in each bucket. With
    `tombstone` set, write a tombstone under each name that is not one; without, add each
    listed object that is not a tombstone to `live`. Return the database clock read before the
    first listing, and whether every listing and read succeeded and every name was a
    tombstone."""
    with store.transaction() as tx:
        listed_at = withdrawals.database_clock(tx)
        registered = write_grants.registered_writes(tx, version_id)
    prefixes = sorted({version_id, *(write.version_id for write in registered)})
    clean = True
    for tier in Tier:
        bucket = buckets[tier]
        names = {write.object_name for write in registered if write.tier == tier.value}
        listed: set[str] = set()
        for prefix in prefixes:
            try:
                listed.update(bucket.names(f"{prefix}/"))
            except GoogleAPICallError:
                logger.exception("listing %s objects of %s failed", tier.value, prefix)
                into.failed.append(f"{tier.value}:{prefix}/")
                clean = False
        for name in sorted(names | listed):
            entry = f"{tier.value}:{name}"
            try:
                if bucket.is_tombstone(name):
                    continue
                if tombstone and bucket.tombstone(name):
                    into.tombstoned.append(entry)
                    if name in listed:
                        into.overwritten.append(entry)
            except GoogleAPICallError:
                logger.exception("writing or reading the tombstone of %s failed", entry)
                into.failed.append(entry)
                clean = False
                continue
            if not tombstone:
                clean = False
                if name in listed and live is not None:
                    live.append(entry)
    return listed_at, clean


def unwithdrawn_revocations(store: DatasetStore) -> list[pinned_map.PinnedPair]:
    """Every v1 revocation of a pair whose kept v2 version has no withdrawal
    (`pinned_map.revoked_unwithdrawn`), for the `recover` task to report: a revocation
    written outside `take_down`, which an `admin takedown` of the version pairs."""
    with store.transaction() as tx:
        return pinned_map.revoked_unwithdrawn(tx)


__all__ = [
    "RELIST_AFTER_PURGE",
    "VERSION_ID",
    "Completed",
    "Reconciled",
    "Takedown",
    "TakedownRefused",
    "complete_withdrawals",
    "reconcile_withdrawn",
    "take_down",
    "unwithdrawn_revocations",
]
