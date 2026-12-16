"""Taking a v2 version down, and every version derived from it (`datasets-maintenance admin
takedown`), and proving its objects gone (`recover`).

`take_down` runs in two parts.

1. The walk, in one transaction, so a run cut short withdraws nothing and a rerun starts it
   again. It locks the named version's row as every writer of its objects does
   (`v2_versions.lock_version`) and inserts its `withdrawal` row. The stored row is the
   decision: when the insert wrote nothing, the run goes on only when the stored
   `replaced_by` equals the run's, and refuses (`TakedownRefused`) naming the stored one
   otherwise. A concurrent run waits on the row lock or the unique key and compares against
   the committed row. The run that inserts the row checks the replacement, locked `FOR
   SHARE`: it must have a version row, no withdrawal, and not be derived from the named
   version, since each would send `next` to a `404` or a `410`. A run that finds the row
   stored skips that check, so a replacement withdrawn since does not block a rerun. A `cv_`
   with neither a version row nor a withdrawal is refused. The walk then goes from the named
   `cv_` through every version whose `inputs` name a version it reached, recursively, input
   before derived, the order publication locks them in. For each version it takes the row
   lock, writes the `withdrawal` row (with `replaced_by` on the named version alone), marks
   stale every dataset whose `latest_version` it is when the row is new, writes the v1
   revocation of each v1 pair the pinned map maps to the version
   (`pinned_map.revoke_pinned_pairs`), ends every live `hold` row of a version with no
   `kept_at`, so no keep of it finishes, and fails every live file job of the version with
   the `410` a build of it fails with (`jobs.fail_live_file_jobs`). It reads the derived
   versions in a statement after the lock: under READ COMMITTED a derived publication that
   took `FOR SHARE` on the input first has committed and is found, and one that comes later
   waits and reads the withdrawal. `latest_version` stays: route 8 builds a stale dataset
   again, and a build of the same bytes is refused and clears the mark
   (`publication.publish_version`). Whether a version is kept or permanent plays no part.
2. The objects (`reconcile_withdrawn`). For every version the walk reached that has no purge
   row, each object under its `{cv}/` prefix is deleted from the working and the pinned
   bucket. Every object a build or a file job writes for a version is named under that prefix
   (`files.attempt_prefix`), and a keep's pinned copy keeps its working name. A listing or
   delete that fails is listed in `failed_deletes`, and a second run deletes what is left.

Every writer of a version's objects reads its withdrawal immediately before its first create
and records the objects in a transaction that takes the version's row lock and reads the
withdrawal there: publication, a keep (`keeping.keep`) and a file job
(`later_files.record_later_file`). An upload or copy in flight when the withdrawal commits
can still land after the second part listed the prefix, for at most `WRITER_DEADLINE`. So a
version is `purged`, with a `withdrawal_purge` row, only once a listing of both buckets begun
at or after `withdrawn_at + WRITER_DEADLINE` on the database clock came back empty, and is
`withdrawing` until then. `reconcile_withdrawn` writes that row, in `admin takedown` and in
`recover`'s check mode, which deletes nothing and names each object it finds, and each
withdrawal still unpurged `OVERDUE_AFTER` past its fence. A rerun of `admin takedown`
deletes the objects, whether or not the version row is still there.

A second takedown of the same `cv_` and `replaced_by` writes no row, marks nothing stale and
deletes only what landed under the unpurged versions' prefixes since the first.
Components and pages drawn on a withdrawn version, and cached copies at the edge, are outside
this walk.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from google.api_core.exceptions import GoogleAPICallError

from dfo_apis.datasets.serving.builds.publication import job_withdrawal_problem
from dfo_apis.datasets.serving.operations.dispatch import RECOVER_PERIOD
from dfo_apis.datasets.serving.operations.jobs import fail_live_file_jobs
from dfo_apis.datasets.serving.operations.lease import RUN_DEADLINE_SECONDS
from dfo_apis.datasets.serving.operations.task_client import DISPATCH_DEADLINE_SECONDS
from dfo_apis.stores.artifacts.named import NamedDeletes
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import pinned_map, v2_versions, withdrawals
from dfo_apis.stores.database.store import DatasetStore, Transaction

logger = logging.getLogger(__name__)

VERSION_ID = re.compile(r"cv_[0-9a-f]{32}")

# The longest one attempt keeps writing a version's objects after it read the withdrawal: the
# worker's request, which Cloud Tasks ends at its dispatch deadline. A worker run starts no
# write past `RUN_DEADLINE_SECONDS`, which the check below keeps under it.
WRITER_DEADLINE = timedelta(seconds=DISPATCH_DEADLINE_SECONDS)
if timedelta(seconds=RUN_DEADLINE_SECONDS) >= WRITER_DEADLINE:
    raise RuntimeError("a worker run's work deadline must end before the writer deadline")

# How long past its fence a withdrawal may stay unpurged before `recover` fails: two of its
# runs, so one failed listing alone does not fail it.
OVERDUE_AFTER = 2 * RECOVER_PERIOD


class TakedownRefused(ValueError):
    """The takedown checks refused the run before it wrote anything."""


@dataclass
class Reconciled:
    """What `reconcile_withdrawn` found under withdrawn versions' `{cv}/` prefixes, each object
    as `tier:name`: `found` every object listed, `deleted` those it deleted, and `failed` each
    listing (`tier:{cv}/`) or delete that failed. `purged` names the versions it wrote a purge
    row for, `pending` maps each version it left unpurged to the instant its verification is
    due (`withdrawn_at + WRITER_DEADLINE`), and `overdue` names those of them past it by
    `OVERDUE_AFTER`."""

    found: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    purged: list[str] = field(default_factory=list)
    pending: dict[str, datetime] = field(default_factory=dict)
    overdue: list[str] = field(default_factory=list)


@dataclass
class Takedown:
    """What one takedown did. `withdrawn` lists the versions this run withdrew, `already` those
    withdrawn before, `stale` the datasets it marked stale, `revoked` the v1 pairs it revoked,
    `deleted` the objects it deleted as `tier:name`, and `failed_deletes` those whose delete
    failed. `pending` maps each version the walk reached that is still `withdrawing` to the
    instant its verification is due. The rest are `purged`."""

    version_id: str
    replaced_by: str | None = None
    withdrawn: list[str] = field(default_factory=list)
    already: list[str] = field(default_factory=list)
    stale: list[str] = field(default_factory=list)
    revoked: list[pinned_map.PinnedPair] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    failed_deletes: list[str] = field(default_factory=list)
    pending: dict[str, datetime] = field(default_factory=dict)


def take_down(
    store: DatasetStore,
    buckets: Mapping[Tier, NamedDeletes],
    *,
    version_id: str,
    reason: str,
    withdrawn_by: str,
    replaced_by: str | None = None,
) -> Takedown:
    """Withdraw `version_id` and every version derived from it, and delete their objects from
    `buckets`, as the module docstring describes.

    Raises:
        ValueError: `version_id` or `replaced_by` is not a `cv_` id, they are the same id, or
            `reason` or `withdrawn_by` is empty.
        TakedownRefused: the walk refused the run, and its transaction wrote nothing.
    """
    for value in (version_id, replaced_by):
        if value is not None and VERSION_ID.fullmatch(value) is None:
            raise ValueError(f"{value!r} is not a cv_ id")
    if replaced_by == version_id:
        raise ValueError("a version cannot replace itself")
    if not reason.strip() or not withdrawn_by.strip():
        raise ValueError("a takedown needs a reason and who took it down")
    outcome = Takedown(version_id=version_id, replaced_by=replaced_by)
    with store.transaction() as tx:
        reached = _walk(tx, outcome, reason=reason, withdrawn_by=withdrawn_by)
    reconciled = reconcile_withdrawn(
        store, buckets, delete=True, verified_by="admin takedown", versions=reached
    )
    outcome.deleted = reconciled.deleted
    outcome.failed_deletes = reconciled.failed
    with store.transaction() as tx:
        outcome.pending = {
            row.version_id: row.withdrawn_at + WRITER_DEADLINE
            for row in withdrawals.unpurged(tx, reached)
        }
    return outcome


def _walk(tx: Transaction, outcome: Takedown, *, reason: str, withdrawn_by: str) -> list[str]:
    """Run the module docstring's first part in `tx`, recording into `outcome`, and return the
    versions it reached, the named one first."""
    root = outcome.version_id
    reached: list[str] = []
    queue, seen = [root], {root}
    while queue:
        current = queue.pop(0)
        reached.append(current)
        # The lock every writer that records the version's objects takes.
        locked = v2_versions.lock_version(tx, current)
        if current == root and locked.row is None and locked.withdrawal is None:
            raise TakedownRefused(f"{root} has no version row and no withdrawal")
        inserted = v2_versions.insert_withdrawal(
            tx,
            version_id=current,
            withdrawn_by=withdrawn_by,
            reason=reason,
            replaced_by=outcome.replaced_by if current == root else None,
        )
        withdrawal = v2_versions.get_withdrawal(tx, current)
        assert withdrawal is not None
        if current == root:
            _decide(tx, outcome, stored=withdrawal, inserted=inserted)
        if inserted:
            outcome.withdrawn.append(current)
            outcome.stale += v2_versions.mark_stale_where_latest(tx, current)
        else:
            outcome.already.append(current)
        outcome.revoked += pinned_map.revoke_pinned_pairs(tx, current, reason=reason)
        v2_versions.release_unkept_holds(tx, current)
        fail_live_file_jobs(
            tx,
            version_id=current,
            problem=job_withdrawal_problem(tx, withdrawal, subject=current),
        )
        for child in v2_versions.derived_versions(tx, current):
            if child not in seen:
                seen.add(child)
                queue.append(child)
    return reached


def _decide(
    tx: Transaction, outcome: Takedown, *, stored: v2_versions.Withdrawal, inserted: bool
) -> None:
    """Check the run against the stored withdrawal of the named version: refuse a `replaced_by` other
    than the stored one, and check the replacement only when this run inserted the row."""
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
    if v2_versions.get_withdrawal(tx, replaced_by) is not None:
        raise TakedownRefused(f"replacement {replaced_by} is withdrawn")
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


def reconcile_withdrawn(
    store: DatasetStore,
    buckets: Mapping[Tier, NamedDeletes],
    *,
    delete: bool,
    verified_by: str,
    versions: Sequence[str] | None = None,
) -> Reconciled:
    """List each object under the `{cv}/` prefix of every withdrawn version with no purge row
    in each of `buckets`, delete it when `delete` is set, and write the version's purge row
    (`withdrawals.insert_purge`, naming `verified_by`) when a listing begun at or after
    `withdrawn_at + WRITER_DEADLINE` came back empty. In delete mode, a version past that
    instant whose objects were all deleted is listed once more. `versions` names the versions
    to look at, every withdrawn `cv_` when `None`. It reads no version row, so a version whose
    row is gone is covered. A listing or delete that fails is logged and listed in `failed`.

    `delete=False` is the `recover` task's check: the maintenance identity can list both
    buckets and delete in neither, so it reports what a rerun of `admin takedown` deletes."""
    with store.transaction() as tx:
        unpurged = withdrawals.unpurged(tx, versions)
    outcome = Reconciled()
    for row in unpurged:
        fence = row.withdrawn_at + WRITER_DEADLINE
        listed_at, clean = _sweep(store, buckets, row.version_id, delete=delete, into=outcome)
        deleted_all = not clean and not any(
            entry.split(":", 1)[1].startswith(f"{row.version_id}/") for entry in outcome.failed
        )
        if delete and deleted_all and listed_at >= fence:
            listed_at, clean = _sweep(store, buckets, row.version_id, delete=False, into=outcome)
        if clean and listed_at >= fence:
            with store.transaction() as tx:
                withdrawals.insert_purge(
                    tx,
                    version_id=row.version_id,
                    withdrawn_at=row.withdrawn_at,
                    writer_deadline=WRITER_DEADLINE,
                    listed_at=listed_at,
                    verified_by=verified_by,
                )
            outcome.purged.append(row.version_id)
            continue
        outcome.pending[row.version_id] = fence
        if listed_at >= fence + OVERDUE_AFTER:
            outcome.overdue.append(row.version_id)
    return outcome


def _sweep(
    store: DatasetStore,
    buckets: Mapping[Tier, NamedDeletes],
    version_id: str,
    *,
    delete: bool,
    into: Reconciled,
) -> tuple[datetime, bool]:
    """List the version's prefix in each bucket, deleting what it finds when `delete` is set.
    Return the database clock read before the first listing, and whether every listing
    succeeded and came back empty."""
    with store.transaction() as tx:
        listed_at = withdrawals.database_clock(tx)
    clean = True
    prefix = f"{version_id}/"
    for tier, bucket in buckets.items():
        try:
            names = bucket.names(prefix)
        except GoogleAPICallError:
            logger.exception("listing %s objects of %s failed", tier.value, version_id)
            into.failed.append(f"{tier.value}:{prefix}")
            clean = False
            continue
        for name in sorted(names):
            clean = False
            into.found.append(f"{tier.value}:{name}")
            if delete:
                _delete(bucket, tier, name, into=into)
    return listed_at, clean


def unwithdrawn_revocations(store: DatasetStore) -> list[pinned_map.PinnedPair]:
    """Every v1 revocation of a pair whose kept v2 version has no withdrawal
    (`pinned_map.revoked_unwithdrawn`), for the `recover` task to report: a revocation
    written outside `take_down`, which an `admin takedown` of the version pairs."""
    with store.transaction() as tx:
        return pinned_map.revoked_unwithdrawn(tx)


def _delete(bucket: NamedDeletes, tier: Tier, name: str, *, into: Reconciled) -> None:
    try:
        if bucket.delete(name):
            into.deleted.append(f"{tier.value}:{name}")
    except GoogleAPICallError:
        logger.exception("deleting %s object %s failed", tier.value, name)
        into.failed.append(f"{tier.value}:{name}")


__all__ = [
    "OVERDUE_AFTER",
    "VERSION_ID",
    "WRITER_DEADLINE",
    "Reconciled",
    "Takedown",
    "TakedownRefused",
    "reconcile_withdrawn",
    "take_down",
    "unwithdrawn_revocations",
]
