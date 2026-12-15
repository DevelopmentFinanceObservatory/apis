"""Taking a v2 version down, and every version derived from it (`datasets-maintenance admin
takedown`).

`take_down` runs in three parts.

1. The checks, which write nothing. It refuses (`TakedownRefused`) a `cv_` with neither a
   version row nor a withdrawal row, and a second run whose `replaced_by` differs from the one
   the stored withdrawal holds, since withdrawal rows are kept for good and as written. A
   withdrawn `cv_` whose version row is gone has nothing left to walk, so the run goes
   straight to the third part for it alone. Otherwise it reads the versions derived from the
   `cv_`, recursively, and refuses a `replaced_by` with no version row, with a withdrawal row,
   or among those versions, since each would send `next` to a `404` or a `410`.
2. The walk, from the named `cv_` through every version whose `inputs` name a version the walk
   reached, recursively. Each version takes one transaction: it locks the version row `FOR
   UPDATE`, the lock publication takes `FOR SHARE` on the rows of a build's inputs
   (`v2_versions.lock_input_versions`), writes the version's `withdrawal` row (with
   `replaced_by` on the named version alone), marks stale every dataset whose `latest_version`
   it is when the row is new, writes the v1 revocation of each pair the id map has as the
   version's (`v2_versions.revoke_pinned_pairs`: a version kept from a frame v1 pinned, which
   `dfo_apis.maintenance.pin_migration` maps from its old `cv_`), so v1 stops serving the
   pinned rows as v2 does, ends the version's pending work, commits, and then reads the
   versions derived from it. The pending work is every live `hold` row of a version with no
   `kept_at`, so no keep of it finishes, and every live file job of the version, failed with
   the `410` a build of it fails with (`jobs.fail_live_file_jobs`), so the `recover` task has
   nothing to retry. A derived publication that locked the row first commits before the read
   and is found, and one that locks it later finds the withdrawal and is refused, so a derived
   version publishing at the same moment ends withdrawn or unpublished. `latest_version` stays: route 8 builds a stale
   dataset again, and a build of the same bytes is refused and clears the mark
   (`publication.publish_version`). Whether a version is kept or permanent plays no part. The walk visits versions
   withdrawn before too, so a run cut short is finished by the next.
3. The objects (`reconcile_withdrawn`). For every version the walk reached, each object under
   its `{cv}/` prefix, and each object its row's `files` names, is deleted from the working
   and the pinned bucket. Every object a build or a file job writes for a version is named
   under that prefix (`files.attempt_prefix`), and a keep's pinned copy keeps its working name.
   A version kept from a frame v1 pinned (`dfo_apis.maintenance.pin_migration`) names that
   frame's pinned object, outside the prefix, so the withdrawn rows go from both ledgers. Once
   such an object is deleted, its v1 `artifact_location` row goes too, so the reconciliation
   sweep does not report it missing. A listing or delete that fails is listed in
   `failed_deletes`, keeps its location row, and a second run deletes what is left.

Every writer of a version's objects uploads before it records them, and records them in a
transaction that takes the version's row lock and reads its withdrawal there
(`v2_versions.lock_version`): publication, a keep (`keeping.keep`) and a file job
(`later_files.record_later_file`). When the withdrawal commits first, the writer records
nothing and its objects are under `{cv}/` for the third part to delete. When the writer commits
first, the third part finds what it wrote. Only an upload or copy already in flight when the
withdrawal commits can land after the third part lists the prefix, once per attempt, since each
writer reads the withdrawal before it starts. `recover`
runs `reconcile_withdrawn` over every withdrawn version in check mode and exits 1 naming each
object it finds, and a rerun of `admin takedown` for that version deletes them, whether or not
its version row is still there.

A second takedown of the same `cv_` and `replaced_by` writes no row, marks nothing stale and
deletes only what landed under the versions' prefixes since the first.
Components and pages drawn on a withdrawn version, and cached copies at the edge, are outside
this walk.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from google.api_core.exceptions import GoogleAPICallError

from dfo_apis.datasets.serving.builds.publication import job_withdrawal_problem
from dfo_apis.datasets.serving.operations.jobs import fail_live_file_jobs
from dfo_apis.stores.artifacts.named import NamedDeletes
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.store import DatasetStore, Transaction

logger = logging.getLogger(__name__)

VERSION_ID = re.compile(r"cv_[0-9a-f]{32}")


class TakedownRefused(ValueError):
    """The takedown checks refused the run before it wrote anything."""


@dataclass
class Reconciled:
    """What `reconcile_withdrawn` found under withdrawn versions' `{cv}/` prefixes, each object
    as `tier:name`: `found` every object listed, `deleted` those it deleted, and `failed` each
    listing (`tier:{cv}/`) or delete that failed."""

    found: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)


@dataclass
class Takedown:
    """What one takedown did. `withdrawn` lists the versions this run withdrew, `already` those
    withdrawn before, `stale` the datasets it marked stale, `revoked` the v1 pairs it revoked,
    `deleted` the objects it deleted as `tier:name`, and `failed_deletes` those whose delete
    failed."""

    version_id: str
    withdrawn: list[str] = field(default_factory=list)
    already: list[str] = field(default_factory=list)
    stale: list[str] = field(default_factory=list)
    revoked: list[v2_versions.PinnedPair] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    failed_deletes: list[str] = field(default_factory=list)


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
        TakedownRefused: a check of the module docstring's first part refused the run.
    """
    for value in (version_id, replaced_by):
        if value is not None and VERSION_ID.fullmatch(value) is None:
            raise ValueError(f"{value!r} is not a cv_ id")
    if replaced_by == version_id:
        raise ValueError("a version cannot replace itself")
    if not reason.strip() or not withdrawn_by.strip():
        raise ValueError("a takedown needs a reason and who took it down")
    outcome = Takedown(version_id=version_id)
    if not _check(store, version_id=version_id, replaced_by=replaced_by):
        reconciled = reconcile_withdrawn(store, buckets, delete=True, versions=[version_id])
        outcome.already.append(version_id)
        outcome.deleted = reconciled.deleted
        outcome.failed_deletes = reconciled.failed
        return outcome
    reached = [version_id]
    queue = [version_id]
    seen = {version_id}
    while queue:
        current = queue.pop(0)
        with store.transaction() as tx:
            # The lock every writer that records the version's objects takes.
            v2_versions.lock_version(tx, current)
            inserted = v2_versions.insert_withdrawal(
                tx,
                version_id=current,
                withdrawn_by=withdrawn_by,
                reason=reason,
                replaced_by=replaced_by if current == version_id else None,
            )
            if inserted:
                outcome.withdrawn.append(current)
                outcome.stale += v2_versions.mark_stale_where_latest(tx, current)
            else:
                outcome.already.append(current)
            outcome.revoked += v2_versions.revoke_pinned_pairs(tx, current, reason=reason)
            v2_versions.release_unkept_holds(tx, current)
            withdrawal = v2_versions.get_withdrawal(tx, current)
            assert withdrawal is not None
            fail_live_file_jobs(
                tx,
                version_id=current,
                problem=job_withdrawal_problem(tx, withdrawal, subject=current),
            )
        # Read after the commit, so a derived publication that locked the row first is found.
        with store.transaction() as tx:
            derived = v2_versions.derived_versions(tx, current)
        for child in derived:
            if child not in seen:
                seen.add(child)
                reached.append(child)
                queue.append(child)
    reconciled = reconcile_withdrawn(store, buckets, delete=True, versions=reached)
    outcome.deleted = reconciled.deleted
    outcome.failed_deletes = reconciled.failed
    return outcome


def reconcile_withdrawn(
    store: DatasetStore,
    buckets: Mapping[Tier, NamedDeletes],
    *,
    delete: bool,
    versions: Sequence[str] | None = None,
) -> Reconciled:
    """List each object under the `{cv}/` prefix of every withdrawn version in each of
    `buckets`, and each object its version row's `files` names there, and delete it when
    `delete` is set, with the `artifact_location` row of a named object once its delete
    succeeds. `versions` names the versions to look at, every `cv_` with a withdrawal row
    when `None`. A version whose row is gone has its prefix covered. A listing or delete that
    fails is logged and listed in `failed`.

    `delete=False` is the `recover` task's check: the maintenance identity can list both buckets
    and delete in neither, so it reports what a rerun of `admin takedown` deletes."""
    with store.transaction() as tx:
        if versions is None:
            versions = v2_versions.withdrawn_version_ids(tx)
        named = {version_id: _named_outside_prefix(tx, version_id) for version_id in versions}
    outcome = Reconciled()
    for version_id in versions:
        for tier, bucket in buckets.items():
            prefix = f"{version_id}/"
            try:
                names = set(bucket.names(prefix))
                for object_name in named[version_id]:
                    names.update(n for n in bucket.names(object_name) if n == object_name)
            except GoogleAPICallError:
                logger.exception("listing %s objects of %s failed", tier.value, version_id)
                outcome.failed.append(f"{tier.value}:{prefix}")
                continue
            for name in sorted(names):
                outcome.found.append(f"{tier.value}:{name}")
                deleted = delete and _delete(bucket, tier, name, into=outcome)
                if deleted and name in named[version_id]:
                    with store.transaction() as tx:
                        v2_versions.delete_artifact_location(tx, tier=tier.value, object_name=name)
    return outcome


def _named_outside_prefix(tx: Transaction, version_id: str) -> list[str]:
    """The object names the version row's `files` records outside its `{cv}/` prefix, sorted:
    none for a version with no row."""
    version = v2_versions.get_version(tx, version_id)
    if version is None:
        return []
    return sorted(
        {
            recorded.object_name
            for recorded in version.files.values()
            if not recorded.object_name.startswith(f"{version_id}/")
        }
    )


def unwithdrawn_revocations(store: DatasetStore) -> list[v2_versions.PinnedPair]:
    """Every v1 revocation of a pair whose kept v2 version has no withdrawal
    (`v2_versions.revoked_unwithdrawn`), for the `recover` task to report: a revocation
    written outside `take_down`, which an `admin takedown` of the version pairs."""
    with store.transaction() as tx:
        return v2_versions.revoked_unwithdrawn(tx)


def _check(store: DatasetStore, *, version_id: str, replaced_by: str | None) -> bool:
    """Run the module docstring's first part, and return whether `version_id` has a version
    row: `False` for a withdrawn version whose row is gone."""
    with store.transaction() as tx:
        row = v2_versions.get_version(tx, version_id)
        stored = v2_versions.get_withdrawal(tx, version_id)
        if row is None and stored is None:
            raise TakedownRefused(f"{version_id} has no version row and no withdrawal")
        if stored is not None and stored.replaced_by != replaced_by:
            raise TakedownRefused(
                f"{version_id} was withdrawn with replaced_by={stored.replaced_by}, and a "
                "withdrawal is kept as written"
            )
        if row is None:
            return False
        if replaced_by is None:
            return True
        if v2_versions.get_version(tx, replaced_by) is None:
            raise TakedownRefused(f"replacement {replaced_by} has no version row")
        if v2_versions.get_withdrawal(tx, replaced_by) is not None:
            raise TakedownRefused(f"replacement {replaced_by} is withdrawn")
        queue, seen = [version_id], {version_id}
        while queue:
            for child in v2_versions.derived_versions(tx, queue.pop()):
                if child == replaced_by:
                    raise TakedownRefused(
                        f"replacement {replaced_by} is derived from {version_id}, so this "
                        "takedown withdraws it"
                    )
                if child not in seen:
                    seen.add(child)
                    queue.append(child)
    return True


def _delete(bucket: NamedDeletes, tier: Tier, name: str, *, into: Reconciled) -> bool:
    """Delete the object `name` from `bucket`, and return whether the bucket no longer has
    it: `False` only when the delete failed."""
    try:
        if bucket.delete(name):
            into.deleted.append(f"{tier.value}:{name}")
    except GoogleAPICallError:
        logger.exception("deleting %s object %s failed", tier.value, name)
        into.failed.append(f"{tier.value}:{name}")
        return False
    return True


__all__ = [
    "VERSION_ID",
    "Reconciled",
    "Takedown",
    "TakedownRefused",
    "reconcile_withdrawn",
    "take_down",
    "unwithdrawn_revocations",
]
