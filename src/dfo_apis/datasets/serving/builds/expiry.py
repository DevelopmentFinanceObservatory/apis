"""The daily delete of v2 retention: expired pinned objects in two passes, object name
registrations no writer needs, and unused dataset definitions.

Pinned objects go in two passes, a day apart at least.

1. `mark_expired` sets `delete_marked_at` on every version kept once whose `expires_at` has
   passed and that nothing keeps: no live `hold` row and no withdrawal. A cited version has no
   `expires_at`, so it is never marked, and takedown writes tombstones over a withdrawn
   version's objects itself (`takedown.reconcile_withdrawn`). The daily `age-operations` task
   runs it.
2. `delete_marked` takes every version marked `DELETE_AFTER_MARK` or more earlier, in two
   transactions, each of which locks its row and reads that the version is marked, not cited,
   not withdrawn and has no live `hold` row (`v2_versions.still_deletable`). The first clears
   its `kept_at` (`v2_versions.unkeep_for_delete`) and commits, so from then on no read takes
   the version's files from the pinned bucket. The second deletes every object under the
   version's `{cv}/` prefix in the pinned bucket under the row lock, then clears the mark
   (`v2_versions.end_pinned`), so the row stays as an unkept version's does. A withdrawal
   voids a mark made before it: each pinned name of a withdrawn version has a tombstone, which
   fails any create-only write still in flight, so the pass leaves it. Every object a build or
   a keep writes for a version is named under that prefix (`files.attempt_prefix`), so the
   copies of an earlier build go too. A version whose listing or delete failed, or whose run
   died between the two transactions, keeps its mark with no `kept_at`, and the next run
   deletes what is left. `admin delete-expired-pinned` runs it by hand, since the maintenance
   identity cannot delete in the pinned bucket.

A keep places its live `hold` row before it writes anything under the prefix, and clears the
mark in its last transaction (`v2_versions.mark_kept`). A keep whose `hold` row committed
before the second pass therefore wins, and the second pass leaves the version alone. A keep
that starts after the mark finds the version expired (`keeping.VersionExpired`), as a keep of
any expired version does. The pin migration and the cited frames backfill store a version
unkept first (`keeping.store_in_place`), then keep it the same way. A rebuild of an expired
version that was kept rewrites its row with new working files and marks it
(`v2_versions.refresh_expired_version`). The old build's pinned copies, which no row names, then
go in the second pass unless a keep comes first.

`delete_orphaned_registrations` deletes the object name registrations (`datasets.version_write`)
of every `cv_` with no version row and no withdrawal of it or of an input, registered more than
`WORKING_LIFECYCLE_AGE` and a run's deadline ago, once the attempt that registered each name lacks
its job's claim (`write_grants.delete_orphaned`). A build attempt that never
published, and the versions `delete_unused_definitions` deleted, leave them. Until the bucket
has deleted a finished derived attempt's objects, a takedown of its input still finds its names
and tombstones them.

`delete_unused_definitions` deletes the dataset row of every definition whose `last_used_at` is
more than `DEFINITION_LIFETIME` and `LAST_USED_THROTTLE` old. Its version rows go with it, with
their `hold` and `version_source` rows, and so does every expired definition row of the memo
(`definition_rows.delete_expired_definition_rows`). `last_used_at` is the latest of four
moments: the dataset's creation, a version request, an answer naming the dataset without
minting it (`definition_rows.confirm_definitions`), and the moment the last holder of one of its versions
went (`v2_versions.end_keep`). Route 8 and an answer write it at most once per
`LAST_USED_THROTTLE`, which widens the age by as much. A definition stays while one of these
is true:

- It has an unexpired definition row, written when an answer names it.
- One of its versions is kept, cited, marked, withdrawn or has a live `hold` row.
- An id map row points to it or to one of its versions.
- A v2 job row names it.
- A stored derived definition whose dataset row stands names it, or one of its versions, in
  its `inputs`.

A withdrawn version keeps its row, though takedown wrote tombstones over its objects: the row has
the digest of its rows and its inputs, by which a repeat of the takedown finds the versions that
still have the figures (`takedown_closure.standing_versions`). The registry row of a deleted
definition stays, as registry rows always do. The id answers `404 dataset_unknown` (`dfo_apis.v2.known.dataset_stands`) until its
definition is posted again, which answers `201` with the same id, or an answer names it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import timedelta

from google.api_core.exceptions import GoogleAPICallError

from dfo_apis.datasets.serving.builds import permanent_bytes
from dfo_apis.datasets.serving.operations.lease import RUN_DEADLINE_SECONDS
from dfo_apis.stores.artifacts.named import NamedDeletes
from dfo_apis.stores.database import definition_rows, v2_versions, write_grants
from dfo_apis.stores.database.definition_rows import LAST_USED_THROTTLE
from dfo_apis.stores.database.store import DatasetStore
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline

logger = logging.getLogger(__name__)

DELETE_AFTER_MARK = timedelta(hours=24)
"""How long a version stays marked before the second pass may delete its pinned objects."""

WORKING_LIFECYCLE_AGE = timedelta(days=31)
"""The age at which the working bucket's lifecycle rule deletes an object, a day past the longest
life of a version (`publication.VERSION_LIFETIME`). The rule in dfo-infra must match it:
`delete_orphaned_registrations` keeps a registration this long, plus `RUN_DEADLINE_SECONDS` for
an attempt that writes after it registers, so a takedown of an input still finds the names of a
finished derived attempt while the bucket can hold its objects."""

DEFINITION_LIFETIME = "12 months"
"""How long a definition outlives its `last_used_at`, as a Postgres interval."""


# The most rows one statement marks or deletes, and the most definitions one read lists.
_BATCH = 500
_DEFINITION_BATCH = 100


@dataclass
class PinnedDeletes:
    """What one `delete_marked` run did: `versions` whose pinned objects it deleted and whose
    rows it recorded unkept, `objects` the names it deleted, and `failed` each listing
    (`{cv}/`) or object whose delete failed. `deferred` lists the busy versions left marked."""

    versions: list[str] = field(default_factory=list)
    objects: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    deferred: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class DefinitionsDeleted:
    """What one `delete_unused_definitions` run deleted: dataset rows, version rows and
    expired memo definition rows."""

    definitions: int
    versions: int
    definition_rows: int


def unused_for() -> str:
    """The age past which a definition may be deleted, as a Postgres interval: its lifetime
    widened by the throttle on `last_used_at`."""
    return f"{DEFINITION_LIFETIME} {int(LAST_USED_THROTTLE.total_seconds())} seconds"


def mark_expired(store: DatasetStore) -> int:
    """Run the first pass (`v2_versions.mark_expired_kept`) in batches until none is left, and
    return how many versions it marked."""
    marked = 0
    while True:
        with store.transaction(deadline=bounded_deadline(None)) as tx:
            batch = v2_versions.mark_expired_kept(tx, limit=_BATCH)
        marked += len(batch)
        if len(batch) < _BATCH:
            return marked


def delete_marked(
    store: DatasetStore, pinned: NamedDeletes, *, marked_before: timedelta = DELETE_AFTER_MARK
) -> PinnedDeletes:
    """Run the second pass over every version marked at least `marked_before` ago, as the module
    docstring describes, deleting from `pinned`. A late file worker keeps a KEY SHARE
    lock until the pinned copy finishes. Leave a busy version marked for the next run."""
    outcome = PinnedDeletes()
    seen: set[str] = set()
    while True:
        with store.transaction(deadline=bounded_deadline(None)) as tx:
            listed = v2_versions.deletable_marked(
                tx, marked_before=marked_before, limit=_BATCH + len(seen)
            )
        batch = [version_id for version_id in listed if version_id not in seen]
        if not batch:
            permanent_bytes.reconcile(store)
            return outcome
        for version_id in batch:
            seen.add(version_id)
            _delete_pinned(store, pinned, version_id, marked_before=marked_before, into=outcome)


def _delete_pinned(
    store: DatasetStore,
    pinned: NamedDeletes,
    version_id: str,
    *,
    marked_before: timedelta,
    into: PinnedDeletes,
) -> None:
    # The first transaction clears `kept_at` and commits before any object is deleted, so a run
    # that dies part way leaves an unkept marked row and never a kept one over missing objects.
    with store.transaction(deadline=bounded_deadline(None)) as tx:
        if v2_versions.lock_version(tx, version_id).row is None:
            return
        if not v2_versions.still_deletable(tx, version_id, marked_before=marked_before):
            return
        v2_versions.unkeep_for_delete(tx, version_id)
    # The second reads the rule again under the row lock, which a keep takes to place its
    # `hold` row, and deletes before the lock is released.
    with store.transaction(deadline=bounded_deadline(None)) as tx:
        if not v2_versions.lock_pinned_delete(tx, version_id):
            into.deferred.append(version_id)
            return
        if not v2_versions.still_deletable(tx, version_id, marked_before=marked_before):
            return
        prefix = f"{version_id}/"
        try:
            names = pinned.names(prefix)
        except GoogleAPICallError:
            logger.exception("listing the pinned objects of %s failed", version_id)
            into.failed.append(prefix)
            return
        failed = False
        for name in sorted(names):
            try:
                if pinned.delete(name):
                    into.objects.append(name)
            except GoogleAPICallError:
                logger.exception("deleting pinned object %s failed", name)
                into.failed.append(name)
                failed = True
        if failed:
            return
        v2_versions.end_pinned(tx, version_id)
    into.versions.append(version_id)


def delete_orphaned_registrations(store: DatasetStore) -> int:
    """Delete the object name registrations no writer needs (`write_grants.delete_orphaned`)
    registered more than `WORKING_LIFECYCLE_AGE` and `RUN_DEADLINE_SECONDS` ago, each version's
    in a separate transaction, and return how many it deleted."""
    older_than = WORKING_LIFECYCLE_AGE + timedelta(seconds=RUN_DEADLINE_SECONDS)
    deleted = 0
    seen: set[str] = set()
    while True:
        with store.transaction(deadline=bounded_deadline(None)) as tx:
            listed = write_grants.orphaned_versions(
                tx, older_than=older_than, limit=_BATCH + len(seen)
            )
        batch = [version_id for version_id in listed if version_id not in seen]
        if not batch:
            return deleted
        for version_id in batch:
            seen.add(version_id)
            with store.transaction(deadline=bounded_deadline(None)) as tx:
                deleted += write_grants.delete_orphaned(tx, version_id, older_than=older_than)


def delete_unused_definitions(store: DatasetStore) -> DefinitionsDeleted:
    """Delete every unused definition and every expired memo definition row, as the module
    docstring describes, each definition in a separate transaction."""
    age = unused_for()
    definitions = versions = 0
    seen: set[str] = set()
    while True:
        with store.transaction(deadline=bounded_deadline(None)) as tx:
            listed = v2_versions.unused_definitions(
                tx, unused_for=age, limit=_DEFINITION_BATCH + len(seen)
            )
        batch = [dataset_id for dataset_id in listed if dataset_id not in seen]
        if not batch:
            break
        for dataset_id in batch:
            seen.add(dataset_id)
            with store.transaction(deadline=bounded_deadline(None)) as tx:
                deleted = v2_versions.delete_definition(tx, dataset_id, unused_for=age)
            if deleted is not None:
                definitions += 1
                versions += deleted
    rows = 0
    while True:
        with store.transaction(deadline=bounded_deadline(None)) as tx:
            batch_rows = definition_rows.delete_expired_definition_rows(tx, limit=_BATCH)
        rows += batch_rows
        if batch_rows < _BATCH:
            return DefinitionsDeleted(
                definitions=definitions, versions=versions, definition_rows=rows
            )


__all__ = [
    "DEFINITION_LIFETIME",
    "DELETE_AFTER_MARK",
    "LAST_USED_THROTTLE",
    "WORKING_LIFECYCLE_AGE",
    "DefinitionsDeleted",
    "PinnedDeletes",
    "delete_marked",
    "delete_orphaned_registrations",
    "delete_unused_definitions",
    "mark_expired",
    "unused_for",
]
