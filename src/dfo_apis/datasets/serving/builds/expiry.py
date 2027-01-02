"""The daily delete of v2 retention: expired pinned objects, object name registrations no writer
needs, and unused dataset definitions.

Pinned objects go in two passes, a day apart: one marks, the next deletes. A keep places its live
`hold` row before it writes anything under the version's prefix, so a keep that commits before the
second pass wins.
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

logger = logging.getLogger(__name__)

DELETE_AFTER_MARK = timedelta(hours=24)
WORKING_LIFECYCLE_AGE = timedelta(days=31)
"""A day past `publication.VERSION_LIFETIME`, and the lifecycle rule in dfo-infra must match it.
Registrations are kept this long so that a takedown of an input still finds the names of a
derived attempt while the bucket can hold its objects.
"""

DEFINITION_LIFETIME = "12 months"

_BATCH = 500
_DEFINITION_BATCH = 100


@dataclass
class PinnedDeletes:
    """What one `delete_marked` run did. `failed` names each listing or object whose delete failed,
    and `deferred` the busy versions left marked.
    """

    versions: list[str] = field(default_factory=list)
    objects: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    deferred: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class DefinitionsDeleted:
    definitions: int
    versions: int
    memo_rows: int


def unused_for() -> str:
    """The age past which a definition may be deleted, widened because `last_used_at` is written at
    most once per throttle.
    """
    return f"{DEFINITION_LIFETIME} {int(LAST_USED_THROTTLE.total_seconds())} seconds"


def mark_expired(store: DatasetStore) -> int:
    """Mark every expired version that nothing keeps, and return how many."""
    marked = 0
    while True:
        with store.transaction() as tx:
            batch = v2_versions.mark_expired_kept(tx, limit=_BATCH)
        marked += len(batch)
        if len(batch) < _BATCH:
            return marked


def delete_marked(
    store: DatasetStore, pinned: NamedDeletes, *, marked_before: timedelta = DELETE_AFTER_MARK
) -> PinnedDeletes:
    """Delete the pinned objects of every version marked at least `marked_before` ago.

    A late file worker keeps a KEY SHARE lock until its pinned copy finishes, so a busy version
    stays marked for the next run. A withdrawn version is left alone: its tombstones must stay to
    fail any create-only write still in flight.
    """
    outcome = PinnedDeletes()
    seen: set[str] = set()
    while True:
        with store.transaction() as tx:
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
    # Commit the cleared `kept_at` before deleting any object, so a run that dies part way never
    # leaves a kept row over missing objects.
    with store.transaction() as tx:
        if v2_versions.lock_version(tx, version_id).row is None:
            return
        if not v2_versions.still_deletable(tx, version_id, marked_before=marked_before):
            return
        v2_versions.unkeep_for_delete(tx, version_id)
    # Read the rule again under the row lock, which a keep takes to place its `hold` row, and delete
    # before releasing it.
    with store.transaction() as tx:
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
    """Delete the object name registrations no writer needs, and return how many."""
    older_than = WORKING_LIFECYCLE_AGE + timedelta(seconds=RUN_DEADLINE_SECONDS)
    deleted = 0
    seen: set[str] = set()
    while True:
        with store.transaction() as tx:
            listed = write_grants.orphaned_versions(
                tx, older_than=older_than, limit=_BATCH + len(seen)
            )
        batch = [version_id for version_id in listed if version_id not in seen]
        if not batch:
            return deleted
        for version_id in batch:
            seen.add(version_id)
            with store.transaction() as tx:
                deleted += write_grants.delete_orphaned(tx, version_id, older_than=older_than)


def delete_unused_definitions(store: DatasetStore) -> DefinitionsDeleted:
    """Delete every unused definition and every expired memo row."""
    age = unused_for()
    definitions = versions = 0
    seen: set[str] = set()
    while True:
        with store.transaction() as tx:
            listed = v2_versions.unused_definitions(
                tx, unused_for=age, limit=_DEFINITION_BATCH + len(seen)
            )
        batch = [dataset_id for dataset_id in listed if dataset_id not in seen]
        if not batch:
            break
        for dataset_id in batch:
            seen.add(dataset_id)
            with store.transaction() as tx:
                deleted = v2_versions.delete_definition(tx, dataset_id, unused_for=age)
            if deleted is not None:
                definitions += 1
                versions += deleted
    rows = 0
    while True:
        with store.transaction() as tx:
            batch_rows = definition_rows.delete_expired_rows(tx, limit=_BATCH)
        rows += batch_rows
        if batch_rows < _BATCH:
            return DefinitionsDeleted(definitions=definitions, versions=versions, memo_rows=rows)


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
