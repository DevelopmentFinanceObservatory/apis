"""Taking a v2 version down, and every version derived from it (`datasets-maintenance admin
takedown`).

`take_down` runs in two parts.

1. The walk, from the named `cv_` through every version whose `inputs` name a version the walk
   reached, recursively. Each version takes one transaction: it locks the version row `FOR
   UPDATE`, the lock publication takes `FOR SHARE` on the rows of a build's inputs
   (`v2_versions.lock_input_versions`), writes the version's `withdrawal` row (with
   `replaced_by` on the named version alone), marks stale every dataset whose `latest_version`
   it is when the row is new, commits, and then reads the versions derived from it. A derived
   publication that locked the row first commits before the read and is found, and one that
   locks it later finds the withdrawal and is refused, so a derived version publishing at the
   same moment ends withdrawn or unpublished. `latest_version` stays: route 8 builds a stale
   dataset again, and a build of the same bytes is refused and clears the mark
   (`publication.publish_version`). Whether a version is kept or permanent plays no part. The walk visits versions
   withdrawn before too, so a run cut short is finished by the next.
2. The objects. For every version the walk reached, each object under its `{cv}/` prefix and
   each object its `files` names is deleted from the working and the pinned bucket. A delete
   that fails is listed in `failed_deletes`, and a second run deletes what is left.

A second takedown of the same `cv_` writes no row, marks nothing stale and deletes nothing.
Components and pages drawn on a withdrawn version, and cached copies at the edge, are outside
this walk.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from google.api_core.exceptions import GoogleAPICallError

from dfo_apis.stores.artifacts.named import NamedDeletes
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.store import DatasetStore

logger = logging.getLogger(__name__)

VERSION_ID = re.compile(r"cv_[0-9a-f]{32}")


@dataclass
class Takedown:
    """What one takedown did. `withdrawn` lists the versions this run withdrew, `already` those
    withdrawn before, `stale` the datasets it marked stale, `deleted` the objects it deleted as
    `tier:name`, and `failed_deletes` those whose delete failed."""

    version_id: str
    withdrawn: list[str] = field(default_factory=list)
    already: list[str] = field(default_factory=list)
    stale: list[str] = field(default_factory=list)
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
    """
    for value in (version_id, replaced_by):
        if value is not None and VERSION_ID.fullmatch(value) is None:
            raise ValueError(f"{value!r} is not a cv_ id")
    if replaced_by == version_id:
        raise ValueError("a version cannot replace itself")
    if not reason.strip() or not withdrawn_by.strip():
        raise ValueError("a takedown needs a reason and who took it down")
    outcome = Takedown(version_id=version_id)
    files: dict[str, list[str]] = {}
    queue = [version_id]
    seen = {version_id}
    while queue:
        current = queue.pop(0)
        with store.transaction() as tx:
            version = v2_versions.lock_version(tx, current)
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
        files[current] = [] if version is None else [f.object_name for f in version.files.values()]
        # Read after the commit, so a derived publication that locked the row first is found.
        with store.transaction() as tx:
            derived = v2_versions.derived_versions(tx, current)
        for child in derived:
            if child not in seen:
                seen.add(child)
                queue.append(child)
    for withdrawn, recorded in files.items():
        for tier, bucket in buckets.items():
            _delete_objects(bucket, tier, version_id=withdrawn, recorded=recorded, into=outcome)
    return outcome


def _delete_objects(
    bucket: NamedDeletes, tier: Tier, *, version_id: str, recorded: list[str], into: Takedown
) -> None:
    try:
        names = set(bucket.names(f"{version_id}/"))
    except GoogleAPICallError:
        logger.exception("listing %s objects of %s failed", tier.value, version_id)
        into.failed_deletes.append(f"{tier.value}:{version_id}/")
        names = set()
    for name in sorted(names | set(recorded)):
        try:
            if bucket.delete(name):
                into.deleted.append(f"{tier.value}:{name}")
        except GoogleAPICallError:
            logger.exception("deleting %s object %s failed", tier.value, name)
            into.failed_deletes.append(f"{tier.value}:{name}")


__all__ = ["VERSION_ID", "Takedown", "take_down"]
