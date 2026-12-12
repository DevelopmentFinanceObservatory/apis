"""Renews a working-tier file readers use before its retention ends.

A working-tier location remains available for `WORKING_TIER_RETENTION` (30 days) from its `stored_at`, and
the working bucket's lifecycle rule deletes each object 30 days after it was created. A read
inside retention signs the stored copy and stores nothing, so a file read every day still ages
out 30 days after it was written, and the next read renders or computes it again.

`renew_if_expiring` is called by a read that found a working-tier location whose retention
ends within `DATASETS_RENEW_MARGIN_SECONDS` (seven days). It records one renewal operation for
the location and creates its task, so the read renews nothing itself:

- an analysis root reading a recorded rendering (`analysis_roots.LiveRootSource`), for the
  derived version's stored frame and the file the root reads.
- a stored analysis answer's hit, for the frame file its body names (`analysis.stored_answer`'s
  `on_hit`, `renew_on_hit`), at the analysis door and the presentation's newest-frame check;
- the files door's servable link (`doors.files.resolve_link`).

The operation is an ordinary row, one per location and generation: its `request_identity` is
`{subject_id, content_version, renew_artifact: <digest>, stored_at: <the location's stored_at>}`,
naming a version that links the file, with no members, `HEAD_CHECK_OPTIONS` as its rendering and a
zero estimate, so no request can name it and nobody polls it. A row on record for that generation
queues nothing more, so reads of one location within the margin queue one renewal, and once it
renews, the location's new `stored_at` names the next generation. A retryable failed or abandoned
row is queued again by a later read, which `create_or_join` reports as the one that reset it, a
`done` row is final (`reset_done`), and a pending row whose task create was lost is retried by a
later read after `ENQUEUE_RECOVERY_SECONDS` (`claim_dispatch_retry`). A new row leaves half of
`DATASETS_OPERATION_BACKLOG_MAX` free, and the task create waits at most
`HEAD_CHECK_ENQUEUE_TIMEOUT_SECONDS`. A pinned location, one further than the margin from the end of
retention, one already past it (whose read renders or renews it in the request), a margin of 0, and
a store with no operation store queue nothing. A full backlog, a store error or a failed create is
logged and never fails the read.

The worker renews the location (`renew_location`, `operations.worker.run_operation`) by a
server-side copy of its object (`artifact_store.RenewingArtifactStore.renew`), judged only past
the end of the location's retention, so it renews whatever the worker's margin or clock. The
copy lands under the next renewal name (`<digest>#r<n>`), a new object whose lifecycle age starts
then, and moves the location there with a fresh `stored_at`, so its `held_until` moves 30 days
on. No byte of the object enters the worker, so the renewal has no ledger reservation. A
location whose ``stored_at` differs from the value the read saw (renewed since), bytes already gone
or disagreeing with their record, and a store that cannot copy server-side renew nothing, and the
row completes.
The inventory row is the digest's, so every version linking the bytes keeps them.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Protocol

from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.operations.dispatch import claim_and_dispatch, dispatch_if_due
from dfo_apis.datasets.serving.operations.head_check import (
    HEAD_CHECK_ENQUEUE_TIMEOUT_SECONDS,
    HEAD_CHECK_HEADROOM_SHARE,
    HEAD_CHECK_OPTIONS,
)
from dfo_apis.datasets.serving.operations.store import (
    NullOperationStore,
    OperationBacklogFull,
    OperationStore,
)
from dfo_apis.datasets.serving.operations.task_client import TaskClient
from dfo_apis.datasets.versions.manifests.origin import catalogue_build_id
from dfo_apis.stores.artifacts.errors import ArtifactCopyMismatchError, ArtifactNotFoundError
from dfo_apis.stores.artifacts.store import RenewingArtifactStore, Tier
from dfo_apis.stores.database.clock import Clock
from dfo_apis.stores.dataset_records.snapshot import WORKING_TIER_RETENTION, StoredArtifactLocation
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate

if TYPE_CHECKING:
    from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps

logger = logging.getLogger(__name__)

# The `request_identity` key that marks an operation as a renewal, with the digest it renews.
RENEW_MARKER = "renew_artifact"

_ZERO_ESTIMATE = Estimate(rows=0, requests=0)
# How far past a location's end of retention the worker's renewal judges it, so the copy renews
# it however the worker's clock stands against the reader's. A renewal name a concurrent renewer
# wrote within the last retention is still adopted.
_PAST_RETENTION = timedelta(minutes=1)


class RenewalDeps(Protocol):
    """What a read that queues a renewal retains: the surface's `Deps` or a request's
    `DefinitionDeps`."""

    @property
    def settings(self) -> DatasetsBuildSettings: ...

    @property
    def operation_store(self) -> OperationStore: ...

    @property
    def task_client(self) -> TaskClient: ...

    @property
    def now(self) -> Clock: ...


def renewal_identity(
    *, subject_id: str, content_version: str, location: StoredArtifactLocation
) -> dict[str, object]:
    """The `request_identity` of the renewal of `location`'s generation, naming the version
    `{subject_id, content_version}` that links it."""
    return {
        "subject_id": subject_id,
        "content_version": content_version,
        RENEW_MARKER: location.artifact_digest,
        "stored_at": location.stored_at.isoformat(),
    }


def renewal_target(request_identity: object) -> tuple[str, datetime] | None:
    """The digest and queued `stored_at` a renewal operation's `request_identity` names, or
    `None` for any other operation."""
    if not isinstance(request_identity, Mapping):
        return None
    digest = request_identity.get(RENEW_MARKER)
    stored_at = request_identity.get("stored_at")
    if not isinstance(digest, str) or not isinstance(stored_at, str):
        return None
    return digest, datetime.fromisoformat(stored_at)


def expiring(location: StoredArtifactLocation, *, now: datetime, margin: timedelta) -> bool:
    """Whether `location` is a working-tier location still available at `now` whose retention ends
    within `margin` of it."""
    if location.tier != Tier.working.value:
        return False
    held_until = location.stored_at + WORKING_TIER_RETENTION
    return now <= held_until <= now + margin


def renew_if_expiring(
    deps: RenewalDeps,
    location: StoredArtifactLocation,
    *,
    subject_id: str,
    content_version: str,
) -> None:
    """Queue the renewal of `location`, linked under `{subject_id, content_version}`, when its
    retention ends within `DATASETS_RENEW_MARGIN_SECONDS`, unless a row for its generation is on
    record. See the module docstring. Every failure is logged and swallowed."""
    operation_store = deps.operation_store
    margin = timedelta(seconds=deps.settings.renew_margin_seconds)
    if isinstance(operation_store, NullOperationStore):
        return
    if not expiring(location, now=deps.now(), margin=margin):
        return
    identity = renewal_identity(
        subject_id=subject_id, content_version=content_version, location=location
    )
    options = HEAD_CHECK_OPTIONS.model_dump(mode="json")
    try:
        build_id = catalogue_build_id()
        operation, wrote = operation_store.create_or_join(
            request_identity=identity,
            options=options,
            coverage_stamp="",
            origin_catalogue_build_id=build_id,
            estimate=_ZERO_ESTIMATE,
            headroom=deps.settings.operation_backlog_max // HEAD_CHECK_HEADROOM_SHARE,
            reset_done=False,
        )
        # A new row, or a reset under a new submission, is this read's to create a task for;
        # a row a concurrent read wrote is that read's, until its create has waited out the
        # recovery interval.
        if wrote:
            dispatch_if_due(
                operation,
                operation_store=operation_store,
                task_client=deps.task_client,
                timeout=HEAD_CHECK_ENQUEUE_TIMEOUT_SECONDS,
            )
        else:
            claim_and_dispatch(
                operation,
                operation_store=operation_store,
                task_client=deps.task_client,
                timeout=HEAD_CHECK_ENQUEUE_TIMEOUT_SECONDS,
            )
    except OperationBacklogFull as exc:
        logger.warning("Datasets renewal of %r not queued: %s", location.artifact_digest, exc)
    except Exception:
        logger.warning(
            "Datasets renewal of %r failed to queue", location.artifact_digest, exc_info=True
        )


def renew_on_hit(deps: RenewalDeps) -> Callable[[str, str, StoredArtifactLocation], None]:
    """The `on_hit` a stored analysis answer's reader passes `analysis.stored_answer`: it queues
    the renewal of the answer's frame file under `deps` (`renew_if_expiring`)."""

    def on_hit(spec_id: str, content_version: str, location: StoredArtifactLocation) -> None:
        renew_if_expiring(deps, location, subject_id=spec_id, content_version=content_version)

    return on_hit


def renew_location(
    *,
    subject_id: str,
    content_version: str,
    digest: str,
    queued_stored_at: datetime,
    deps: DefinitionDeps,
) -> bool:
    """Renew the working-tier location of `digest` linked under `{subject_id,
    content_version}` while its `stored_at` is still the `queued_stored_at` its read saw, and
    return whether the renewal copied the object.

    The object is copied server-side (`RenewingArtifactStore.renew`), judged only past the end
    of that location's retention, so the copy renews it whatever this worker's margin or
    clock: it lands under the next renewal name, or adopts one a concurrent renewer only wrote
    (no copy). No byte of the object enters the worker, so no ledger reservation is active. A
    location whose `stored_at` has moved (renewed since), one that is not linked, bytes already
    gone or disagreeing with their record, and a store that cannot copy server-side renew
    nothing.

    Raises:
        DatasetsStoreUnavailable: The location read failed.
        ArtifactWriteError, ArtifactInventoryError: The copy or its record failed.
    """
    store = deps.artifact_store
    if not isinstance(store, RenewingArtifactStore):
        return False
    location = next(
        (
            linked
            for linked in deps.snapshot_reader.read_artifact_locations(subject_id, content_version)
            if linked.artifact_digest == digest and linked.tier == Tier.working.value
        ),
        None,
    )
    if location is None or location.stored_at != queued_stored_at:
        return False
    held_until = location.stored_at + WORKING_TIER_RETENTION
    within = max(held_until - deps.now(), timedelta(0)) + _PAST_RETENTION
    try:
        renewed = store.renew(digest, size_bytes=location.size_bytes, within=within)
    except (ArtifactNotFoundError, ArtifactCopyMismatchError):
        return False
    return not renewed.deduplicated


__all__ = [
    "RENEW_MARKER",
    "RenewalDeps",
    "expiring",
    "renew_if_expiring",
    "renew_location",
    "renew_on_hit",
    "renewal_identity",
    "renewal_target",
]
