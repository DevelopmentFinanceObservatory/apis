"""Reads the move facts a render deferred, for the worker, with no render of the file.

A render that skips a frame-layout file's move facts for want of time, of a facts' fold permit
or of a graph read (`move_facts.MoveFactsTap.deferred`) links the file with a deferred read
(`manifest_models.deferred_move_facts`): the stamp of the code index it ran under, the refill
attempts made, none yet, and whether the render read a name. Once the link is recorded the
render's caller queues one refill operation for it (`queue_move_facts_refill`) when the link as
written stores that deferral: a link that kept other bytes, or kept a read of the same bytes,
queues nothing. No request waits on the facts.

The operation is an ordinary row, one per link, file and stamp: its `request_identity` is
`{subject_id, content_version, refill_move_facts: <rendering_key>, artifact_digest, stamp:
<facts stamp>}`, so a link re-rendered to new bytes queues a refill of its own, with no members, `HEAD_CHECK_OPTIONS` as its rendering and a zero estimate, as a renewal's is
(`operations.renewal`), so no request can name it and nobody polls it. A row on record for the
link, file and stamp queues nothing more, except a retryable failed row, which `create_or_get` resets
under a new submission, and a `pending` row whose task create was lost, which a later queue
claims once it has waited `ENQUEUE_RECOVERY_SECONDS`. A new row leaves half of
`DATASETS_OPERATION_BACKLOG_MAX` free, and the task create waits at most
`HEAD_CHECK_ENQUEUE_TIMEOUT_SECONDS`. A full backlog, a store error or a failed create is
logged and fails nothing. The deferred read is the refill's record, written with the link: a
read of an analysis root that lists the file from a link storing it queues the refill again
(`queue_served_refills`, from `analysis_roots.LiveRootSource`), so a failed queue or a row
failed retryable is recovered by the next read while the link keeps serving the file.

The worker reads the facts (`refill_move_facts`) under one materialise permit, within
`REFILL_BUDGET_S` of taking it: the version's stored frame (`render.linked_stored_frame`) and
the linked file's bytes from any tier that holds them intact, whose row groups go through the
tap the render's writer feeds (`render.file_move_facts`), with the version's trace, coverage
and judged record as the render read them. It stores the read with the link only while the
link stores the deferred read it refilled, the same digest, stamp and attempts
(`VersionRecordWriter.settle_move_facts`). A read deferred again counts one more attempt on
the link and hands the operation back to Cloud Tasks, which delivers it again after its
backoff; the `MAX_REFILL_ATTEMPTS`th deferred attempt, or one on the operation's last
delivery, settles a stamped null, so the link states none for good under that index. A stored
frame or file no tier holds any more settles a null too. A link that now links other bytes,
or stores anything but that deferred read, as one a later render or another refill wrote, is
left as it is.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol, cast

from artifact_store import Tier
from artifact_store.errors import ArtifactIntegrityError, ArtifactNotFoundError
from dataset_store.snapshot import ManifestFacts, select_servable_locations
from datasets_api.admission import bounded_materialise_slot
from datasets_api.config import DatasetsBuildSettings
from datasets_api.default_enrichment import coverage_roles
from datasets_api.manifest import provenance_refs_of
from datasets_api.manifest_models import (
    ArtifactEntryModel,
    CoverageModel,
    deferred_move_facts,
    move_facts_deferral,
)
from datasets_api.move_facts import facts_stamp, served_partial_years
from datasets_api.operation_store import (
    NullOperationStore,
    OperationBacklogFull,
    OperationStore,
    compute_operation_id,
)
from datasets_api.operations.dispatch import ENQUEUE_RECOVERY_SECONDS, dispatch_if_due
from datasets_api.operations.head_check import (
    HEAD_CHECK_ENQUEUE_TIMEOUT_SECONDS,
    HEAD_CHECK_HEADROOM_SHARE,
    HEAD_CHECK_OPTIONS,
)
from datasets_api.operations.task_client import TaskClient
from datasets_api.origin import catalogue_build_id
from datasets_api.render import file_move_facts, linked_stored_frame, rendering_options
from datasets_api.version_store import enriched_rendering_key
from datasets_api.versions import ArtifactRecord
from materialise.trace import stated_five_tuples
from series_coverage.index import Estimate

if TYPE_CHECKING:
    from dataset_store.snapshot import SnapshotReader, StoredArtifactLocation
    from datasets_api.current import DefinitionDeps

logger = logging.getLogger(__name__)

# The `request_identity` key that marks an operation as a move facts refill, holding the
# rendering key of the link it refills.
REFILL_MARKER = "refill_move_facts"

MAX_REFILL_ATTEMPTS = 3
"""The refill attempts a deferred read takes before the link settles a stamped null."""

REFILL_BUDGET_S = 30.0
"""The longest one refill's facts may take once it holds its permit, the reads of the stored
frame and the file and the summed read's fold included, within the run's work deadline. The
facts of a 2,000,000-row CRS frame of 40 StatVars take 1.2 to 4.4 s."""

_ZERO_ESTIMATE = Estimate(rows=0, requests=0)
_RECOVERY = timedelta(seconds=ENQUEUE_RECOVERY_SECONDS)


def refill_identity(
    *,
    subject_id: str,
    content_version: str,
    rendering_key: str,
    artifact_digest: str,
    stamp: str,
) -> dict[str, object]:
    """The `request_identity` of the refill of the link `rendering_key` of `{subject_id,
    content_version}` to the file of `artifact_digest` under the facts stamp `stamp`. A link
    replaced by other bytes is a refill of its own."""
    return {
        "subject_id": subject_id,
        "content_version": content_version,
        REFILL_MARKER: rendering_key,
        "artifact_digest": artifact_digest,
        "stamp": stamp,
    }


@dataclass(frozen=True)
class RefillTarget:
    """The link, the file and the facts stamp a refill operation names."""

    rendering_key: str
    artifact_digest: str
    stamp: str


def refill_target(request_identity: object) -> RefillTarget | None:
    """What a refill operation's `request_identity` names (`refill_identity`), or `None` for
    any other operation."""
    if not isinstance(request_identity, Mapping):
        return None
    key = request_identity.get(REFILL_MARKER)
    digest = request_identity.get("artifact_digest")
    stamp = request_identity.get("stamp")
    if not isinstance(key, str) or not isinstance(digest, str) or not isinstance(stamp, str):
        return None
    return RefillTarget(rendering_key=key, artifact_digest=digest, stamp=stamp)


class RefillQueueDeps(Protocol):
    """What a render's caller that queues a refill holds: a request's `DefinitionDeps` or
    `serve.ServeDeps`."""

    @property
    def settings(self) -> DatasetsBuildSettings: ...

    @property
    def operation_store(self) -> OperationStore: ...

    @property
    def task_client(self) -> TaskClient: ...

    @property
    def snapshot_reader(self) -> SnapshotReader | None: ...


def queue_move_facts_refill(
    deps: RefillQueueDeps,
    *,
    subject_id: str,
    content_version: str,
    artifact: ArtifactRecord,
) -> None:
    """Queue the refill of `artifact`'s link under `{subject_id, content_version}`, once it is
    recorded, when the link as written stores `artifact`'s deferred read
    (`manifest_models.deferred_move_facts`), unless a live row for the link, the file and the
    stamp is on record. A link that kept other bytes, or kept a stored read over the deferred
    one (`version_store._keeps_stored_facts`), queues nothing. See the module docstring.
    Every failure is logged and swallowed."""
    stored = artifact.move_facts
    stamp = stored.get("stamp") if stored is not None else None
    if (
        not _queues(deps)
        or not isinstance(stamp, str)
        or move_facts_deferral(stored, artifact_digest=artifact.artifact_digest, stamp=stamp)
        is None
    ):
        return
    key = enriched_rendering_key(artifact.rendering, artifact.enrichment_digest)
    with _logged_failure(subject_id):
        reader = cast("SnapshotReader", deps.snapshot_reader)
        written = next(
            (
                location
                for location in reader.read_artifact_locations(subject_id, content_version)
                if location.rendering_key == key
            ),
            None,
        )
        if written is not None and written.artifact_digest == artifact.artifact_digest:
            _queue_link(
                deps,
                subject_id=subject_id,
                content_version=content_version,
                written=written,
                stamp=stamp,
            )


def queue_served_refills(
    deps: RefillQueueDeps,
    *,
    subject_id: str,
    content_version: str,
    artifacts: Iterable[ArtifactEntryModel],
    stamp: str,
) -> None:
    """Queue the refill of each link of `{subject_id, content_version}` that serves one of
    `artifacts`, a stored version's listed files, and stores a deferred read of it under
    `stamp`, the serving index's (`ArtifactEntryModel.move_facts_deferred`), unless a live row
    for the link, the file and the stamp is on record. The deferred read is written with the
    link, so a refill whose first queue failed, for a full backlog, a store error or a lost
    task create, or whose row failed retryable, is queued by the next read of the file. A
    read listing no deferred file reads nothing. Every failure is logged and swallowed."""
    deferred = {
        artifact.artifact_digest
        for artifact in artifacts
        if artifact.move_facts_deferred and artifact.move_facts_stamp is None
    }
    if not deferred or not _queues(deps):
        return
    with _logged_failure(subject_id):
        reader = cast("SnapshotReader", deps.snapshot_reader)
        links = {
            location.rendering_key: location
            for location in reader.read_artifact_locations(subject_id, content_version)
            if location.artifact_digest in deferred
        }
        for written in links.values():
            _queue_link(
                deps,
                subject_id=subject_id,
                content_version=content_version,
                written=written,
                stamp=stamp,
            )


def _queues(deps: RefillQueueDeps) -> bool:
    return not isinstance(deps.operation_store, NullOperationStore) and (
        deps.snapshot_reader is not None
    )


@contextmanager
def _logged_failure(subject_id: str) -> Iterator[None]:
    try:
        yield
    except OperationBacklogFull as exc:
        logger.warning("Datasets move facts refill of %r not queued: %s", subject_id, exc)
    except Exception:
        logger.warning(
            "Datasets move facts refill of %r failed to queue", subject_id, exc_info=True
        )


def _queue_link(
    deps: RefillQueueDeps,
    *,
    subject_id: str,
    content_version: str,
    written: StoredArtifactLocation,
    stamp: str,
) -> None:
    """Queue the refill of `written`, a link as stored, when it stores a deferred read of its
    file under `stamp` and no row for it is live: create a missing row, reset a retryable
    failed one, or claim a `pending` row whose task create was lost once it has waited
    `ENQUEUE_RECOVERY_SECONDS`."""
    if (
        move_facts_deferral(
            written.move_facts, artifact_digest=written.artifact_digest, stamp=stamp
        )
        is None
    ):
        return
    identity = refill_identity(
        subject_id=subject_id,
        content_version=content_version,
        rendering_key=written.rendering_key,
        artifact_digest=written.artifact_digest,
        stamp=stamp,
    )
    options = HEAD_CHECK_OPTIONS.model_dump(mode="json")
    operation_store = deps.operation_store
    build_id = catalogue_build_id()
    before = operation_store.get(
        compute_operation_id(
            request_identity=identity, origin_catalogue_build_id=build_id, options=options
        )
    )
    if before is None or (before.state == "failed" and before.retryable):
        operation = operation_store.create_or_get(
            request_identity=identity,
            options=options,
            coverage_stamp="",
            origin_catalogue_build_id=build_id,
            estimate=_ZERO_ESTIMATE,
            headroom=deps.settings.operation_backlog_max // HEAD_CHECK_HEADROOM_SHARE,
        )
        # A row a concurrent queue wrote is that queue's to create a task for.
        if before is not None and before.submission_count == operation.submission_count:
            return
    elif before.state == "pending" and before.dispatched_at is None:
        claimed = operation_store.claim_dispatch_retry(
            before.id, submission_count=before.submission_count, retry_after=_RECOVERY
        )
        if claimed is None:
            return
        operation = claimed
    else:
        return
    dispatch_if_due(
        operation,
        operation_store=operation_store,
        task_client=deps.task_client,
        timeout=HEAD_CHECK_ENQUEUE_TIMEOUT_SECONDS,
    )


class RefillOutcome(StrEnum):
    """What a refill did: stored facts, settled a stamped null, counted a deferred attempt,
    or found nothing to refill."""

    STORED = "stored"
    SETTLED = "settled"
    DEFERRED = "deferred"
    NOTHING = "nothing"


@dataclass(frozen=True)
class _Link:
    location: StoredArtifactLocation
    enrichment_digest: str | None
    attempts: int
    graph: bool


def _deferred_link(
    deps: DefinitionDeps,
    locations: list[StoredArtifactLocation],
    *,
    target: RefillTarget,
) -> _Link | None:
    """The link `target` names among `locations` when it still links the file `target` names
    and stores a deferred read of it under `target`'s stamp, the serving index's, keyed under
    the serving index's enrichment digest."""
    key, stamp = target.rendering_key, target.stamp
    if stamp != facts_stamp(deps.code_index):
        return None
    location = next((link for link in locations if link.rendering_key == key), None)
    if location is None or location.artifact_digest != target.artifact_digest:
        return None
    deferral = move_facts_deferral(
        location.move_facts, artifact_digest=location.artifact_digest, stamp=stamp
    )
    if deferral is None:
        return None
    # A link rendered under the serving index is keyed under its digest, which salts only a
    # rendering that carries a party kind (`enriched_rendering_key`); a link of another digest
    # is one a later render replaces.
    enrichment_digest = deps.code_index.enrichment_digest
    if enriched_rendering_key(location.rendering, enrichment_digest) != key:
        return None
    attempts = deferral.get("attempts")
    return _Link(
        location=location,
        enrichment_digest=enrichment_digest,
        attempts=attempts if isinstance(attempts, int) else 0,
        graph=deferral.get("graph") is True,
    )


def refill_move_facts(
    *,
    subject_id: str,
    content_version: str,
    target: RefillTarget,
    deps: DefinitionDeps,
    final: bool,
) -> RefillOutcome:
    """Read and store the move facts of the link of `{subject_id, content_version}` that
    `target` names, whose render deferred them, with no render of its file. See the module
    docstring. `final` says the operation has no further delivery, so a deferred read settles.

    Raises:
        DatasetsStoreUnavailable: A store read or write failed.
        MintBackpressure: No materialise permit came free in time.
    """
    locations = list(deps.snapshot_reader.read_artifact_locations(subject_id, content_version))
    link = _deferred_link(deps, locations, target=target)
    stamp = target.stamp
    if link is None:
        return RefillOutcome.NOTHING
    location = link.location
    options = rendering_options(location.rendering, site=deps.settings.site)
    stored = deps.snapshot_reader.read_version(subject_id, content_version)
    facts = stored.facts if stored is not None else None
    if options is None or not isinstance(facts, ManifestFacts):
        return _store(deps, subject_id, content_version, link, stamp=stamp, envelope_facts=None)
    with bounded_materialise_slot(
        deps.materialise_semaphore,
        wait_seconds=deps.settings.materialise_wait_seconds,
        deadline=deps.deadline,
    ):
        deadline = _refill_deadline(deps)
        frame = linked_stored_frame(locations, artifact_store=deps.artifact_store, now=deps.now())
        data = _file_bytes(deps, locations, artifact_digest=location.artifact_digest)
        if frame is None or data is None:
            # The frame or the file left every tier, so no read of these bytes is due.
            return _store(deps, subject_id, content_version, link, stamp=stamp, envelope_facts=None)
        trace = facts.trace
        resolved = cast("list[dict[str, object]]", trace.get("resolved_stat_vars") or [])
        coverage = CoverageModel.model_validate(facts.coverage)
        read = file_move_facts(
            data,
            frame=frame,
            options=options,
            code_index=deps.code_index,
            enrichment=deps.enrichment,
            resolved_stat_var_refs=_refs(resolved),
            provenance_refs=provenance_refs_of(
                cast("list[dict[str, object]]", trace.get("facets") or [])
            ),
            partial_years=served_partial_years(coverage, incomplete_after=facts.incomplete_after),
            subject_id=subject_id,
            identity=facts.definition.get("identity"),
            stated_five_tuples=stated_five_tuples(resolved),
            version_roles=coverage_roles(coverage),
            graph=link.graph,
            groupby_fold_max_rows=deps.settings.groupby_fold_max_rows,
            deadline=deadline,
        )
    if not read.deferred:
        return _store(
            deps,
            subject_id,
            content_version,
            link,
            stamp=stamp,
            envelope_facts=None if read.facts is None else read.facts.model_dump(mode="json"),
        )
    if final or link.attempts + 1 >= MAX_REFILL_ATTEMPTS:
        return _store(deps, subject_id, content_version, link, stamp=stamp, envelope_facts=None)
    if not _record(
        deps,
        subject_id,
        content_version,
        link,
        deferred_move_facts(
            artifact_digest=location.artifact_digest,
            stamp=stamp,
            attempts=link.attempts + 1,
            graph=link.graph,
        ),
    ):
        return RefillOutcome.NOTHING
    return RefillOutcome.DEFERRED


def _refs(resolved: list[dict[str, object]]) -> tuple[str, ...]:
    # The import is deferred: `serve` imports this module's queue.
    from datasets_api.serve import refs_from_resolved_stat_vars

    return refs_from_resolved_stat_vars(resolved)


def _refill_deadline(deps: DefinitionDeps) -> float:
    ends = time.monotonic() + REFILL_BUDGET_S
    return ends if deps.work_deadline is None else min(ends, deps.work_deadline)


def _file_bytes(
    deps: DefinitionDeps, locations: Iterable[StoredArtifactLocation], *, artifact_digest: str
) -> bytes | None:
    """The bytes of `artifact_digest` from the first tier of its `locations`, the version's
    links, that holds them intact, its servable locations first, or `None` when none does."""
    held = [location for location in locations if location.artifact_digest == artifact_digest]
    servable = select_servable_locations(held, now=deps.now())
    tiers = dict.fromkeys(
        Tier(location.tier)
        for location in (*servable, *(location for location in held if location not in servable))
    )
    for tier in tiers:
        try:
            return deps.artifact_store.get(artifact_digest=artifact_digest, tier=tier)
        except (ArtifactNotFoundError, ArtifactIntegrityError):
            continue
    return None


def _store(
    deps: DefinitionDeps,
    subject_id: str,
    content_version: str,
    link: _Link,
    *,
    stamp: str,
    envelope_facts: object,
) -> RefillOutcome:
    """Store a read of the link's bytes under `stamp`: `envelope_facts`, null when the file
    states none. `NOTHING` when the link no longer stores the deferred read refilled."""
    if not _record(
        deps,
        subject_id,
        content_version,
        link,
        {
            "artifact_digest": link.location.artifact_digest,
            "stamp": stamp,
            "facts": envelope_facts,
        },
    ):
        return RefillOutcome.NOTHING
    return RefillOutcome.STORED if envelope_facts is not None else RefillOutcome.SETTLED


def _record(
    deps: DefinitionDeps,
    subject_id: str,
    content_version: str,
    link: _Link,
    move_facts: Mapping[str, object],
) -> bool:
    """Store `move_facts` with the link while it stores the deferred read the refill read
    (`VersionRecordWriter.settle_move_facts`), and say whether it did."""
    location = link.location
    assert location.move_facts is not None
    return deps.version_writer.settle_move_facts(
        subject_id=subject_id,
        content_version=content_version,
        rendering_key=location.rendering_key,
        artifact_digest=location.artifact_digest,
        expected=location.move_facts,
        move_facts=move_facts,
    )


__all__ = [
    "MAX_REFILL_ATTEMPTS",
    "REFILL_MARKER",
    "RefillOutcome",
    "RefillTarget",
    "queue_move_facts_refill",
    "queue_served_refills",
    "refill_identity",
    "refill_move_facts",
    "refill_target",
]
