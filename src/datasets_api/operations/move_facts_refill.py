"""Reads the move facts a render deferred, for the worker, with no render of the file.

A render that skips a frame-layout file's move facts for want of time, of a facts' fold permit
or of a graph read (`move_facts.MoveFactsTap.deferred`) links the file with a deferred read
(`manifest_models.deferred_move_facts`): the stamp of the code index it ran under, the refill
attempts made, none yet, and whether the render read a name. Once the link is recorded the
render's caller queues one refill operation for it (`queue_move_facts_refill`), so no request
waits on the facts.

The operation is an ordinary row, one per link and stamp: its `request_identity` is
`{subject_id, content_version, refill_move_facts: <rendering_key>, stamp: <facts stamp>}`, with
no members, `HEAD_CHECK_OPTIONS` as its rendering and a zero estimate, as a renewal's is
(`operations.renewal`), so no request can name it and nobody polls it. A row on record for the
link and stamp queues nothing more, except a retryable failed row, which `create_or_get` resets
under a new submission, and a `pending` row whose task create was lost, which a later queue
claims once it has waited `ENQUEUE_RECOVERY_SECONDS`. A new row leaves half of
`DATASETS_OPERATION_BACKLOG_MAX` free, and the task create waits at most
`HEAD_CHECK_ENQUEUE_TIMEOUT_SECONDS`. A full backlog, a store error or a failed create is
logged and fails nothing.

The worker reads the facts (`refill_move_facts`) under one materialise permit: the version's
stored frame (`render.linked_stored_frame`) and the linked file's bytes, whose row groups go
through the tap the render's writer feeds (`render.file_move_facts`), with the version's
trace, coverage and judged record as the render read them. It stores the read with the link,
against its digest and stamp (`version_store._insert_artifact`). A read deferred again counts
one more attempt on the link and hands the operation back to Cloud Tasks, which delivers it
again after its backoff; the `MAX_REFILL_ATTEMPTS`th deferred attempt, or one on the
operation's last delivery, settles a stamped null, so the link states none for good under that
index. A stored frame or file no tier holds any more settles a null too. A link that stores
anything but a deferred read of the same bytes under the serving stamp, as one a later render
read, is left as it is.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import timedelta
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol, cast

from artifact_store import Tier
from artifact_store.errors import ArtifactIntegrityError, ArtifactNotFoundError
from dataset_store.snapshot import ManifestFacts
from datasets_api.admission import bounded_materialise_slot
from datasets_api.config import DatasetsBuildSettings
from datasets_api.default_enrichment import coverage_roles
from datasets_api.manifest import provenance_refs_of
from datasets_api.manifest_models import (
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
from datasets_api.version_store import enriched_rendering_key, rendering_key
from datasets_api.versions import ArtifactRecord
from materialise.trace import stated_five_tuples
from series_coverage.index import Estimate

if TYPE_CHECKING:
    from dataset_store.snapshot import StoredArtifactLocation
    from datasets_api.current import DefinitionDeps

logger = logging.getLogger(__name__)

# The `request_identity` key that marks an operation as a move facts refill, holding the
# rendering key of the link it refills.
REFILL_MARKER = "refill_move_facts"

MAX_REFILL_ATTEMPTS = 3
"""The refill attempts a deferred read takes before the link settles a stamped null."""

REFILL_BUDGET_S = 30.0
"""The longest one refill's facts may take, the summed read's fold included, within the run's
work deadline. The facts of a 2,000,000-row CRS frame of 40 StatVars take about 1.5 s."""

_ZERO_ESTIMATE = Estimate(rows=0, requests=0)
_RECOVERY = timedelta(seconds=ENQUEUE_RECOVERY_SECONDS)


def refill_identity(
    *, subject_id: str, content_version: str, rendering_key: str, stamp: str
) -> dict[str, object]:
    """The `request_identity` of the refill of the link `rendering_key` of `{subject_id,
    content_version}` under the facts stamp `stamp`."""
    return {
        "subject_id": subject_id,
        "content_version": content_version,
        REFILL_MARKER: rendering_key,
        "stamp": stamp,
    }


def refill_target(request_identity: object) -> tuple[str, str] | None:
    """The rendering key and facts stamp a refill operation's `request_identity` names, or
    `None` for any other operation."""
    if not isinstance(request_identity, Mapping):
        return None
    key = request_identity.get(REFILL_MARKER)
    stamp = request_identity.get("stamp")
    if not isinstance(key, str) or not isinstance(stamp, str):
        return None
    return key, stamp


class RefillQueueDeps(Protocol):
    """What a render's caller that queues a refill holds: a request's `DefinitionDeps` or
    `serve.ServeDeps`."""

    @property
    def settings(self) -> DatasetsBuildSettings: ...

    @property
    def operation_store(self) -> OperationStore: ...

    @property
    def task_client(self) -> TaskClient: ...


def queue_move_facts_refill(
    deps: RefillQueueDeps,
    *,
    subject_id: str,
    content_version: str,
    artifact: ArtifactRecord,
) -> None:
    """Queue the refill of `artifact`'s link under `{subject_id, content_version}` when it
    stores a deferred read (`manifest_models.deferred_move_facts`), unless a row for the link
    and stamp is on record. See the module docstring. Every failure is logged and swallowed."""
    stored = artifact.move_facts
    stamp = stored.get("stamp") if stored is not None else None
    if (
        isinstance(deps.operation_store, NullOperationStore)
        or not isinstance(stamp, str)
        or move_facts_deferral(stored, artifact_digest=artifact.artifact_digest, stamp=stamp)
        is None
    ):
        return
    identity = refill_identity(
        subject_id=subject_id,
        content_version=content_version,
        rendering_key=enriched_rendering_key(artifact.rendering, artifact.enrichment_digest),
        stamp=stamp,
    )
    options = HEAD_CHECK_OPTIONS.model_dump(mode="json")
    operation_store = deps.operation_store
    try:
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
    except OperationBacklogFull as exc:
        logger.warning("Datasets move facts refill of %r not queued: %s", subject_id, exc)
    except Exception:
        logger.warning(
            "Datasets move facts refill of %r failed to queue", subject_id, exc_info=True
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
    key: str,
    stamp: str,
) -> _Link | None:
    """The link `key` among `locations` when it stores a deferred read under `stamp`, the
    serving index's, with the enrichment digest its key is salted with."""
    if stamp != facts_stamp(deps.code_index):
        return None
    location = next((link for link in locations if link.rendering_key == key), None)
    if location is None:
        return None
    deferral = move_facts_deferral(
        location.move_facts, artifact_digest=location.artifact_digest, stamp=stamp
    )
    if deferral is None:
        return None
    enrichment_digest = deps.code_index.enrichment_digest
    if enriched_rendering_key(location.rendering, enrichment_digest) != key:
        if rendering_key(location.rendering) != key:
            return None
        enrichment_digest = None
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
    key: str,
    stamp: str,
    deps: DefinitionDeps,
    final: bool,
) -> RefillOutcome:
    """Read and store the move facts of the link `key` of `{subject_id, content_version}`
    whose render deferred them under `stamp`, with no render of its file. See the module
    docstring. `final` says the operation has no further delivery, so a deferred read settles.

    Raises:
        DatasetsStoreUnavailable: A store read or write failed.
        MintBackpressure: No materialise permit came free in time.
    """
    locations = list(deps.snapshot_reader.read_artifact_locations(subject_id, content_version))
    link = _deferred_link(deps, locations, key=key, stamp=stamp)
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
        frame = linked_stored_frame(locations, artifact_store=deps.artifact_store, now=deps.now())
        data = _file_bytes(deps, location)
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
            deadline=_refill_deadline(deps),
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
        _store(deps, subject_id, content_version, link, stamp=stamp, envelope_facts=None)
        return RefillOutcome.SETTLED
    _record(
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
    )
    return RefillOutcome.DEFERRED


def _refs(resolved: list[dict[str, object]]) -> tuple[str, ...]:
    # The import is deferred: `serve` imports this module's queue.
    from datasets_api.serve import refs_from_resolved_stat_vars

    return refs_from_resolved_stat_vars(resolved)


def _refill_deadline(deps: DefinitionDeps) -> float:
    ends = time.monotonic() + REFILL_BUDGET_S
    return ends if deps.work_deadline is None else min(ends, deps.work_deadline)


def _file_bytes(deps: DefinitionDeps, location: StoredArtifactLocation) -> bytes | None:
    try:
        return deps.artifact_store.get(
            artifact_digest=location.artifact_digest, tier=Tier(location.tier)
        )
    except (ArtifactNotFoundError, ArtifactIntegrityError):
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
    states none."""
    _record(
        deps,
        subject_id,
        content_version,
        link,
        {
            "artifact_digest": link.location.artifact_digest,
            "stamp": stamp,
            "facts": envelope_facts,
        },
    )
    return RefillOutcome.STORED if envelope_facts is not None else RefillOutcome.SETTLED


def _record(
    deps: DefinitionDeps,
    subject_id: str,
    content_version: str,
    link: _Link,
    move_facts: Mapping[str, object],
) -> None:
    location = link.location
    deps.version_writer.record_artifact(
        subject_id=subject_id,
        content_version=content_version,
        artifact=ArtifactRecord(
            artifact_digest=location.artifact_digest,
            rendering=location.rendering,
            media_type=location.media_type,
            enrichment_digest=link.enrichment_digest,
            move_facts=dict(move_facts),
        ),
    )


__all__ = [
    "MAX_REFILL_ATTEMPTS",
    "REFILL_MARKER",
    "RefillOutcome",
    "queue_move_facts_refill",
    "refill_identity",
    "refill_move_facts",
    "refill_target",
]
