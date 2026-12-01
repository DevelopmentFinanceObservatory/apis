"""Reads the move facts a render deferred, for the worker, with no render of the file.

A render that skips a frame-layout file's move facts for want of time, of a price that holds
their summed read (`pricing.render_with_facts`) or of a graph read
(`move_facts.MoveFactsTap.deferred`) links the file with a deferred read
(`manifest_models.deferred_move_facts`): the stamp of the code index it ran under, the refill
attempts made, none yet, and whether the render read a name. Once the link is recorded the
render's caller queues one refill operation for it (`queue_move_facts_refill`) when the link as
written stores that deferral: a link that kept other bytes, or kept a read of the same bytes,
queues nothing. No request waits on the facts.

The operation is an ordinary row, one per link, file and stamp: its `request_identity` is
`{subject_id, content_version, refill_move_facts: <rendering_key>, artifact_digest, stamp:
<facts stamp>}`, so a link re-rendered to new bytes queues a refill of its own, with no members, `HEAD_CHECK_OPTIONS` as its rendering and a zero estimate, as a renewal's is
(`operations.renewal`), so no request can name it and nobody polls it. A live row on record for
the link, file and stamp queues nothing more. A retryable failed row, and a completed one, since
the link stores the deferred read again, `create_or_get` resets under a new submission; a
`pending` row whose task create was lost a later queue claims once it has waited
`ENQUEUE_RECOVERY_SECONDS`. A new row leaves half of
`DATASETS_OPERATION_BACKLOG_MAX` free, and the task create waits at most
`HEAD_CHECK_ENQUEUE_TIMEOUT_SECONDS`. A full backlog, a store error or a failed create is
logged and fails nothing. The deferred read is the refill's record, written with the link: a
read of an analysis root that lists the file from a link storing it queues the refill again
(`queue_served_refills`, which `analysis_roots.LiveRootSource` hands to the surface's task
create pool, off the request), so a failed queue or a row
failed retryable is recovered by the next read while the link keeps serving the file. The same
read queues the refill of a stale link, a bare frame-layout Parquet file whose link stores no
read of its bytes under the serving index's facts stamp, as every link does after a change of
the facts format or the code index: it first stores a deferred read of the bytes under that
stamp with the link while the link still stores what the read found
(`VersionRecordWriter.settle_move_facts`), so a link a render under another index wrote since
is left as it is, and then queues the refill of that deferred read, the row a render's
deferral queues. The serve states no facts for the link until the refill stores them.

The worker reads the facts (`refill_move_facts`) under a ledger reservation, taken as the
background class (`ledger.admitting_as`) with no wait, and priced before it reads a byte from
the records it reads first (`pricing.facts_refill`): the file, the stored frame at the rows
its version records and the summed read's fold. A reservation the ledger declines raises
`MintBackgroundDeclined`, which releases the operation for a later delivery. The worker's
one-holder ledger holds `DatasetsBuildSettings.single_holder_bytes`, sized to hold a refill of
`DATASETS_ASYNC_MAX_ROWS` rows whose file holds at most `config.REFILL_FILE_BYTES_PER_ROW` a
row, so a price past its class's cap fits no worker of these settings. A frame priced past
it is passed over for the next serving frame; when every frame not found gone is, the refill
reads nothing, settles a stamped null recording the ledger it passed
(`manifest_models.over_ledger_move_facts`) and returns `RefillOutcome.OVER_LEDGER`, which the
worker logs and completes as a settled read. Once the environment sizes a larger one-holder
ledger, as a larger `DATASETS_ASYNC_MAX_ROWS` does, a root read treats that null as unread
(`manifest_models.move_facts_read`) and queues the refill again. The graph is never read under the reservation: a first pass
answers no name and ends at the first ref the facts ask for, the names are read holding
nothing, and a second pass under a new reservation reads the facts with them (`_ReadNames`);
a pass that asks a ref the names lack, or a name read that fails for any reason, defers the
read. It reads within `REFILL_BUDGET_S` of its first reservation: the first stored frame a
tier holds of those that serve the version (`recorded_rendering.serving_frames`), a derived
version's own and then its base version's (`render.linked_stored_frame`), each priced and
reserved alone just before it is read, so a frame it never reads refuses nothing, a frame
whose only copy left is a frame1 document past the decode bound counting as gone, and the linked
file's bytes from any tier that holds them intact, whose row groups go through the
tap the render's writer feeds (`render.file_move_facts`), with the version's trace, coverage
and judged record as the render read them. It stores the read with the link only while the
link stores the deferred read it refilled, the same digest, stamp and attempts
(`VersionRecordWriter.settle_move_facts`). A read deferred again counts one more attempt on
the link and hands the operation back to Cloud Tasks, which delivers it again after its
backoff; the `MAX_REFILL_ATTEMPTS`th deferred attempt, or one on the operation's last
delivery, settles a stamped null, so the link states none for good under that index. A stored
frame or file no tier holds any more settles a null too. A link that now links other bytes,
or stores anything but that deferred read, as one a later render or another refill wrote, is
left as it is. A worker serving another code index than the one whose stamp the operation
names, as during a deploy, reads nothing and fails the row retryable, so the next analysis
root read that lists the file unread queues it again; no other serve of the file does.

A derived version's links (an `ops_` subject) are never refilled: the record its frame file's
link holds was written by the run that computed the frame, from facts its roots carried, which
no read of the file can state. Every queue and the worker leave such a link as it is; its
record moves only through an analysis run of the pair (`analysis._recorded_facts`).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Collection, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol, cast

from artifact_store import Tier
from artifact_store.errors import ArtifactIntegrityError, ArtifactNotFoundError
from dataset_store.snapshot import ManifestFacts, select_servable_locations
from datasets_api import pricing
from datasets_api.admission import bounded_materialise_slot
from datasets_api.config import DatasetsBuildSettings, PublicSiteSettings
from datasets_api.default_enrichment import coverage_roles
from datasets_api.ledger import CallerClass, CapacityOverCeiling, admitting_as
from datasets_api.manifest import provenance_refs_of, stored_manifest
from datasets_api.manifest_models import (
    ArtifactEntryModel,
    CoverageModel,
    deferred_move_facts,
    move_facts_deferral,
    move_facts_read,
    over_ledger_move_facts,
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
from datasets_api.recorded_rendering import serving_frames
from datasets_api.render import (
    FRAME_LAYOUT,
    LAYOUT_KEY,
    FileMoveFacts,
    Frame1PastDecodeBound,
    FrameMode,
    file_move_facts,
    is_canonical_frame_rendering,
    linked_stored_frame,
    refuse_frame1_past_decode_bound,
    rendering_options,
    states_move_facts,
)
from datasets_api.version_store import enriched_rendering_key
from datasets_api.versions import ArtifactRecord, VersionRecordWriter
from materialise.formats import FRAME1_MEDIA_TYPE
from materialise.trace import stated_five_tuples
from series_coverage.index import Estimate

if TYPE_CHECKING:
    from dataset_store.snapshot import SnapshotReader, StoredArtifactLocation, StoredVersion
    from datasets_api.current import DefinitionDeps
    from materialise.enrichment import EnrichmentLookup

logger = logging.getLogger(__name__)

# The `request_identity` key that marks an operation as a move facts refill, holding the
# rendering key of the link it refills.
REFILL_MARKER = "refill_move_facts"

MAX_REFILL_ATTEMPTS = 3
"""The refill attempts a deferred read takes before the link settles a stamped null."""

REFILL_BUDGET_S = 30.0
"""The longest one refill's facts may take from its first reservation, both passes, the reads
of the stored frame and the file and the summed read's fold included, within the run's work
deadline. The facts of a 2,000,000-row CRS frame of 40 StatVars take 1.2 to 4.4 s."""

_ZERO_ESTIMATE = Estimate(rows=0, requests=0)

# The subject id prefix of a derived version, whose links no refill touches.
_DERIVED_SUBJECT_PREFIX = "ops_"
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
    content_version}` to the file of `artifact_digest` under the facts stamp `stamp`, whichever
    read queued it. A link replaced by other bytes is a refill of its own."""
    return {
        "subject_id": subject_id,
        "content_version": content_version,
        REFILL_MARKER: rendering_key,
        "artifact_digest": artifact_digest,
        "stamp": stamp,
    }


@dataclass(frozen=True)
class RefillTarget:
    """The link, the file and the facts stamp a refill operation names (`refill_identity`)."""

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


def _stored_stamp(stored: Mapping[str, object] | None) -> str:
    """The stamp of the move facts a link stores, `""` when it stores none or none stamped."""
    stamp = stored.get("stamp") if stored is not None else None
    return stamp if isinstance(stamp, str) else ""


def _stale(
    location: StoredArtifactLocation,
    *,
    stamp: str,
    enrichment_digest: str | None,
    site: PublicSiteSettings,
) -> bool:
    """Whether the link `location` is a stale one the refill reads: a bare frame-layout
    Parquet file (`render.states_move_facts`) keyed under `enrichment_digest`, the serving
    index's, that stores no read of its bytes under `stamp`, the serving index's facts stamp,
    and no deferred read of them under it. A link of another key is one a later render
    replaces."""
    if move_facts_read(
        location.move_facts, artifact_digest=location.artifact_digest, stamp=stamp
    ) or move_facts_deferral(
        location.move_facts, artifact_digest=location.artifact_digest, stamp=stamp
    ):
        return False
    if enriched_rendering_key(location.rendering, enrichment_digest) != location.rendering_key:
        return False
    return _states_move_facts(location.rendering, site=site)


def _states_move_facts(rendering: Mapping[str, object], *, site: PublicSiteSettings) -> bool:
    options = rendering_options(rendering, site=site)
    return options is not None and states_move_facts(options)


def refill_due(artifact: ArtifactEntryModel) -> bool:
    """Whether the listed file `artifact` may be due a refill (`queue_served_refills`): it
    states no read under the serving index (`ArtifactEntryModel.move_facts_stamp`) and its
    link stores a deferred read, or it is named as a bare frame-layout Parquet file, which its
    link confirms (`_stale`)."""
    rendering = artifact.rendering
    return artifact.move_facts_stamp is None and (
        artifact.move_facts_deferred
        or (
            rendering.get(LAYOUT_KEY) == FRAME_LAYOUT
            and rendering.get("format") == "parquet"
            and not rendering.get("bundle")
        )
    )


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

    @property
    def version_writer(self) -> VersionRecordWriter: ...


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
        subject_id.startswith(_DERIVED_SUBJECT_PREFIX)
        or not _queues(deps)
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
        if (
            written is not None
            and written.artifact_digest == artifact.artifact_digest
            and move_facts_deferral(
                written.move_facts, artifact_digest=written.artifact_digest, stamp=stamp
            )
            is not None
        ):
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
    enrichment_digest: str | None,
) -> None:
    """Queue the refill of each link of `{subject_id, content_version}` that serves one of
    `artifacts`, a stored version's listed files, and stores no read of it under `stamp`, the
    serving index's facts stamp, unless a live row for the link, the file and the stamp is on
    record. A link storing a deferred read of the file under `stamp`
    (`ArtifactEntryModel.move_facts_deferred`) queues its refill. So does a stale link
    (`_stale`), a bare frame-layout Parquet file keyed under `enrichment_digest` whose facts
    were read under another stamp, an older facts format or code index, or not read, once
    the link stores a deferred read under `stamp` in place of what this read found
    (`_defer_stale`); a link written since is left as it is. The serve states no facts for
    either until the refill stores them. The queue reads the links only when a listed file
    states no read under `stamp`, so a version whose files all do reads nothing. Every
    failure is logged and swallowed."""
    if subject_id.startswith(_DERIVED_SUBJECT_PREFIX):
        return
    unread = {artifact.artifact_digest for artifact in artifacts if refill_due(artifact)}
    if not unread or not _queues(deps):
        return
    site = deps.settings.site
    with _logged_failure(subject_id):
        reader = cast("SnapshotReader", deps.snapshot_reader)
        links = {
            location.rendering_key: location
            for location in reader.read_artifact_locations(subject_id, content_version)
            if location.artifact_digest in unread
        }
        for written in links.values():
            if move_facts_deferral(
                written.move_facts, artifact_digest=written.artifact_digest, stamp=stamp
            ) is None and not (
                _stale(written, stamp=stamp, enrichment_digest=enrichment_digest, site=site)
                and _defer_stale(
                    deps,
                    subject_id=subject_id,
                    content_version=content_version,
                    written=written,
                    stamp=stamp,
                )
            ):
                continue
            _queue_link(
                deps,
                subject_id=subject_id,
                content_version=content_version,
                written=written,
                stamp=stamp,
            )


def _defer_stale(
    deps: RefillQueueDeps,
    *,
    subject_id: str,
    content_version: str,
    written: StoredArtifactLocation,
    stamp: str,
) -> bool:
    """Store a deferred read of the stale link `written`'s bytes under `stamp` while the link
    still stores the move facts `written` holds, and say whether it did. A stale link says
    whether its render read a name only in a deferred read of its bytes under the stamp it
    stores. Otherwise the refill reads the default enrichment the cells lack from the graph,
    as the root reading the file would, so a file whose render read no name states facts
    where its render stated none."""
    earlier = move_facts_deferral(
        written.move_facts,
        artifact_digest=written.artifact_digest,
        stamp=_stored_stamp(written.move_facts),
    )
    return deps.version_writer.settle_move_facts(
        subject_id=subject_id,
        content_version=content_version,
        rendering_key=written.rendering_key,
        artifact_digest=written.artifact_digest,
        expected=written.move_facts,
        move_facts=deferred_move_facts(
            artifact_digest=written.artifact_digest,
            stamp=stamp,
            attempts=0,
            graph=earlier is None or earlier.get("graph") is True,
        ),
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
    """Queue the refill of `written`, a link that stores a deferred read of its bytes under
    `stamp`, when no row for it is live: create a missing row, reset a retryable failed or a
    completed one, or claim a `pending` row whose task create was lost once it has waited
    `ENQUEUE_RECOVERY_SECONDS`. A completed row left the deferred read on the link, as one
    that found the link storing another read while it ran, so the deferral is due again."""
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
    if before is None or before.state == "done" or (before.state == "failed" and before.retryable):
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
    found nothing to refill, or read nothing because the worker serves another code index
    than the one whose facts stamp the operation names, or settled a stamped null because its
    price passes the cap of the worker's ledger (`OVER_LEDGER`)."""

    STORED = "stored"
    SETTLED = "settled"
    DEFERRED = "deferred"
    NOTHING = "nothing"
    OTHER_INDEX = "other_index"
    OVER_LEDGER = "over_ledger"


@dataclass(frozen=True)
class _Link:
    location: StoredArtifactLocation
    enrichment_digest: str | None
    attempts: int
    graph: bool


def _refill_link(
    deps: DefinitionDeps,
    locations: list[StoredArtifactLocation],
    *,
    target: RefillTarget,
) -> _Link | None:
    """The link `target` names among `locations` when it still links the file `target` names,
    keyed under the serving index's enrichment digest, and stores a deferred read of the file
    under `target`'s stamp, which the caller checked is the serving index's. A link a render
    or another refill wrote since is left to that write."""
    key, stamp = target.rendering_key, target.stamp
    location = next((link for link in locations if link.rendering_key == key), None)
    if location is None or location.artifact_digest != target.artifact_digest:
        return None
    # A link rendered under the serving index is keyed under its digest, which salts only a
    # rendering that carries a party kind (`enriched_rendering_key`); a link of another digest
    # is one a later render replaces.
    enrichment_digest = deps.code_index.enrichment_digest
    if enriched_rendering_key(location.rendering, enrichment_digest) != key:
        return None
    deferral = move_facts_deferral(
        location.move_facts, artifact_digest=location.artifact_digest, stamp=stamp
    )
    if deferral is None:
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
    `OTHER_INDEX`, reading nothing, when `target`'s stamp is not the facts stamp of the code
    index the worker serves, as during a deploy: only a worker of that index reads the facts
    the stamp names.

    Raises:
        DatasetsStoreUnavailable: A store read or write failed.
        MintBackpressure: No ledger reservation of the refill's price came free at once
            (`MintBackgroundDeclined`), so the operation is released for a later delivery.
    """
    if target.stamp != facts_stamp(deps.code_index):
        return RefillOutcome.OTHER_INDEX
    if subject_id.startswith(_DERIVED_SUBJECT_PREFIX):
        return RefillOutcome.NOTHING
    locations = list(deps.snapshot_reader.read_artifact_locations(subject_id, content_version))
    link = _refill_link(deps, locations, target=target)
    stamp = target.stamp
    if link is None:
        return RefillOutcome.NOTHING
    location = link.location
    options = rendering_options(location.rendering, site=deps.settings.site)
    stored = deps.snapshot_reader.read_version(subject_id, content_version)
    facts = stored.facts if stored is not None else None
    if options is None or stored is None or not isinstance(facts, ManifestFacts):
        return _store(deps, subject_id, content_version, link, stamp=stamp, envelope_facts=None)
    trace = facts.trace
    resolved = cast("list[dict[str, object]]", trace.get("resolved_stat_vars") or [])
    coverage = CoverageModel.model_validate(facts.coverage)
    # Every record the refill reads is read here, before its reservation.
    frames = [
        (links, copies, mode, rows)
        for links, mode, rows in _serving_links(
            deps, stored, subject_id=subject_id, locations=locations
        )
        if (copies := _frame_copies(links, deps=deps))
    ]
    groups = _facts_fold_groups(stored, deps=deps)
    deadline = _refill_deadline(deps)

    def read_with(names: _ReadNames) -> FileMoveFacts | None:
        """The facts of the file read with the first stored frame of `frames` a tier still
        holds and the worker's ledger holds, each priced and reserved alone before it is read,
        so a frame it never reads refuses nothing, their names answered by `names`. Deferred when
        the read asks a ref `names` lacks, which ends it (`_NamesUnread`). `None` when the
        frames or the file left every tier.

        Raises:
            _PastLedger: Every frame not found gone prices past the ledger's cap.
        """
        past: CapacityOverCeiling | None = None
        for links, copies, mode, rows in frames:
            try:
                price = pricing.facts_refill(
                    copies,
                    rows=rows,
                    file_bytes=location.size_bytes,
                    fold_max_rows=deps.settings.groupby_fold_max_rows,
                    ledger=deps.materialise_ledger,
                    groups=groups,
                )
            except CapacityOverCeiling as over:
                # A later frame, as a cut version's own frame's base, may fit.
                past = over
                continue
            with bounded_materialise_slot(
                deps.materialise_ledger,
                charge=price,
                wait_seconds=deps.settings.materialise_wait_seconds,
                deadline=deps.deadline,
            ):
                try:
                    frame = linked_stored_frame(
                        links,
                        artifact_store=deps.artifact_store,
                        now=deps.now(),
                        frame1_max_bytes=deps.settings.frame1_decode_max_bytes,
                    )
                except Frame1PastDecodeBound:
                    # Its only copy left is a frame1 document no read here decodes, as a
                    # frame that left every tier.
                    frame = None
                if frame is None:
                    continue
                data = _file_bytes(deps, locations, artifact_digest=location.artifact_digest)
                try:
                    read = (
                        None
                        if data is None
                        else file_move_facts(
                            data,
                            frame=frame,
                            frame_mode=mode,
                            options=options,
                            code_index=deps.code_index,
                            enrichment=cast("EnrichmentLookup", names),
                            resolved_stat_var_refs=_refs(resolved),
                            provenance_refs=provenance_refs_of(
                                cast("list[dict[str, object]]", trace.get("facets") or [])
                            ),
                            partial_years=served_partial_years(
                                coverage, incomplete_after=facts.incomplete_after
                            ),
                            subject_id=subject_id,
                            identity=facts.definition.get("identity"),
                            stated_five_tuples=stated_five_tuples(resolved),
                            version_roles=coverage_roles(coverage),
                            graph=link.graph,
                            groupby_fold_max_rows=deps.settings.groupby_fold_max_rows,
                            deadline=deadline,
                        )
                    )
                except _NamesUnread:
                    read = FileMoveFacts(facts=None, deferred=True)
                # The frame and the file are freed within the reservation that priced them.
                del frame, data
            return read
        if past is not None:
            raise _PastLedger(str(past)) from past
        return None

    with admitting_as(CallerClass.background):
        try:
            # The graph is never read under the reservation (`pricing`, rule 3). A first
            # pass answers no name and ends at the first ref the facts ask for; the names
            # are read holding nothing, and a second pass reads the facts with them.
            names = _ReadNames({})
            read = read_with(names)
            if names.unread:
                fetched = _read_names(deps, names.unread, subject_id=subject_id, deadline=deadline)
                read = (
                    FileMoveFacts(facts=None, deferred=True)
                    if fetched is None
                    else read_with(_ReadNames(fetched))
                )
        except _PastLedger as over:
            # The worker's settings decide it (`CapacityOverCeiling`): its one-holder ledger
            # holds `single_holder_bytes`, so no worker of these settings reads these bytes,
            # and the link states none for good under this index. A reservation the ledger
            # declines while another holds it raises `MintBackgroundDeclined` instead.
            logger.warning(
                "Datasets move facts refill of %r %r: %s (over_ledger)",
                subject_id,
                content_version,
                over,
            )
            read = None
            over_ledger = True
        else:
            over_ledger = False
    # The reservation is given back before any record is written.
    if over_ledger:
        if not _record(
            deps,
            subject_id,
            content_version,
            link,
            over_ledger_move_facts(
                artifact_digest=location.artifact_digest,
                stamp=stamp,
                ledger_bytes=deps.settings.single_holder_bytes,
            ),
        ):
            return RefillOutcome.NOTHING
        return RefillOutcome.OVER_LEDGER
    if read is None:
        # No stored frame serving the version, or not the file, is left on any tier, so no
        # read of these bytes is due.
        return _store(deps, subject_id, content_version, link, stamp=stamp, envelope_facts=None)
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


class _PastLedger(Exception):
    """Raised by a refill's pass when every serving frame it did not find gone prices past
    the worker's ledger (`pricing.facts_refill`)."""


class _NamesUnread(BaseException):
    """Raised by `_ReadNames.lookup` to end a pass at the first ref it cannot answer, so the
    pass reads no more of facts it would discard. It derives from `BaseException` to pass the
    tap's handler of failed reads (`move_facts.MoveFactsTap.facts`), which would log it as
    one."""


class _ReadNames:
    """The enrichment lookup of a refill's pass (`render.file_move_facts`): it answers each ref
    from `names`, read before the pass, and records every ref asked, so the refs left `unread`
    are those the pass needed and `names` lacked. A ref it cannot answer ends the pass
    (`_NamesUnread`). It reads no graph."""

    def __init__(self, names: Mapping[str, Mapping[str, str]]) -> None:
        self._names = dict(names)
        self._asked: set[str] = set()

    def lookup(
        self, refs: Iterable[str], *, deadline: float | None = None
    ) -> Mapping[str, Mapping[str, str]]:
        requested = list(dict.fromkeys(refs))
        self._asked.update(requested)
        if self.unread:
            raise _NamesUnread
        return {ref: self._names[ref] for ref in requested}

    @property
    def unread(self) -> set[str]:
        return self._asked - self._names.keys()


def _read_names(
    deps: DefinitionDeps, refs: Collection[str], *, subject_id: str, deadline: float
) -> Mapping[str, Mapping[str, str]] | None:
    """The names of `refs`, read holding no reservation, or `None` when the read fails, which
    is logged and defers the facts."""
    try:
        return deps.enrichment.lookup(sorted(refs), deadline=deadline)
    except Exception:
        # A failed read, a response past its byte cap (`GraphCapExceededError`) among them,
        # counts one deferred attempt, so the link settles after `MAX_REFILL_ATTEMPTS`.
        logger.warning(
            "Datasets move facts refill of %r: reading %d names failed",
            subject_id,
            len(refs),
            exc_info=True,
        )
        return None


def _refs(resolved: list[dict[str, object]]) -> tuple[str, ...]:
    # The import is deferred: `serve` imports this module's queue.
    from datasets_api.serve import refs_from_resolved_stat_vars

    return refs_from_resolved_stat_vars(resolved)


def _serving_links(
    deps: DefinitionDeps,
    version: StoredVersion,
    *,
    subject_id: str,
    locations: list[StoredArtifactLocation],
) -> list[tuple[list[StoredArtifactLocation], FrameMode, int]]:
    """The links of each stored frame that serves `version`, whose own links are `locations`,
    with what it holds of the version and its recorded rows, in the order a render tries them
    (`recorded_rendering.serving_frames`): a derived version's own frame, then its base
    version's, whose rows a cut leaves more of. It reads the records the refill needs before
    it reserves."""
    serving = []
    for frame in serving_frames(version, renderings=[link.rendering for link in locations]):
        if frame.content_version == version.content_version:
            serving.append((locations, frame.mode, stored_manifest(version).coverage.rows))
            continue
        base = deps.snapshot_reader.read_version(subject_id, frame.content_version)
        if base is None:
            continue
        links = list(
            deps.snapshot_reader.read_artifact_locations(subject_id, frame.content_version)
        )
        serving.append((links, frame.mode, stored_manifest(base).coverage.rows))
    return serving


def _frame_copies(
    links: list[StoredArtifactLocation], *, deps: DefinitionDeps
) -> list[StoredArtifactLocation]:
    """The copies of a stored frame among `links` its read may request
    (`render.linked_stored_frame`): its canonical frames and its frame1 documents within the
    decode bound."""
    copies = []
    for link in links:
        if is_canonical_frame_rendering(link.rendering):
            copies.append(link)
        elif link.media_type == FRAME1_MEDIA_TYPE:
            try:
                refuse_frame1_past_decode_bound(
                    link, max_bytes=deps.settings.frame1_decode_max_bytes
                )
            except Frame1PastDecodeBound:
                continue
            copies.append(link)
    return copies


def _facts_fold_groups(version: StoredVersion, *, deps: DefinitionDeps) -> int | None:
    # The import is deferred: `current` imports this module's queue.
    from datasets_api.current import facts_fold_groups

    return facts_fold_groups(stored_manifest(version), stored=version, deps=deps)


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
    """Store `move_facts` with the link while it stores the deferred read the refill read with
    it (`VersionRecordWriter.settle_move_facts`), and say whether it did."""
    location = link.location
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
    "refill_due",
    "refill_identity",
    "refill_move_facts",
    "refill_target",
]
