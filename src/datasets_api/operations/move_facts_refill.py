"""Reads the move facts of a file no render read, for the worker, with no render of the file.

A file's move facts are stored under their key, beside the file's digest
(`datasets.move_facts`, `manifest_models.facts_row`): the facts stamp of the code index they
were read under and the digest of the version's judged inputs they read
(`move_facts.judged_digest`). A row is final for its key, and no row means the facts are unread
under it. The refill operation row, and the sweep row of a stamp (`operations.move_facts_sweep`),
are the only work state.

A render that leaves a frame-layout file's move facts unread, for want of time, of a price that
has their summed read (`pricing.render_with_facts`), of a fold within the process's ceiling or
of a graph read (`move_facts.MoveFactsTap.deferred`), stores nothing for them, and its caller
queues the refill once the link is recorded (`queue_move_facts_refill`) when the link as written
links the file and no row of its key is stored. A read of an analysis root that lists a bare
frame-layout Parquet file with no row under the serving key (`refill_due`), a render that left
it unread, a failed queue, a file read under another code index or release coverage or a
re-judged version, queues the refill too, and so does every Datasets door that answers a
manifest listing such a file: the mint, the snapshot read, the dataset GET and the operations
poll (`deliver_manifest`, whose `offer_served_refills` hands `queue_served_refills` to the
surface's task create pool, beside the request). A reader that reads the facts from those doors
alone gains them once the refill stores them. The serve states no facts for the file until the
refill stores them. No request reads the facts: the door joins only the queue's task create, for
at most `REFILL_OFFER_JOIN_SECONDS`. A stamp that moves also has a sweep, which reads the facts of
the files callers read in the last week before a reader lists them
(`operations.move_facts_sweep`). These queues cover the files it has not reached. The same
offer records each listed bare frame-layout Parquet file's read (`datasets.file_read`,
`mark_listed_read`), at most once per `READ_MARK_INTERVAL` a process, which the sweep selects
by. No worker records one.

The operation is an ordinary row, one per link, file and key: its `request_identity` is
`{subject_id, content_version, refill_move_facts: <rendering_key>, artifact_digest, stamp: <facts
stamp>, judged: <judged digest>}`, with no members, `HEAD_CHECK_OPTIONS` as its rendering and a zero
estimate, as a renewal's is (`operations.renewal`), so no request can name it and nobody polls it.
Its id hashes the identity with the origin catalogue build the queue ran under
(`operation_store.compute_operation_id`). `ensure_refill` creates a missing row, resets a retryable
failed or abandoned one (`create_or_join`), and claims a `pending` row whose task create was lost
once it has waited `ENQUEUE_RECOVERY_SECONDS`. A live row or a `done` one queues nothing. A `done`
row is terminal for its id, so a refill that completed with nothing stored is tried once more under
the next catalogue build, whose id is another. A new row leaves half of
`DATASETS_OPERATION_BACKLOG_MAX` free, and the task create waits at most
`HEAD_CHECK_ENQUEUE_TIMEOUT_SECONDS`. A full backlog, a store error or a failed create is logged and
fails nothing.

The worker reads the facts (`refill_move_facts`) under a ledger reservation, taken as the
background class (`ledger.admitting_as`) with no wait, and priced before it reads a byte from
the records it reads first (`pricing.facts_refill`): the file, the stored frame at the rows its
version records and the summed read's fold. A reservation the ledger declines raises
`MintBackgroundDeclined`, which releases the operation for a later delivery. The worker's
one-holder ledger has `DatasetsBuildSettings.single_holder_bytes`, sized to have a refill of
`DATASETS_ASYNC_MAX_ROWS` rows whose file has at most `config.REFILL_FILE_BYTES_PER_ROW` a
row. The graph is never read under the reservation: a first pass answers no name and ends at
the first ref the facts ask for, the names are read with nothing, and a second pass under a
new reservation reads the facts with them (`_ReadNames`). Before either pass, with no
reservation, one batched graph read gives the `measuredProperty`, `statType` and
`measurementDenominator` of each `StatVar` off the code index whose count fact the arcs at hand
leave unknown, as one whose trace entry was written before entries stated `measured_property`
(`_stated_arcs`), so a version stored then states whether its measure is a count. No render or
door reads them: a render whose facts need them defers the facts to the refill, which stores
whatever the graph gives once. A read that fails for a reason a later delivery may not meet, as
its deadline, a transport error or an HTTP error status, leaves the facts unread, since a row
stored with the count unknown would be final for its key. A read that fails the same way on
every delivery (`_read_recurs`) stores the facts with the count unknown, as a graph that
classifies none of the refs would. Whether the facts read the graph at all comes
from the link's rendering (`render.reads_graph_names`), as it does for the render. It reads
within `REFILL_BUDGET_S` of its first reservation: the first stored frame a tier has of
those that serve the version (`recorded_rendering.serving_frames`), a derived version's and
then its base version's (`render.linked_stored_frame`), each priced and reserved separately
before it is read, so a frame it never reads refuses nothing, and the linked file's bytes from
any tier that has them intact, whose row groups go through the tap the render's writer feeds
(`render.file_move_facts`), with the version's trace, coverage and judged record as it stands.
The key of the row it inserts is the serving stamp and the judged digest of that record, so the
row identifies every input its facts read.

A read of facts or of none inserts its row (`VersionRecordWriter.record_move_facts`) and the
operation completes. Three reads end for good and raise `FactsUnreadable`, which the worker logs
and completes with nothing stored: every serving frame not found gone priced past the cap of
the worker's ledger (`over_ledger`), the frame or the file gone from every tier (`gone`), and
the summed read's fold past the worker's fold ceiling (`fold_ceiling`). Every other read that
ends without facts, as one past its time or a failed name read, raises `FactsUnread`, and the
worker hands the operation back to Cloud Tasks, which delivers it again after its backoff; on
the last delivery the worker completes it with nothing stored. A worker serving another code
index than the one whose stamp the operation names, as during a deploy, reads nothing and fails
the row retryable, so the next analysis root read that lists the file unread queues it again.

A derived version's links (an `ops_` subject) are never refilled: the record of its frame file
was written by the run that computed the frame, from facts its roots included, which no read of
the file can state. Every queue and the worker leave such a link as it is. Its record moves
only through an analysis run of the pair (`analysis._recorded_facts`).
"""

from __future__ import annotations

import dataclasses
import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Collection, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import timedelta
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol, cast

from artifact_store import Tier
from artifact_store.errors import ArtifactIntegrityError, ArtifactNotFoundError
from code_index.additivity import stat_var_five_tuples, unclassified_refs
from dataset_store.clock import Clock
from dataset_store.snapshot import ManifestFacts, select_servable_locations
from datasets_api import pricing
from datasets_api.admission import bounded_materialise_slot
from datasets_api.config import DatasetsBuildSettings, PublicSiteSettings
from datasets_api.default_enrichment import coverage_roles
from datasets_api.delivery import record_manifest
from datasets_api.ledger import CallerClass, CapacityOverCeiling, admitting_as
from datasets_api.manifest import provenance_refs_of, stored_manifest
from datasets_api.manifest_models import (
    ArtifactEntryModel,
    CoverageModel,
    FactsKey,
    facts_row,
    facts_row_under,
)
from datasets_api.move_facts import judged_digest, served_partial_years, serving_facts_stamp
from datasets_api.operation_store import (
    NullOperationStore,
    OperationBacklogFull,
    OperationStore,
)
from datasets_api.operations.dispatch import claim_and_dispatch, dispatch_if_due
from datasets_api.operations.head_check import (
    HEAD_CHECK_ENQUEUE_TIMEOUT_SECONDS,
    HEAD_CHECK_HEADROOM_SHARE,
    HEAD_CHECK_OPTIONS,
)
from datasets_api.operations.move_facts_sweep import (
    claim_recovery,
    recover_sweep,
    release_recovery,
)
from datasets_api.operations.task_client import TaskClient
from datasets_api.operations.task_create_pool import OfferedCreates, TaskCreates, offered_creates
from datasets_api.origin import catalogue_build_id
from datasets_api.recorded_rendering import serving_frames
from datasets_api.render import (
    FileMoveFacts,
    Frame1PastDecodeBound,
    FrameMode,
    file_move_facts,
    is_canonical_frame_rendering,
    linked_stored_frame,
    member_coverage,
    refuse_frame1_past_decode_bound,
    rendering_options,
    states_move_facts,
    states_rendered_move_facts,
)
from datasets_api.version_store import current_rendering_keys, enriched_rendering_key
from datasets_api.versions import ArtifactRecord, VersionLister
from dc_graph import (
    GraphCapExceededError,
    GraphDeadlineExceededError,
    GraphNotAdvancingError,
    GraphOmittedDcidsError,
    GraphReadError,
)
from materialise.formats import FRAME1_MEDIA_TYPE
from materialise.graph import UNRESOLVED_NODE
from materialise.trace import stated_five_tuples
from origin_catalogue import Catalogue, CatalogueNotBound, bound_catalogue, current_catalogue
from series_coverage.index import Estimate
from series_coverage.shared import get_coverage_service
from statvar_members import FiveTuple

if TYPE_CHECKING:
    from code_index.query import CodeIndex
    from dataset_store.snapshot import SnapshotReader, StoredArtifactLocation, StoredVersion
    from datasets_api.current import DefinitionDeps
    from datasets_api.deps import Deps
    from datasets_api.manifest_models import Manifest
    from materialise.enrichment import EnrichmentLookup

logger = logging.getLogger(__name__)

# The `request_identity` key that marks an operation as a move facts refill, with the
# rendering key of the link it refills.
REFILL_MARKER = "refill_move_facts"

REFILL_BUDGET_S = 30.0
"""The longest one refill's facts may take from its first reservation, both passes, the reads
of the stored frame and the file and the summed read's fold included, within the run's work
deadline. The facts of a 2,000,000-row CRS frame of 40 StatVars take 1.2 to 4.4 s."""

REFILL_OFFER_JOIN_SECONDS = 0.5
"""The longest a door waits for the refill queue it offered (`offer_served_refills`) before
its response leaves. The queue is one links read, one operation row insert and one Cloud
Tasks create. The store steps take a few milliseconds; the create answers in well under a
second when Cloud Tasks is healthy (`head_check.HEAD_CHECK_ENQUEUE_TIMEOUT_SECONDS`, which a
head check's door joins in full). Half of that keeps the door's added latency bounded on
the reads dfo-ai makes before each analysis; a queue that outlives it finishes when the CPU
next runs, and one whose create times out is recovered by the next listing past
`ENQUEUE_RECOVERY_SECONDS`."""

READ_MARK_INTERVAL = timedelta(hours=1)
"""The longest a file's recorded read (`datasets.file_read`) lags the last listing of it, as
`render_ahead.READ_MARK_INTERVAL` is for an analysis root's read of a rendering. A process
writes a file's read at most once per interval, and the write keeps a row that records a read
within it."""

_READ_MARKS_MAX = 100_000
"""The most files whose last written read a process remembers; past it, the least recently
marked is forgotten, so its next listing writes its read again."""

_ZERO_ESTIMATE = Estimate(rows=0, requests=0)

# The subject id prefix of a derived version, whose links no refill touches.
_DERIVED_SUBJECT_PREFIX = "ops_"


def refill_identity(
    *,
    subject_id: str,
    content_version: str,
    rendering_key: str,
    artifact_digest: str,
    key: FactsKey,
) -> dict[str, object]:
    """The `request_identity` of the refill of the link `rendering_key` of `{subject_id,
    content_version}` to the file of `artifact_digest` under `key`, whichever read queued it. A
    link replaced by other bytes, another code index and a re-judged version each name a
    separate refill."""
    return {
        "subject_id": subject_id,
        "content_version": content_version,
        REFILL_MARKER: rendering_key,
        "artifact_digest": artifact_digest,
        "stamp": key.stamp,
        "judged": key.judged,
    }


@dataclass(frozen=True)
class RefillTarget:
    """The link, the file and the facts stamp a refill operation names (`refill_identity`).
    The worker reads under the judged digest of the version record as it stands, so the
    target has none."""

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


def refill_due(artifact: ArtifactEntryModel) -> bool:
    """Whether the listed file `artifact` may be due a refill (`queue_served_refills`): a bare
    frame-layout Parquet file of a version whose judged digest is known that states no read
    under the serving key (`ArtifactEntryModel.move_facts_stamp`)."""
    return (
        artifact.move_facts_stamp is None
        and artifact.move_facts_judged is not None
        and states_rendered_move_facts(artifact.rendering)
    )


class RefillQueueDeps(Protocol):
    """The request's `DefinitionDeps` needed to queue a refill."""

    @property
    def settings(self) -> DatasetsBuildSettings: ...

    @property
    def operation_store(self) -> OperationStore: ...

    @property
    def task_client(self) -> TaskClient: ...

    @property
    def snapshot_reader(self) -> SnapshotReader | None: ...

    @property
    def code_index(self) -> CodeIndex: ...

    @property
    def facts_stamp(self) -> str:
        """The facts stamp the request serves (`current.DefinitionDeps.facts_stamp`)."""
        ...

    @property
    def version_lister(self) -> VersionLister | None:
        """Where a listing records the files it read (`VersionLister.mark_files_read`). `None`
        records none."""
        ...

    @property
    def now(self) -> Clock: ...


def queue_move_facts_refill(
    deps: RefillQueueDeps,
    *,
    subject_id: str,
    content_version: str,
    artifact: ArtifactRecord,
    judged: str | None,
) -> None:
    """Queue the refill of `artifact`'s link under `{subject_id, content_version}`, once it is
    recorded, when its render left the facts of a bare frame-layout Parquet file unread
    (`artifact.move_facts` `None`) under `judged`, the judged digest it read, and the link as
    written links `artifact`'s file with no row stored under the serving key
    (`ensure_refill`). A link that kept other bytes queues nothing. See the module docstring.
    Every failure is logged and swallowed."""
    if (
        subject_id.startswith(_DERIVED_SUBJECT_PREFIX)
        or artifact.move_facts is not None
        or judged is None
        or not states_rendered_move_facts(artifact.rendering)
        or not _queues(deps)
    ):
        return
    key = FactsKey(stamp=deps.facts_stamp, judged=judged)
    if (offered := offered_creates()) is not None:
        # The door's delivery of this file in the same request offers nothing more.
        offered.claim(_offer_key(subject_id, content_version, artifact.artifact_digest, key.stamp))
    rendering_key = enriched_rendering_key(artifact.rendering, artifact.enrichment_digest)
    with _logged_failure(subject_id):
        reader = cast("SnapshotReader", deps.snapshot_reader)
        written = next(
            (
                location
                for location in reader.read_artifact_locations(subject_id, content_version)
                if location.rendering_key == rendering_key
            ),
            None,
        )
        if (
            written is not None
            and written.artifact_digest == artifact.artifact_digest
            and facts_row_under(written.move_facts, key) is None
        ):
            ensure_refill(
                deps,
                subject_id=subject_id,
                content_version=content_version,
                rendering_key=written.rendering_key,
                artifact_digest=written.artifact_digest,
                key=key,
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
    `artifacts`, a stored version's listed files, that `refill_due` names: a bare frame-layout
    Parquet file keyed under a current key of `enrichment_digest`, the serving index's
    (`current_rendering_keys`), with no row stored under `stamp`, the serving index's facts
    stamp, and the judged digest the listing read (`ensure_refill`). A link of another key is
    one a later render replaces. The serve states no facts for the file until the refill
    stores them. The queue reads the links only when a
    listed file is due, so a version whose files all state a read reads nothing. Every failure
    is logged and swallowed."""
    if subject_id.startswith(_DERIVED_SUBJECT_PREFIX):
        return
    due = {
        artifact.artifact_digest: cast(str, artifact.move_facts_judged)
        for artifact in artifacts
        if refill_due(artifact)
    }
    if not due or not _queues(deps):
        return
    site = deps.settings.site
    with _logged_failure(subject_id):
        reader = cast("SnapshotReader", deps.snapshot_reader)
        links = {
            location.rendering_key: location
            for location in reader.read_artifact_locations(subject_id, content_version)
            if location.artifact_digest in due
        }
        for written in links.values():
            key = FactsKey(stamp=stamp, judged=due[written.artifact_digest])
            if (
                written.rendering_key
                not in current_rendering_keys(written.rendering, enrichment_digest)
                or not _states_move_facts(written.rendering, site=site)
                or facts_row_under(written.move_facts, key) is not None
            ):
                continue
            ensure_refill(
                deps,
                subject_id=subject_id,
                content_version=content_version,
                rendering_key=written.rendering_key,
                artifact_digest=written.artifact_digest,
                key=key,
            )


MOVE_FACTS_UNREAD_MARKER = "datasets_move_facts_unread"
"""The marker of the line `offer_served_refills` logs for each listed file that states no
read of its move facts under the serving key, so a reader finds why a served file states
none."""


@dataclass(frozen=True)
class ServedRefillQueue:
    """What a door that lists a version's files needs to queue their refills
    (`RefillQueueDeps`): the surface's stores and task client, and the facts stamp the
    request serves (`move_facts.serving_facts_stamp`)."""

    settings: DatasetsBuildSettings
    operation_store: OperationStore
    task_client: TaskClient
    snapshot_reader: SnapshotReader | None
    code_index: CodeIndex
    facts_stamp: str
    version_lister: VersionLister | None
    now: Clock

    @classmethod
    def of(cls, deps: Deps) -> ServedRefillQueue:
        """The refill queue of a request on the surface of `deps`, under the facts stamp of
        the release bound where it is called (`move_facts.serving_facts_stamp`).

        Raises:
            graph_release.context.ReleaseNotBound: No release is bound.
        """
        code_index = deps.code_index
        return cls(
            settings=deps.settings,
            operation_store=deps.operation_store,
            task_client=deps.task_client,
            snapshot_reader=deps.snapshot_reader,
            code_index=code_index,
            facts_stamp=serving_facts_stamp(code_index),
            version_lister=deps.version_lister,
            now=deps.now,
        )


class OfferedOutsideJoin(RuntimeError):
    """A manifest was delivered (`deliver_manifest`), or a refill queue offered
    (`offer_served_refills`), with no door's `joining_creates` block open, so a queue it
    offers could stall once the response leaves."""


def _offer_key(
    subject_id: str, content_version: str, artifact_digest: str, stamp: str
) -> tuple[str, ...]:
    """The key a request claims (`OfferedCreates.claim`) when it queues the refill of a file,
    so it queues it once whichever read queues it first."""
    return ("move_facts_refill", subject_id, content_version, artifact_digest, stamp)


def deliver_manifest(manifest: Manifest, *, deps: Deps) -> None:
    """Deliver `manifest`, which a Datasets door answers: record it on the call's delivery line
    (`delivery.record_manifest`) and offer the refill queue of each listed file with no read of
    its move facts under the serving key (`offer_served_refills`). Every door that answers a
    manifest delivers it here: the mint, the snapshot read, the dataset GET and the operations
    poll. A file whose facts stamp moved, after an index-changing deploy or a coverage import,
    is then queued by whichever door lists it first, and the door answers with no facts for it
    at its usual latency. No door reads facts in the request.

    The door joins the offer before its response leaves, so this runs inside its
    `joining_creates` block, on the event loop or in an executor job under its context. A
    refill offer that raises is logged and the manifest is still delivered.

    Raises:
        OfferedOutsideJoin: No `joining_creates` block is open, so an offered queue could
            stall once the response leaves. The door that called this forgot its join.
    """
    if offered_creates() is None:
        raise OfferedOutsideJoin("deliver_manifest ran outside a door's joining_creates block")
    record_manifest(manifest)
    try:
        queue = ServedRefillQueue.of(deps)
        offer_served_refills(
            queue,
            task_creates=deps.task_creates,
            subject_id=manifest.definition.spec_id,
            content_version=manifest.content_version,
            artifacts=manifest.artifacts,
        )
        offer_listed_reads(
            queue,
            task_creates=deps.task_creates,
            subject_id=manifest.definition.spec_id,
            content_version=manifest.content_version,
            artifacts=manifest.artifacts,
        )
    except OfferedOutsideJoin:
        raise
    except Exception:
        logger.warning(
            "Datasets move facts refill of %r %r not offered",
            manifest.definition.spec_id,
            manifest.content_version,
            exc_info=True,
        )


class RefillOffer(StrEnum):
    """What became of a refill queue a door offered, as its `MOVE_FACTS_UNREAD_MARKER` line
    states it. `JOINED`: offered and joined. `UNJOINED`: offered after the door's join started,
    so it runs unjoined and a later read offers it again if it stalls. `POOL_FULL`: refused by a
    full task create pool, so a later read offers it. `NO_STORE`: never offered, on a surface
    with no operation store."""

    JOINED = "joined"
    UNJOINED = "unjoined"
    POOL_FULL = "pool_full"
    NO_STORE = "no_store"


def offer_served_refills(
    deps: RefillQueueDeps,
    *,
    task_creates: TaskCreates,
    subject_id: str,
    content_version: str,
    artifacts: Sequence[ArtifactEntryModel],
) -> None:
    """Hand the refill queue of `artifacts`, files of `{subject_id, content_version}` a door
    lists, to `task_creates` when one of them `refill_due` names, so the links read, the
    operation row and the task create run beside the request (`queue_served_refills`). Every door that lists a version's files offers it: each door that
    answers a manifest, through `deliver_manifest`, and an analysis root's read
    (`analysis_roots.LiveRootSource`). A reader that gates its analysis on the facts a listing
    states then gains them once the refill stores them, whichever door it reads.

    It runs inside a door's `joining_creates`, which records the offer, so the door's
    response leaves once the queue has run or `REFILL_OFFER_JOIN_SECONDS` have passed: Cloud
    Run throttles the CPU once no request is in flight, and a queue left running after the
    response would stall until the next request (`task_create_pool`). A door that offers
    nothing waits for nothing. A file is offered once a request: one this request's render
    already queued (`queue_move_facts_refill`), or another read of it offered, is left out
    (`OfferedCreates.claim`).

    A queue offered also offers the recovery of the serving stamp's sweep
    (`move_facts_sweep.recover_sweep`) as one more pool job, after the queue and never joined,
    since the request needs none of it, at most once a minute a process
    (`move_facts_sweep.claim_recovery`). A job that outlives the response may wait for the
    process's next request to run, and one a full pool refuses runs at a later listing. The
    listing's read of each file is offered apart (`offer_listed_reads`).

    Each due file offered logs `MOVE_FACTS_UNREAD_MARKER` once, after the offer, with the
    serving stamp it has no row under and what became of the offer. A surface with no operation
    store queues nothing. A full pool queues nothing, and a later listing offers it again. A queue offered as the join starts, by an executor job that outlived
    its door after a timeout or a client disconnect, runs unjoined, and the job goes on: the
    refill is optional to whatever the job computes.
    The pool runs the queue in an empty context, so the stamp and the origin catalogue are
    the request's, read here.

    Raises:
        OfferedOutsideJoin: A file is due and no `joining_creates` block is open.
    """
    if subject_id.startswith(_DERIVED_SUBJECT_PREFIX):
        return
    due = [artifact for artifact in artifacts if refill_due(artifact)]
    offered = offered_creates()
    if due and offered is None:
        raise OfferedOutsideJoin(
            f"the move facts refill of {subject_id!r} {content_version!r} was offered outside "
            "a door's joining_creates block"
        )
    stamp = deps.facts_stamp
    if offered is not None:
        due = [
            artifact
            for artifact in due
            if offered.claim(
                _offer_key(subject_id, content_version, artifact.artifact_digest, stamp)
            )
        ]
    if not due:
        return
    outcome = _offer_queue(
        deps,
        task_creates=task_creates,
        offered=offered,
        subject_id=subject_id,
        content_version=content_version,
        due=due,
        stamp=stamp,
    )
    if outcome is not RefillOffer.NO_STORE and claim_recovery(stamp):

        def recover() -> None:
            with _logged_failure(subject_id):
                recover_sweep(deps)

        if task_creates.offer(recover) is None:
            release_recovery(stamp)
    for artifact in due:
        logger.info(
            "%s subject_id=%s content_version=%s artifact_digest=%s stamp=%s offer=%s: %s",
            MOVE_FACTS_UNREAD_MARKER,
            subject_id,
            content_version,
            artifact.artifact_digest,
            stamp,
            outcome,
            "no read of the file's move facts is stored under the serving key",
        )


def _offer_queue(
    deps: RefillQueueDeps,
    *,
    task_creates: TaskCreates,
    offered: OfferedCreates | None,
    subject_id: str,
    content_version: str,
    due: Sequence[ArtifactEntryModel],
    stamp: str,
) -> RefillOffer:
    """Offer the refill queue of `due` (`offer_served_refills`), joined by the door's
    `offered`, and return what became of it, for the line each due file logs."""
    if not _queues(deps):
        return RefillOffer.NO_STORE
    try:
        catalogue: Catalogue | None = current_catalogue()
    except CatalogueNotBound:
        catalogue = None
    enrichment_digest = deps.code_index.enrichment_digest

    def queue() -> None:
        with bound_catalogue(catalogue) if catalogue is not None else nullcontext():
            queue_served_refills(
                deps,
                subject_id=subject_id,
                content_version=content_version,
                artifacts=due,
                stamp=stamp,
                enrichment_digest=enrichment_digest,
            )

    future = task_creates.offer(queue)
    if future is None:
        return RefillOffer.POOL_FULL
    if offered is None or not offered.add(future, timeout=REFILL_OFFER_JOIN_SECONDS):
        return RefillOffer.UNJOINED
    return RefillOffer.JOINED


def offer_listed_reads(
    deps: RefillQueueDeps,
    *,
    task_creates: TaskCreates,
    subject_id: str,
    content_version: str,
    artifacts: Sequence[ArtifactEntryModel],
) -> None:
    """Hand the write of a listing's read of each bare frame-layout Parquet file of
    `artifacts`, files of `{subject_id, content_version}` (`mark_listed_read`), to
    `task_creates` as one pool job no door joins, since the request needs none of it. Every
    door that lists a version's files offers it beside `offer_served_refills`: each door that
    answers a manifest, through `deliver_manifest`, and an analysis root's read
    (`analysis_roots.LiveRootSource`). A file's read is offered at most once per
    `READ_MARK_INTERVAL` a process (`_reads_to_mark`), so a door that lists a hot file offers
    nothing in most requests. A job that outlives the response may wait for the process's
    next request to run. One a full pool refuses writes nothing, and its reads are forgotten,
    so the next listing offers them again."""
    if subject_id.startswith(_DERIVED_SUBJECT_PREFIX):
        return
    read = _reads_to_mark(
        deps,
        subject_id=subject_id,
        content_version=content_version,
        digests=[
            artifact.artifact_digest
            for artifact in artifacts
            if states_rendered_move_facts(artifact.rendering)
        ],
    )
    if not read:
        return

    def mark() -> None:
        mark_listed_read(deps, subject_id=subject_id, content_version=content_version, digests=read)

    if task_creates.offer(mark) is None:
        _forget_reads(subject_id, content_version, read)


# The files whose read this process last wrote (`mark_listed_read`), each with the monotonic
# instant it offered the write, so a listing writes a file's read at most once per
# `READ_MARK_INTERVAL`.
_read_marks: OrderedDict[tuple[str, str, str], float] = OrderedDict()
_read_marks_lock = threading.Lock()
_monotonic = time.monotonic


def _reads_to_mark(
    deps: RefillQueueDeps, *, subject_id: str, content_version: str, digests: Sequence[str]
) -> list[str]:
    """The digests of `digests`, files of `{subject_id, content_version}` a listing read, whose
    read this process has not offered to write within `READ_MARK_INTERVAL`, each remembered as
    offered now. None when `deps` records no reads. The memory is a least recently marked
    cache of `_READ_MARKS_MAX` files, so each listing does constant work under the lock."""
    if deps.version_lister is None or not digests:
        return []
    now = _monotonic()
    interval = READ_MARK_INTERVAL.total_seconds()
    marked: list[str] = []
    with _read_marks_lock:
        for digest in dict.fromkeys(digests):
            key = (subject_id, content_version, digest)
            at = _read_marks.get(key)
            if at is not None and now - at < interval:
                continue
            _read_marks[key] = now
            _read_marks.move_to_end(key)
            marked.append(digest)
        while len(_read_marks) > _READ_MARKS_MAX:
            _read_marks.popitem(last=False)
    return marked


def _forget_reads(subject_id: str, content_version: str, digests: Iterable[str]) -> None:
    """Forget that this process offered to write the read of `digests`, a write that did not
    run, so the next listing offers it again."""
    with _read_marks_lock:
        for digest in digests:
            _read_marks.pop((subject_id, content_version, digest), None)


def forget_read_marks() -> None:
    """Forget every read this process wrote, as a new process starts."""
    with _read_marks_lock:
        _read_marks.clear()


def mark_listed_read(
    deps: RefillQueueDeps, *, subject_id: str, content_version: str, digests: Sequence[str]
) -> None:
    """Write `deps.now()` as the last read of each file of `digests` under `{subject_id,
    content_version}` (`VersionLister.mark_files_read`), keeping a row that records a read
    within `READ_MARK_INTERVAL`: the read a move facts sweep selects its files by
    (`move_facts_sweep.SweptFiles`). A failure is logged and forgotten, so the next listing
    writes it again."""
    lister = deps.version_lister
    if lister is None or not digests:
        return
    now = deps.now()
    try:
        lister.mark_files_read(
            subject_id,
            content_version=content_version,
            artifact_digests=digests,
            read_at=now,
            unless_read_since=now - READ_MARK_INTERVAL,
        )
    except Exception:
        _forget_reads(subject_id, content_version, digests)
        logger.warning(
            "Datasets: recording a read of %r %r failed; the read goes on",
            subject_id,
            content_version,
            exc_info=True,
        )


def _states_move_facts(rendering: Mapping[str, object], *, site: PublicSiteSettings) -> bool:
    options = rendering_options(rendering, site=site)
    return options is not None and states_move_facts(options)


def _queues(deps: RefillQueueDeps) -> bool:
    return not isinstance(deps.operation_store, NullOperationStore) and (
        deps.snapshot_reader is not None
    )


@contextmanager
def _logged_failure(subject_id: str) -> Generator[None]:
    try:
        yield
    except OperationBacklogFull as exc:
        logger.warning("Datasets move facts refill of %r not queued: %s", subject_id, exc)
    except Exception:
        logger.warning(
            "Datasets move facts refill of %r failed to queue", subject_id, exc_info=True
        )


def ensure_refill(
    deps: RefillQueueDeps,
    *,
    subject_id: str,
    content_version: str,
    rendering_key: str,
    artifact_digest: str,
    key: FactsKey,
) -> None:
    """Queue the refill of the link `rendering_key` of `{subject_id, content_version}` to the file
    of `artifact_digest` under `key` when its row under the bound catalogue build is neither live
    nor done: create a missing row, reset a retryable failed or abandoned one, or claim a `pending`
    row whose task create was lost once it has waited `ENQUEUE_RECOVERY_SECONDS`. A `done` row is
    terminal for its id, which the next catalogue build moves."""
    identity = refill_identity(
        subject_id=subject_id,
        content_version=content_version,
        rendering_key=rendering_key,
        artifact_digest=artifact_digest,
        key=key,
    )
    options = HEAD_CHECK_OPTIONS.model_dump(mode="json")
    operation_store = deps.operation_store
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
    # A row a concurrent queue wrote is that queue's to create a task for, until its create
    # has waited out the recovery interval.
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


class RefillOutcome(StrEnum):
    """What a refill did: stored a read of facts or of none (`STORED`), found nothing to
    refill (`NOTHING`), or read nothing because the worker serves another code index than the
    one whose facts stamp the operation names (`OTHER_INDEX`)."""

    STORED = "stored"
    NOTHING = "nothing"
    OTHER_INDEX = "other_index"


class FactsUnreadable(Exception):
    """Raised by a refill whose facts no later delivery reads: `reason` is `over_ledger`,
    `gone` or `fold_ceiling` (see the module docstring). The worker logs it and completes the
    operation with nothing stored."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


class FactsUnread(Exception):
    """Raised by a refill whose read ended without facts for a reason a later delivery may not
    meet, as its time or a failed name read (`FactsNamesUnread`). The worker hands the
    operation back to Cloud Tasks."""


class FactsPastBudget(FactsUnread):
    """Raised by a refill whose read ran past its budget (`REFILL_BUDGET_S`) or the run's work
    deadline before it read the facts: a large file's read, or a slow artefact store. A
    sweep tells the two apart by trying the file again at its end (`worker.sweep_move_facts`)."""


class FactsNamesUnread(FactsUnread):
    """Raised by a refill whose read of the names its facts ask failed, as when the graph is
    out, so the read says nothing of the file. A sweep fails its run on it."""


def _refill_link(
    deps: DefinitionDeps, locations: list[StoredArtifactLocation], *, target: RefillTarget
) -> StoredArtifactLocation | None:
    """The link `target` names among `locations` when it still links the file `target` names,
    keyed under a current key of the serving index's enrichment digest. A link of another file
    or key is one a later render replaces."""
    location = next(
        (link for link in locations if link.rendering_key == target.rendering_key), None
    )
    if location is None or location.artifact_digest != target.artifact_digest:
        return None
    # A link rendered under the serving index is keyed under its digest, or under
    # `NO_PARTY_ROLE` for a frame with no party role; either salts only a rendering that includes
    # a party kind (`current_rendering_keys`).
    if target.rendering_key not in current_rendering_keys(
        location.rendering, deps.code_index.enrichment_digest
    ):
        return None
    return location


def refill_move_facts(
    *,
    subject_id: str,
    content_version: str,
    target: RefillTarget,
    deps: DefinitionDeps,
) -> RefillOutcome:
    """Read and store the move facts of the link of `{subject_id, content_version}` that
    `target` names, with no render of its file, under the serving stamp and the judged digest
    of the version record as it stands. See the module docstring. `NOTHING` when the link
    links other bytes, states no move facts, or a row of the key is stored. `OTHER_INDEX`,
    reading nothing, when `target`'s stamp is not the facts stamp of the code index the worker
    serves, as during a deploy: only a worker of that index reads the facts the stamp names.
    The facts' reads end by `REFILL_BUDGET_S` after the records are read, or by
    `deps.work_deadline` when that is earlier.

    Raises:
        FactsUnreadable: No later delivery reads the facts.
        FactsUnread: The read ended without facts. A later delivery may read them.
            `FactsPastBudget` when it ran out of time, `FactsNamesUnread` when the read of
            the names the facts ask failed.
        DatasetsStoreUnavailable: A store read or write failed.
        MintBackpressure: No ledger reservation of the refill's price came free at once
            (`MintBackgroundDeclined`), so the operation is released for a later delivery.
    """
    if target.stamp != deps.facts_stamp:
        return RefillOutcome.OTHER_INDEX
    if subject_id.startswith(_DERIVED_SUBJECT_PREFIX):
        return RefillOutcome.NOTHING
    locations = list(deps.snapshot_reader.read_artifact_locations(subject_id, content_version))
    location = _refill_link(deps, locations, target=target)
    if location is None:
        return RefillOutcome.NOTHING
    options = rendering_options(location.rendering, site=deps.settings.site)
    if options is None or not states_move_facts(options):
        return RefillOutcome.NOTHING
    stored = deps.snapshot_reader.read_version(subject_id, content_version)
    if stored is None:
        raise FactsUnreadable("gone", "the version is no longer recorded")
    facts = stored.facts
    if not isinstance(facts, ManifestFacts):
        return RefillOutcome.NOTHING
    trace = facts.trace
    resolved = cast("list[dict[str, object]]", trace.get("resolved_stat_vars") or [])
    coverage = CoverageModel.model_validate(facts.coverage)
    partial_years = served_partial_years(coverage, incomplete_after=facts.incomplete_after)
    key = FactsKey(stamp=target.stamp, judged=judged_digest(partial_years))
    if facts_row_under(location.move_facts, key) is not None:
        return RefillOutcome.NOTHING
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
        """The file's facts from the first frame in `frames` that is available in storage
        and fits the worker's ledger. Price and reserve each frame separately before reading
        it, using `names` to resolve references. Unread
        when the read asks a ref `names` lacks, which ends it (`_NamesUnread`). `None` when the
        frames or the file left every tier.

        Raises:
            FactsUnreadable: Every frame not found gone prices past the ledger's cap
                (`over_ledger`).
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
                # A later frame, as a cut version's frame's base, may fit.
                past = over
                continue
            with bounded_materialise_slot(
                deps.materialise_ledger,
                charge=price,
                wait_seconds=deps.settings.materialise_wait_seconds,
                deadline=deps.deadline,
            ):
                _check_deadline(deadline, "the stored frame's fetch")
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
                _check_deadline(deadline, "the file's fetch")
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
                            partial_years=partial_years,
                            subject_id=subject_id,
                            identity=facts.definition.get("identity"),
                            stated_five_tuples=stated,
                            version_roles=coverage_roles(coverage),
                            groupby_fold_max_rows=deps.settings.groupby_fold_max_rows,
                            deadline=deadline,
                            member_coverage=member_coverage(
                                get_coverage_service().current,
                                identity=cast(
                                    "Mapping[str, object]",
                                    facts.definition.get("identity") or {},
                                ),
                                code_index=deps.code_index,
                            ),
                            applied_window=coverage.window,
                        )
                    )
                except _NamesUnread:
                    read = FileMoveFacts(facts=None, deferred=True)
                # The frame and the file are freed within the reservation that priced them.
                del frame, data
            return read
        if past is not None:
            # The worker's settings decide it (`CapacityOverCeiling`): its one-holder ledger
            # has `single_holder_bytes`, so no worker of these settings reads these bytes.
            # A reservation the ledger declines while another has it raises
            # `MintBackgroundDeclined` instead.
            logger.warning(
                "Datasets move facts refill of %r %r: %s (over_ledger)",
                subject_id,
                content_version,
                past,
            )
            raise FactsUnreadable("over_ledger", str(past)) from past
        return None

    # Read before any reservation, as the names are (`pricing`, rule 3).
    read_arcs = _stated_arcs(
        deps,
        resolved,
        identity=facts.definition.get("identity"),
        subject_id=subject_id,
        deadline=deadline,
    )
    if read_arcs is None:
        raise FactsNamesUnread("reading the arcs the facts ask failed")
    stated: Mapping[str, FiveTuple] = read_arcs
    with admitting_as(CallerClass.background):
        # The graph is never read under the reservation (`pricing`, rule 3). A first pass
        # answers no name and ends at the first ref the facts ask for. The names are read
        # with nothing, and a second pass reads the facts with them.
        names = _ReadNames({})
        read = read_with(names)
        if names.unread:
            fetched = _read_names(deps, names.unread, subject_id=subject_id, deadline=deadline)
            if fetched is None:
                raise FactsNamesUnread("reading the names the facts ask failed")
            read = read_with(_ReadNames(fetched))
    # The reservation is given back before any record is written.
    if read is None:
        raise FactsUnreadable("gone", "no stored frame serving the version, or the file, is left")
    if read.deferred:
        if read.past_fold_ceiling:
            raise FactsUnreadable("fold_ceiling", "the summed read folds past the worker's ceiling")
        raise FactsPastBudget("the facts ended unread, past their time")
    deps.version_writer.record_move_facts(
        subject_id=subject_id,
        content_version=content_version,
        move_facts=facts_row(
            artifact_digest=location.artifact_digest,
            key=key,
            facts=None if read.facts is None else read.facts.model_dump(mode="json"),
        ),
    )
    return RefillOutcome.STORED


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
    """The names of `refs`, read with no reservation, or `None` when the read fails, which
    is logged and leaves the facts unread."""
    try:
        return deps.enrichment.lookup(sorted(refs), deadline=deadline)
    except Exception:
        # A failed read, a response past its byte cap (`GraphCapExceededError`) among them,
        # leaves the facts unread, so Cloud Tasks delivers the refill again.
        logger.warning(
            "Datasets move facts refill of %r: reading %d names failed",
            subject_id,
            len(refs),
            exc_info=True,
        )
        return None


_MEASURED_PROPERTY = "measuredProperty"
_STAT_TYPE = "statType"
_MEASUREMENT_DENOMINATOR = "measurementDenominator"
_STAT_VAR_PREFIX = "dcid:"


def _stated_arcs(
    deps: DefinitionDeps,
    resolved: Sequence[Mapping[str, object]],
    *,
    identity: object,
    subject_id: str,
    deadline: float,
) -> dict[str, FiveTuple] | None:
    """The arcs the trace entries `resolved` state (`materialise.trace.stated_five_tuples`),
    with those of each `StatVar` of the trace's refs that the arcs at hand leave unclassified
    (`code_index.additivity.unclassified_refs`), as every one off the code index whose entry
    was written before entries stated `measured_property`, read from the graph in one batch
    (`GraphReader.node_arcs_many`): its `measuredProperty` and `statType` where the graph
    states one of each, and its `measurementDenominator` as the graph states it, which
    replaces the trace's. A denominator the graph cannot resolve sets
    `denominator_unresolved`, so the measure is no count
    (`code_index.additivity.measure_is_count`). An arc the graph states no single value of
    keeps the trace's, and a node the graph lacks keeps its arcs as they were. A failed read is
    logged. One that fails the same way on every delivery (`_read_recurs`) gives the trace's
    arcs alone, so the facts are stored with the count unknown, final for their key. Any other
    gives `None`, which leaves the facts unread for Cloud Tasks' next delivery. Only a refill
    reads these arcs: a render whose facts need them defers them to it
    (`move_facts.MoveFactsTap`)."""
    stated = stated_five_tuples(resolved)
    missing = unclassified_refs(
        deps.code_index,
        _refs(cast("list[dict[str, object]]", resolved)),
        identity=identity,
        stated=stated,
    )
    if not missing:
        return stated
    try:
        arcs = deps.graph.node_arcs_many(
            [ref.removeprefix(_STAT_VAR_PREFIX) for ref in missing],
            properties=(_MEASURED_PROPERTY, _STAT_TYPE, _MEASUREMENT_DENOMINATOR),
            deadline=deadline,
        )
    except Exception as exc:
        if _read_recurs(exc):
            logger.warning(
                "Datasets move facts refill of %r: reading the arcs of %d statistical variables "
                "fails on every read, so the facts are stored with the count unknown",
                subject_id,
                len(missing),
                exc_info=True,
            )
            return stated
        # Cloud Tasks delivers the refill again. A row stored with the count unknown would be
        # final for its key.
        logger.warning(
            "Datasets move facts refill of %r: reading the arcs of %d statistical variables failed",
            subject_id,
            len(missing),
            exc_info=True,
        )
        return None
    held = stat_var_five_tuples(deps.code_index, missing, identity=identity, stated=stated)
    for ref, five_tuple in zip(missing, held, strict=True):
        node = arcs.get(ref.removeprefix(_STAT_VAR_PREFIX))
        if node is None:
            continue
        base = five_tuple or FiveTuple()
        denominators = node.get(_MEASUREMENT_DENOMINATOR, ())
        resolved_denominators = [value for value in denominators if value != UNRESOLVED_NODE]
        stated[ref] = dataclasses.replace(
            base,
            measured_property=_one(node.get(_MEASURED_PROPERTY, ()), base.measured_property),
            stat_type=_one(node.get(_STAT_TYPE, ()), base.stat_type),
            measurement_denominator=resolved_denominators[0] if resolved_denominators else None,
            denominator_unresolved=UNRESOLVED_NODE in denominators,
        )
    return stated


def _read_recurs(exc: BaseException) -> bool:
    """Whether a failed graph read fails the same way on every delivery: a response past its
    byte cap (`GraphCapExceededError`), a 2xx response whose body is no JSON, or a read the
    graph client marks as one a later read repeats, by a `GraphNotAdvancingError` (a paged read
    that never advances) or a `GraphOmittedDcidsError` (dcids a scoped re-request still omits)
    in its cause chain (`dc_graph.errors`). A deadline, a transport error, an HTTP error status
    and any other exception may clear on a later delivery."""
    if isinstance(exc, GraphCapExceededError):
        return True
    if not isinstance(exc, GraphReadError) or isinstance(exc, GraphDeadlineExceededError):
        return False
    if exc.upstream_status is not None and 200 <= exc.upstream_status < 300:
        return True
    cause: BaseException | None = exc
    while cause is not None:
        if isinstance(cause, GraphNotAdvancingError | GraphOmittedDcidsError):
            return True
        cause = cause.__cause__
    return False


def _one(values: Sequence[str], held: str | None) -> str | None:
    """The one value of an arc the graph states, else `held`."""
    return values[0] if len(values) == 1 and values[0] != UNRESOLVED_NODE else held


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
    """The links, read mode and recorded row count for each stored frame that serves
    `version`, in render order. `locations` are the links of the version itself
    (`recorded_rendering.serving_frames`): a derived version's frame, then its base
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


def _check_deadline(deadline: float, fetch: str) -> None:
    """Refuse to start `fetch`, a whole-object read of the artefact store, which does not take a
    deadline, once `deadline` has passed.

    Raises:
        FactsPastBudget: `deadline` has passed.
    """
    if time.monotonic() >= deadline:
        raise FactsPastBudget(f"the facts' deadline passed before {fetch}")


def _refill_deadline(deps: DefinitionDeps) -> float:
    ends = time.monotonic() + REFILL_BUDGET_S
    return ends if deps.work_deadline is None else min(ends, deps.work_deadline)


def _file_bytes(
    deps: DefinitionDeps, locations: Iterable[StoredArtifactLocation], *, artifact_digest: str
) -> bytes | None:
    """The bytes of `artifact_digest` from the first tier of its `locations`, the version's
    links, that has them intact, its servable locations first, or `None` when none does."""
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


__all__ = [
    "MOVE_FACTS_UNREAD_MARKER",
    "REFILL_MARKER",
    "REFILL_OFFER_JOIN_SECONDS",
    "FactsNamesUnread",
    "FactsPastBudget",
    "FactsUnread",
    "FactsUnreadable",
    "OfferedOutsideJoin",
    "RefillOffer",
    "RefillOutcome",
    "RefillTarget",
    "ServedRefillQueue",
    "deliver_manifest",
    "ensure_refill",
    "offer_listed_reads",
    "offer_served_refills",
    "queue_move_facts_refill",
    "queue_served_refills",
    "refill_due",
    "refill_identity",
    "refill_move_facts",
    "refill_target",
]
