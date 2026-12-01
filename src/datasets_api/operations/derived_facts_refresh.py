"""Computes a derived frame again after a root it read gained move facts, so the record of its
move facts catches up without another analysis request.

A derived frame's move facts are a record stored with its frame file's link, written by the
analysis run that computes the frame (`analysis._recorded_facts`), under the derived stamp
(`analysis.derived_facts_stamp`). A record written while a root's facts were unread, a deferred
read or a link under an older index, states those facts unknown. Once a link of that root's
version stores facts, the record is weaker than a recompute's until a run of the pair writes it
again.

Every write that leaves a root's link storing a read that states any of the three a root carries
(additivity, dimensionlessness, `complete_through`) queues those runs
(`queue_refreshes_after_read`): the refill that reads a deferred link's facts
(`move_facts_refill.refill_move_facts`), and each render that links a file with its read
(`move_facts_refill.queue_move_facts_refill`, which every render's caller runs once its link is
recorded), whose queue runs on `deps.task_creates`, off the request, once it finds the link
storing that read (`offer_refreshes_after_read`). The queue reads the derived versions whose
computing run read the root version (`VersionRecordWriter.derived_readers`,
`datasets.derived_root_read`), newest first, `REFRESH_MAX_PAIRS` of them and one more to learn
that more are left, and queues one operation for each of the first `REFRESH_MAX_PAIRS`. Every
pair past the cap is left as it is, for its next analysis request or a later read of a root it
read.

A pair holds two operation rows under each derived stamp, its two slots: `request_identity`
`{subject_id, content_version, refresh_derived_facts: <derived stamp>, refresh_slot: 0 | 1}`,
with no members, `HEAD_CHECK_OPTIONS` as its rendering and a zero estimate, as a refill's is
(`move_facts_refill.queue_operation`). A `pending` slot has not read the roots yet, so it answers
any later read and the queue adds nothing. A running slot may have read a root before the read
that queues, so the queue resets the other slot, which waits behind it: a run that finds the
other slot running under a live lease hands its row back for a later delivery (`waits_behind`).
So at most one run of a pair waits behind the one that runs. Whatever order runs write in, a
run's write leaves a record read from facts no older than its own
(`manifest_models.record_reads_cover`), and the run queued last read every fact written before
it. Each pair logs one `datasets_derived_facts_refresh`
line with its `outcome`: `queued`, `live` (a pending slot answers it), or `failed` (a full
backlog or a store error), and a cap that left pairs logs one `over_cap` line, so the rate is
read from the logs.

The worker runs each operation (`refresh_derived_facts`): it computes the pair's stored recipe
again over the root versions the recipe names, as a request naming the derived root alone does,
under the gates of a run that stores its answer (`analysis.compute_analysis` with
`stores_answer`, the roots read through `analysis_roots.LiveRootSource`, which renders nothing
while it resolves), under a ledger reservation of the flat charge taken as the background class
(`ledger.CallerClass.background`): one try with no wait, declined while any foreground caller
would wait (`admission.bounded_materialise_slot`). A computed frame that is the pair's own, under
its own ids and of the frame hash its version records, writes its record and its root reads
through the one writer every run takes (`VersionRecordWriter.store_derived_facts`), which keeps
a record whose run read every root fact this one read (`manifest_models.record_reads_cover`). It
logs one
`datasets_derived_facts_refresh` line with its outcome (`RefreshOutcome`), or `transient` for a
failure a later delivery may clear, which it raises.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Mapping
from contextlib import nullcontext
from datetime import datetime
from enum import StrEnum
from typing import TYPE_CHECKING

from dfo_frame_grammar.content_version import mint_content_version

from dataset_store.snapshot import SnapshotNotFound, SnapshotRevoked, read_servable_version
from datasets_api.admission import bounded_materialise_slot
from datasets_api.analysis import (
    AnalysisPending,
    AnalysisRequest,
    DerivedRoot,
    RecipeFrozen,
    RecipeNotMigrated,
    RootRenderingUnreadable,
    compute_analysis,
    derived_facts_stamp,
    roots_read,
    settings_bounds,
)
from datasets_api.doors.mint_errors import MintBackgroundDeclined, MintBackpressure
from datasets_api.ledger import CallerClass, Charge, admitting_as
from datasets_api.manifest_models import ROOTS_READ
from datasets_api.operation_store import (
    Operation,
    OperationBacklogFull,
    OperationStore,
    compute_operation_id,
)
from datasets_api.operations.head_check import HEAD_CHECK_OPTIONS
from datasets_api.operations.move_facts_refill import RefillQueueDeps, queue_operation
from datasets_api.origin import catalogue_build_id
from datasets_api.render import frame_file_location
from datasets_api.store_errors import DatasetsStoreUnavailable
from dfo_analysis_engine.frame_ref import FrameRef
from origin_catalogue import Catalogue, CatalogueNotBound, bound_catalogue, current_catalogue

if TYPE_CHECKING:
    from datasets_api.current import DefinitionDeps

logger = logging.getLogger(__name__)

# The `request_identity` key that marks an operation as a derived frame's refresh, holding the
# derived stamp the record is written under.
REFRESH_MARKER = "refresh_derived_facts"

# The `request_identity` key naming which of a pair's two rows an operation is.
_SLOT = "refresh_slot"

REFRESH_MAX_PAIRS = 20
"""The most derived frames one read of a root queues a refresh of. Each runs a whole analysis on
the worker, which holds one frame at a time, so the cap bounds what one read adds to its
queue."""

# The subject id prefix of a derived version, whose links hold a run's record and no root's read.
_DERIVED_SUBJECT_PREFIX = "ops_"


def refresh_identity(
    *, subject_id: str, content_version: str, stamp: str, slot: int = 0
) -> dict[str, object]:
    """The `request_identity` of slot `slot` of the refresh of the derived version
    `{subject_id, content_version}` under the derived stamp `stamp`."""
    return {
        "subject_id": subject_id,
        "content_version": content_version,
        REFRESH_MARKER: stamp,
        _SLOT: slot,
    }


def refresh_target(request_identity: object) -> str | None:
    """The derived stamp a refresh operation's `request_identity` names (`refresh_identity`),
    or `None` for any other operation."""
    if not isinstance(request_identity, Mapping):
        return None
    stamp = request_identity.get(REFRESH_MARKER)
    return stamp if isinstance(stamp, str) else None


def states_carried(facts: object) -> bool:
    """Whether `facts`, the `facts` member of a link's stored read, states any of the three a
    root carries: additivity, dimensionlessness, or `complete_through`."""
    if not isinstance(facts, Mapping):
        return False
    periods = facts.get("periods")
    return (
        facts.get("additive_across_entities") is not None
        or facts.get("dimensionless") is not None
        or (isinstance(periods, Mapping) and periods.get("complete_through") is not None)
    )


def _log(outcome: str, *, subject_id: str, content_version: str, root: str = "") -> None:
    logger.info(
        "datasets_derived_facts_refresh outcome=%s spec_id=%s content_version=%s root=%s",
        outcome,
        subject_id,
        content_version,
        root,
    )


def queue_refreshes_after_read(
    deps: RefillQueueDeps, *, spec_id: str, content_version: str, facts: object
) -> None:
    """Queue the refresh of each derived version computed from the root version `{spec_id,
    content_version}` (`queue_derived_refreshes`) when `facts`, a read a write left one of its
    links storing, states any of the three a root carries (`states_carried`). A derived
    version's own links are no root's. See the module docstring."""
    if spec_id.startswith(_DERIVED_SUBJECT_PREFIX) or not states_carried(facts):
        return
    queue_derived_refreshes(deps, spec_id=spec_id, content_version=content_version)


def offer_refreshes_after_read(
    deps: RefillQueueDeps, *, spec_id: str, content_version: str, read: object
) -> None:
    """Hand to `deps.task_creates` the refresh queue of a render's `read`, the move facts it
    wrote on a link of `{spec_id, content_version}`: off the request, once a link of the
    version stores `read`, `queue_refreshes_after_read` over its facts. A link that kept what
    it stored queues nothing. The queue runs under the request's origin catalogue, whose build
    id its rows record. A pool that refuses it leaves each pair's record for its next analysis
    request."""
    if (
        spec_id.startswith(_DERIVED_SUBJECT_PREFIX)
        or not isinstance(read, Mapping)
        or not states_carried(read.get("facts"))
    ):
        return
    try:
        catalogue: Catalogue | None = current_catalogue()
    except CatalogueNotBound:
        catalogue = None

    def queue() -> None:
        with bound_catalogue(catalogue) if catalogue is not None else nullcontext():
            reader = deps.snapshot_reader
            try:
                stored = reader is not None and any(
                    location.move_facts == read
                    for location in reader.read_artifact_locations(spec_id, content_version)
                )
            except Exception:
                logger.warning(
                    "Datasets derived facts refresh: the links of %s %s were not read",
                    spec_id,
                    content_version,
                    exc_info=True,
                )
                return
            if stored:
                queue_refreshes_after_read(
                    deps,
                    spec_id=spec_id,
                    content_version=content_version,
                    facts=read.get("facts"),
                )

    if deps.task_creates.offer(queue) is None:
        logger.info(
            "Datasets derived facts refresh after a read of %s %s not queued: the task create "
            "pool is full",
            spec_id,
            content_version,
        )


def queue_derived_refreshes(deps: RefillQueueDeps, *, spec_id: str, content_version: str) -> None:
    """Queue the refresh of each derived version whose computing run read the root version
    `{spec_id, content_version}`, newest first, up to `REFRESH_MAX_PAIRS`, logging one line per
    pair and one `over_cap` line when more are left. See the module docstring. Every failure is
    logged and swallowed: the write that queued stands."""
    root = f"{spec_id}@{content_version}"
    try:
        pairs = deps.version_writer.derived_readers(
            spec_id=spec_id, content_version=content_version, limit=REFRESH_MAX_PAIRS + 1
        )
    except DatasetsStoreUnavailable:
        logger.warning(
            "Datasets derived facts refresh: the readers of %s were not read", root, exc_info=True
        )
        return
    stamp = derived_facts_stamp(deps.code_index)
    for subject_id, derived_version in pairs[:REFRESH_MAX_PAIRS]:
        queued: bool | None
        try:
            queued = _queue_pair(
                deps, subject_id=subject_id, content_version=derived_version, stamp=stamp
            )
        except (OperationBacklogFull, DatasetsStoreUnavailable):
            logger.warning(
                "Datasets derived facts refresh of %s %s not queued",
                subject_id,
                derived_version,
                exc_info=True,
            )
            queued = None
        outcome = "failed" if queued is None else "queued" if queued else "live"
        _log(outcome, subject_id=subject_id, content_version=derived_version, root=root)
    if len(pairs) > REFRESH_MAX_PAIRS:
        logger.info(
            "datasets_derived_facts_refresh outcome=over_cap root=%s queued=%d left=more_than_0",
            root,
            REFRESH_MAX_PAIRS,
        )


def _queue_pair(
    deps: RefillQueueDeps, *, subject_id: str, content_version: str, stamp: str
) -> bool:
    """Queue a refresh of the pair `{subject_id, content_version}` under `stamp`, `True` when
    this call queued one. A `pending` slot reads the roots when it runs, so it answers, once a
    lost task create of it is recovered (`queue_operation`). Otherwise the slot a running one
    leaves free is queued, or the first."""
    slots = [
        refresh_identity(
            subject_id=subject_id, content_version=content_version, stamp=stamp, slot=slot
        )
        for slot in (0, 1)
    ]
    options = HEAD_CHECK_OPTIONS.model_dump(mode="json")
    build_id = catalogue_build_id()
    rows = [
        deps.operation_store.get(
            compute_operation_id(
                request_identity=identity, origin_catalogue_build_id=build_id, options=options
            )
        )
        for identity in slots
    ]
    for identity, row in zip(slots, rows, strict=True):
        if row is not None and row.state == "pending":
            return queue_operation(deps, identity=identity)
    first = rows[0]
    return queue_operation(
        deps, identity=slots[1 if first is not None and first.state == "running" else 0]
    )


def waits_behind(operation: Operation, *, operation_store: OperationStore, now: datetime) -> bool:
    """Whether the refresh `operation` waits behind the other slot of its pair, which runs
    under a live lease at `now`, so a run spends no reservation on a record the running one may
    supersede."""
    identity = dict(operation.request_identity)
    slot = identity.get(_SLOT)
    build_id = operation.origin_catalogue_build_id
    if not isinstance(slot, int) or slot not in (0, 1) or build_id is None:
        return False
    other = operation_store.get(
        compute_operation_id(
            request_identity={**identity, _SLOT: 1 - slot},
            origin_catalogue_build_id=build_id,
            options=operation.options,
        )
    )
    return other is not None and other.state == "running" and not other.lease_ended(now)


class RefreshOutcome(StrEnum):
    """What a refresh did: wrote the record of a frame computed again, or skipped the pair
    because the worker serves another stamp than the operation names, the pair serves no frame
    file, holds no recipe, holds one a run that stores its answer refuses, its recompute failed
    for good, it computed another frame than the pair's, or the ledger declined the background
    reservation."""

    REFRESHED = "refreshed"
    OTHER_STAMP = "other_stamp"
    NOT_HELD = "not_held"
    NO_RECIPE = "no_recipe"
    GATED = "gated"
    UNREADABLE = "unreadable"
    DIFFERS = "differs"
    DECLINED = "declined"


def refresh_derived_facts(
    *, subject_id: str, content_version: str, stamp: str, deps: DefinitionDeps
) -> RefreshOutcome:
    """Compute the derived version `{subject_id, content_version}` again and write the record
    of its frame's move facts under `stamp`. See the module docstring. Logs one line with the
    outcome, `transient` for what it raises.

    Raises:
        DatasetsStoreUnavailable: A store read or write failed.
        AnalysisPending: A root is still building.
        MintBackpressure: The ledger refused the reservation other than by declining the
            background class.
    """
    try:
        outcome = _refreshed(
            subject_id=subject_id, content_version=content_version, stamp=stamp, deps=deps
        )
    except (DatasetsStoreUnavailable, AnalysisPending, MintBackpressure):
        _log("transient", subject_id=subject_id, content_version=content_version)
        raise
    _log(outcome.value, subject_id=subject_id, content_version=content_version)
    return outcome


def _refreshed(
    *, subject_id: str, content_version: str, stamp: str, deps: DefinitionDeps
) -> RefreshOutcome:
    """`refresh_derived_facts` before its log line."""
    if stamp != derived_facts_stamp(deps.code_index):
        return RefreshOutcome.OTHER_STAMP
    recipes = deps.recipe_reader
    if recipes is None:
        return RefreshOutcome.NO_RECIPE
    try:
        stored = read_servable_version(
            deps.snapshot_reader,
            subject_id=subject_id,
            content_version=content_version,
            now=deps.now(),
        )
    except (SnapshotNotFound, SnapshotRevoked):
        return RefreshOutcome.NOT_HELD
    location = frame_file_location(stored.servable, site=deps.settings.site)
    if location is None:
        return RefreshOutcome.NOT_HELD
    if recipes.read_recipe(spec_id=subject_id, content_version=content_version) is None:
        return RefreshOutcome.NO_RECIPE
    # The import is deferred: `analysis_roots` imports the refill queue, which defers its
    # import of this module in turn.
    from datasets_api.analysis_roots import LiveRootSource

    permit = functools.partial(
        bounded_materialise_slot,
        deps.materialise_ledger,
        charge=Charge.flat,
        wait_seconds=deps.settings.materialise_wait_seconds,
        deadline=deps.deadline,
    )
    request = AnalysisRequest(tree=DerivedRoot(spec_id=subject_id, content_version=content_version))
    try:
        with admitting_as(CallerClass.background):
            computed = compute_analysis(
                request,
                source=LiveRootSource(deps=deps, recipes=recipes, defer_renders=True),
                bounds=settings_bounds(deps.settings),
                permit=permit,
                stores_answer=True,
            )
    except MintBackgroundDeclined:
        return RefreshOutcome.DECLINED
    except (DatasetsStoreUnavailable, AnalysisPending, MintBackpressure):
        raise
    except (RecipeNotMigrated, RecipeFrozen, RootRenderingUnreadable):
        return RefreshOutcome.GATED
    except Exception:
        logger.info(
            "Datasets derived facts refresh of %s %s computed nothing",
            subject_id,
            content_version,
            exc_info=True,
        )
        return RefreshOutcome.UNREADABLE
    evaluation = computed.evaluation
    recorded = stored.version.frame_sha256
    if evaluation.ref != FrameRef(spec_id=subject_id, content_version=content_version) or (
        recorded is not None
        and mint_content_version(frame_sha256=recorded) != evaluation.shape.frame_content_version
    ):
        return RefreshOutcome.DIFFERS
    deps.version_writer.store_derived_facts(
        subject_id=subject_id,
        content_version=content_version,
        artifact_digest=location.artifact_digest,
        move_facts={
            "artifact_digest": location.artifact_digest,
            "stamp": stamp,
            "facts": evaluation.summary.get("move_facts"),
            ROOTS_READ: roots_read(computed.roots),
        },
        roots=[(root.dataset.spec_id, root.dataset.content_version) for root in computed.roots],
    )
    return RefreshOutcome.REFRESHED


__all__ = [
    "REFRESH_MARKER",
    "REFRESH_MAX_PAIRS",
    "RefreshOutcome",
    "offer_refreshes_after_read",
    "queue_derived_refreshes",
    "queue_refreshes_after_read",
    "refresh_derived_facts",
    "refresh_identity",
    "refresh_target",
    "states_carried",
    "waits_behind",
]
