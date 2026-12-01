"""Brings the record of each derived frame's move facts up to what its roots' links hold, on
the worker, so the record catches up without another analysis request.

A derived frame's move facts are a record stored with its frame file's link, written by the run
that computes the frame (`analysis._recorded_facts`), under the derived stamp
(`analysis.derived_facts_stamp`), with what that run read of each root's facts and the digests
of the links it read them from (`analysis.roots_read`). A record is behind exactly when a run
reading the same links carries other facts now (`analysis.reads_behind`, which reads them as the
run's resolve does, `analysis.linked_carried`): a record written while a root's facts were
unread, a deferred read or a link under an older index, is behind once that link stores them.
Under one stamp a link's facts move only from unknown to known, so a record falls behind at most
three times for each root it read, and a render that links no new fact moves nothing.

A write that leaves a root version's link storing a read that states any of the three a root
carries (additivity, dimensionlessness, `complete_through`), the refill's
(`move_facts_refill.refill_move_facts`) or a render's (`move_facts_refill.queue_move_facts_refill`,
which every render's caller runs once its link is recorded), queues one `reconcile_readers`
operation for that root version when a derived version was read from it
(`queue_reconcile_readers`): one row per root version and derived stamp, `request_identity`
`{subject_id, content_version, reconcile_readers: <derived stamp>}`, with no members,
`HEAD_CHECK_OPTIONS` as its rendering and a zero estimate, as a refill's is
(`move_facts_refill.queue_operation`), so a write while one is queued adds no task. A failure to
queue it fails the refill retryably, and a redelivery that finds the link already storing the
facts queues it again; on a render it is logged, and the next render or analysis read of the
root queues it again.

The worker runs it (`reconcile_readers`): it reads the derived versions whose computing run read
the root version (`VersionRecordWriter.derived_readers`, `datasets.derived_root_read`), newest
first, `REFRESH_MAX_PAIRS` of them and one more to learn that more are left. For each it reads
the pair's record and queues a `reconcile_pair` operation,
`{subject_id, content_version, reconcile_pair: <derived stamp>}`, only for a pair whose record is
behind (`record_behind`): no record this build reads, or one whose reads are behind. A failure
to queue one raises, so the row is handed back for another delivery. A pair past the cap is left
for its next analysis request or a later write to a root it read. Once the operation completes,
a pair it found current whose reads fell behind since queues its reconcile
(`requeue_if_moved`).

A request that computes a pair (`analysis.answer_prepared`, from the analysis door and a live
share slot's newest frame) checks the reads its record states once its body is built and its
key is no longer held, one read of each root version's links, and queues the pair's
`reconcile_pair` when they are behind (`queue_pair_if_reads_behind`). A write that lands
between the run's read and its record write finds no reader on record when it is the root's
first read, so queues no reconcile of the readers; this check catches it, and a failure to
queue is logged and leaves the answer as it is. A request answered from a stored answer reads
nothing.

The worker runs each `reconcile_pair` (`reconcile_pair`): a pair whose record is no longer behind
is `current`. Otherwise it computes the pair's stored recipe again over the root versions the
recipe names, as a request naming the derived root alone does, under the gates of a run that
stores its answer (`analysis.compute_analysis` with `stores_answer`), and writes the record
(`VersionRecordWriter.store_derived_facts`), which keeps a stronger record read from facts no
older (`manifest_models.record_reads_cover`). Roots resolve through
`analysis_roots.LiveRootSource` with renders deferred; a root that needs a rendering made, or its
StatVars read, resolves again rendering it, as the analysis door does. The run holds a ledger
reservation of the flat charge taken as the background class (`ledger.CallerClass.background`):
one try with no wait, declined while any foreground caller would wait
(`admission.bounded_materialise_slot`). After its write it checks the reads it wrote and computes
again while they are behind, at most `RECONCILE_PASSES` passes; once the operation completes,
reads behind since queue it again (`requeue_if_moved`). A recipe a run that stores its answer
refuses (`GATED_REFUSALS`) or one the engine refuses (`UNREADABLE_REFUSALS`) completes the row at
once; any other failure raises, so the row is handed back until its last delivery. Each
operation logs one `datasets_derived_facts_reconcile` line per pair with its outcome, or
`transient` for what it raises.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable, Mapping, Sequence
from enum import StrEnum
from typing import TYPE_CHECKING, cast

from dfo_frame_grammar.content_version import mint_content_version

from dataset_store.snapshot import (
    SnapshotNotFound,
    SnapshotRevoked,
    StoredArtifactLocation,
    read_servable_version,
)
from datasets_api.admission import bounded_materialise_slot
from datasets_api.analysis import (
    AnalysisRecipeInvalid,
    AnalysisRequest,
    Computed,
    DerivedRoot,
    RecipeFrozen,
    RecipeNotMigrated,
    RenderNeeded,
    RootRenderingUnreadable,
    compute_analysis,
    derived_facts_stamp,
    reads_behind,
    roots_read,
    settings_bounds,
)
from datasets_api.doors.mint_errors import MintBackgroundDeclined
from datasets_api.ledger import CallerClass, Charge, admitting_as
from datasets_api.manifest_models import ROOTS_READ, derived_frame_facts
from datasets_api.move_facts import facts_stamp
from datasets_api.operations.move_facts_refill import RefillQueueDeps, queue_operation
from datasets_api.render import frame_file_location
from dfo_analysis_engine.frame_ref import FrameRef
from dfo_analysis_engine.refusal import AnalysisRefused

if TYPE_CHECKING:
    from datasets_api.current import DefinitionDeps

logger = logging.getLogger(__name__)

# The `request_identity` keys that mark a root version's and a pair's reconcile operations,
# each holding the derived stamp the records are read and written under.
READERS_MARKER = "reconcile_readers"
PAIR_MARKER = "reconcile_pair"

REFRESH_MAX_PAIRS = 20
"""The most derived frames one root version's reconcile reads. Each behind runs a whole analysis
on the worker, which holds one frame at a time, so the cap bounds what one write adds to its
queue."""

RECONCILE_PASSES = 3
"""The most computations one `reconcile_pair` runs while its reads fall behind under it, before
it leaves the pair to the operation it queues again."""

GATED_REFUSALS: tuple[type[Exception], ...] = (
    RecipeNotMigrated,
    RecipeFrozen,
    RootRenderingUnreadable,
)
"""What a run that stores its answer refuses a recipe with, which no later delivery clears."""

UNREADABLE_REFUSALS: tuple[type[Exception], ...] = (AnalysisRecipeInvalid, AnalysisRefused)
"""What the engine refuses a recipe's tree with, which no later delivery clears."""

# The subject id prefix of a derived version, whose links hold a run's record and no root's read.
_DERIVED_SUBJECT_PREFIX = "ops_"

type Reads = list[list[object]]
"""What a run read of its roots' facts (`analysis.roots_read`)."""

type Held = list[tuple[Mapping[str, object], Reads]]
"""Each operation an operation leaves to queue again once it completes, with the reads it
checks (`requeue_if_moved`)."""


def readers_identity(*, spec_id: str, content_version: str, stamp: str) -> dict[str, object]:
    """The `request_identity` of the reconcile of the readers of the root version `{spec_id,
    content_version}` under the derived stamp `stamp`."""
    return {"subject_id": spec_id, "content_version": content_version, READERS_MARKER: stamp}


def pair_identity(*, subject_id: str, content_version: str, stamp: str) -> dict[str, object]:
    """The `request_identity` of the reconcile of the derived version `{subject_id,
    content_version}` under the derived stamp `stamp`."""
    return {"subject_id": subject_id, "content_version": content_version, PAIR_MARKER: stamp}


def reconcile_target(request_identity: object) -> tuple[str, str] | None:
    """`(marker, derived stamp)` of a reconcile operation's `request_identity`, or `None` for
    any other operation."""
    if not isinstance(request_identity, Mapping):
        return None
    for marker in (READERS_MARKER, PAIR_MARKER):
        stamp = request_identity.get(marker)
        if isinstance(stamp, str):
            return marker, stamp
    return None


def states_carried(facts: object) -> bool:
    """Whether `facts`, the `facts` member of a link's stored read, states any of the three a
    root carries: additivity, dimensionlessness, or `complete_through`."""
    if not isinstance(facts, Mapping):
        return False
    periods = facts.get("periods")
    return any(
        value is not None
        for value in (
            facts.get("additive_across_entities"),
            facts.get("dimensionless"),
            periods.get("complete_through") if isinstance(periods, Mapping) else None,
        )
    )


def _log(outcome: str, *, subject_id: str, content_version: str, root: str = "") -> None:
    logger.info(
        "datasets_derived_facts_reconcile outcome=%s spec_id=%s content_version=%s root=%s",
        outcome,
        subject_id,
        content_version,
        root,
    )


def queue_reconcile_readers(
    deps: RefillQueueDeps, *, spec_id: str, content_version: str, facts: object
) -> None:
    """Queue the reconcile of the readers of the root version `{spec_id, content_version}` when
    `facts`, a read a write left one of its links storing, states any of the three a root
    carries (`states_carried`) and a derived version was read from it, unless one is queued.
    A derived version's own links are no root's. See the module docstring.

    Raises:
        DatasetsStoreUnavailable: A store read or write failed.
        OperationBacklogFull: The backlog has no room for the row.
    """
    if spec_id.startswith(_DERIVED_SUBJECT_PREFIX) or not states_carried(facts):
        return
    if not deps.version_writer.derived_readers(
        spec_id=spec_id, content_version=content_version, limit=1
    ):
        return
    queue_operation(
        deps,
        identity=readers_identity(
            spec_id=spec_id,
            content_version=content_version,
            stamp=derived_facts_stamp(deps.code_index),
        ),
    )


def _locations(deps: RefillQueueDeps) -> Callable[[str, str], Sequence[StoredArtifactLocation]]:
    """Each version's links, read once for each version however often it is asked."""
    reader = deps.snapshot_reader
    assert reader is not None, "a reconcile reads stored links"

    @functools.cache
    def read(spec_id: str, content_version: str) -> tuple[StoredArtifactLocation, ...]:
        return tuple(reader.read_artifact_locations(spec_id, content_version))

    return read


def _behind(
    deps: RefillQueueDeps,
    reads: object,
    *,
    locations: Callable[[str, str], Sequence[StoredArtifactLocation]] | None = None,
) -> bool:
    """Whether `reads` are behind what their links store now (`analysis.reads_behind`)."""
    return reads_behind(
        reads,
        locations=locations if locations is not None else _locations(deps),
        stamp=facts_stamp(deps.code_index),
    )


def queue_pair_if_reads_behind(deps: RefillQueueDeps, *, ref: FrameRef, reads: Reads) -> None:
    """Queue the reconcile of the derived pair `ref` a request computed when `reads`, what its
    run read of its roots' facts (`analysis.roots_read`), are behind what their links store now,
    unless one is queued. See the module docstring. Every failure is logged and swallowed: the
    answer stands."""
    try:
        if not reads or not _behind(deps, reads):
            return
        queued = queue_operation(
            deps,
            identity=pair_identity(
                subject_id=ref.spec_id,
                content_version=ref.content_version,
                stamp=derived_facts_stamp(deps.code_index),
            ),
        )
        _log(
            "queued" if queued else "live",
            subject_id=ref.spec_id,
            content_version=ref.content_version,
        )
    except Exception:
        logger.warning(
            "Datasets derived facts reconcile of %s %s not queued after its run",
            ref.spec_id,
            ref.content_version,
            exc_info=True,
        )


def record_behind(
    record: Mapping[str, object] | None,
    *,
    subject_id: str,
    artifact_digest: str,
    stamp: str,
    deps: RefillQueueDeps,
    locations: Callable[[str, str], Sequence[StoredArtifactLocation]] | None = None,
) -> bool:
    """Whether `record`, what a derived frame's link of `artifact_digest` stores, is behind its
    roots' links: no record this build reads under `stamp`, or one whose run's reads
    (`ROOTS_READ`) are behind what their links store now (`analysis.reads_behind`)."""
    if record is None or (
        derived_frame_facts(
            record, subject_id=subject_id, artifact_digest=artifact_digest, stamp=stamp
        )
        is None
    ):
        return True
    return _behind(deps, record.get(ROOTS_READ), locations=locations)


def _pair_record(
    deps: DefinitionDeps, *, subject_id: str, content_version: str
) -> tuple[str, Mapping[str, object] | None] | None:
    """The digest of the pair's frame file and the record its link stores, `None` when the
    pair serves no frame file."""
    try:
        stored = read_servable_version(
            deps.snapshot_reader,
            subject_id=subject_id,
            content_version=content_version,
            now=deps.now(),
        )
    except (SnapshotNotFound, SnapshotRevoked):
        return None
    location = frame_file_location(stored.servable, site=deps.settings.site)
    if location is None:
        return None
    return location.artifact_digest, location.move_facts


class ReadersOutcome(StrEnum):
    """What a root version's reconcile did: read its readers, or nothing because the worker
    serves another stamp than the operation names."""

    READ = "read"
    OTHER_STAMP = "other_stamp"


def reconcile_readers(
    *, spec_id: str, content_version: str, stamp: str, deps: DefinitionDeps
) -> tuple[ReadersOutcome, Held]:
    """Queue the reconcile of each derived version read from the root version `{spec_id,
    content_version}` whose record is behind its roots' links, newest first, up to
    `REFRESH_MAX_PAIRS`, logging one line per pair and one `over_cap` line when more are left.
    Return the outcome and each pair found current with the reads its record states, which
    `requeue_if_moved` checks once the operation completes. See the module docstring.

    Raises:
        DatasetsStoreUnavailable: A store read or write failed.
        OperationBacklogFull: The backlog has no room for a pair's row.
    """
    root = f"{spec_id}@{content_version}"
    if stamp != derived_facts_stamp(deps.code_index):
        return ReadersOutcome.OTHER_STAMP, []
    locations = _locations(deps)
    current: Held = []
    pairs = deps.version_writer.derived_readers(
        spec_id=spec_id, content_version=content_version, limit=REFRESH_MAX_PAIRS + 1
    )
    for subject_id, derived_version in pairs[:REFRESH_MAX_PAIRS]:
        found = _pair_record(deps, subject_id=subject_id, content_version=derived_version)
        if found is None:
            _log("not_held", subject_id=subject_id, content_version=derived_version, root=root)
            continue
        digest, record = found
        identity = pair_identity(
            subject_id=subject_id, content_version=derived_version, stamp=stamp
        )
        if record is not None and not record_behind(
            record,
            subject_id=subject_id,
            artifact_digest=digest,
            stamp=stamp,
            deps=deps,
            locations=locations,
        ):
            _log("current", subject_id=subject_id, content_version=derived_version, root=root)
            current.append((identity, _reads(record)))
            continue
        queued = queue_operation(deps, identity=identity)
        _log(
            "queued" if queued else "live",
            subject_id=subject_id,
            content_version=derived_version,
            root=root,
        )
    if len(pairs) > REFRESH_MAX_PAIRS:
        logger.info(
            "datasets_derived_facts_reconcile outcome=over_cap root=%s queued=%d left=more_than_0",
            root,
            REFRESH_MAX_PAIRS,
        )
    return ReadersOutcome.READ, current


def _reads(record: Mapping[str, object]) -> Reads:
    reads = record.get(ROOTS_READ)
    assert isinstance(reads, list), "a current record states its reads"
    return cast("Reads", reads)


class PairOutcome(StrEnum):
    """What a pair's reconcile did: wrote the record of a frame computed again, found the
    record current, or skipped the pair because the worker serves another stamp than the
    operation names, the pair serves no frame file, holds no recipe, holds one a run that
    stores its answer refuses (`GATED_REFUSALS`) or the engine refuses
    (`UNREADABLE_REFUSALS`), it computed another frame than the pair's, or the ledger declined
    the background reservation."""

    RECONCILED = "reconciled"
    CURRENT = "current"
    OTHER_STAMP = "other_stamp"
    NOT_HELD = "not_held"
    NO_RECIPE = "no_recipe"
    GATED = "gated"
    UNREADABLE = "unreadable"
    DIFFERS = "differs"
    DECLINED = "declined"


def reconcile_pair(
    *, subject_id: str, content_version: str, stamp: str, deps: DefinitionDeps
) -> tuple[PairOutcome, Held]:
    """Bring the record of the derived version `{subject_id, content_version}` up to what its
    roots' links hold, under `stamp`. Return the outcome and the operation with the reads the
    last computation wrote, which `requeue_if_moved` checks once the operation completes, none
    when nothing was computed. See the module docstring. Logs one line with the outcome,
    `transient` for what it raises.

    Raises:
        Exception: Any failure but a refusal no delivery clears, such as a store failure
            (`DatasetsStoreUnavailable`), a root still building (`AnalysisPending`), a head to
            settle (`HeadsUnsettled`) or a full ledger (`MintBackpressure`), which a later
            delivery may clear.
    """
    try:
        outcome, held = _reconciled(
            subject_id=subject_id, content_version=content_version, stamp=stamp, deps=deps
        )
    except Exception:
        _log("transient", subject_id=subject_id, content_version=content_version)
        raise
    _log(outcome.value, subject_id=subject_id, content_version=content_version)
    return outcome, held


def _reconciled(
    *, subject_id: str, content_version: str, stamp: str, deps: DefinitionDeps
) -> tuple[PairOutcome, Held]:
    """`reconcile_pair` before its log line."""
    if stamp != derived_facts_stamp(deps.code_index):
        return PairOutcome.OTHER_STAMP, []
    recipes = deps.recipe_reader
    if recipes is None:
        return PairOutcome.NO_RECIPE, []
    try:
        stored = read_servable_version(
            deps.snapshot_reader,
            subject_id=subject_id,
            content_version=content_version,
            now=deps.now(),
        )
    except (SnapshotNotFound, SnapshotRevoked):
        return PairOutcome.NOT_HELD, []
    location = frame_file_location(stored.servable, site=deps.settings.site)
    if location is None:
        return PairOutcome.NOT_HELD, []
    digest = location.artifact_digest
    if not record_behind(
        location.move_facts, subject_id=subject_id, artifact_digest=digest, stamp=stamp, deps=deps
    ):
        return PairOutcome.CURRENT, []
    if recipes.read_recipe(spec_id=subject_id, content_version=content_version) is None:
        return PairOutcome.NO_RECIPE, []
    identity = pair_identity(subject_id=subject_id, content_version=content_version, stamp=stamp)
    reads: Reads = []
    for _ in range(RECONCILE_PASSES):
        try:
            computed = _computed(deps, subject_id=subject_id, content_version=content_version)
        except MintBackgroundDeclined:
            return PairOutcome.DECLINED, []
        except GATED_REFUSALS:
            return PairOutcome.GATED, []
        except UNREADABLE_REFUSALS:
            logger.info(
                "Datasets derived facts reconcile of %s %s refused",
                subject_id,
                content_version,
                exc_info=True,
            )
            return PairOutcome.UNREADABLE, []
        evaluation = computed.evaluation
        recorded = stored.version.frame_sha256
        if evaluation.ref != FrameRef(spec_id=subject_id, content_version=content_version) or (
            recorded is not None
            and mint_content_version(frame_sha256=recorded)
            != evaluation.shape.frame_content_version
        ):
            return PairOutcome.DIFFERS, []
        reads = roots_read(computed.roots)
        deps.version_writer.store_derived_facts(
            subject_id=subject_id,
            content_version=content_version,
            artifact_digest=digest,
            move_facts={
                "artifact_digest": digest,
                "stamp": stamp,
                "facts": evaluation.summary.get("move_facts"),
                ROOTS_READ: reads,
            },
            roots=[(root.dataset.spec_id, root.dataset.content_version) for root in computed.roots],
        )
        if not _behind(deps, reads):
            break
    return PairOutcome.RECONCILED, [(identity, reads)]


def _computed(deps: DefinitionDeps, *, subject_id: str, content_version: str) -> Computed:
    """The pair's recipe computed again under a background reservation of the flat charge,
    its roots resolved with renders deferred and, for a root that needs a rendering made or its
    StatVars read, resolved again rendering it, as the analysis door does."""
    # The import is deferred: `analysis_roots` imports the refill queue, which imports this
    # module's queue in turn.
    from datasets_api.analysis_roots import LiveRootSource

    recipes = deps.recipe_reader
    assert recipes is not None, "the caller read the recipe"
    permit = functools.partial(
        bounded_materialise_slot,
        deps.materialise_ledger,
        charge=Charge.flat,
        wait_seconds=deps.settings.materialise_wait_seconds,
        deadline=deps.deadline,
    )
    request = AnalysisRequest(tree=DerivedRoot(spec_id=subject_id, content_version=content_version))
    bounds = settings_bounds(deps.settings)
    with admitting_as(CallerClass.background):
        try:
            return compute_analysis(
                request,
                source=LiveRootSource(deps=deps, recipes=recipes, defer_renders=True),
                bounds=bounds,
                permit=permit,
                stores_answer=True,
            )
        except RenderNeeded:
            return compute_analysis(
                request,
                source=LiveRootSource(deps=deps, recipes=recipes),
                bounds=bounds,
                permit=permit,
                stores_answer=True,
            )


def requeue_if_moved(deps: DefinitionDeps, *, held: Held) -> None:
    """Queue the operation of each identity in `held` again when its reads are behind what
    their links store now (`analysis.reads_behind`), so a write that landed after an
    operation's last check is caught. Run once the operation completed, so its row is reset.
    Every failure is logged and swallowed."""
    locations = _locations(deps)
    for identity, reads in held:
        try:
            if _behind(deps, reads, locations=locations):
                queue_operation(deps, identity=identity)
        except Exception:
            logger.warning(
                "Datasets derived facts reconcile %s not queued again",
                dict(identity),
                exc_info=True,
            )


__all__ = [
    "GATED_REFUSALS",
    "PAIR_MARKER",
    "READERS_MARKER",
    "RECONCILE_PASSES",
    "REFRESH_MAX_PAIRS",
    "UNREADABLE_REFUSALS",
    "Held",
    "PairOutcome",
    "ReadersOutcome",
    "pair_identity",
    "queue_pair_if_reads_behind",
    "queue_reconcile_readers",
    "readers_identity",
    "reconcile_pair",
    "reconcile_readers",
    "reconcile_target",
    "record_behind",
    "requeue_if_moved",
    "states_carried",
]
