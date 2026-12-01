"""Brings the record of each derived frame's move facts up to what its roots' links hold, on
the worker, so the record catches up without another analysis request.

A derived frame's move facts are a record stored with its frame file's link, written by the run
that computes the frame (`analysis._recorded_facts`), under the derived stamp
(`analysis.derived_facts_stamp`), with what that run read of each root's facts
(`analysis.roots_read`). A record written while a root's facts were unread, a deferred read or a
link under an older index, states those facts unknown, and stays weaker than a recompute's once
a link of that root's version stores them.

A write that leaves a root version's link storing a read that states any of the three a root
carries (additivity, dimensionlessness, `complete_through`), the refill's
(`move_facts_refill.refill_move_facts`) or a render's (`move_facts_refill.queue_move_facts_refill`,
which every render's caller runs once its link is recorded), queues one `reconcile_readers`
operation for that root version when a derived version was read from it
(`queue_reconcile_readers`): one row per root version and derived stamp, `request_identity` `{subject_id, content_version, reconcile_readers: <derived stamp>}`,
with no members, `HEAD_CHECK_OPTIONS` as its rendering and a zero estimate, as a refill's is
(`move_facts_refill.queue_operation`), so a write while one is queued adds no task.

The worker runs it (`reconcile_readers`): it reads the derived versions whose computing run read
the root version (`VersionRecordWriter.derived_readers`, `datasets.derived_root_read`), newest
first, `REFRESH_MAX_PAIRS` of them and one more to learn that more are left. For each it reads
the pair's record and what the links of the pair's root versions hold now (`roots_held`, one read
of each version's links, with no render), and queues a `reconcile_pair` operation,
`{subject_id, content_version, reconcile_pair: <derived stamp>}`, only for a pair whose record is
behind (`record_behind`): no record this build reads, a record holding the root links it was
computed over (`ROOTS_HELD`) that differ from those held now, or, for a record a request wrote
with none, a root link stating a fact the record's run did not read. A pair past the cap is left
for its next analysis request or a later write to a root it read. Once the operation completes,
a root version whose links moved since the run read them queues the operation again.

A request that computes a pair (`analysis.answer_prepared`, from the analysis door and a live
share slot's newest frame) reads its roots' links once its body is built, one read of each root
version, and queues the pair's `reconcile_pair` when a link states a fact the run did not read
(`queue_pair_if_reads_behind`). A write that lands between the run's read and its record write
finds no reader on record when it is the root's first read, so queues no reconcile of the
readers; this check catches it, and a failure to queue is logged and leaves the answer as it is.
A request answered from a stored answer reads nothing.

The worker runs each `reconcile_pair` (`reconcile_pair`): a pair whose record is no longer behind
is `current`. Otherwise it reads its roots' links, computes the pair's stored recipe again over
the root versions the recipe names, as a request naming the derived root alone does, under the
gates of a run that stores its answer (`analysis.compute_analysis` with `stores_answer`), and
writes the record with the links it read (`VersionRecordWriter.store_derived_facts`), which keeps
a stronger record read from facts no older (`manifest_models.record_reads_cover`). Roots resolve
through `analysis_roots.LiveRootSource` with renders deferred; a root that needs a rendering
made, or its StatVars read, resolves again rendering it, as the analysis door does. The run holds
a ledger reservation of the flat charge taken as the background class
(`ledger.CallerClass.background`): one try with no wait, declined while any foreground caller
would wait (`admission.bounded_materialise_slot`). After its write it reads the roots' links
again and computes again while they moved, at most `RECONCILE_PASSES` passes; once the operation
completes, links that moved since the last pass read them queue it again (`requeue_if_moved`),
so a write that lands while the pair runs is caught. Each operation logs one
`datasets_derived_facts_reconcile` line per pair with its outcome, or `transient` for a failure a
later delivery may clear, which it raises.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable, Mapping, Sequence
from enum import StrEnum
from typing import TYPE_CHECKING, Any, cast

from dfo_frame_grammar.content_version import mint_content_version

from dataset_store.snapshot import SnapshotNotFound, SnapshotRevoked, read_servable_version
from datasets_api.admission import bounded_materialise_slot
from datasets_api.analysis import (
    AnalysisPending,
    AnalysisRequest,
    Computed,
    DerivedRoot,
    HeadsUnsettled,
    RecipeFrozen,
    RecipeNotMigrated,
    RenderNeeded,
    RootRenderingUnreadable,
    compute_analysis,
    derived_facts_stamp,
    roots_read,
    settings_bounds,
)
from datasets_api.doors.mint_errors import MintBackgroundDeclined, MintBackpressure
from datasets_api.ledger import CallerClass, Charge, admitting_as
from datasets_api.manifest_models import (
    ROOTS_HELD,
    ROOTS_READ,
    derived_frame_facts,
    move_facts_read,
)
from datasets_api.move_facts import facts_stamp
from datasets_api.operation_store import OperationBacklogFull
from datasets_api.operations.move_facts_refill import RefillQueueDeps, queue_operation
from datasets_api.render import FRAME_LAYOUT, LAYOUT_KEY, frame_file_location
from datasets_api.store_errors import DatasetsStoreUnavailable
from dfo_analysis_engine.frame_ref import FrameRef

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
"""The most computations one `reconcile_pair` runs while its roots' links move under it, before
it leaves the pair to the operation it queues again."""

# The subject id prefix of a derived version, whose links hold a run's record and no root's read.
_DERIVED_SUBJECT_PREFIX = "ops_"

# The facts a root carries, as `calls.CarriedFacts` names them.
_CARRIED = ("additive_across_entities", "dimensionless", "complete_through")

type RootsHeld = list[list[object]]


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


def _carried(facts: object) -> dict[str, object] | None:
    """The three a root carries that the `facts` member of a link's read states, `None` when
    it states none."""
    if not isinstance(facts, Mapping):
        return None
    periods = facts.get("periods")
    carried = {
        "additive_across_entities": facts.get("additive_across_entities"),
        "dimensionless": facts.get("dimensionless"),
        "complete_through": periods.get("complete_through")
        if isinstance(periods, Mapping)
        else None,
    }
    return carried if any(value is not None for value in carried.values()) else None


def states_carried(facts: object) -> bool:
    """Whether `facts`, the `facts` member of a link's stored read, states any of the three a
    root carries: additivity, dimensionlessness, or `complete_through`."""
    return _carried(facts) is not None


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
    A derived version's own links are no root's. See the module docstring. Every failure is
    logged and swallowed: the write stands."""
    if spec_id.startswith(_DERIVED_SUBJECT_PREFIX) or not states_carried(facts):
        return
    try:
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
    except Exception:
        logger.warning(
            "Datasets derived facts reconcile of the readers of %s %s not queued",
            spec_id,
            content_version,
            exc_info=True,
        )


def roots_held(deps: RefillQueueDeps, roots: Sequence[tuple[str, str]]) -> RootsHeld:
    """What the links of each root version `roots` names hold now, in order: `[spec_id,
    content_version, links]`, `links` each bare frame-layout Parquet link's `[rendering_key,
    carried]`, `carried` the three a root carries its read states under the serving index's
    facts stamp, `None` for a link storing a deferred read, a read under another stamp or one
    stating none. One read of each version's links; the digests are left out, so a link
    rendered again to bytes of the same facts holds the same."""
    stamp = facts_stamp(deps.code_index)
    reader = deps.snapshot_reader
    assert reader is not None, "a worker run reads stored links"
    held: RootsHeld = []
    for spec_id, content_version in roots:
        links: list[list[object]] = []
        for location in reader.read_artifact_locations(spec_id, content_version):
            rendering = location.rendering
            if (
                rendering.get(LAYOUT_KEY) != FRAME_LAYOUT
                or rendering.get("format") != "parquet"
                or rendering.get("bundle")
            ):
                continue
            stored = location.move_facts
            read = move_facts_read(stored, artifact_digest=location.artifact_digest, stamp=stamp)
            facts = stored.get("facts") if read and stored is not None else None
            links.append([location.rendering_key, _carried(facts)])
        held.append([spec_id, content_version, sorted(links, key=lambda link: str(link[0]))])
    return held


def _record_roots(record: Mapping[str, object]) -> list[tuple[str, str]] | None:
    """The root versions whose facts the run that wrote `record` read, in order."""
    reads = record.get(ROOTS_READ)
    if not isinstance(reads, list):
        return None
    roots: list[tuple[str, str]] = []
    for read in cast("list[object]", reads):
        if not (
            isinstance(read, list) and len(read) == 3 and all(isinstance(v, str) for v in read[:2])
        ):
            return None
        roots.append((str(read[0]), str(read[1])))
    return roots


def record_behind(
    record: Mapping[str, object] | None,
    *,
    subject_id: str,
    artifact_digest: str,
    stamp: str,
    held: Callable[[Sequence[tuple[str, str]]], RootsHeld],
) -> bool:
    """Whether `record`, what a derived frame's link of `artifact_digest` stores, is behind the
    links of its roots, which `held` reads (`roots_held`): no record this build reads under
    `stamp`, a record holding the root links its run read (`ROOTS_HELD`) other than those held
    now, or a record holding none, as a request writes, whose run did not read a fact a root
    link states now."""
    if record is None or (
        derived_frame_facts(
            record, subject_id=subject_id, artifact_digest=artifact_digest, stamp=stamp
        )
        is None
    ):
        return True
    roots = _record_roots(record)
    if roots is None:
        return True
    current = held(roots)
    stored = record.get(ROOTS_HELD)
    if stored is not None:
        return stored != current
    return reads_behind(cast("list[list[object]]", record[ROOTS_READ]), current)


def reads_behind(reads: Sequence[Sequence[object]], held: RootsHeld) -> bool:
    """Whether a root link in `held`, what `roots_held` reads of the root versions `reads`
    names in the same order, states a fact a root carries that `reads`, a run's read of its
    roots' facts (`analysis.roots_read`), lacks or states otherwise."""
    for read, (_spec_id, _content_version, links) in zip(reads, held, strict=True):
        facts = read[2] if isinstance(read[2], Mapping) else {}
        for _key, carried in cast("list[list[Any]]", links):
            if carried is not None and any(
                value is not None and facts.get(name) != value for name, value in carried.items()
            ):
                return True
    return False


def queue_pair_if_reads_behind(
    deps: RefillQueueDeps, *, ref: FrameRef, reads: Sequence[Sequence[object]]
) -> None:
    """Queue the reconcile of the derived pair `ref` a request computed when its roots' links
    state a fact its run did not read (`reads_behind` over `reads`, what the run read of its
    roots' facts, `analysis.roots_read`), unless one is queued. Run once the request's record
    is written and its body built, so a write to a root link that lands between the run's
    read and its record write, which may find no reader on record and queue no reconcile of
    the root's readers (`queue_reconcile_readers`), is caught. One read of each root version's
    links. Every failure is logged and swallowed: the answer stands."""
    try:
        roots = [(str(read[0]), str(read[1])) for read in reads]
        if not roots or not reads_behind(reads, roots_held(deps, roots)):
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
) -> tuple[ReadersOutcome, RootsHeld]:
    """Queue the reconcile of each derived version read from the root version `{spec_id,
    content_version}` whose record is behind its roots' links, newest first, up to
    `REFRESH_MAX_PAIRS`, logging one line per pair and one `over_cap` line when more are left.
    Return the outcome and what the root version's links held when the run read them, which
    `requeue_if_moved` compares once the operation completes. See the module docstring.

    Raises:
        DatasetsStoreUnavailable: A store read failed.
    """
    root = f"{spec_id}@{content_version}"
    if stamp != derived_facts_stamp(deps.code_index):
        return ReadersOutcome.OTHER_STAMP, []
    own = roots_held(deps, [(spec_id, content_version)])
    cache: dict[tuple[str, str], list[object]] = {(spec_id, content_version): own[0]}

    def held(roots: Sequence[tuple[str, str]]) -> RootsHeld:
        missing = [pair for pair in roots if pair not in cache]
        for entry in roots_held(deps, missing):
            cache[(str(entry[0]), str(entry[1]))] = entry
        return [cache[pair] for pair in roots]

    pairs = deps.version_writer.derived_readers(
        spec_id=spec_id, content_version=content_version, limit=REFRESH_MAX_PAIRS + 1
    )
    for subject_id, derived_version in pairs[:REFRESH_MAX_PAIRS]:
        found = _pair_record(deps, subject_id=subject_id, content_version=derived_version)
        if found is None:
            _log("not_held", subject_id=subject_id, content_version=derived_version, root=root)
            continue
        digest, record = found
        if not record_behind(
            record, subject_id=subject_id, artifact_digest=digest, stamp=stamp, held=held
        ):
            _log("current", subject_id=subject_id, content_version=derived_version, root=root)
            continue
        queued: bool | None
        try:
            queued = queue_operation(
                deps,
                identity=pair_identity(
                    subject_id=subject_id, content_version=derived_version, stamp=stamp
                ),
            )
        except (OperationBacklogFull, DatasetsStoreUnavailable):
            logger.warning(
                "Datasets derived facts reconcile of %s %s not queued",
                subject_id,
                derived_version,
                exc_info=True,
            )
            queued = None
        outcome = "failed" if queued is None else "queued" if queued else "live"
        _log(outcome, subject_id=subject_id, content_version=derived_version, root=root)
    if len(pairs) > REFRESH_MAX_PAIRS:
        logger.info(
            "datasets_derived_facts_reconcile outcome=over_cap root=%s queued=%d left=more_than_0",
            root,
            REFRESH_MAX_PAIRS,
        )
    return ReadersOutcome.READ, own


class PairOutcome(StrEnum):
    """What a pair's reconcile did: wrote the record of a frame computed again, found the
    record current, or skipped the pair because the worker serves another stamp than the
    operation names, the pair serves no frame file, holds no recipe, holds one a run that
    stores its answer refuses, its recompute failed for good, it computed another frame than
    the pair's, or the ledger declined the background reservation."""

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
) -> tuple[PairOutcome, RootsHeld | None]:
    """Bring the record of the derived version `{subject_id, content_version}` up to what its
    roots' links hold, under `stamp`. Return the outcome and what the roots' links held when
    the last computation read them, which `requeue_if_moved` compares once the operation
    completes, `None` when nothing was computed. See the module docstring. Logs one line with
    the outcome, `transient` for what it raises.

    Raises:
        DatasetsStoreUnavailable: A store read or write failed.
        AnalysisPending: A root is still building.
        HeadsUnsettled: A root's head needs settling first.
        MintBackpressure: The ledger refused the reservation other than by declining the
            background class.
    """
    try:
        outcome, held = _reconciled(
            subject_id=subject_id, content_version=content_version, stamp=stamp, deps=deps
        )
    except (DatasetsStoreUnavailable, AnalysisPending, HeadsUnsettled, MintBackpressure):
        _log("transient", subject_id=subject_id, content_version=content_version)
        raise
    _log(outcome.value, subject_id=subject_id, content_version=content_version)
    return outcome, held


def _reconciled(
    *, subject_id: str, content_version: str, stamp: str, deps: DefinitionDeps
) -> tuple[PairOutcome, RootsHeld | None]:
    """`reconcile_pair` before its log line."""
    if stamp != derived_facts_stamp(deps.code_index):
        return PairOutcome.OTHER_STAMP, None
    recipes = deps.recipe_reader
    if recipes is None:
        return PairOutcome.NO_RECIPE, None
    try:
        stored = read_servable_version(
            deps.snapshot_reader,
            subject_id=subject_id,
            content_version=content_version,
            now=deps.now(),
        )
    except (SnapshotNotFound, SnapshotRevoked):
        return PairOutcome.NOT_HELD, None
    location = frame_file_location(stored.servable, site=deps.settings.site)
    if location is None:
        return PairOutcome.NOT_HELD, None
    record = location.move_facts
    digest = location.artifact_digest
    if not record_behind(
        record,
        subject_id=subject_id,
        artifact_digest=digest,
        stamp=stamp,
        held=functools.partial(roots_held, deps),
    ):
        return PairOutcome.CURRENT, None
    if recipes.read_recipe(spec_id=subject_id, content_version=content_version) is None:
        return PairOutcome.NO_RECIPE, None
    known = None if record is None else _record_roots(record)
    held: RootsHeld | None = None
    for _ in range(RECONCILE_PASSES):
        held = roots_held(deps, known) if known is not None else None
        try:
            computed = _computed(deps, subject_id=subject_id, content_version=content_version)
        except MintBackgroundDeclined:
            return PairOutcome.DECLINED, None
        except (DatasetsStoreUnavailable, AnalysisPending, HeadsUnsettled, MintBackpressure):
            raise
        except (RecipeNotMigrated, RecipeFrozen, RootRenderingUnreadable):
            return PairOutcome.GATED, None
        except Exception:
            logger.info(
                "Datasets derived facts reconcile of %s %s computed nothing",
                subject_id,
                content_version,
                exc_info=True,
            )
            return PairOutcome.UNREADABLE, None
        evaluation = computed.evaluation
        recorded = stored.version.frame_sha256
        if evaluation.ref != FrameRef(spec_id=subject_id, content_version=content_version) or (
            recorded is not None
            and mint_content_version(frame_sha256=recorded)
            != evaluation.shape.frame_content_version
        ):
            return PairOutcome.DIFFERS, None
        roots = [(root.dataset.spec_id, root.dataset.content_version) for root in computed.roots]
        # Links read before the pass are held only for the roots it computed over; a pass
        # whose roots were not known before it read them records none, and a later reconcile
        # checks its record by the facts it read.
        before = held if known == roots else None
        move_facts: dict[str, object] = {
            "artifact_digest": digest,
            "stamp": stamp,
            "facts": evaluation.summary.get("move_facts"),
            ROOTS_READ: roots_read(computed.roots),
        }
        if before is not None:
            move_facts[ROOTS_HELD] = before
        deps.version_writer.store_derived_facts(
            subject_id=subject_id,
            content_version=content_version,
            artifact_digest=digest,
            move_facts=move_facts,
            roots=roots,
        )
        after = roots_held(deps, roots)
        if before is None or after == before:
            return PairOutcome.RECONCILED, after if before is None else before
        known = roots
    return PairOutcome.RECONCILED, held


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


def requeue_if_moved(
    deps: DefinitionDeps, *, identity: Mapping[str, object], held: RootsHeld | None
) -> None:
    """Queue the operation of `identity` again when the root links `held` names hold other
    than `held` now, so a write that landed while it ran, after its last read, is caught. Run
    once the operation completed, so its row is reset. Every failure is logged and
    swallowed."""
    if not held:
        return
    roots = [(str(entry[0]), str(entry[1])) for entry in held]
    try:
        if roots_held(deps, roots) != held:
            queue_operation(deps, identity=identity)
    except Exception:
        logger.warning(
            "Datasets derived facts reconcile %s not queued again", dict(identity), exc_info=True
        )


__all__ = [
    "PAIR_MARKER",
    "READERS_MARKER",
    "RECONCILE_PASSES",
    "REFRESH_MAX_PAIRS",
    "PairOutcome",
    "ReadersOutcome",
    "pair_identity",
    "queue_pair_if_reads_behind",
    "queue_reconcile_readers",
    "readers_identity",
    "reads_behind",
    "reconcile_pair",
    "reconcile_readers",
    "reconcile_target",
    "record_behind",
    "requeue_if_moved",
    "roots_held",
    "states_carried",
]
