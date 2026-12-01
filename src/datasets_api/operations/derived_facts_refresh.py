"""Computes a derived frame again after a refill changed what a root it read carries, so the
record of its move facts catches up without another analysis request.

A derived frame's move facts are a record stored with its frame file's link, written by the
analysis run that computes the frame (`analysis._recorded_facts`), under the derived stamp
(`analysis.derived_facts_stamp`). A record written while a root's facts were unread, a deferred
read or a link under an older index, states those facts unknown. Once the refill of that root's
link stores facts (`move_facts_refill.refill_move_facts`), the record is weaker than a recompute's
until a run of the pair writes it again.

The refill queues those runs (`queue_derived_refreshes`) when it stores facts that state any of
the three a root carries. It reads the derived versions whose computing run read the refilled
version (`VersionRecordWriter.derived_readers`, `datasets.derived_root_read`), newest first, and
queues one operation for each of the first `REFRESH_MAX_PAIRS`. An operation's
`request_identity` is `{subject_id, content_version, refresh_derived_facts: <derived stamp>}`,
one per pair and stamp, with no members, `HEAD_CHECK_OPTIONS` as its rendering and a zero
estimate, as a refill's is (`move_facts_refill.queue_operation`): a pair already queued by
another refill shares its live row, and a completed row is reset. Every pair past the cap is left
as it is, for its next analysis request or a later refill of a root it read. Each pair logs one
`datasets_derived_facts_refresh` line with its `outcome`: `queued`, `live` (a row for it is live),
`over_cap`, or `failed` (a full backlog or a store error), so the rate is read from the logs.

The worker runs each operation (`refresh_derived_facts`): it computes the pair's stored recipe
again over the root versions the recipe names, as a request naming the derived root alone does
(`analysis.compute_analysis`, the roots read through `analysis_roots.LiveRootSource`, which
renders nothing while it resolves), under a ledger reservation of the flat charge taken as the
background class (`ledger.CallerClass.background`): one try with no wait, declined while any
foreground caller would wait (`admission.bounded_materialise_slot`). A computed frame that is the
pair's own, under its own ids and of the frame hash its version records, writes its record and its
root reads through the one writer every run takes (`VersionRecordWriter.store_derived_facts`). It
logs one `datasets_derived_facts_refresh` line with its outcome (`RefreshOutcome`).
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Mapping
from enum import StrEnum
from typing import TYPE_CHECKING

from dfo_frame_grammar.content_version import mint_content_version

from dataset_store.snapshot import SnapshotNotFound, SnapshotRevoked, read_servable_version
from datasets_api.admission import bounded_materialise_slot
from datasets_api.analysis import (
    AnalysisRequest,
    DerivedRoot,
    compute_analysis,
    derived_facts_stamp,
    settings_bounds,
)
from datasets_api.doors.mint_errors import MintBackgroundDeclined
from datasets_api.ledger import CallerClass, Charge, admitting_as
from datasets_api.operation_store import OperationBacklogFull
from datasets_api.operations.move_facts_refill import queue_operation
from datasets_api.render import frame_file_location
from datasets_api.store_errors import DatasetsStoreUnavailable
from dfo_analysis_engine.frame_ref import FrameRef

if TYPE_CHECKING:
    from datasets_api.current import DefinitionDeps

logger = logging.getLogger(__name__)

# The `request_identity` key that marks an operation as a derived frame's refresh, holding the
# derived stamp the record is written under.
REFRESH_MARKER = "refresh_derived_facts"

REFRESH_MAX_PAIRS = 20
"""The most derived frames one refill queues a refresh of. Each runs a whole analysis on the
worker, which holds one frame at a time, so the cap bounds what one refill adds to its queue."""


def refresh_identity(*, subject_id: str, content_version: str, stamp: str) -> dict[str, object]:
    """The `request_identity` of the refresh of the derived version `{subject_id,
    content_version}` under the derived stamp `stamp`."""
    return {"subject_id": subject_id, "content_version": content_version, REFRESH_MARKER: stamp}


def refresh_target(request_identity: object) -> str | None:
    """The derived stamp a refresh operation's `request_identity` names (`refresh_identity`),
    or `None` for any other operation."""
    if not isinstance(request_identity, Mapping):
        return None
    stamp = request_identity.get(REFRESH_MARKER)
    return stamp if isinstance(stamp, str) else None


def _log(outcome: str, *, subject_id: str, content_version: str, root: str = "") -> None:
    logger.info(
        "datasets_derived_facts_refresh outcome=%s spec_id=%s content_version=%s root=%s",
        outcome,
        subject_id,
        content_version,
        root,
    )


def queue_derived_refreshes(deps: DefinitionDeps, *, spec_id: str, content_version: str) -> None:
    """Queue the refresh of each derived version whose computing run read the root version
    `{spec_id, content_version}`, newest first, up to `REFRESH_MAX_PAIRS`, logging one line per
    pair. See the module docstring. Every failure is logged and swallowed: the refill stands."""
    root = f"{spec_id}@{content_version}"
    try:
        pairs = deps.version_writer.derived_readers(
            spec_id=spec_id, content_version=content_version
        )
    except DatasetsStoreUnavailable:
        logger.warning(
            "Datasets derived facts refresh: the readers of %s were not read", root, exc_info=True
        )
        return
    stamp = derived_facts_stamp(deps.code_index)
    for index, (subject_id, derived_version) in enumerate(pairs):
        if index >= REFRESH_MAX_PAIRS:
            _log("over_cap", subject_id=subject_id, content_version=derived_version, root=root)
            continue
        identity = refresh_identity(
            subject_id=subject_id, content_version=derived_version, stamp=stamp
        )
        try:
            queued = queue_operation(deps, identity=identity)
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


class RefreshOutcome(StrEnum):
    """What a refresh did: wrote the record of a frame computed again, or skipped the pair
    because the worker serves another stamp than the operation names, the pair serves no frame
    file, holds no recipe, its recompute failed or was refused, it computed another frame than
    the pair's, or the ledger declined the background reservation."""

    REFRESHED = "refreshed"
    OTHER_STAMP = "other_stamp"
    NOT_HELD = "not_held"
    NO_RECIPE = "no_recipe"
    UNREADABLE = "unreadable"
    DIFFERS = "differs"
    DECLINED = "declined"


def refresh_derived_facts(
    *, subject_id: str, content_version: str, stamp: str, deps: DefinitionDeps
) -> RefreshOutcome:
    """Compute the derived version `{subject_id, content_version}` again and write the record
    of its frame's move facts under `stamp`. See the module docstring. Logs one line with the
    outcome.

    Raises:
        DatasetsStoreUnavailable: A store read or write failed.
    """
    outcome = _refreshed(
        subject_id=subject_id, content_version=content_version, stamp=stamp, deps=deps
    )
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
    # The import is deferred: `analysis_roots` imports the refill queue, which defers this
    # module's import in turn.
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
            )
    except MintBackgroundDeclined:
        return RefreshOutcome.DECLINED
    except DatasetsStoreUnavailable:
        raise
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
        },
        roots=[(root.dataset.spec_id, root.dataset.content_version) for root in computed.roots],
    )
    return RefreshOutcome.REFRESHED


__all__ = [
    "REFRESH_MARKER",
    "REFRESH_MAX_PAIRS",
    "RefreshOutcome",
    "queue_derived_refreshes",
    "refresh_derived_facts",
    "refresh_identity",
    "refresh_target",
]
