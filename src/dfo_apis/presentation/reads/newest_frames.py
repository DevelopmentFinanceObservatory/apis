"""The newest frame a live share slot's card can draw, asked of the Datasets surface in process.

A live slot's data read (`dfo_apis.presentation.shares.door`) asks `NewestFrames.newest` for the
frame of the newest data in place of the frame its card revision is stored on, once the slot's
last check is due (`dfo_apis.presentation.shares.slots`):

- a dataset frame (`spec_`) is answered as the frame refresh answers it
  (`dfo_apis.datasets.doors.minting.refresh.answer_frame_refresh`): the current frame of the same rendering,
  rebuilding the dataset when its data moved or its head is too old. The rendering is the one
  the card revision recorded (`RevisionRecord.frame_rendering`) when it has one, so a file of
  another rendering linked later under the stored version changes nothing, as on the render
  routes; a revision that recorded none is refreshed under the stored frame's records, and one
  whose record names no rendering this build reads refuses `rendering_not_recorded`, as the
  render routes accept no other frame for it.
- a derived frame (`ops_`) is answered as `POST /api/datasets/analysis` answers a bare derived
  root with `latest=true`: the run is keyed (`dfo_apis.datasets.analysis.runner.answers.prepare_analysis`), a key
  with a stored answer whose frame file is still served answers that frame
  (`dfo_apis.datasets.analysis.runner.answers.stored_answer`), and only a new key computes its stored recipe again
  on its datasets' newest versions (`dfo_apis.datasets.analysis.runner.answers.answer_prepared`). So an unchanged
  recipe on unchanged roots computes nothing, and a key that another check or a
  `POST /api/datasets/analysis` in this process is computing answers `NewestPending` after the
  analysis door's join wait (both have one `RunningAnalyses`).

Either answers `NewestPending` while a rebuild runs over its inline budget, with the seconds
the refresh or the runner asks the caller to wait. A derived frame whose stored recipe the run
does not replay answers `NewestUnreplayable` with the code the analysis route refuses it with:
`recipe_not_migrated` until an operator's `normalise-recipes` settles it, `recipe_frozen` or
`rendering_not_recorded` for good. Any other refusal or failure raises. The read states the slot `stale` for both.

`NewestFrames.newest_of_spec` answers a bare `spec_` id, which the frames door and a component
create accept in place of a pair, with the dataset version the analysis runner reads
for a Spec root `{spec_id}` (`dfo_apis.datasets.analysis.roots.source.newest_spec_version`). That is the
served definition's newest version in the root's default rendering, rebuilt when its head is stale.
A rebuild too large for the call's budget (`doors.definition.inline_definition_deps`) goes to an
operation, so a retry finds it, and the call answers `NewestPending`.
`resolve_bare_spec` turns its refusals into the `FrameUnavailable` the presentation doors refuse,
and `NewestPending` into `NewestNotReady`.

`DatasetsNewestFrames` reads the Datasets surface's `DepsCell`, so it answers only in an app
that mounts that surface (`dfo_apis.app` passes the cell and the `RunningAnalyses` to both).
The work runs on the share door's executor thread under the Presentation request's bound catalogue and release, with the same ledger reservations as Datasets reads.
The frames, components and shares doors join the task creates the reads offer, a head check's
or a move facts refill's queue (`dfo_apis.datasets.serving.operations.task_create_pool.joining_creates`),
before they answer, as the Datasets doors do.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Protocol

from dfo_apis.datasets.analysis.roots.source import LiveRootSource, newest_spec_version
from dfo_apis.datasets.analysis.runner.answers import (
    answer_prepared,
    prepare_analysis,
    stored_answer,
)
from dfo_apis.datasets.analysis.runner.requests import (
    AnalysisPending,
    AnalysisRequest,
    DerivedRoot,
    RecipeFrozen,
    RecipeNotMigrated,
    RootRenderingUnreadable,
)
from dfo_apis.datasets.doors.computed.analysis import (
    RunningAnalyses,
    analysis_bounds,
    analysis_permit,
    analysis_stores,
)
from dfo_apis.datasets.doors.computed.export_files import resolve_endpoint
from dfo_apis.datasets.doors.minting.definition import definition_deps, inline_definition_deps
from dfo_apis.datasets.doors.minting.refresh import (
    FramePending,
    RenderingNotRecorded,
    StoredRendering,
    answer_frame_refresh,
)
from dfo_apis.datasets.doors.v1.routes import classify_datasets_exception
from dfo_apis.datasets.execution.deps import Deps, DepsCell
from dfo_apis.datasets.serving.operations.renewal import renew_on_hit
from dfo_apis.datasets.serving.operations.store import OperationBacklogFull
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
from dfo_apis.datasets.wire.refusals.backpressure import Backpressure
from dfo_apis.presentation.wire.refusals import NEWEST_NOT_READY_OUTCOME, retry_after_headers
from dfo_data_tools.assembler.core.ports import FrameRef, FrameUnavailable
from dfo_data_tools.platform.telemetry.trace import get_trace_id
from dfo_data_tools.platform.wire.codes import bound_registry_endpoint
from dfo_data_tools.platform.wire.problem import ProblemSpec, log_problem, refused

__all__ = [
    "FRESHNESS_WINDOW",
    "DatasetsNewestFrames",
    "NewestFrames",
    "NewestNotReady",
    "NewestPending",
    "NewestUnreplayable",
    "newest_not_ready_spec",
    "resolve_bare_spec",
]

logger = logging.getLogger(__name__)

FRESHNESS_WINDOW = timedelta(minutes=15)
"""How long a live slot serves a `current` or `stale` check's answer before it asks for newer
data again, and the longest a `pending` check waits."""

_DERIVED_SPEC_PREFIX = "ops_"


@dataclass(frozen=True)
class NewestPending:
    """Newer data is building as a queued operation, and the refresh or the run asks for a retry
    after `retry_after_s` seconds."""

    retry_after_s: float


@dataclass(frozen=True)
class NewestUnreplayable:
    """A derived frame's stored recipe is one the run does not replay
    (`dfo_apis.datasets.analysis.recipes.replay_verdict`), so no newer frame stands for it: `code` is
    `recipe_not_migrated`, which an operator's `normalise-recipes` settles, or `recipe_frozen`
    or `rendering_not_recorded`, which nothing clears."""

    code: str


class NewestFrames(Protocol):
    def newest(
        self, frame: FrameRef, *, rendering: Mapping[str, object] | None
    ) -> FrameRef | NewestPending | NewestUnreplayable:
        """The frame of the newest data that stands for `frame`, which is `frame` itself while
        its data has not moved, `NewestPending` while newer data builds, or
        `NewestUnreplayable` for a derived frame whose recipe the run does not replay.
        `rendering` is the frame's rendering as the card revision recorded it
        (`RevisionRecord.frame_rendering`), `None` when it recorded none.

        Raises:
            Exception: Any refusal or failure of the refresh or the run.
        """
        ...

    def newest_of_spec(self, spec_id: str) -> FrameRef | NewestPending:
        """The dataset version a Spec root `{spec_id}` reads, named by the served id it is
        recorded under, or `NewestPending` while it builds.

        Raises:
            Exception: Any refusal or failure of the serve.
        """
        ...


class DatasetsNewestFrames:
    """`NewestFrames` over the Datasets surface's dependencies. Each call gets `budget_seconds`
    before its SDMX reads and ledger reservation give up. `running` is the analysis door's set
    of keys computing, so a check and `POST /api/datasets/analysis` of one key compute once."""

    def __init__(self, cell: DepsCell, *, running: RunningAnalyses, budget_seconds: float) -> None:
        self._cell = cell
        self._running = running
        self._budget_seconds = budget_seconds

    def newest(
        self, frame: FrameRef, *, rendering: Mapping[str, object] | None
    ) -> FrameRef | NewestPending | NewestUnreplayable:
        current = self._cell.get()
        deps = definition_deps(current, deadline=time.monotonic() + self._budget_seconds)
        trace_id = get_trace_id()
        if frame.spec_id.startswith(_DERIVED_SPEC_PREFIX):
            try:
                answer = self._derived_answer(frame, current=current, deps=deps, trace_id=trace_id)
            except AnalysisPending as pending:
                return NewestPending(retry_after_s=pending.retry_after_s)
            except (RecipeNotMigrated, RecipeFrozen, RootRenderingUnreadable) as refused:
                # Each is the recipe's verdict (`dfo_apis.datasets.analysis.runner.requests.recipe_roots`), a
                # stored state no retry inside the slot's wait changes.
                return NewestUnreplayable(code=refused.code)
            member = answer["ref"]["members"][0]
            return FrameRef(
                spec_id=member["spec"]["spec_id"], content_version=member["content_version"]
            )
        recorded = None
        if rendering is not None:
            try:
                recorded = StoredRendering.from_record(rendering)
            except ValueError:
                # The render routes accept no other frame for such a card
                # (`doors.render._same_dataset_rendering`), so it cannot move either.
                raise RenderingNotRecorded(
                    spec_id=frame.spec_id,
                    content_version=frame.content_version,
                    unreadable_record=True,
                ) from None
        refreshed = answer_frame_refresh(
            spec_id=frame.spec_id,
            content_version=frame.content_version,
            deps=deps,
            trace_id=trace_id,
            recorded=recorded,
        )
        if isinstance(refreshed, FramePending):
            return NewestPending(retry_after_s=refreshed.retry_after_s)
        return FrameRef(
            spec_id=refreshed.frame.spec_id, content_version=refreshed.frame.content_version
        )

    def newest_of_spec(self, spec_id: str) -> FrameRef | NewestPending:
        current = self._cell.get()
        deps = inline_definition_deps(current, seconds=self._budget_seconds)
        try:
            dataset = newest_spec_version(
                spec_id, deps=deps, recipes=current.recipe_store, trace_id=get_trace_id()
            )
        except AnalysisPending as pending:
            return NewestPending(retry_after_s=pending.retry_after_s)
        return FrameRef(spec_id=dataset.spec_id, content_version=dataset.content_version)

    def _derived_answer(
        self, frame: FrameRef, *, current: Deps, deps: DefinitionDeps, trace_id: str | None
    ) -> dict[str, Any]:
        """The analysis answer body of `frame`'s recipe on its datasets' newest versions: the
        one stored under the run's key, else the one a run computes and stores.

        Raises:
            AnalysisPending: A root is still building, or another check computes the key.
            RecipeNotMigrated, RecipeFrozen, RootRenderingUnreadable: The recipe's verdict
                refuses a run that stores its answer (`dfo_apis.datasets.analysis.runner.requests.recipe_roots`).
        """
        request = AnalysisRequest(
            tree=DerivedRoot(spec_id=frame.spec_id, content_version=frame.content_version),
            latest=True,
        )
        source = LiveRootSource(deps=deps, recipes=current.recipe_store)
        stores = analysis_stores(current)
        bounds = analysis_bounds(current)
        prepared = prepare_analysis(request, source=source, bounds=bounds, trace_id=trace_id)
        answer = stored_answer(prepared, stores=stores, on_hit=renew_on_hit(current))
        if answer is not None:
            return answer
        with self._running.claim(prepared.key):
            return answer_prepared(
                prepared,
                source=source,
                stores=stores,
                bounds=bounds,
                permit=analysis_permit(current, deps),
                trace_id=trace_id,
            )


class NewestNotReady(Exception):
    """A bare `spec_id`'s newest version is not ready to serve, and a retry after
    `retry_after_s` seconds may find it. Maps to retryable `service_unavailable` with
    `Retry-After` (`newest_not_ready_spec`)."""

    def __init__(self, detail: str, *, retry_after_s: float) -> None:
        self.retry_after_s = retry_after_s
        super().__init__(detail)


def newest_not_ready_spec(exc: NewestNotReady) -> ProblemSpec:
    code, retryable = NEWEST_NOT_READY_OUTCOME
    return refused(
        code,
        detail=str(exc),
        retryable=retryable,
        headers=retry_after_headers(exc.retry_after_s),
    )


# The Datasets refusals that say the surface is at capacity, which no stored state explains.
_CAPACITY_REFUSALS = (Backpressure, OperationBacklogFull)


def resolve_bare_spec(spec_id: str, *, newest: NewestFrames | None) -> FrameRef:
    """The frame a bare `spec_id` names (`NewestFrames.newest_of_spec`).

    Raises:
        NewestNotReady: While the version builds.
        FrameUnavailable: `busy` for a Datasets surface at capacity and `io` for any other
            retryable Datasets refusal, each keeping its `Retry-After`; `quarantined` for a quarantined identity; `revoked` for a revoked
            version; `unknown` (404) for any other refusal below status 500, the Datasets code
            and detail in its detail; and
            `unknown` when no Datasets surface is mounted beside this one, so no bare id
            resolves.
        Exception: Any other Datasets refusal the Datasets surface answers at 500 or above,
            or a failure it does not classify, unchanged.
    """
    if newest is None:
        raise FrameUnavailable(
            reason="unknown",
            detail=f"this deployment resolves no bare spec_id; name {spec_id}'s content_version",
        )
    try:
        resolved = newest.newest_of_spec(spec_id)
    except Exception as exc:
        endpoint = resolve_endpoint(exc)
        if endpoint is None:
            raise
        with bound_registry_endpoint(endpoint):
            problem = classify_datasets_exception(exc)
        if problem is None:
            raise
        detail = (
            f"the newest version of {spec_id} cannot be served: {problem.code}: {problem.detail}"
        )
        if problem.retryable:
            # Classifiers log nothing, so a read that answers for the refusal logs its line.
            log_problem(problem, exc, logger=logger, context="datasets")
            retry_after = (problem.headers or {}).get("Retry-After")
            raise FrameUnavailable(
                reason="busy" if isinstance(exc, _CAPACITY_REFUSALS) else "io",
                detail=detail,
                retry_after_s=None if retry_after is None else float(retry_after),
            ) from exc
        if problem.code == "identity_quarantined":
            reason = "quarantined"
        elif problem.code == "snapshot_revoked":
            reason = "revoked"
        elif problem.status >= 500:
            # A server fault stays a server fault, which the surface answers `internal_error`
            # and logs with its traceback, so the read logs no second line for it.
            raise
        else:
            reason = "unknown"
        log_problem(problem, exc, logger=logger, context="datasets")
        raise FrameUnavailable(reason=reason, detail=detail) from exc
    if isinstance(resolved, NewestPending):
        raise NewestNotReady(
            f"the newest version of {spec_id} is building; retry in "
            f"{math.ceil(resolved.retry_after_s)} s",
            retry_after_s=resolved.retry_after_s,
        )
    return resolved
