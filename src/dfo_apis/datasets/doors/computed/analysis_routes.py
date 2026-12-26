from __future__ import annotations

import asyncio
import functools
import time
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Annotated, Any

from fastapi import APIRouter, Body, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from dfo_analysis_engine.refusal import AnalysisRefused, RefusalCode
from dfo_analysis_engine.refusal import Refusal as EngineRefusal
from dfo_apis.datasets.admission.admission import (
    bound_release_served,
    keying_holds_no_bytes,
    refusing_materialise_waits,
)
from dfo_apis.datasets.admission.ledger import CallerClass, admitting_as
from dfo_apis.datasets.admission.pricing import class_cap
from dfo_apis.datasets.admission.principals import VerifyNotPermitted
from dfo_apis.datasets.analysis.recipes.replay_verdict import Frozen, FrozenReason
from dfo_apis.datasets.analysis.recipes.store import RunWarningsRefused
from dfo_apis.datasets.analysis.roots.heads import settle_heads
from dfo_apis.datasets.analysis.roots.plans import CarriedReads
from dfo_apis.datasets.analysis.roots.source import LiveRootSource
from dfo_apis.datasets.analysis.runner.answers import (
    answered_prepared,
    prepare_analysis,
    stored_answered,
)
from dfo_apis.datasets.analysis.runner.requests import (
    STORED,
    AnalysisPending,
    AnalysisRecipeInvalid,
    AnalysisRequest,
    AnalysisStoreDiverges,
    AnalysisTooLarge,
    HeadsUnsettled,
    RecipeFrozen,
    RecipeNotMigrated,
    RootExpired,
    RootNotStored,
    RootRecipeMissing,
    RootRenderingUnreadable,
    SeveralMembers,
)
from dfo_apis.datasets.analysis.runner.verification import (
    UNPRICED,
    AnchorRequest,
    VerificationCharge,
    parsed_populations,
    verify_analysis,
)
from dfo_apis.datasets.doors.computed.analysis import (
    ANALYSIS_PATH,
    ANCHOR_PATH,
    SETTLE_POLL_SECONDS,
    VERIFY_HEADROOM,
    AnalysisBackpressure,
    AnalysisPendingBody,
    AnalysisReady,
    AnalysisVerified,
    AnchorAnswer,
    AnchorKeyed,
    Answering,
    CallerOverShare,
    CallerShares,
    Keyed,
    Reservations,
    RunningAnalyses,
    SettlePlaces,
    admit_verify,
    analysis_bounds,
    analysis_permit,
    analysis_stores,
    anchor_job,
    anchor_key_job,
    caller_share,
    caller_share_key,
    classify_analysis_exception,
    keyed,
    logger,
    once_more_if_unreadable,
    pending_response,
    reads_newest,
    ready,
    refused_response,
    unsettled_pending,
    wants_summary,
)
from dfo_apis.datasets.doors.examples import ANALYSIS_BODY, ANCHOR_BODY
from dfo_apis.datasets.doors.headers import NO_STORE_HEADERS
from dfo_apis.datasets.doors.minting.definition import (
    SERVING_EXCEPTION_EXEMPLARS,
    SERVING_EXCEPTION_TYPES,
    definition_deps,
    run_retrieval,
)
from dfo_apis.datasets.execution.deps import Deps, DepsCell
from dfo_apis.datasets.runtime.delivery import record_analysis
from dfo_apis.datasets.runtime.timings import PhaseTimings, door_call
from dfo_apis.datasets.serving.operations.renewal import renew_on_hit
from dfo_apis.datasets.serving.operations.task_create_pool import joining_creates
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
from dfo_apis.datasets.wire.refusals.backpressure import Backpressure
from dfo_apis.datasets.wire.refusals.mint import MintBackpressure
from dfo_apis.datasets.wire.refusals.refresh import RefreshRebuildFailed
from dfo_apis.stores.dataset_records.snapshot import SharedVersionReads, stamped_reader
from dfo_data_tools.platform.telemetry.trace import get_trace_id
from dfo_data_tools.platform.web.doors import DoorContribution, route_registry_endpoints
from dfo_data_tools.platform.wire.problem import Refusal

__all__ = [
    "build_analysis_door",
]


def verification_charge(current: Deps, deps: DefinitionDeps) -> VerificationCharge:
    """How a verification run by the caller in context reserves (`analysis.verify_analysis`):
    its price, through a run's permit (`analysis_permit`), within the cap of the caller's
    class, a background caller limited to the outside class's cap (`pricing.class_cap`). The
    verification job reserves inside `admission.refusing_materialise_waits`, so it never
    waits. A background caller whose price passes its cap declines at the reservation
    (`admission.bounded_materialise_slot`)."""
    ledger = current.materialise_ledger
    if ledger is None:
        return UNPRICED
    return VerificationCharge(cap=class_cap(ledger), reserve=analysis_permit(current, deps))


def verify_job(
    *, deps: DefinitionDeps, current: Deps, body: AnalysisRequest, trace_id: str | None
) -> dict[str, Any]:
    """Verify `body` as the ledger's outside class (`ledger.admitting_as`), reserving every
    charge without waiting (`refusing_materialise_waits`), so it is taken within the outside
    cap and only when no ask waits ahead of it. Its source is given no settled versions, so it
    settles no head: a request validated for `verify` names no newest root, and one that did
    would raise `HeadsUnsettled` here.

    Raises:
        AnalysisBackpressure: A reservation could not be taken at once.
    """
    bounds = analysis_bounds(current)
    try:
        with admitting_as(CallerClass.outside), refusing_materialise_waits():
            verification = verify_analysis(
                body,
                source=LiveRootSource(
                    deps=deps,
                    recipes=current.recipe_store,
                    render=False,
                    defer_renders=True,
                    settled={},
                ),
                stores=analysis_stores(current, deps=deps),
                bounds=bounds,
                charge=verification_charge(current, deps),
                trace_id=trace_id,
            )
    except MintBackpressure:
        raise AnalysisBackpressure() from None
    return AnalysisVerified.model_validate(verification.body()).model_dump(mode="json")


def key_job(
    *,
    deps: DefinitionDeps,
    current: Deps,
    body: AnalysisRequest,
    trace_id: str | None,
    settled: Mapping[str, str],
    carried: CarriedReads,
) -> Keyed:
    """Key `body` (`analysis.prepare_analysis`) from records alone and read the answer stored
    under its key. Its roots resolve with renders deferred (`LiveRootSource` `defer_renders`),
    and a newest root reads the version `settled` names for its dataset, else the one its
    head's records serve, so keying renders nothing, reads no frame and no graph, does not use a
    ledger reservation and changes no version state (it writes a head read mark and
    may queue renewals and head checks). A head the records cannot serve is named in
    `Keyed.unsettled`, every one across the roots, for the settle stage. A `latest:
    "stored"` request's reads share each version's record, state and locations
    (`SharedVersionReads`): the roots' resolution, the stored answer's file check and the
    derived manifest of a hit read each once for each set of revoking ids. The sharing ends
    with this job. The source it hands a run that misses, and that run's reads on its
    analysis thread, read the stores as they stand then, so a version revoked or renewed since
    keying is judged anew. Any ledger slot keying reaches raises at once
    (`admission.keying_holds_no_bytes`), and the run is keyed on its analysis thread, as one
    that needs a render is."""
    with keying_holds_no_bytes():
        if body.latest != STORED:
            return keyed(
                deps=deps,
                current=current,
                body=body,
                trace_id=trace_id,
                settled=settled,
                carried=carried,
            )
        reads = SharedVersionReads(stamped_reader(current.snapshot_reader, deps.facts_stamp))
        try:
            return keyed(
                deps=replace(deps, snapshot_reader=reads),
                current=replace(current, snapshot_reader=reads),
                body=body,
                trace_id=trace_id,
                settled=settled,
                carried=carried,
            )
        finally:
            reads.close()


# The refusals of a frame or a dataset that is no longer to be served.
_TAKEN_DOWN = frozenset({"snapshot_revoked", "identity_quarantined"})


def unless_taken_down(failed: Exception, *, key: str, running: RunningAnalyses) -> None:
    """Let a stored answer due a new check stand in for the run of `key` that `failed`, logged, or
    raise `failed` where a frame was taken down meanwhile, since the answer is then no longer to
    be served. A run that computed and failed is noted in `running`, so the next requests answer as
    stored without one. One that found no capacity or waits for another computes at the next
    request."""
    if isinstance(failed, Refusal) and failed.code in _TAKEN_DOWN:
        raise failed
    if not isinstance(failed, Backpressure | AnalysisPending):
        running.note_failed_check(key)
    logger.warning(
        "datasets_analysis_overlap_unchecked request_key=%s error=%s", key, type(failed).__name__
    )


def analysis_job(
    *,
    deps: DefinitionDeps,
    current: Deps,
    keyed: Keyed,
    trace_id: str | None,
    running: RunningAnalyses,
    carried: CarriedReads,
) -> dict[str, Any]:
    """Compute and store the keyed run, joining a run of its key this process is computing.
    The answer stored under the key since it was keyed answers in its place, and one due a new
    check (`Answered.recheck`) where the run fails. A run keying
    could not prepare from records is prepared here, rendering what its roots need, its newest
    roots reading the versions keying read (`Keyed.versions`), so it reads no head, and
    marking its reads in the request's `carried`, so it marks no read keying marked. A run
    with a root that pins a file is prepared here again even when keying prepared it, so each
    pin is judged against the link the run reads (`RootPlanner.pinned_link`) and a link
    replaced since keying refuses (`PinnedFileReplaced`). It reads the versions keying read
    and the statistical variables any earlier source of the request read (`RequestFacts.stat_vars`), so
    its unpinned roots read no head and no stored frame again."""
    stores = analysis_stores(current, deps=deps)
    body, source, prepared = keyed.body, keyed.source, keyed.prepared
    if (
        prepared is None
        or source is None
        or any(root.pinned is not None for root in prepared.resolved)
    ):
        source = LiveRootSource(
            deps=deps, recipes=current.recipe_store, settled=keyed.versions, carried=carried
        )
        prepared = prepare_analysis(
            body, source=source, bounds=analysis_bounds(current), trace_id=trace_id
        )
    with running.claim(prepared.key):
        stored = stored_answered(
            prepared,
            stores=stores,
            summary=wants_summary(body),
            on_hit=renew_on_hit(current),
        )
        if stored is not None and (not stored.recheck or running.check_failed(prepared.key)):
            answer = stored
        else:
            try:
                answer = answered_prepared(
                    prepared,
                    source=source,
                    stores=stores,
                    bounds=analysis_bounds(current),
                    permit=analysis_permit(current, deps),
                    trace_id=trace_id,
                )
            except Exception as failed:
                if stored is None:
                    raise
                unless_taken_down(failed, key=prepared.key, running=running)
                answer = stored
    return ready(answer, body=body, prepared=prepared, current=current, code_index=deps.code_index)


# The longest a request waits for a thread of the analysis key executor, as the shares door waits
# for a slot. Warm keys take well under a second, so a burst of stored answers queues within it.
KEY_WAIT_SECONDS = 5.0


# The requests that may wait for each thread of the analysis key executor. One more refuses 503
# at once, so the waits polling the executor's semaphore stay few.
KEY_QUEUE_PER_THREAD = 4


# The longest a run with no stored answer, an anchor or a verification waits for an analysis
# thread, and the requests that may wait for each one, so two readers that miss at once both
# compute in turn within the bound.
RUN_WAIT_SECONDS = 5.0


RUN_QUEUE_PER_THREAD = 4


# The longest a request waits for a settle place (`analysis_settle_max_concurrency`), as long
# as it waits for a keying thread, and how often it looks for one, as an executor's admission
# polls (`class_executor.ClassExecutor.run`).
SETTLE_WAIT_SECONDS = 5.0


class AnalysisRoutes:
    """The door's two handlers over the surface's dependency cell."""

    def __init__(self, cell: DepsCell, *, running: RunningAnalyses) -> None:
        self._cell = cell
        self._analysis_job = functools.partial(analysis_job, running=running)
        self._analyses = running
        # The requests waiting for or with a thread of the analysis key executor, and of the
        # analysis executor for a run, an anchor or a verification. Read and written on the
        # event loop alone.
        self._keying = 0
        self._running = 0
        # The places available to settle jobs on the work executor (`analysis_settle_max_concurrency`).
        self._settling = SettlePlaces()
        # The same requests counted by caller, each caller to its share of the stage.
        self._keying_shares = CallerShares("keying")
        self._running_shares = CallerShares("computing")
        self._reservations = Reservations()

    async def _run(
        self,
        answering: Answering,
        *,
        name: str,
        request: Request,
        record: Callable[[dict[str, Any]], None] | None = None,
    ) -> JSONResponse:
        """Answer door `name` with `answering`. A door given `record` delivers: `record`
        records its answer for the call's `datasets.delivery` line."""
        current = self._cell.get()
        caller = caller_share_key(request, current, route=name)
        deps = definition_deps(
            current, deadline=time.monotonic() + current.settings.analysis_timeout_seconds
        )
        with door_call(name, logger=logger, delivers=record is not None) as call:
            # A `latest: "stored"` root's head check task create runs beside the rest of
            # the call.
            async with joining_creates(call.timings):
                try:
                    answer = await answering(current, deps, call.timings, caller)
                except AnalysisPending as pending:
                    outcome: JSONResponse = pending_response(pending)
                except HeadsUnsettled as unsettled:
                    outcome = pending_response(unsettled_pending(unsettled, route=name))
                except (AnalysisRefused, Refusal) as refused:
                    outcome = refused_response(refused)
                else:
                    if record is not None:
                        record(answer)
                    started = time.perf_counter()
                    outcome = JSONResponse(answer, headers=dict(NO_STORE_HEADERS))
                    call.timings.record("serialise", (time.perf_counter() - started) * 1000)
        outcome.headers["Server-Timing"] = call.server_timing
        return call.delivered(outcome)

    async def _on_analysis_thread(
        self,
        job: Callable[..., Any],
        *,
        current: Deps,
        deps: DefinitionDeps,
        timings: PhaseTimings,
        caller: str,
        headroom: int = 0,
        reserve: bool = False,
        **kwargs: object,
    ) -> Any:
        """Run `job` on a thread of the analysis executor, waiting for one up to
        `RUN_WAIT_SECONDS` or the deadline, with `RUN_QUEUE_PER_THREAD` requests waiting per
        thread, and refusing 503 past either bound or once a swap replaces the release the
        request bound. `caller` waits or has one of its share of the stage meanwhile. `headroom`
        is the threads that must stay free after `job` takes one. A
        `reserve` job, an anchor or a verification, has the threads it needs while it waits,
        and a run waiting beside it leaves them free (`Reservations`), so runs queued for
        every thread never starve it.

        Raises:
            CallerOverShare: `caller` already has its share of the stage.
            AnalysisBackpressure: As above.
        """
        assert deps.deadline is not None
        executor = current.analysis_executor
        share = caller_share(
            current.settings.analysis_max_per_caller,
            pool_size=executor.pool_size,
            queue_per_thread=RUN_QUEUE_PER_THREAD,
        )
        with self._running_shares.hold(caller, share=share, timings=timings):
            if self._running >= executor.pool_size * (1 + RUN_QUEUE_PER_THREAD):
                raise AnalysisBackpressure()
            reservations = self._reservations
            token = reservations.add(1 + headroom) if reserve else None

            def started(**arguments: object) -> Any:
                if token is not None:
                    reservations.drop(token)
                return job(**arguments)

            self._running += 1
            try:
                return await run_retrieval(
                    executor,
                    started,
                    deps=deps,
                    timings=timings,
                    refuse=AnalysisBackpressure,
                    wait_seconds=min(RUN_WAIT_SECONDS, max(0.0, deps.deadline - time.monotonic())),
                    headroom=headroom if reserve else reservations.headroom,
                    keep_waiting=bound_release_served(),
                    timed_hop=True,
                    on_done=None,
                    current=current,
                    **kwargs,
                )
            finally:
                self._running -= 1
                if token is not None:
                    reservations.drop(token)

    def _on_analysis_executor(self, job: Any, *, body: BaseModel, headroom: int = 0) -> Answering:
        """Answer with `job`, a verification, on a thread of the analysis executor
        (`_on_analysis_thread`). `headroom` is the threads that must stay free after
        `job` takes one."""

        async def answering(
            current: Deps, deps: DefinitionDeps, timings: PhaseTimings, caller: str
        ) -> dict[str, Any]:
            return await self._on_analysis_thread(
                job,
                current=current,
                deps=deps,
                timings=timings,
                caller=caller,
                headroom=headroom,
                reserve=True,
                body=body,
                trace_id=get_trace_id(),
            )

        return answering

    async def _on_key_thread[K: Keyed | AnchorKeyed](
        self,
        job: Callable[..., K],
        *,
        current: Deps,
        deps: DefinitionDeps,
        timings: PhaseTimings,
        body: AnalysisRequest | AnchorRequest,
        trace_id: str | None,
        settled: Mapping[str, str],
        carried: CarriedReads,
    ) -> K:
        """Key `body` on a thread of the analysis key executor (`key_job`, or
        `anchor_key_job` for an anchor), waiting for one as the module docstring says. The
        caller has its keying share.

        Raises:
            AnalysisBackpressure: As above.
        """
        assert deps.deadline is not None
        executor = current.analysis_key_executor
        if self._keying >= executor.pool_size * (1 + KEY_QUEUE_PER_THREAD):
            raise AnalysisBackpressure()
        self._keying += 1
        try:
            return await run_retrieval(
                executor,
                job,
                deps=deps,
                timings=timings,
                refuse=AnalysisBackpressure,
                wait_seconds=min(KEY_WAIT_SECONDS, max(0.0, deps.deadline - time.monotonic())),
                keep_waiting=bound_release_served(),
                timed_hop=True,
                current=current,
                body=body,
                trace_id=trace_id,
                settled=settled,
                carried=carried,
            )
        finally:
            self._keying -= 1

    async def _settled[K: Keyed | AnchorKeyed](
        self,
        job: Callable[..., K],
        *,
        current: Deps,
        deps: DefinitionDeps,
        timings: PhaseTimings,
        caller: str,
        body: AnalysisRequest | AnchorRequest,
        trace_id: str | None,
        carried: CarriedReads,
        unusable: Mapping[str, str] | None = None,
    ) -> K:
        """Key `body` with `job` on the analysis key executor, settle the newest heads it
        names in one job on the work executor (`_settle`), and key it once more over the
        versions settled. `unusable` maps a served id to a stored frame of its head's version a
        run found unreadable (`HeadFrameUnreadable`), and those heads are settled too, the
        frame named, whatever keying named. Both keyings mark their reads in the request's
        `carried`. The caller has one of its keying share across the three stages.

        Raises:
            CallerOverShare: `caller` already has its keying share.
            AnalysisBackpressure: An executor stays full, or the settle places do, as the
                module docstring says.
            AnalysisPending: A rebuild runs past the inline budget, every one named.
            HeadsUnsettled: The second key still names heads to settle.
        """
        share = caller_share(
            current.settings.analysis_key_max_per_caller,
            pool_size=current.analysis_key_executor.pool_size,
            queue_per_thread=KEY_QUEUE_PER_THREAD,
        )
        key = functools.partial(
            self._on_key_thread,
            job,
            current=current,
            deps=deps,
            timings=timings,
            body=body,
            trace_id=trace_id,
            carried=carried,
        )
        with self._keying_shares.hold(caller, share=share, timings=timings):
            keyed = await key(settled={})
            heads = {**keyed.unsettled, **{spec_id: spec_id for spec_id in unusable or {}}}
            if not heads:
                return keyed
            settled = await self._settle(
                current=current,
                deps=deps,
                timings=timings,
                heads=heads,
                trace_id=trace_id,
                unusable=unusable or {},
            )
            keyed = await key(settled={**keyed.versions, **settled})
            if keyed.unsettled:
                raise HeadsUnsettled(keyed.unsettled)
            return keyed

    async def _settle(
        self,
        *,
        current: Deps,
        deps: DefinitionDeps,
        timings: PhaseTimings,
        heads: Mapping[str, str],
        trace_id: str | None,
        unusable: Mapping[str, str],
    ) -> dict[str, str]:
        """Settle `heads` in one job on the work executor (`analysis_roots.settle_heads`),
        with one of the `analysis_settle_max_concurrency` settle places from before the job
        waits for a thread until it ends. The executor future's completion gives the place
        back, so a job still running after its request timed out keeps it, and a job never
        submitted gives it back at once. A request finding every place occupied polls for one, on
        the event loop, for at most `SETTLE_WAIT_SECONDS` and the request's deadline.

        Raises:
            AnalysisBackpressure: No settle place, or no work-executor thread, came free.
            As `settle_heads`.
        """
        assert deps.deadline is not None
        limit = current.settings.analysis_settle_max_concurrency
        waited_by = time.monotonic() + min(
            SETTLE_WAIT_SECONDS, max(0.0, deps.deadline - time.monotonic())
        )
        while not self._settling.take(limit):
            if time.monotonic() >= waited_by:
                raise AnalysisBackpressure()
            await asyncio.sleep(SETTLE_POLL_SECONDS)
        return await run_retrieval(
            current.work_executor,
            settle_heads,
            deps=deps,
            timings=timings,
            refuse=AnalysisBackpressure,
            wait_seconds=min(KEY_WAIT_SECONDS, max(0.0, deps.deadline - time.monotonic())),
            keep_waiting=bound_release_served(),
            timed_hop=True,
            on_done=self._settling.give,
            heads=heads,
            trace_id=trace_id,
            unusable=unusable,
        )

    def _keyed_run(self, body: AnalysisRequest) -> Answering:
        """Key `body` and read its stored answer on the analysis key executor, settling the
        newest heads keying names on the work executor in between, then compute any other run
        on the analysis executor. A run that finds a newest root's stored frame unreadable
        (`HeadFrameUnreadable`) settles that head again, the frame named, and runs once more;
        meeting it again, it refuses `artifact_expired`. A run made to check a stored answer again
        (`Keyed.unchecked`) answers that one where it finds no thread or fails. The caller has one of its keying
        share across keying and settling, and one of its computing share while it waits for or
        has an analysis thread."""

        async def answering(
            current: Deps, deps: DefinitionDeps, timings: PhaseTimings, caller: str
        ) -> dict[str, Any]:
            trace_id = get_trace_id()
            # Every source of the request, across a run again on an unreadable frame, marks
            # each read once.
            carried = CarriedReads()

            async def run(unusable: Mapping[str, str] | None) -> dict[str, Any]:
                keyed = await self._settled(
                    key_job,
                    current=current,
                    deps=deps,
                    timings=timings,
                    caller=caller,
                    body=body,
                    trace_id=trace_id,
                    carried=carried,
                    unusable=unusable,
                )
                if keyed.answer is not None:
                    return keyed.answer
                if (
                    keyed.unchecked is not None
                    and keyed.prepared is not None
                    and self._analyses.check_failed(keyed.prepared.key)
                ):
                    return keyed.unchecked
                try:
                    return await self._on_analysis_thread(
                        self._analysis_job,
                        current=current,
                        deps=deps,
                        timings=timings,
                        caller=caller,
                        keyed=keyed,
                        trace_id=trace_id,
                        carried=carried,
                    )
                except Exception as failed:
                    if keyed.unchecked is None or keyed.prepared is None:
                        raise
                    unless_taken_down(failed, key=keyed.prepared.key, running=self._analyses)
                    return keyed.unchecked

            return await once_more_if_unreadable(run)

        return answering

    async def post_analysis(
        self,
        body: Annotated[AnalysisRequest, Body(openapi_examples=ANALYSIS_BODY)],
        request: Request,
    ) -> JSONResponse:
        """Compute a recipe tree and store its frame. Answers the stored frame's format 2 ref,
        `pending` while a root builds, or the refusal with its fix. With `verify`, compute it
        again at the versions its roots name, storing nothing, for the `verify` grant's holder."""
        if body.verify:
            admit_verify(request, self._cell.get().settings)
            return await self._run(
                self._on_analysis_executor(verify_job, body=body, headroom=VERIFY_HEADROOM),
                name="analysis_verify",
                request=request,
            )
        return await self._run(
            self._keyed_run(body), name="analysis", request=request, record=record_analysis
        )

    def _anchored(self, body: AnchorRequest) -> Answering:
        """Answer the anchor `body` on a thread of the analysis executor (`anchor_job`). Its
        populations are parsed first (`analysis.parsed_populations`), so populations that do not parse
        refuse before any root is resolved or head settled. An anchor with a newest root then
        settles its heads as a run does (`_settled`), so its analysis thread reads the versions
        keying read and settles no head, and settles a head whose frame it finds unreadable
        once more as a run does (`_keyed_run`)."""

        async def answering(
            current: Deps, deps: DefinitionDeps, timings: PhaseTimings, caller: str
        ) -> dict[str, Any]:
            trace_id = get_trace_id()
            parsed_populations(body)
            carried = CarriedReads()

            async def run(unusable: Mapping[str, str] | None) -> dict[str, Any]:
                versions: Mapping[str, str] = {}
                if reads_newest(body):
                    keyed = await self._settled(
                        anchor_key_job,
                        current=current,
                        deps=deps,
                        timings=timings,
                        caller=caller,
                        body=body,
                        trace_id=trace_id,
                        carried=carried,
                        unusable=unusable,
                    )
                    versions = keyed.versions
                return await self._on_analysis_thread(
                    anchor_job,
                    current=current,
                    deps=deps,
                    timings=timings,
                    caller=caller,
                    reserve=True,
                    body=body,
                    trace_id=trace_id,
                    versions=versions,
                    carried=carried,
                )

            return await once_more_if_unreadable(run)

        return answering

    async def post_anchor(
        self,
        body: Annotated[AnchorRequest, Body(openapi_examples=ANCHOR_BODY)],
        request: Request,
    ) -> JSONResponse:
        """The latest period of the roots over the populations, and the series it leaves
        out. Stores nothing."""
        return await self._run(self._anchored(body), name="analysis_anchor", request=request)


def build_analysis_door(*, deps: DepsCell, running: RunningAnalyses) -> DoorContribution:
    """Build the analysis door over the surface's dependency cell. `running` has the keys
    the process computes, shared with every other caller that runs a keyed analysis."""
    routes = AnalysisRoutes(deps, running=running)
    router = APIRouter()
    router.add_api_route(
        ANALYSIS_PATH,
        routes.post_analysis,
        methods=["POST"],
        name="post_analysis",
        # `verify` answers `AnalysisVerified`, every other request `AnalysisReady`.
        response_model=AnalysisReady | AnalysisVerified,
        responses={202: {"model": AnalysisPendingBody}},
    )
    router.add_api_route(
        ANCHOR_PATH,
        routes.post_anchor,
        methods=["POST"],
        name="post_analysis_anchor",
        response_model=AnchorAnswer,
    )
    return DoorContribution(
        router=router,
        registry_endpoints=route_registry_endpoints(router, "datasets.analysis"),
        classify=classify_analysis_exception,
        # A Spec root's, and a dataset root's under `latest`, head is settled as the definition
        # door serves it, so its refusals reach this route too.
        exception_types=(
            *SERVING_EXCEPTION_TYPES,
            AnalysisRefused,
            SeveralMembers,
            RootNotStored,
            RootExpired,
            RootRecipeMissing,
            RootRenderingUnreadable,
            RecipeNotMigrated,
            RecipeFrozen,
            AnalysisTooLarge,
            AnalysisStoreDiverges,
            AnalysisRecipeInvalid,
            RunWarningsRefused,
            AnalysisBackpressure,
            CallerOverShare,
            # A dataset root whose queued rebuild failed (`dfo_apis.datasets.analysis.roots.source`).
            RefreshRebuildFailed,
            # A `verify` request from a caller without the `verify` grant.
            VerifyNotPermitted,
        ),
        endpoint_exemplars={
            "datasets.analysis": (
                *SERVING_EXCEPTION_EXEMPLARS,
                # A run refuses with any engine code.
                *(
                    AnalysisRefused(EngineRefusal(code=code, message="exemplar", fix={}))
                    for code in RefusalCode
                ),
                SeveralMembers(verb="quotient_of", side="data", spec_ids=["spec_a", "spec_b"]),
                RootNotStored(
                    spec_id="spec_exemplar", content_version="cv_exemplar", reason="absent"
                ),
                RootExpired(
                    spec_id="spec_exemplar", content_version="cv_exemplar", reason="expired"
                ),
                RootRecipeMissing(
                    spec_id="ops_exemplar", content_version="ocv_exemplar", reason="none"
                ),
                RootRenderingUnreadable(
                    spec_id="spec_exemplar", content_version="cv_exemplar", reason="a groupby"
                ),
                RecipeNotMigrated(
                    spec_id="ops_exemplar", content_version="ocv_exemplar", schema_version=1
                ),
                RecipeFrozen(
                    spec_id="ops_exemplar",
                    content_version="ocv_exemplar",
                    verdict=Frozen(FrozenReason.ACCEPTED, accepted="unreproducible"),
                ),
                AnalysisTooLarge(ceiling_kind="analysis_nodes", count=65, cap=64),
                AnalysisStoreDiverges(spec_id="ops_exemplar", content_version="ocv_exemplar"),
                AnalysisRecipeInvalid(spec_id="ops_exemplar", content_version="ocv_exemplar"),
                RunWarningsRefused(
                    spec_id="ops_exemplar",
                    content_version="ocv_exemplar",
                    constraint="frame_run_warning_count",
                ),
                AnalysisBackpressure(),
                CallerOverShare(stage="keying", share=10),
                RefreshRebuildFailed(operation_id="op_exemplar", refusal_code="over_ceiling"),
                VerifyNotPermitted(presented=False),
            )
        },
    )
