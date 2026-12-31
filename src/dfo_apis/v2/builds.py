"""Route 8's admission and builds: from a version request to a version or a job.

`request_version` runs, in order:

1. An old id the id map has answers `308` to its identity version 2 dataset
   (`known.registered_dataset`). Otherwise the dataset must be registered (`spec_registry`),
   and an identity version 2 one must have its dataset row (`known.dataset_stands`).
   On a miss, a definition row an answer stored (`stores.database.definition_rows`) is
   promoted (`promote_definition`, `stored_dataset`), the one promotion any route makes. A
   promotion whose derived definition names an input the store does not have answers
   `404 dataset_unknown`, or `404 version_unknown` for the version of a fixed input.
   Without one the request answers
   `404 dataset_unknown` with `next` naming `POST /v2/datasets`. For a body
   `{"rebuild": "cv_..."}` the named version is read first, and a withdrawn or replaced one
   answers its `410` at the pointer `/rebuild`. The
   rebuild runs under the dataset its row records, which the path names or the id map moved
   to the path's dataset, so the `next` of an expired version under a moved dataset rebuilds it
   after the `308`. A named version with no row of either answers `404 version_unknown`.
2. The dataset's `last_used_at` moves to now when it is a day or more old
   (`v2_versions.touch_dataset`, `expiry.LAST_USED_THROTTLE`), whether the request is served or
   builds, in the transaction that judges the latest version. The `410` is raised once that
   transaction has committed, so a request answered with one records its use too and a
   dataset requested daily keeps its definition. Without `rebuild`, the dataset's
   latest version is served at once (`Served`) while no build of it is due
   (`staleness.judge`) and the version has not
   expired. The check writes nothing else. A withdrawn or replaced latest version answers its
   `410` while no build is due, expired or not, unless its dataset is blocked. One is due 15
   minutes after the last build began reading or failed,
   whatever the release and the version's age. Otherwise the dataset builds. A takedown marks stale every dataset whose latest version it withdraws, and
   blocks it. A request that would build a blocked dataset, one derived from it, or a `rebuild`
   of a version of either answers `410 version_withdrawn`, naming the version taken down
   (`admission.build_refusal`), before any estimate, graph read or job. Where the
   takedown set no block, or it is lifted, a build of the same bytes is refused, observes the
   head, clears the mark and answers that `410` (`builds.publication.publish_version`), so a
   stale mark costs one build, and a withdrawn version one build in 15 minutes at most.
   A dataset with no version to serve whose build was refused once it had read its source, for a
   withdrawn version or for a source row that an operator named, answers the same `410` for 15
   minutes with no build, unless the refusal ends or a newer graph release serves before that
   (`refused_reads.standing_refusal`). A latest version that is withdrawn or has a named row itself
   is none to serve once a named row refused its next build. The latest version of a base dataset
   without such a row is given again where only newer data are due, and the next build is due 15
   minutes later (`publication.sound_head`). A calculation refused for a named row answers the `410`,
   and is built again once an input it follows has another version, or is due a build
   that is not refused itself.
   While a source is down, a build that only newer data ask for gives the latest version again, with
   the warning `not_refreshed` (`staleness.not_refreshed`), and the next is due 15 minutes later.

   A calculation whose next version was refused for a certain fault of a step (`builds.refusals`)
   answers with that refusal at once, while the same inputs, release and rules would give it again
   (`staleness.Judgement.refusal`).

   A version whose build could not read the full list of places is served the same way
   15 minutes after that build, and so is a calculation whose amounts are to be checked again for a
   double count (`staleness.Judgement.answers`). The request queues its repair for the worker
   (`_queue_repair`): a build of the latest version, or for such a calculation a rebuild of the
   version served (`staleness.Judgement.due`). It is a background job under no caller, so no
   sign-in, limit or wait of the caller applies to it. Under a block it is served with no repair.
   The next repair is due 15 minutes after one was queued or failed, whatever ended it, and one that
   cannot be queued is logged and left to the next request. A repair that fails leaves the stored
   version (`publication.keep_after_failure`), as does any build that falls short of a version with
   the full list of places. An inline build under the default wait never checks the places a second
   time, since its reads end 27 seconds after the request and that check needs 34 seconds left.
3. The cost of the dataset's whole tree (`v2_jobs.tree_estimate`), read under the request
   scope's release and catalogue as the build reads it (`v2_jobs.resolve_build_requests`): a
   base dataset's `admission.sync_estimate`, a derived dataset's the sum over its followed and
   fixed inputs, or for a rebuild over the input versions the named version recorded, as the
   worker's recheck counts them. A version 2 definition the build core cannot read answers
   `422 requested_option_unavailable` (`engine_query.DefinitionNotBuildable`). The limits of
   the caller's tier (`v2_jobs.limit_problem`) refuse it next: over `CEILING_ROWS` or
   `CEILING_REQUESTS` `422 too_many_rows` for every caller, then an anonymous caller over
   `ANONYMOUS_ROWS` or `ANONYMOUS_REQUESTS` `401 unauthenticated`. An anonymous caller asking
   `"priority": "background"` answers `401 unauthenticated` (`runs_after_request`). Every check
   comes before the request joins a job.
4. Under the synchronous budget (`within_sync_budget`), with every row of the tree counted, in
   the foreground, and for a request that waits for the job (a wait above zero with room in
   `runtime.OpenWaits`), the build runs inline when this instance has a slot for the caller
   (`InlineSlots`, or in class mode a build seat). A base definition that leaves party totals
   out then answers the `422 too_many_rows` its build would fail with when the cut's price
   passes the caller's class cap (`build.build_charge`) in the ledger of the process the build
   runs in: this process's for an inline build, and for any other a one-holder ledger of the
   worker's `single_holder_bytes`, read from the settings. A waiting request that finds no slot
   joins the key's live job, and with none waits for a slot (`_when_seated`), then its build goes
   to the worker. In module mode a signed-in or first-party one goes there without that wait. So
   does a build past the budget, and one whose request does not wait: for want of open-wait room,
   or for a signed-in or first-party caller with `Prefer: wait=0` or `"priority": "background"`.

   An anonymous caller's worker build runs on the background queue and goes on after the
   request's wait ends. It meets the caps any worker insert meets, its caller's limits by the
   address as well as the subject, and only half of the backlog is open to it
   (`jobs.GUEST_HEADROOM_SHARE`). The caller asking again joins it. Such a join leaves a build
   past the budget on that queue, and raises one within the budget to the foreground as any join
   does. Two kinds of anonymous request join the key's live job and insert none (`_joined_only`).
   With none to join, one asked with `Prefer: wait=0` answers the `401 unauthenticated` of a build
   its request does not wait for (`runs_after_request`), and one whose rows are not known answers
   `401 unauthenticated` naming the definition post.

   The wait for a seat or slot (`_when_seated`) lasts at most `SEAT_WAIT_SECONDS` and ends
   with the request's own wait, or when the reader disconnects. It is a sleep on the event
   loop that holds the request's open wait and one of the instance's `runtime.seat_waits`, and
   no thread, database connection, ledger bytes or build seat. Every `SEAT_POLL_SECONDS` it checks
   in memory whether a seat is free. When one is, and every `SEAT_LOOK_SECONDS` in any case, it
   runs steps 1, 2 and 4 again, at the cost step 3 read, so it serves a version or joins a job that
   another request made meanwhile. Its last try, as the wait ends, takes a free seat or else sends
   the build to the worker, and a request that finds the seat waits full makes that try at once. A
   disconnected reader's request makes none, so it leaves no job. Waiting requests are seated in no
   order. A build that starts after a wait keeps the request's wait deadline.
5. The job of the join key (`LiveJobStore.create_or_join`): the dataset, the mode (`latest`, or
   `rebuild:` the named `cv_`) and the build-rule revision. A request that would insert a worker
   job answers `429 rate_limited` once the caller has `CALLER_QUEUED_MAX` queued jobs besides
   those the build waits on (`v2_jobs.input_builds`), or `CALLER_QUEUED_TOTAL_MAX` in all, and
   one that joins a live job is never refused by those limits. The row this step inserts takes one
   of the caller's per-minute `build` tokens and adds one to its daily count of builds, whether it
   runs inline or on the worker. A caller with no token left answers `429 rate_limited` and one at
   the daily limit `429 allowance_exhausted`, with no row written (`Admission.take_build`), and a
   request that inserts none gives both back (`Admission.give_back_build`). A hand-off, a repair
   and the builds of a derived dataset's inputs insert no row here, so they use neither. Callers
   of every tier share a job, and the worker's recheck checks it against the limits of every caller. A job inserted for
   an anonymous caller says so (`jobs.guest_options`), and a derived one whose inputs have since
   grown past that caller's limits fails with a problem that asks each caller to ask again. A new
   inline job starts its build in
   a thread, under a copy of the request's context with the release and catalogue bound, as the
   worker binds them (`doors.worker.v2_jobs.run_build_job`, which writes progress under
   `JobProgress.writing`). The build stops at its next chunk once the request's wait deadline
   passes or the route stops it, and its reads and work end `INLINE_STOP_SECONDS` after that
   deadline, so a stalled read ends and frees the slot. A new worker job is
   dispatched, and so is a queued background build a foreground request raised to the default
   queue. Any other joined job goes through its recovery.

The route then waits on the job (`jobs.wait_for_job`), which the end of an inline build wakes
(`InlineRun.ended_event`), to a deadline taken before step 1, unless
the request has
`"priority": "background"` or no room is left for the wait (`runtime.OpenWaits`). The caller
already has `OPEN_WAITS_PER_CALLER` open waits, or the instance `OPEN_WAITS_PER_INSTANCE`.

An inline build runs only while its request is in flight, since the service has CPU only then.
The build hands its own job to the worker (`v2_jobs.InlineStop`, `_hand_off`) once its
request's wait deadline has passed or the route has stopped it, when it next adds rows or when
it raises, before it can fail the job, and when the ledger refuses it its bytes, for want of room
or for a release swap, after a wait of at most `INLINE_LEDGER_WAIT_SECONDS` that ends with the
request's own. A derived build whose input's job is live elsewhere, or was handed off so, is handed
off too, to run once that job has finished. The job moves to `pending` on a new submission
(`LiveJobStore.hand_off`, which spends none of the job's attempts) and is dispatched to the
worker (`dispatch.dispatch_job_if_due`). It goes to the background queue when the request
that started it was anonymous, and to the queue `dispatch.job_queue` gives otherwise; the row
records no later joiner, so a signed-in caller who joined an anonymous caller's build waits on
the background queue until a foreground request raises it. The hand-off meets the caps a
worker insert meets, the backlog and the caller's two limits, and fails the job with the problem
route 8 answers for that cap when it is over one, so an anonymous caller never queues more
work than those caps allow. A build that ends the race with its own completion keeps it:
the hand-off of a job that left `running` does nothing. An attempt that has already lost the
job finds the hand-off refused and ends. An enqueue that fails leaves the job pending with no
recorded dispatch, which its recovery dispatches (`dispatch.claim_and_dispatch_job`, the
`recover` task). Every exit of the route, at the wait deadline, on an exception or on
cancellation, ends the run (`end_inline`): it stops the build and waits up to
`INLINE_STOP_SECONDS` for it to end, so the slot and the build's memory are free when the
response goes out, and answers the job as it then stands. A build blocked in a read past that
bound ends when the read's deadline does, `INLINE_STOP_SECONDS` after the wait deadline, and
hands its job off then. A request cancelled before its build started never reaches
`end_inline`, and its build still stops at the wait deadline and hands itself off.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import logging
import threading
import time
from collections.abc import Awaitable, Callable, Collection
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Literal

from dfo_spec_kit.identity import IDENTITY_VERSION as SPEC1
from dfo_spec_kit.identity import IdentityError

from dfo_apis.datasets.admission.admission import limiting_materialise_waits, within_sync_budget
from dfo_apis.datasets.admission.class_executor import Seat
from dfo_apis.datasets.admission.classes import WorkClass, current_classes
from dfo_apis.datasets.admission.ledger import ByteLedger
from dfo_apis.datasets.analysis.builds.build import derived_definition
from dfo_apis.datasets.execution.definition import classify_definition_exception
from dfo_apis.datasets.execution.v2_jobs import (
    ANONYMOUS_REQUESTS,
    ANONYMOUS_ROWS,
    CEILING_REQUESTS,
    CEILING_ROWS,
    InlineStop,
    TreeEstimate,
    input_builds,
    job_problem,
    limit_problem,
    not_buildable_problem,
    run_build_job,
    source_down,
    tree_estimate,
    wait_over,
)
from dfo_apis.datasets.serving.builds.admission import build_refusal
from dfo_apis.datasets.serving.builds.build import build_charge
from dfo_apis.datasets.serving.builds.engine_query import (
    DefinitionNotBuildable,
)
from dfo_apis.datasets.serving.builds.expiry import LAST_USED_THROTTLE
from dfo_apis.datasets.serving.builds.refused_reads import standing_refusal
from dfo_apis.datasets.serving.builds.staleness import (
    Judgement,
    ServingRelease,
    judge,
    lacks_only_newer_data,
)
from dfo_apis.datasets.serving.operations.dispatch import (
    claim_and_dispatch_job,
    dispatch_job_if_due,
)
from dfo_apis.datasets.serving.operations.jobs import (
    BACKLOG_FULL,
    CALLER_QUEUE_FULL,
    GUEST_BACKLOG_FULL,
    GUEST_QUEUE_FULL,
    CallerQueueFull,
    Job,
    guest_options,
    rebuild_mode,
)
from dfo_apis.datasets.serving.operations.store import OperationBacklogFull
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.search.models.terms.vocab import SCHEMA_VERSION
from dfo_apis.stores.database import definition_rows, v2_versions
from dfo_apis.stores.database.errors import PoolTimeoutError
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.database.v2_versions import Version
from dfo_apis.stores.specs.errors import (
    IdentityCollision,
    IdentityQuarantined,
    SpecIdMismatch,
    SpecRegistryStoreError,
    SpecRegistryUnavailable,
    registry_is_unavailable,
)
from dfo_apis.stores.specs.identity import read_row
from dfo_apis.stores.specs.registry import (
    InputMissing,
    InputWithdrawn,
    LiveSpecRegistry,
    V2Stored,
    store_v2_definition,
)
from dfo_apis.v2.access import scope_challenge
from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.codes import DEFINITION_POST, stored_problem
from dfo_apis.v2.known import (
    KnownDataset,
    dataset_stands,
    dataset_unknown,
    missing_input_code,
    registered_dataset,
)
from dfo_apis.v2.problems import DEFAULT_RETRY_AFTER_SECONDS, ProblemError
from dfo_apis.v2.runtime import DatasetsRuntime
from dfo_apis.v2.versions import version_unknown, withdrawal_problem
from dfo_apis.v2.work import blocking, class_full
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline
from dfo_data_tools.platform.telemetry.timings import phase
from dfo_data_tools.platform.wire.codes import bound_registry_endpoint

logger = logging.getLogger(__name__)

CAPACITY_RETRY_AFTER_SECONDS = 3
# How long route 8 waits for an inline build it stopped to end before it answers, and how long
# past the request's wait deadline the build's own reads and work may run.
INLINE_STOP_SECONDS = 2.0
# How long an inline build waits for ledger bytes before it goes to the worker. A small build
# often frees room in this time, and past it the worker, which has a ledger of its own, can
# start the build while the request still waits for it.
INLINE_LEDGER_WAIT_SECONDS = 2.0
# The longest a request waits for a build seat, as long as an analysis waits for a thread.
SEAT_WAIT_SECONDS = 5.0
# How often a request waiting for a seat checks in memory whether one is free, and how often it
# reads the dataset's stored state and live job again while none is.
SEAT_POLL_SECONDS = 0.05
SEAT_LOOK_SECONDS = 1.0

type Priority = Literal["foreground", "background"]


@dataclass(frozen=True)
class Served:
    """The stored latest version, served at once."""

    version: Version


@dataclass
class InlineRun:
    """An inline build a request started, until the `time.monotonic` `deadline` of the
    request's wait. Setting `stop` stops the build at its next chunk before then. `priority`
    is the one its job takes at hand-off: `background` for an anonymous request, else `None`,
    which keeps the job's own. `ended` is set once the build has ended, however it did, and
    returned its slot or seat (`finish`). A module-mode build runs on `thread`, which ends just
    after that."""

    job: Job
    deadline: float
    priority: Priority | None = None
    stop: threading.Event = field(default_factory=threading.Event)
    ended: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None
    _wake: Callable[[], None] | None = None

    def finish(self) -> None:
        """Record that the build has ended, and wake the request that waits for it."""
        self.ended.set()
        if (wake := self._wake) is not None:
            wake()

    def ended_event(self) -> asyncio.Event:
        """An event of the running loop that is set once the build has ended, at once when it
        already has."""
        loop, event = asyncio.get_running_loop(), asyncio.Event()

        def wake() -> None:
            # The loop is closed when the process stopped before the build did.
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(event.set)

        # `finish` sets `ended` and then reads `_wake`, so whichever runs first, one of the two
        # sets the event.
        self._wake = wake
        if self.ended.is_set():
            event.set()
        return event

    def stopped(self) -> bool:
        """Whether the build must stop: the route stopped it, or the wait deadline passed."""
        return self.stop.is_set() or time.monotonic() >= self.deadline

    def wait_ended(self, timeout: float) -> bool:
        """Wait up to `timeout` seconds for the build to end, and return whether it has."""
        if self.thread is not None:
            self.thread.join(timeout)
            return not self.thread.is_alive()
        return self.ended.wait(timeout)


class BuildSeatsBusy(ProblemError):
    """A try that found no free seat or slot and no live job to join, which `_when_seated` tries
    again. It answers `503 capacity_exhausted` only a reader who has gone. `cost` is the build's,
    for the request's next try."""

    def __init__(self, cost: TreeEstimate) -> None:
        super().__init__(
            "capacity_exhausted",
            detail="Every build slot is busy.",
            retry_after=CAPACITY_RETRY_AFTER_SECONDS,
        )
        self.cost = cost


@dataclass(frozen=True)
class Building:
    """The job the request created or joined. `requested` is the version a rebuild named, and
    `inline` the build the request started in this process, which the route ends
    (`end_inline`)."""

    job: Job
    requested: Version | None
    inline: InlineRun | None = None


def refusal_problem(exc: BaseException) -> ProblemError:
    """The `/v2` problem for a refusal the build core raised: the body a failed job stores for
    it (`doors.worker.v2_jobs.job_problem`), as `codes.stored_problem` renders it, so a
    synchronous refusal and a failed job answer the same problem. A version 2 definition the
    build core cannot read answers `not_buildable_problem`."""
    if isinstance(exc, DefinitionNotBuildable):
        return stored_problem(not_buildable_problem(exc))
    with bound_registry_endpoint("datasets.mint"):
        spec = classify_definition_exception(exc)
    if spec is None:
        raise exc
    return stored_problem(job_problem(spec))


def _estimate(runtime: DatasetsRuntime, dataset_id: str, recorded: Version | None) -> TreeEstimate:
    """The cost of the dataset's whole tree, read as the build reads it
    (`v2_jobs.tree_estimate`), for a rebuild of `recorded` over the inputs it recorded. Runs
    under the request scope."""
    return tree_estimate(
        dataset_id, deps=runtime.definition_deps(), store=runtime.store, recorded=recorded
    )


def admit(estimate: Estimate, *, caller: V2Caller, priority: Priority) -> None:
    """The limits of the caller's tier (`v2_jobs.limit_problem`), then the anonymous
    background refusal (`runs_after_request`)."""
    tier = _build_tier(caller)
    if (refused := limit_problem(estimate, tier=tier.value)) is not None:
        problem = stored_problem(refused)
        if problem.code == "unauthenticated":
            # Only the anonymous rows and requests caps refuse with 401.
            problem.headers = scope_challenge("builds")
        raise problem
    if tier is Tier.ANONYMOUS and priority == "background":
        raise runs_after_request(background=True)


def runs_after_request(*, background: bool) -> ProblemError:
    """The `401 unauthenticated` of an anonymous build whose request does not wait for it,
    which starts none: one asked at
    `"priority": "background"` (`admit`), and one asked with `Prefer: wait=0` that finds no live job
    to join (`_joined_only`)."""
    if background:
        return ProblemError(
            "unauthenticated",
            detail="A background build needs a signed-in caller.",
            headers=scope_challenge("builds"),
        )
    return ProblemError(
        "unauthenticated",
        detail="A build of a caller who is not signed in starts only for a request that waits. "
        "Send Prefer: wait=N with N above zero, or sign in.",
        headers=scope_challenge("builds"),
    )


def _build_tier(caller: V2Caller) -> Tier:
    return caller.tier if caller.may("builds") else Tier.ANONYMOUS


def _refuse_cut_over_cap(
    runtime: DatasetsRuntime, dataset_id: str, *, rows: int, inline: bool
) -> None:
    """Price a base definition's build as the build reserves it (`build.build_charge`), against
    this process's ledger for an `inline` build and the worker's one-holder ledger otherwise,
    so a cut of party totals past the caller's class cap is refused before any job exists.
    Runs under the request scope.

    Raises:
        ProblemError: the `422 too_many_rows` of a cut past the cap (`refusal_problem`).
    """
    deps = runtime.definition_deps()
    stored = deps.spec_reader.read_definition(dataset_id)
    if stored is None or derived_definition(stored) is not None:
        return
    ledger = (
        deps.materialise_ledger
        if inline
        else ByteLedger.single(runtime.settings.single_holder_bytes)
    )
    try:
        build_charge(stored, rows=rows, deps=deps, ledger=ledger)
    except Exception as exc:
        raise refusal_problem(exc) from exc


def _inline_build(runtime: DatasetsRuntime, run: InlineRun) -> None:
    """Run the reserved inline build until `run.stopped`, when it hands its job off
    (`_hand_off`), its reads and work ending `INLINE_STOP_SECONDS` after the request's wait
    deadline. It waits for ledger bytes at most `INLINE_LEDGER_WAIT_SECONDS`, and never past that
    wait deadline."""
    deadline = run.deadline + INLINE_STOP_SECONDS
    try:
        with limiting_materialise_waits(INLINE_LEDGER_WAIT_SECONDS, until=run.deadline):
            run_build_job(
                inline=True,
                job=run.job,
                job_store=runtime.job_store,
                # The attempt's recheck reads the synchronous budget route 8 admitted it by.
                deps=replace(
                    runtime.definition_deps(),
                    settings=runtime.settings,
                    deadline=deadline,
                    work_deadline=deadline,
                ),
                services=runtime.build_services,
                stop=InlineStop(
                    stopped=run.stopped,
                    hand_off=partial(_hand_off, runtime, priority=run.priority),
                ),
            )
    except Exception:
        logger.exception("v2 inline build of job %r raised", run.job.id)


def _start_inline(runtime: DatasetsRuntime, run: InlineRun) -> None:
    """Start a module-mode inline thread, `run.thread`, which returns its slot when it ends."""

    def build() -> None:
        try:
            _inline_build(runtime, run)
        finally:
            try:
                runtime.slots.release()
            finally:
                run.finish()

    context = contextvars.copy_context()
    run.thread = threading.Thread(
        target=context.run, args=(build,), name=f"build-{run.job.id}", daemon=True
    )
    try:
        run.thread.start()
    except BaseException:
        run.thread = None
        runtime.slots.release()
        run.finish()
        raise


def _job_for(
    runtime: DatasetsRuntime,
    *,
    dataset_id: str,
    mode: str,
    cost: TreeEstimate,
    caller: V2Caller,
    priority: Priority,
    wait_deadline: float | None,
    wait_declined: bool,
    queue: bool,
) -> tuple[Job, InlineRun | None]:
    """Create or join the job of the key, start or dispatch a new one, and recover a joined
    one. A build runs inline only for a request that waits until the `time.monotonic`
    `wait_deadline`. `wait_declined` says the request asked for no wait (`Prefer: wait=0`).
    `queue` sends a build that finds no slot to the worker. Runs under the request scope, in a
    worker thread.

    Raises:
        BuildSeatsBusy: a build that may run inline found no slot and no live job, and `queue`
            is false.
    """
    budget = not cost.uncounted and within_sync_budget(
        cost.estimate,
        sync_budget_rows=runtime.settings.sync_budget_rows,
        sync_budget_requests=runtime.settings.sync_budget_requests,
    )
    tier = _build_tier(caller)
    classes = current_classes()
    guest = tier is Tier.ANONYMOUS
    slot: Seat | Callable[[], None] | None = None
    waits = wait_deadline is not None and time.monotonic() < wait_deadline
    if budget and priority == "foreground" and waits:
        if classes is not None:
            slot = classes.take(WorkClass.build, tier)
        elif runtime.slots.try_acquire(tier):
            slot = runtime.slots.release
        if slot is None and not queue and (classes is not None or guest):
            joined = runtime.job_store.join_live(
                kind="build", dataset=dataset_id, mode=mode, build_rule=runtime.build_rule
            )
            if joined is None:
                raise BuildSeatsBusy(cost)
            job, raised = joined
            return _dispatched(runtime, job, written=raised), None
    inline = slot is not None
    try:
        _refuse_cut_over_cap(runtime, dataset_id, rows=cost.estimate.rows, inline=inline)
        if guest and not inline and (cost.uncounted or wait_declined):
            joined_job = _joined_only(
                runtime,
                dataset_id=dataset_id,
                mode=mode,
                budget=budget,
                declined=wait_declined,
            )
            return joined_job, None
        # Only a request that starts a build meets the caller's limits, so one that joins a live
        # job is not counted and does not read the inputs they leave out.
        live = runtime.job_store.join_live(
            kind="build",
            dataset=dataset_id,
            mode=mode,
            build_rule=runtime.build_rule,
            priority="background" if guest and not budget else priority,
        )
        if live is not None:
            job, raised = live
            return _dispatched(runtime, job, written=raised), None
        needs: Collection[tuple[str, str]] = ()
        if not inline:
            try:
                needs = _input_needs(runtime, dataset_id, mode)
            except Exception as exc:
                raise refusal_problem(exc) from exc
        admission = runtime.admission
        counted_on = admission.take_build(caller)
        inserted = False
        try:
            job, inserted = runtime.job_store.create_or_join(
                kind="build",
                dataset=dataset_id,
                mode=mode,
                build_rule=runtime.build_rule,
                estimate=cost.estimate,
                inline=inline,
                # The worker runs a guest's build on the background queue.
                priority="background" if guest and not inline else priority,
                caller=caller.key,
                options=guest_options(caller.address_key) if guest else None,
                needs=needs,
            )
        except OperationBacklogFull:
            raise stored_problem(GUEST_BACKLOG_FULL if guest else BACKLOG_FULL) from None
        except CallerQueueFull:
            full = GUEST_QUEUE_FULL if guest else CALLER_QUEUE_FULL
            raise ProblemError("rate_limited", detail=str(full["detail"]), retry_after=60) from None
        finally:
            if not inserted:
                admission.give_back_build(caller, counted_on)
        # A build this call raised from `background` (`create_or_join`) is still queued, and
        # goes to the worker on the default queue.
        if inserted and slot is not None and job.state == "running":
            assert wait_deadline is not None
            run = InlineRun(
                job=job,
                deadline=wait_deadline,
                priority="background" if guest else None,
            )
            transferred, slot = slot, None
            try:
                if isinstance(transferred, Seat):
                    transferred.executor.submit_seated(
                        transferred,
                        lambda: _inline_build(runtime, run),
                        refuse=lambda: class_full(WorkClass.build),
                        on_done=run.finish,
                    )
                else:
                    _start_inline(runtime, run)
            except Exception:
                # The row says `running`, and no thread here runs it.
                _hand_off(runtime, job, priority=run.priority)
                raise
            return job, run
        return _dispatched(runtime, job, written=inserted), None
    finally:
        if isinstance(slot, Seat):
            slot.release()
        elif slot is not None:
            slot()


def _input_needs(runtime: DatasetsRuntime, dataset_id: str, mode: str) -> set[tuple[str, str]]:
    return input_builds(dataset_id, mode=mode, deps=runtime.definition_deps(), store=runtime.store)


def _joined_only(
    runtime: DatasetsRuntime,
    *,
    dataset_id: str,
    mode: str,
    budget: bool,
    declined: bool,
) -> Job:
    """The anonymous caller's join of the key's live job, for a request that may insert none:
    one that `declined` a wait, and one for a build whose rows are not known.
    A build within the synchronous budget is raised to the foreground as any foreground join
    raises it (`LiveJobStore.join_live`), and one past it stays on the queue it is on. With no
    live job the request is refused: `runs_after_request` for one that `declined` a wait, and
    `401 unauthenticated` naming the definition post for a build whose rows are not known, which
    no limit can admit."""
    joined = runtime.job_store.join_live(
        kind="build",
        dataset=dataset_id,
        mode=mode,
        build_rule=runtime.build_rule,
        priority="foreground" if budget else "background",
    )
    if joined is not None:
        job, raised = joined
        return _dispatched(runtime, job, written=raised)
    if declined:
        raise runs_after_request(background=False)
    raise ProblemError(
        "unauthenticated",
        detail="The size of this build is not known before it runs, so it needs a signed-in "
        "caller. Sign in, or post a narrower definition.",
        next_requests=[DEFINITION_POST],
        headers=scope_challenge("builds"),
    )


def _hand_off(
    runtime: DatasetsRuntime,
    job: Job,
    *,
    priority: Priority | None,
    waiting_on: str | None = None,
) -> None:
    """Hand `job`, the inline run's job or an input job its derived build runs, to the worker
    (`LiveJobStore.hand_off`, at the run's `priority`), and dispatch it when the hand-off left
    it queued (`dispatch_job_if_due`). The build's own thread hands it off, or the request's
    when the build's could not start. A job `waiting_on` another is left for that job's finish
    to dispatch, unless it has finished already. A refused hand-off means another writer
    settled the job, and a job the hand-off failed at a cap is not dispatched. When the job's
    input builds cannot be read, the caller's count leaves out only the job `waiting_on` and
    those it waits on. A store that does not answer is logged, and the job's lease lapses into
    its recovery."""
    needs: Collection[tuple[str, str]] = ()
    try:
        needs = _input_needs(runtime, job.dataset, job.mode)
    except Exception:
        logger.warning(
            "v2 inline build of job %r: reading its input builds failed; its hand-off counts "
            "their queued jobs",
            job.id,
            exc_info=True,
        )
    try:
        handed = runtime.job_store.hand_off(
            job.id,
            attempt=job.attempt_count,
            priority=priority,
            waiting_on=waiting_on,
            needs=needs,
        )
        due = waiting_on is None or wait_over(waiting_on, job_store=runtime.job_store)
    except DatasetsStoreUnavailable:
        logger.warning(
            "v2 inline build of job %r: its hand-off to the worker failed; its lease lapses "
            "and its recovery dispatches it",
            job.id,
            exc_info=True,
        )
        return
    if due and handed is not None and handed.state == "pending":
        dispatch_job_if_due(handed, job_store=runtime.job_store, task_client=runtime.task_client)


def end_inline(runtime: DatasetsRuntime, run: InlineRun, job: Job) -> Job:
    """End the inline run `run` of the request that started it, whose wait last read `job`:
    stop the build, which hands its own job off (`_hand_off`), wait up to
    `INLINE_STOP_SECONDS` for it to end, and return the job as it then stands. A build that
    would have finished inside that bound is stopped all the same, so the worker builds it
    again. A job last read as succeeded or failed is final and is not read again. A store that
    does not answer leaves `job`."""
    run.stop.set()
    if not run.wait_ended(INLINE_STOP_SECONDS):
        logger.warning(
            "v2 inline build of job %r still running %s s after it was stopped; it hands its "
            "job off once its read ends",
            job.id,
            INLINE_STOP_SECONDS,
        )
    if job.status in ("succeeded", "failed"):
        return job
    try:
        current = runtime.job_store.get(job.id)
    except DatasetsStoreUnavailable:
        logger.warning("v2 inline build of job %r: reading it failed", job.id, exc_info=True)
        return job
    return job if current is None else current


def _dispatched(runtime: DatasetsRuntime, job: Job, *, written: bool) -> Job:
    """Dispatch the worker job this call inserted or raised, and recover one it joined."""
    if written:
        return dispatch_job_if_due(
            job, job_store=runtime.job_store, task_client=runtime.task_client
        )
    return claim_and_dispatch_job(job, job_store=runtime.job_store, task_client=runtime.task_client)


def _kept_through_outage(runtime: DatasetsRuntime, dataset_id: str) -> Version | None:
    """The latest version of `dataset_id`, its head recorded as kept, where only newer data are due
    (`staleness.lacks_only_newer_data`) and the version can be read. Runs under the request scope."""
    serving = ServingRelease.of(current_release())
    with phase("pg_version"), runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
        v2_versions.lock_dataset(tx, dataset_id)
        head = v2_versions.get_head(tx, dataset_id)
        if head is None or head.dataset.latest_version is None:
            return None
        version = v2_versions.get_version(tx, head.dataset.latest_version)
        now = v2_versions.database_now(tx)
        if (
            version is None
            or (version.expires_at is not None and version.expires_at <= now)
            or v2_versions.get_withdrawal(tx, version.version_id) is not None
            or not lacks_only_newer_data(tx, head, serving=serving, now=now)
        ):
            return None
        v2_versions.keep_head(tx, dataset_id=dataset_id)
        return version


def _admitted_job(
    runtime: DatasetsRuntime,
    *,
    dataset_id: str,
    mode: str,
    recorded: Version | None,
    caller: V2Caller,
    priority: Priority,
    wait_deadline: float | None,
    wait_declined: bool,
    cost: TreeEstimate | None,
    queue: bool,
) -> Served | tuple[Job, InlineRun | None]:
    """Admit the build and create or join its job (`_job_for`), or serve the stored version while a
    source that the estimate reads is down (`_kept_through_outage`). A blocked dataset, and one whose
    last build was refused for what it read while that refusal stands (`standing_refusal`), answer
    first, from the store alone, so their requests read no graph and leave no job. `cost` is the one an
    earlier try of the request was admitted at, `None` on its first, and `queue` is as `_job_for`
    takes it."""
    with runtime.request_scope():
        with phase("pg_version"), runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
            refusal = build_refusal(tx, dataset_id)
            problem = (
                standing_refusal(
                    tx,
                    dataset_id,
                    mode=mode,
                    build_rule=runtime.build_rule,
                    serving=ServingRelease.of(current_release()),
                )
                if refusal is None
                else refusal.problem
            )
        if problem is not None:
            raise stored_problem(problem)
        if cost is None:
            try:
                cost = _estimate(runtime, dataset_id, recorded)
                admit(cost.estimate, caller=caller, priority=priority)
            except ProblemError:
                raise
            except Exception as exc:
                if recorded is None and source_down(exc):
                    kept = _kept_through_outage(runtime, dataset_id)
                    if kept is not None:
                        logger.warning(
                            "v2 dataset %r: a source is down; %s stays", dataset_id, kept.version_id
                        )
                        return Served(kept)
                raise refusal_problem(exc) from exc
        return _job_for(
            runtime,
            dataset_id=dataset_id,
            mode=mode,
            cost=cost,
            caller=caller,
            priority=priority,
            wait_deadline=wait_deadline,
            wait_declined=wait_declined,
            queue=queue,
        )


def promote_definition(store: DatasetStore, dataset_id: str) -> str | None:
    """Register the definition row of `dataset_id`, and return the identity version the
    registry then records for it, or `None` when nothing is promoted.

    A `spec1` row registers as the v1 mint door registers a definition
    (`LiveSpecRegistry.register_definition`). Its dataset row is written when a version of it
    is published (`builds.publication`). A version 2 row registers and writes its dataset row
    (`store_definition`). A version 2 row is read by
    its bytes (`identity.row_identity`), as route 6 reads it (`known._row_definition`), so an
    alias row added since it was written leaves it promotable. A row of another identity
    version and a version 2 row the grammar
    does not read promote nothing, and so does a version 2 row whose bytes do not hash to
    `dataset_id`, logged at error with the id, since the next answer naming the dataset writes
    its row again. Every registry write and the dataset row insert when absent,
    so two concurrent promotions both succeed and write one row apiece.

    Raises:
        ProblemError: `409 identity_quarantined` for a quarantined id or one the registry has
            other bytes at, a retryable `503 service_unavailable` when the registry or the
            store does not answer, the `410` of a withdrawn fixed input
            (`versions.withdrawal_problem`), and a `404` naming the input
            (`known.missing_input_code`) when a version 2 definition is derived and an input is
            not stored.
    """
    try:
        with phase("pg_version"), store.transaction(deadline=bounded_deadline(None)) as tx:
            row = definition_rows.read_definition_row(tx, dataset_id)
        if row is None:
            return None
        if row.identity_version == SPEC1:
            return _promote_spec1(store, dataset_id, row.definition)
    except (IdentityQuarantined, IdentityCollision):
        raise quarantined(dataset_id) from None
    except (SpecRegistryUnavailable, SpecRegistryStoreError, PoolTimeoutError) as failed:
        if not (isinstance(failed, PoolTimeoutError) or registry_is_unavailable(failed)):
            raise
        raise _registry_unavailable() from None
    if row.identity_version != 2:
        return None
    read = read_row(dataset_id, row.definition)
    if read is None:
        return None
    canonical = read.identity_bytes
    try:
        store_definition(store, dataset_id=dataset_id, canonical=canonical)
    except InputWithdrawn as withdrawn:
        with phase("pg_version"), store.transaction(deadline=bounded_deadline(None)) as tx:
            raise withdrawal_problem(tx, withdrawn.withdrawal) from None
    except InputMissing as missing:
        raise ProblemError(
            missing_input_code(missing),
            detail=f"Input {missing.name} of {dataset_id} names {missing.input_id}, which is not "
            "stored.",
            next_requests=[DEFINITION_POST],
        ) from None
    return "2"


def _promote_spec1(store: DatasetStore, dataset_id: str, definition: object) -> str | None:
    try:
        LiveSpecRegistry(store=store).register_definition(
            identity_definition=definition,
            schema_version=SCHEMA_VERSION,
            supplied_spec_id=dataset_id,
        )
    except (SpecIdMismatch, IdentityError) as exc:
        logger.error("definition row of %s does not promote: %s", dataset_id, exc)
        return None
    return SPEC1


def store_definition(store: DatasetStore, *, dataset_id: str, canonical: bytes) -> V2Stored:
    """Register the canonical identity version 2 definition `canonical` under `dataset_id` and
    write its dataset row, in one transaction (`registry.store_v2_definition`), the store that
    route 8's promotion and route 5 share. A collision is quarantined
    (`LiveSpecRegistry.register_canonical`) and answered.

    Raises:
        ProblemError: `409 identity_quarantined` for a quarantined id or one the registry stores
            other bytes at, a retryable `503 service_unavailable` with the wait a pool timeout
            answers (`problems.DEFAULT_RETRY_AFTER_SECONDS`) when the registry or the store
            does not answer, and `500 internal_error` when `canonical` does not hash to
            `dataset_id` or is not the RFC 8785 encoding of an identity version 2 definition.
        InputMissing: the definition is derived and an input is not stored, which route 5
            answers at the input's pointer.
    """
    try:
        with phase("pg_version"), store.transaction(deadline=bounded_deadline(None)) as tx:
            stored = store_v2_definition(
                tx, dataset_id=dataset_id, canonical=canonical, schema_version=SCHEMA_VERSION
            )
        if stored is V2Stored.COLLIDED:
            # Quarantines the collision and raises it.
            LiveSpecRegistry(store=store).register_canonical(
                canonical=canonical, schema_version=SCHEMA_VERSION, supplied_spec_id=dataset_id
            )
    except (IdentityQuarantined, IdentityCollision):
        raise quarantined(dataset_id) from None
    except (SpecRegistryUnavailable, SpecRegistryStoreError, PoolTimeoutError) as failed:
        if not (isinstance(failed, PoolTimeoutError) or registry_is_unavailable(failed)):
            raise
        raise _registry_unavailable() from None
    except SpecIdMismatch:
        raise ProblemError(
            "internal_error", detail=f"The stored bytes of {dataset_id} do not hash to it."
        ) from None
    except IdentityError:
        logger.error("canonical bytes of %s are not a stored definition", dataset_id)
        raise ProblemError(
            "internal_error", detail=f"The bytes of {dataset_id} are not a stored definition."
        ) from None
    return stored


def _registry_unavailable() -> ProblemError:
    return ProblemError(
        "service_unavailable",
        detail="The dataset registry did not answer.",
        retry_after=DEFAULT_RETRY_AFTER_SECONDS,
    )


def quarantined(dataset_id: str) -> ProblemError:
    """The `409 identity_quarantined` problem for `dataset_id`."""
    return ProblemError(
        "identity_quarantined",
        detail=f"Dataset {dataset_id} is quarantined after an identity collision.",
    )


def _standing(tx: Transaction, dataset_id: str) -> KnownDataset | None:
    """The registered dataset `dataset_id`, or `None` when the registry does not record it or its
    dataset row was removed (`known.dataset_stands`).

    Raises:
        DatasetMoved: the id map has `dataset_id`.
    """
    found = registered_dataset(tx, dataset_id)
    return found if found is not None and dataset_stands(tx, found) else None


def _promoted(store: DatasetStore, dataset_id: str) -> KnownDataset:
    """The dataset `dataset_id`, registered from its definition row (`promote_definition`).

    Raises:
        ProblemError: `dataset_unknown` when no row promotes, and as `promote_definition`.
    """
    identity_version = promote_definition(store, dataset_id)
    if identity_version is None:
        raise dataset_unknown(dataset_id)
    return KnownDataset(id=dataset_id, identity_version=identity_version)


def stored_dataset(store: DatasetStore, dataset_id: str) -> KnownDataset:
    """The registered dataset `dataset_id`, promoting its definition row
    (`promote_definition`) when the registry does not record it or records an identity version
    2 dataset whose dataset row the daily delete removed (`known.dataset_stands`). Its
    transactions end their connection borrows by the bound request deadline, as route 4's base
    answer binds it.

    Raises:
        ProblemError: `dataset_unknown` when neither the registry nor a promotable definition
            row has the dataset, and a retryable `503 service_unavailable` when the store does
            not answer.
        DatasetMoved: the id map has `dataset_id`.
    """
    try:
        with phase("pg_version"), store.transaction(deadline=bounded_deadline(None)) as tx:
            found = _standing(tx, dataset_id)
    except PoolTimeoutError:
        raise _registry_unavailable() from None
    return _promoted(store, dataset_id) if found is None else found


def _judged_use(tx: Transaction, dataset_id: str, *, serving: ServingRelease) -> Judgement | None:
    """The judgement of the dataset's latest version (`staleness.judge`), `None` where it has
    none, with the dataset's use recorded in `tx`. The use is written last, so the row's lock is
    not held through the reads."""
    head = v2_versions.get_head(tx, dataset_id)
    judged = (
        None
        if head is None or head.dataset.latest_version is None
        else judge(tx, head, serving=serving, now=v2_versions.database_now(tx))
    )
    v2_versions.touch_dataset(tx, dataset_id, throttle=LAST_USED_THROTTLE)
    return judged


def _stored_state(
    runtime: DatasetsRuntime, *, dataset_id: str, rebuild: str | None
) -> Served | Version | None:
    """Step 1 and 2: the served latest version, its repair queued when one is due, the version a
    rebuild names, or `None` when the request builds the latest version. One transaction reads
    whether the dataset is stored, judges its latest version and records its use
    (`_judged_use`), and a refusal is raised after it commits, so the use is recorded even for a
    request answered with a `410`. A dataset whose definition row this request promotes
    (`_promoted`) is judged in a second one. A pool with no free connection for either is a
    retryable `503`. The serving release is read before the store
    transaction opens, so no release binding runs while the transaction has a connection checked
    out."""
    if rebuild is not None:
        return _named_version(runtime, dataset_id=dataset_id, version_id=rebuild)
    serving = serving_release(runtime)
    with runtime.request_scope():
        try:
            with (
                phase("pg_version"),
                runtime.store.transaction(deadline=bounded_deadline(None)) as tx,
            ):
                standing = _standing(tx, dataset_id)
                judged = None if standing is None else _judged_use(tx, dataset_id, serving=serving)
            if standing is None:
                _promoted(runtime.store, dataset_id)
                with (
                    phase("pg_version"),
                    runtime.store.transaction(deadline=bounded_deadline(None)) as tx,
                ):
                    judged = _judged_use(tx, dataset_id, serving=serving)
        except PoolTimeoutError:
            raise _registry_unavailable() from None
    if judged is None:
        return None
    if judged.due is not None and (judged.answers or judged.problem is not None):
        _queue_repair(runtime, dataset_id, mode=judged.due, keeps_head=judged.answers)
    if judged.problem is not None:
        raise stored_problem(judged.problem)
    return None if judged.version is None or not judged.answers else Served(judged.version)


def _queue_repair(
    runtime: DatasetsRuntime, dataset_id: str, *, mode: str, keeps_head: bool = True
) -> None:
    """Join or queue the background build in `mode` that repairs the place scope of the served latest
    version or checks its amounts again, and dispatch it to the worker. The job names no caller and no estimate, which the
    worker reads itself, so nothing of the request is checked or charged for it. Queueing one
    records the head as kept (`v2_versions.keep_head`), so none is due again for
    `staleness.SCOPE_RETRY` however this one ends, a refusal no retry clears and a worker that
    ran out of memory included. One that queues the check of a version whose next one was refused
    leaves that record out (`keeps_head`), since a head recorded as kept is served for that time in
    place of the refusal, and the check records its own end. Any refusal or failure is logged, since
    the request already has its answer."""
    try:
        job, inserted = runtime.job_store.create_or_join(
            kind="build",
            dataset=dataset_id,
            mode=mode,
            build_rule=runtime.build_rule,
            estimate=Estimate(rows=0, requests=0),
            inline=False,
            priority="background",
        )
        if inserted and keeps_head:
            # Before the dispatch, since a build that moves the head ends this wait.
            with runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
                v2_versions.keep_head(tx, dataset_id=dataset_id)
        _dispatched(runtime, job, written=inserted)
    except Exception:
        logger.warning("v2 dataset %r: queueing its repair failed", dataset_id, exc_info=True)


def _named_version(runtime: DatasetsRuntime, *, dataset_id: str, version_id: str) -> Version:
    """The version a rebuild of `version_id` requested under `dataset_id` builds, read before
    the dataset resolves, so a dataset the id map moved does not hide the version: its row
    when its dataset is `dataset_id` or the map moved its dataset to `dataset_id`. The row's
    dataset's use is recorded.

    Raises:
        ProblemError: the `410` of a withdrawn or replaced version, and `404 version_unknown`
            when the version has no row under either dataset.
        DatasetMoved: as `stored_dataset`, for a version with no such row under a moved id.
    """
    with phase("pg_version"), runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
        withdrawal = v2_versions.get_withdrawal(tx, version_id)
        if withdrawal is not None:
            raise withdrawal_problem(tx, withdrawal, pointer="/rebuild")
        named = v2_versions.get_version(tx, version_id)
        moved = (
            None
            if named is None or named.dataset_id == dataset_id
            else v2_versions.get_id_mapping(tx, named.dataset_id)
        )
    if named is not None and (
        named.dataset_id == dataset_id or (moved is not None and moved.new_id == dataset_id)
    ):
        with phase("pg_version"), runtime.store.transaction(deadline=bounded_deadline(None)) as tx:
            v2_versions.touch_dataset(tx, named.dataset_id, throttle=LAST_USED_THROTTLE)
        return named
    stored_dataset(runtime.store, dataset_id)
    raise version_unknown(version_id, dataset_id, pointer="/rebuild")


def serving_release(runtime: DatasetsRuntime) -> ServingRelease:
    """The request scope's bound release, the one an inline build of this request reads under,
    as the time it read the graph and the revision it gives a source (`Release.source_revision`).
    Routes take it before their store transaction opens, so no release binding runs while the
    transaction has a connection checked out. The revision reads the release object alone."""
    with runtime.request_scope():
        release = current_release()
        return ServingRelease.of(release)


async def _never() -> bool:
    return False


async def request_version(
    runtime: DatasetsRuntime,
    *,
    dataset_id: str,
    caller: V2Caller,
    priority: Priority,
    rebuild: str | None,
    hold_wait: Callable[[], float | None] = lambda: None,
    wait_declined: bool = False,
    disconnected: Callable[[], Awaitable[bool]] = _never,
) -> Served | Building:
    """Serve the stored latest version, or the job that builds the requested one. Before a
    build, `hold_wait` opens the request's wait for the job and returns its `time.monotonic`
    deadline, or `None` when the request will not wait, so starts no inline build.
    `wait_declined` says the request asked for no wait (`Prefer: wait=0`). A request that holds
    a wait and finds no build seat waits for one, then queues its build (`_when_seated`), unless
    `disconnected` says its reader has gone."""
    mode = "latest" if rebuild is None else rebuild_mode(rebuild)
    wait_deadline: float | None = None

    async def attempt(cost: TreeEstimate | None, *, queue: bool = False) -> Served | Building:
        nonlocal wait_deadline
        state = await blocking(
            _stored_state, runtime, dataset_id=dataset_id, rebuild=rebuild, tier=caller.tier
        )
        if isinstance(state, Served):
            return state
        if cost is None:
            wait_deadline = hold_wait()
        admitted = await blocking(
            _admitted_job,
            runtime,
            # A rebuild builds under the dataset the named version's row records.
            dataset_id=dataset_id if state is None else state.dataset_id,
            mode=mode,
            recorded=state,
            caller=caller,
            priority=priority,
            wait_deadline=wait_deadline,
            wait_declined=wait_declined,
            cost=cost,
            queue=queue,
            tier=_build_tier(caller),
            work=WorkClass.background if priority == "background" else WorkClass.page,
        )
        if isinstance(admitted, Served):
            return admitted
        job, run = admitted
        return Building(job=job, requested=state, inline=run)

    try:
        return await attempt(None)
    except BuildSeatsBusy as busy:
        # Only a request that waits is refused for want of a seat.
        assert wait_deadline is not None
        return await _when_seated(
            runtime,
            attempt,
            busy,
            caller=caller,
            wait_deadline=wait_deadline,
            disconnected=disconnected,
        )


async def _when_seated(
    runtime: DatasetsRuntime,
    attempt: Callable[..., Awaitable[Served | Building]],
    refused: BuildSeatsBusy,
    *,
    caller: V2Caller,
    wait_deadline: float,
    disconnected: Callable[[], Awaitable[bool]],
) -> Served | Building:
    """What `attempt` answers once a build seat is free to `caller`, tried again whenever one
    is and every `SEAT_LOOK_SECONDS`, for at most `SEAT_WAIT_SECONDS` and to `wait_deadline`. The
    last try, at once when `runtime.seat_waits` has no room, queues the build when it finds no
    seat, so it always answers.

    Raises:
        BuildSeatsBusy: the last refusal, when the reader has gone.
        ProblemError: any other refusal of a try, which ends the wait.
    """
    tier = _build_tier(caller)
    classes = current_classes()
    until = min(time.monotonic() + SEAT_WAIT_SECONDS, wait_deadline)
    look_at = time.monotonic() + SEAT_LOOK_SECONDS
    with runtime.seat_waits.holding(caller.key) as waiting:
        while not await disconnected():
            now = time.monotonic()
            last = not waiting or now >= until
            free = (
                runtime.slots.has_slot(tier)
                if classes is None
                else classes.has_seat(WorkClass.build, tier)
            )
            if free or last or now >= look_at:
                try:
                    return await attempt(refused.cost, queue=last)
                except BuildSeatsBusy as busy:
                    refused = busy
                look_at = time.monotonic() + SEAT_LOOK_SECONDS
            await asyncio.sleep(max(0.0, min(SEAT_POLL_SECONDS, until - time.monotonic())))
    raise refused


__all__ = [
    "ANONYMOUS_REQUESTS",
    "ANONYMOUS_ROWS",
    "CEILING_REQUESTS",
    "CEILING_ROWS",
    "INLINE_STOP_SECONDS",
    "Building",
    "InlineRun",
    "Served",
    "admit",
    "end_inline",
    "promote_definition",
    "quarantined",
    "refusal_problem",
    "request_version",
    "runs_after_request",
    "serving_release",
    "store_definition",
    "stored_dataset",
]
