"""Route 8's admission and builds: from a version request to a version or a job.

`request_version` runs, in order:

1. The dataset id resolves (`known.resolve_dataset`): an old id the id map has answers `308`
   to its identity version 2 dataset, a registered dataset is built, and a dataset known by
   the version 2 definition row an answer stored is promoted first (`promote_definition`,
   `stored_dataset`), the one promotion any route makes. A promotion whose derived definition
   names an input the store does not have answers `404 dataset_unknown`. Any other id answers
   `404 dataset_unknown` with `next` naming `POST /v2/datasets`. For `rebuild=cv_...` the
   named version is read first, and a withdrawn or replaced one answers its `410`. The
   rebuild runs under the dataset its row records, which the path names or the id map moved
   to the path's dataset, so the `next` of an expired version under a moved dataset rebuilds it
   after the `308`. A named version with no row of either answers `404 dataset_unknown`.
2. The dataset's `last_used_at` moves to now when it is a day or more old
   (`v2_versions.touch_dataset`, `expiry.LAST_USED_THROTTLE`), whether the request is served or
   builds, in a separate transaction, so a request answered with a `410` records it too and a
   dataset requested daily keeps its definition. Without `rebuild`, the dataset's
   latest version is served at once (`Served`) while its head is fresh
   (`staleness.dataset_stale_reason`, the rule route 6's `stale` reads) and the version has not
   expired. The check writes nothing else. A withdrawn or replaced latest version answers its
   `410` while the head is fresh, expired or not. Otherwise the
   dataset builds: a takedown marks stale every dataset whose latest version it withdraws, and
   a build of the same bytes is refused, observes the head, clears the mark and answers that
   `410` (`builds.publication.publish_version`), so each stale mark costs one build.
3. The cost of the dataset's whole tree (`v2_jobs.tree_estimate`), read under the request
   scope's release and catalogue as the build reads it (`v2_jobs.resolve_build_requests`): a
   base dataset's `admission.sync_estimate`, a derived dataset's the sum over its followed and
   fixed inputs, or for a rebuild over the input versions the named version recorded, as the
   worker's recheck counts them. A version 2 definition the build core cannot read answers
   `422 requested_option_unavailable` (`engine_query.DefinitionNotBuildable`). The limits of
   the caller's tier (`v2_jobs.limit_problem`) refuse it next: over `CEILING_ROWS` or
   `CEILING_REQUESTS` `422 too_many_rows` for every caller, then an anonymous caller over
   `ANONYMOUS_ROWS` or `ANONYMOUS_REQUESTS` `401 unauthenticated`. An anonymous caller asking
   `priority=background` answers `401 unauthenticated`. Every check comes before the request
   joins a job.
4. Under the synchronous budget (`within_sync_budget`), with every row of the tree counted, and
   in the foreground, the build runs inline when this instance has a slot for the caller
   (`InlineSlots`). A base definition that leaves party totals out then answers the
   `422 too_many_rows` its build would fail with when the cut's price passes the caller's class
   cap (`build.build_charge`) in the ledger of the process the build runs in: this process's
   for an inline build, and for any other a one-holder ledger of the worker's
   `single_holder_bytes`, read from the settings. Any other signed-in or first-party caller's build goes to the worker. An
   anonymous caller never inserts a worker job: with no slot, or past the budget, it joins the
   key's live job (`LiveJobStore.join_live`), raising a queued background build to the
   foreground as any join does, and with none answers `503 capacity_exhausted` when the build
   fits the budget and `401 unauthenticated` when it does not.
5. The job of the join key (`LiveJobStore.create_or_join`): the dataset, the mode (`latest`, or
   `rebuild:` the named `cv_`) and the build-rule revision. A request that would insert a worker
   job answers `429 rate_limited` once the caller has `CALLER_QUEUED_MAX` queued jobs, and one
   that joins a live job is never refused by that cap. A job stores no tier: callers of every
   tier share it, and the worker's recheck checks it against the limits of every caller alone. A new
   inline job starts its build in
   a thread, under a copy of the request's context with the release and catalogue bound, as the
   worker binds them (`doors.worker.v2_jobs.run_build_job`, which writes progress under
   `JobProgress.writing`). The thread's reads and work stop at a deadline
   `RUN_DEADLINE_SECONDS` after it starts, the bound a worker run has, so a stalled read
   ends and frees the slot. A new worker job is dispatched, and so is a queued background build
   a foreground request raised to the default queue. Any other joined job goes through its
   recovery.

The dispatch of a new worker job and the recovery of a joined one run after step 5, to the
route's deadline taken before step 1, and a dispatch still running at it runs on in its thread
while the route answers the job as created or joined (`Building.settled`). The route then waits
on the job (`jobs.wait_for_job`), to the same deadline, unless the dispatch ran past it, the
request has `priority=background`, or no room is left for the wait (`runtime.OpenWaits`): the
caller already has `OPEN_WAITS_PER_CALLER` open waits, or the instance
`OPEN_WAITS_PER_INSTANCE`.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from typing import Literal

from dfo_apis.datasets.admission.admission import within_sync_budget
from dfo_apis.datasets.admission.ledger import ByteLedger
from dfo_apis.datasets.analysis.builds.build import derived_definition
from dfo_apis.datasets.doors.minting.definition import classify_definition_exception
from dfo_apis.datasets.doors.worker.v2_jobs import (
    ANONYMOUS_REQUESTS,
    ANONYMOUS_ROWS,
    CEILING_REQUESTS,
    CEILING_ROWS,
    TreeEstimate,
    job_problem,
    limit_problem,
    not_buildable_problem,
    run_build_job,
    tree_estimate,
)
from dfo_apis.datasets.serving.builds.build import build_charge
from dfo_apis.datasets.serving.builds.engine_query import (
    DefinitionNotBuildable,
)
from dfo_apis.datasets.serving.builds.expiry import LAST_USED_THROTTLE
from dfo_apis.datasets.serving.builds.staleness import ServingRelease, dataset_stale_reason
from dfo_apis.datasets.serving.operations.dispatch import (
    claim_and_dispatch_job,
    dispatch_job_if_due,
)
from dfo_apis.datasets.serving.operations.jobs import CallerQueueFull, Job, rebuild_mode
from dfo_apis.datasets.serving.operations.lease import RUN_DEADLINE_SECONDS
from dfo_apis.datasets.serving.operations.store import OperationBacklogFull
from dfo_apis.search.models.terms.vocab import SCHEMA_VERSION
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.errors import PoolTimeoutError
from dfo_apis.stores.database.v2_versions import Version
from dfo_apis.stores.specs.errors import (
    IdentityCollision,
    IdentityQuarantined,
    SpecIdMismatch,
    SpecRegistryStoreError,
    SpecRegistryUnavailable,
)
from dfo_apis.stores.specs.registry import (
    InputMissing,
    LiveSpecRegistry,
    V2Stored,
    store_v2_definition,
)
from dfo_apis.v2.callers import V2Caller
from dfo_apis.v2.codes import DEFINITION_POST, stored_problem
from dfo_apis.v2.jobs import within
from dfo_apis.v2.known import Defined, Registered, resolve_dataset
from dfo_apis.v2.problems import DEFAULT_RETRY_AFTER_SECONDS, ProblemError
from dfo_apis.v2.runtime import DatasetsRuntime
from dfo_apis.v2.versions import version_problem, withdrawal_problem
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.platform.wire.codes import bound_registry_endpoint

logger = logging.getLogger(__name__)

CAPACITY_RETRY_AFTER_SECONDS = 3

type Priority = Literal["foreground", "background"]


@dataclass(frozen=True)
class Served:
    """The stored latest version, served at once."""

    version: Version


@dataclass(frozen=True)
class Building:
    """The job the request created or joined. `requested` is the version a rebuild named.
    `settled` is whether the job's dispatch or recovery ended before the request's deadline;
    when it did not, `job` is the row as created or joined, and the dispatch or recovery runs
    on in its thread."""

    job: Job
    requested: Version | None
    settled: bool = True


@dataclass(frozen=True)
class _Admitted:
    """The job the request created or joined, and the dispatch or recovery it still needs, run
    after admission (`request_version`). `None` for an inline job, which has started."""

    job: Job
    dispatch: Callable[[], Job] | None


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
    background refusal."""
    if (refused := limit_problem(estimate, tier=caller.tier.value)) is not None:
        raise stored_problem(refused)
    if caller.anonymous and priority == "background":
        raise ProblemError("unauthenticated", detail="A background build needs a signed-in caller.")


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


def _start_inline(runtime: DatasetsRuntime, job: Job) -> None:
    """Run the inline job's build in a thread under a copy of the current context, which the
    caller has bound to the request scope. Its reads (`DefinitionDeps.deadline`) and its work
    (`DefinitionDeps.work_deadline`) stop at a deadline `RUN_DEADLINE_SECONDS` after the thread
    starts. The thread frees the slot it was given."""
    context = contextvars.copy_context()

    def build() -> None:
        deadline = time.monotonic() + RUN_DEADLINE_SECONDS
        try:
            run_build_job(
                inline=True,
                job=job,
                job_store=runtime.job_store,
                # The attempt's recheck reads the synchronous budget route 8 admitted it by.
                deps=replace(
                    runtime.definition_deps(),
                    settings=runtime.settings,
                    deadline=deadline,
                    work_deadline=deadline,
                ),
                services=runtime.build_services,
            )
        except Exception:
            logger.exception("v2 inline build of job %r raised", job.id)
        finally:
            runtime.slots.release()

    threading.Thread(target=context.run, args=(build,), name=f"build-{job.id}", daemon=True).start()


def _job_for(
    runtime: DatasetsRuntime,
    *,
    dataset_id: str,
    mode: str,
    cost: TreeEstimate,
    caller: V2Caller,
    priority: Priority,
) -> _Admitted:
    """Create or join the job of the key and start a new inline one, with the dispatch of a new
    worker job or the recovery of a joined one still to run. Runs under the request scope, in a
    worker thread."""
    budget = not cost.uncounted and within_sync_budget(
        cost.estimate,
        sync_budget_rows=runtime.settings.sync_budget_rows,
        sync_budget_requests=runtime.settings.sync_budget_requests,
    )
    slot = budget and priority == "foreground" and runtime.slots.try_acquire(caller.tier)
    inline = slot
    try:
        _refuse_cut_over_cap(runtime, dataset_id, rows=cost.estimate.rows, inline=inline)
        if caller.anonymous and not inline:
            return _joined_only(runtime, dataset_id=dataset_id, mode=mode, budget=budget)
        try:
            job, inserted = runtime.job_store.create_or_join(
                kind="build",
                dataset=dataset_id,
                mode=mode,
                build_rule=runtime.build_rule,
                estimate=cost.estimate,
                inline=inline,
                priority=priority,
                caller=caller.key,
            )
        except OperationBacklogFull:
            raise ProblemError(
                "capacity_exhausted", detail="The build queue is full.", retry_after=30
            ) from None
        except CallerQueueFull as exc:
            raise ProblemError(
                "rate_limited",
                detail=f"A caller may have {exc.limit} queued builds.",
                retry_after=60,
            ) from None
        # A build this call raised from `background` (`create_or_join`) is still queued, and
        # goes to the worker on the default queue.
        if inserted and inline and job.state == "running":
            _start_inline(runtime, job)
            slot = False
            return _Admitted(job=job, dispatch=None)
        return _Admitted(job=job, dispatch=_dispatch(runtime, job, written=inserted))
    finally:
        if slot:
            runtime.slots.release()


def _joined_only(
    runtime: DatasetsRuntime, *, dataset_id: str, mode: str, budget: bool
) -> _Admitted:
    """The anonymous caller's join of the key's live job, raised to the foreground as any
    foreground join raises it (`LiveJobStore.join_live`). An anonymous caller inserts no worker
    job, so with no live job it is refused: `503 capacity_exhausted` for a build that fits the
    synchronous budget, which a free slot would run, and `401 unauthenticated` for one past it,
    which only the worker runs."""
    joined = runtime.job_store.join_live(
        kind="build", dataset=dataset_id, mode=mode, build_rule=runtime.build_rule
    )
    if joined is not None:
        job, raised = joined
        return _Admitted(job=job, dispatch=_dispatch(runtime, job, written=raised))
    if budget:
        raise ProblemError(
            "capacity_exhausted",
            detail="Every build slot open to anonymous callers is busy.",
            retry_after=CAPACITY_RETRY_AFTER_SECONDS,
        )
    raise ProblemError(
        "unauthenticated",
        detail="A build past the synchronous budget runs on the worker and needs a signed-in "
        "caller. Sign in, or post a narrower definition.",
        next_requests=[DEFINITION_POST],
    )


def _dispatch(runtime: DatasetsRuntime, job: Job, *, written: bool) -> Callable[[], Job]:
    """The dispatch of the worker job this call inserted or raised, or the recovery of one it
    joined, each returning the row as it then stands."""
    step = dispatch_job_if_due if written else claim_and_dispatch_job
    return partial(step, job, job_store=runtime.job_store, task_client=runtime.task_client)


def _admitted_job(
    runtime: DatasetsRuntime,
    *,
    dataset_id: str,
    mode: str,
    recorded: Version | None,
    caller: V2Caller,
    priority: Priority,
) -> _Admitted:
    with runtime.request_scope():
        try:
            cost = _estimate(runtime, dataset_id, recorded)
            admit(cost.estimate, caller=caller, priority=priority)
        except ProblemError:
            raise
        except Exception as exc:
            raise refusal_problem(exc) from exc
        return _job_for(
            runtime,
            dataset_id=dataset_id,
            mode=mode,
            cost=cost,
            caller=caller,
            priority=priority,
        )


def promote_definition(runtime: DatasetsRuntime, defined: Defined) -> Registered:
    """Register the canonical definition of `defined` and write its dataset row
    (`store_definition`), and return the registered dataset. The registry write and the
    dataset row each insert when absent, so two concurrent promotions both succeed and write
    one row of each.

    Raises:
        ProblemError: as `store_definition` raises it, and `404 dataset_unknown` naming the
            input when the definition is derived and an input is not stored.
    """
    try:
        store_definition(runtime, dataset_id=defined.id, canonical=defined.canonical)
    except InputMissing as missing:
        raise ProblemError(
            "dataset_unknown",
            detail=f"Input {missing.name} of {defined.id} names {missing.input_id}, which is not "
            "stored.",
            next_requests=[DEFINITION_POST],
        ) from None
    return Registered(id=defined.id, identity_version="2")


def store_definition(runtime: DatasetsRuntime, *, dataset_id: str, canonical: bytes) -> V2Stored:
    """Register the canonical identity version 2 definition `canonical` under `dataset_id` and
    write its dataset row, in one transaction (`registry.store_v2_definition`), the store that
    route 8's promotion and route 5 share. A collision is quarantined
    (`LiveSpecRegistry.register_definition`) and answered.

    Raises:
        ProblemError: `409 identity_quarantined` for a quarantined id or one the registry stores
            other bytes at, a retryable `503 service_unavailable` with the wait a pool timeout
            answers (`problems.DEFAULT_RETRY_AFTER_SECONDS`) when the registry or the store
            does not answer, and `500 internal_error` when `canonical` does not hash to
            `dataset_id`.
        InputMissing: the definition is derived and an input is not stored, which route 5
            answers at the input's pointer.
    """
    try:
        with runtime.store.transaction() as tx:
            stored = store_v2_definition(
                tx, dataset_id=dataset_id, canonical=canonical, schema_version=SCHEMA_VERSION
            )
        if stored is V2Stored.COLLIDED:
            # Quarantines the collision and raises it.
            LiveSpecRegistry(store=runtime.store).register_definition(
                identity_definition=json.loads(canonical),
                schema_version=SCHEMA_VERSION,
                supplied_spec_id=dataset_id,
            )
    except (IdentityQuarantined, IdentityCollision):
        raise quarantined(dataset_id) from None
    except (SpecRegistryUnavailable, SpecRegistryStoreError, PoolTimeoutError):
        raise _registry_unavailable() from None
    except SpecIdMismatch:
        raise ProblemError(
            "internal_error", detail=f"The stored bytes of {dataset_id} do not hash to it."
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


def stored_dataset(runtime: DatasetsRuntime, dataset_id: str) -> Registered:
    """The registered dataset `dataset_id`, promoting the dataset its definition row defines
    (`promote_definition`) when the registry does not record it.

    Raises:
        ProblemError: `dataset_unknown` when neither the registry nor a definition row has the
            dataset, and a retryable `503 service_unavailable` when the store does not answer.
        DatasetMoved: the id map has `dataset_id`.
    """
    try:
        with runtime.store.transaction() as tx:
            found = resolve_dataset(tx, dataset_id)
    except PoolTimeoutError:
        raise _registry_unavailable() from None
    if isinstance(found, Defined):
        return promote_definition(runtime, found)
    return found


def _stored_state(
    runtime: DatasetsRuntime, *, dataset_id: str, rebuild: str | None
) -> Served | Version | None:
    """Step 1 and 2: the served latest version, the version a rebuild names, or `None` when
    the request builds the latest version. The dataset's use is committed in a separate
    transaction first, so the use is recorded even for a request answered with a `410` or
    `404`. The serving release is read before the store transaction opens, so no release
    binding runs while the transaction has a connection checked out."""
    if rebuild is not None:
        return _named_version(runtime, dataset_id=dataset_id, version_id=rebuild)
    stored_dataset(runtime, dataset_id)
    with runtime.store.transaction() as tx:
        v2_versions.touch_dataset(tx, dataset_id, throttle=LAST_USED_THROTTLE)
    serving = serving_release(runtime)
    with runtime.store.transaction() as tx:
        head = v2_versions.get_head(tx, dataset_id)
        if head is None or head.dataset.latest_version is None:
            return None
        latest = v2_versions.get_version(tx, head.dataset.latest_version)
        if latest is None:
            return None
        if (
            dataset_stale_reason(tx, head, serving=serving, now=v2_versions.database_now(tx))
            is not None
        ):
            return None
        problem = version_problem(
            tx, dataset_id=dataset_id, version_id=latest.version_id, version=latest
        )
        if problem is None:
            return Served(latest)
        if problem.code == "version_expired":
            return None
        raise problem


def _named_version(runtime: DatasetsRuntime, *, dataset_id: str, version_id: str) -> Version:
    """The version a rebuild of `version_id` requested under `dataset_id` builds, read before
    the dataset resolves, so a dataset the id map moved does not hide the version: its row
    when its dataset is `dataset_id` or the map moved its dataset to `dataset_id`. The row's
    dataset's use is recorded.

    Raises:
        ProblemError: the `410` of a withdrawn or replaced version, and `404 dataset_unknown`
            when the version has no row under either dataset.
        DatasetMoved: as `stored_dataset`, for a version with no such row under a moved id.
    """
    with runtime.store.transaction() as tx:
        withdrawal = v2_versions.get_withdrawal(tx, version_id)
        if withdrawal is not None:
            raise withdrawal_problem(tx, withdrawal)
        named = v2_versions.get_version(tx, version_id)
        moved = (
            None
            if named is None or named.dataset_id == dataset_id
            else v2_versions.get_id_mapping(tx, named.dataset_id)
        )
    if named is not None and (
        named.dataset_id == dataset_id or (moved is not None and moved.new_id == dataset_id)
    ):
        with runtime.store.transaction() as tx:
            v2_versions.touch_dataset(tx, named.dataset_id, throttle=LAST_USED_THROTTLE)
        return named
    stored_dataset(runtime, dataset_id)
    raise ProblemError(
        "dataset_unknown",
        detail=f"Version {version_id} of {dataset_id} is no longer stored.",
        next_requests=[DEFINITION_POST],
    )


def serving_release(runtime: DatasetsRuntime) -> ServingRelease:
    """The request scope's bound release, the one an inline build of this request reads under,
    as the time it read the graph and the revision it gives a source (`Release.source_revision`).
    Routes take it before their store transaction opens, so no release binding runs while the
    transaction has a connection checked out. The revision reads the release object alone."""
    with runtime.request_scope():
        release = current_release()
        return ServingRelease.of(release)


async def request_version(
    runtime: DatasetsRuntime,
    *,
    dataset_id: str,
    caller: V2Caller,
    priority: Priority,
    rebuild: str | None,
    deadline: float | None = None,
) -> Served | Building:
    """Serve the stored latest version, or the job that builds the requested one.

    The job's dispatch or recovery runs after admission, to the `time.monotonic` `deadline`
    when one is given (`jobs.within`): past it the job is returned as created or joined, not
    `settled`, and the dispatch or recovery runs on in its thread. The reads and admission
    before it run to their end."""
    state = await asyncio.to_thread(_stored_state, runtime, dataset_id=dataset_id, rebuild=rebuild)
    if isinstance(state, Served):
        return state
    mode = "latest" if rebuild is None else rebuild_mode(rebuild)
    admitted = await asyncio.to_thread(
        _admitted_job,
        runtime,
        # A rebuild builds under the dataset the named version's row records.
        dataset_id=dataset_id if state is None else state.dataset_id,
        mode=mode,
        recorded=state,
        caller=caller,
        priority=priority,
    )
    if admitted.dispatch is None:
        return Building(job=admitted.job, requested=state)
    if deadline is None:
        job = await asyncio.to_thread(admitted.dispatch)
        return Building(job=job, requested=state)
    settled = await within(deadline, admitted.dispatch)
    if settled is None:
        return Building(job=admitted.job, requested=state, settled=False)
    return Building(job=settled, requested=state)


__all__ = [
    "ANONYMOUS_REQUESTS",
    "ANONYMOUS_ROWS",
    "CEILING_REQUESTS",
    "CEILING_ROWS",
    "Building",
    "Served",
    "admit",
    "promote_definition",
    "quarantined",
    "refusal_problem",
    "request_version",
    "serving_release",
    "store_definition",
    "stored_dataset",
]
