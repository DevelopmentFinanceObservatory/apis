"""Route 8's admission and builds: from a version request to a version or a job.

`request_version` runs, in order:

1. An old id the id map has answers `308` to its identity version 2 dataset
   (`known.registered_dataset`). Otherwise the dataset must be registered (`spec_registry`).
   On a miss, a definition row an answer stored (`stores.database.definition_rows`) is
   promoted (`promote_definition`, `stored_dataset`), the one promotion any route makes.
   Without one the request answers
   `404 dataset_unknown` with `next` naming `POST /v2/datasets`. For `rebuild=cv_...` the
   named version must have a row of this dataset, else `404 dataset_unknown`, and a withdrawn
   or replaced one answers its `410`.
2. Without `rebuild`, the dataset's latest version is served at once (`Served`) while the
   dataset has no stale mark, its head is fresh (`head_is_fresh`) and the version has not
   expired. The check writes nothing. A withdrawn or replaced latest version answers its `410`
   while the dataset has no stale mark and its head is fresh, expired or not. Otherwise the
   dataset builds: a takedown marks stale every dataset whose latest version it withdraws, and
   a build of the same bytes is refused, observes the head, clears the mark and answers that
   `410` (`builds.publication.publish_version`), so each stale mark costs one build.
3. The estimate (`admission.sync_estimate`) of the dataset's definition, read under the
   request scope's release and catalogue as the build reads it (`v2_jobs.resolve_build_requests`).
   A version 2 definition the build core cannot read answers `422 requested_option_unavailable`
   (`engine_query.DefinitionNotBuildable`). Over `CEILING_ROWS` or `CEILING_REQUESTS` answers
   `422 too_many_rows` for every caller. Then an anonymous caller over `ANONYMOUS_ROWS` or
   `ANONYMOUS_REQUESTS`, or asking `priority=background`, answers `401 unauthenticated`. Both
   checks come before the request joins a job.
4. Under the synchronous budget (`within_sync_budget`) and in the foreground, the build runs
   inline when this instance has a slot for the caller (`InlineSlots`). An anonymous caller that
   finds none joins the key's live job (`LiveJobStore.live_job`), and answers
   `503 capacity_exhausted` when there is none. Any other caller's build goes to the worker.
5. The job of the join key (`LiveJobStore.create_or_join`): the dataset, the mode (`latest`, or
   `rebuild:` the named `cv_`) and the build-rule revision. A request that would insert a worker
   job answers `429 rate_limited` once the caller has `CALLER_QUEUED_MAX` queued jobs, and one
   that joins a live job is never refused by that cap. A new inline job starts its build in
   a thread, under a copy of the request's context with the release and catalogue bound, as the
   worker binds them (`doors.worker.v2_jobs.run_build_job`, which writes progress under
   `JobProgress.writing`). A new worker job is dispatched, and so is a queued background build
   a foreground request raised to the default queue. Any other joined job goes through its
   recovery.

The route then waits on the job (`jobs.wait_for_job`) unless the request has
`priority=background` or the wait finds no room (`runtime.OpenWaits`): the caller already has
`OPEN_WAITS_PER_CALLER` open waits, or the instance `OPEN_WAITS_PER_INSTANCE`.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

from dfo_spec_kit.identity import IDENTITY_VERSION as SPEC1
from dfo_spec_kit.identity import IdentityError

from dfo_apis.datasets.admission.admission import sync_estimate, within_sync_budget
from dfo_apis.datasets.doors.minting.definition import classify_definition_exception
from dfo_apis.datasets.doors.worker.v2_jobs import (
    job_problem,
    not_buildable_problem,
    resolve_build_requests,
    run_build_job,
)
from dfo_apis.datasets.identities.adapter import identity_composite
from dfo_apis.datasets.serving.builds.build import release_read_time
from dfo_apis.datasets.serving.builds.engine_query import (
    DefinitionNotBuildable,
    legacy_build_definition,
)
from dfo_apis.datasets.serving.operations.dispatch import (
    claim_and_dispatch_job,
    dispatch_job_if_due,
)
from dfo_apis.datasets.serving.operations.jobs import CallerQueueFull, Job, rebuild_mode
from dfo_apis.datasets.serving.operations.store import OperationBacklogFull
from dfo_apis.search.models.terms.vocab import SCHEMA_VERSION
from dfo_apis.stores.database import definition_rows, v2_versions
from dfo_apis.stores.database.errors import PoolTimeoutError
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.stores.database.v2_versions import Observation, Version, VersionSource
from dfo_apis.stores.specs.errors import (
    IdentityCollision,
    IdentityQuarantined,
    SpecIdMismatch,
    SpecRegistryStoreError,
    SpecRegistryUnavailable,
)
from dfo_apis.stores.specs.registry import LiveSpecRegistry, V2Stored, store_v2_definition
from dfo_apis.stores.specs.runtime import enabled_rules, mint_version
from dfo_apis.stores.specs.v2 import prepare_definition
from dfo_apis.v2.callers import V2Caller
from dfo_apis.v2.codes import DEFINITION_POST, stored_problem
from dfo_apis.v2.known import KnownDataset, dataset_unknown, registered_dataset
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import DatasetsRuntime
from dfo_apis.v2.versions import version_problem, withdrawal_problem
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.platform.wire.codes import bound_registry_endpoint

logger = logging.getLogger(__name__)

CEILING_ROWS = 2_000_000
CEILING_REQUESTS = 800
ANONYMOUS_ROWS = 100_000
ANONYMOUS_REQUESTS = 40
CAPACITY_RETRY_AFTER_SECONDS = 3
# How long a head stays fresh after its build began reading, by how the version knew a
# source's revision: a DFO source, known by the release, for edits made without an import,
# and a base Data Commons or UN System source, known by its refresh date or its age. A DFO
# source is also stale once the bound release read the graph after the head's release did.
DFO_FRESHNESS = timedelta(days=7)
BASE_FRESHNESS = timedelta(hours=24)

type Priority = Literal["foreground", "background"]


@dataclass(frozen=True)
class Served:
    """The stored latest version, served at once."""

    version: Version


@dataclass(frozen=True)
class Building:
    """The job the request created or joined. `requested` is the version a rebuild named."""

    job: Job
    requested: Version | None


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


def _estimate(runtime: DatasetsRuntime, dataset_id: str) -> Estimate:
    """The estimate of the dataset's definition, read as the build reads it
    (`v2_jobs.resolve_build_requests`, `builds.build.build_and_publish`). Runs under the request
    scope."""
    deps = runtime.definition_deps()
    stored, requests = resolve_build_requests(dataset_id=dataset_id, deps=deps)
    query = legacy_build_definition(stored)
    return sync_estimate(
        requests,
        index=deps.coverage.snapshot().index,
        member_concurrency=deps.member_concurrency,
        composite=identity_composite(query.identity, code_index=deps.code_index),
    )


def admit(estimate: Estimate, *, caller: V2Caller, priority: Priority) -> None:
    """The contract ceilings, the anonymous cap and the anonymous background refusal, in that
    order. The anonymous cap's `401` names `POST /v2/datasets` as its `next`, where a caller
    stores a narrower definition."""
    if estimate.rows > CEILING_ROWS or estimate.requests > CEILING_REQUESTS:
        raise ProblemError(
            "too_many_rows",
            detail=(
                f"The build needs about {estimate.rows} rows and {estimate.requests} source "
                f"requests, over the {CEILING_ROWS:,} rows or {CEILING_REQUESTS} requests any "
                "build may read. Ask for fewer places, years or members."
            ),
        )
    if caller.anonymous and (
        estimate.rows > ANONYMOUS_ROWS or estimate.requests > ANONYMOUS_REQUESTS
    ):
        raise ProblemError(
            "unauthenticated",
            detail=(
                f"A build over {ANONYMOUS_ROWS:,} rows or {ANONYMOUS_REQUESTS} source requests "
                "needs a signed-in caller. Sign in, or post a narrower definition."
            ),
            next_requests=[DEFINITION_POST],
        )
    if caller.anonymous and priority == "background":
        raise ProblemError("unauthenticated", detail="A background build needs a signed-in caller.")


def _start_inline(runtime: DatasetsRuntime, job: Job) -> None:
    """Run the inline job's build in a thread under a copy of the current context, which the
    caller has bound to the request scope. The thread frees the slot it was given."""
    context = contextvars.copy_context()

    def build() -> None:
        try:
            run_build_job(
                job=job,
                job_store=runtime.job_store,
                deps=runtime.definition_deps(),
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
    estimate: Estimate,
    caller: V2Caller,
    priority: Priority,
) -> Job:
    """Create or join the job of the key, start or dispatch a new one, and recover a joined
    one. Runs under the request scope, in a worker thread."""
    budget = within_sync_budget(
        estimate,
        sync_budget_rows=runtime.settings.sync_budget_rows,
        sync_budget_requests=runtime.settings.sync_budget_requests,
    )
    inline = budget and priority == "foreground"
    slot = False
    if inline:
        slot = runtime.slots.try_acquire(caller.tier)
        if not slot and caller.anonymous:
            live = runtime.job_store.live_job(
                kind="build", dataset=dataset_id, mode=mode, build_rule=runtime.build_rule
            )
            if live is not None:
                return claim_and_dispatch_job(
                    live, job_store=runtime.job_store, task_client=runtime.task_client
                )
            raise ProblemError(
                "capacity_exhausted",
                detail="Every build slot open to anonymous callers is busy.",
                retry_after=CAPACITY_RETRY_AFTER_SECONDS,
            )
        inline = slot
    try:
        try:
            job, inserted = runtime.job_store.create_or_join(
                kind="build",
                dataset=dataset_id,
                mode=mode,
                build_rule=runtime.build_rule,
                estimate=estimate,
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
            return job
        if inserted:
            return dispatch_job_if_due(
                job, job_store=runtime.job_store, task_client=runtime.task_client
            )
        return claim_and_dispatch_job(
            job, job_store=runtime.job_store, task_client=runtime.task_client
        )
    finally:
        if slot:
            runtime.slots.release()


def _admitted_job(
    runtime: DatasetsRuntime,
    *,
    dataset_id: str,
    mode: str,
    caller: V2Caller,
    priority: Priority,
) -> Job:
    with runtime.request_scope():
        try:
            estimate = _estimate(runtime, dataset_id)
        except ProblemError:
            raise
        except Exception as exc:
            raise refusal_problem(exc) from exc
        admit(estimate, caller=caller, priority=priority)
        return _job_for(
            runtime,
            dataset_id=dataset_id,
            mode=mode,
            estimate=estimate,
            caller=caller,
            priority=priority,
        )


def promote_definition(store: DatasetStore, dataset_id: str) -> str | None:
    """Register the definition row of `dataset_id`, and return the identity version the
    registry then records for it, or `None` when nothing is promoted.

    A `spec1` row registers as the v1 mint door registers a definition
    (`LiveSpecRegistry.register_definition`); its dataset row is written when a version of it
    is published (`builds.publication`). A version 2 row registers and writes its dataset row
    (`store_definition`), and only while identity version 2 is on. A row of another identity
    version, a version 2 row while identity version 2 is off, and a row that does not hash to
    `dataset_id` promote nothing. Each registry write and the dataset row insert when absent,
    so two concurrent promotions both succeed and write one row of each.

    Raises:
        ProblemError: `409 identity_quarantined` for a quarantined id or one the registry holds
            other bytes at, and a retryable `503 service_unavailable` when the registry or the
            store does not answer.
    """
    try:
        with store.transaction() as tx:
            row = definition_rows.read_definition_row(tx, dataset_id)
        if row is None:
            return None
        if row.identity_version == SPEC1:
            return _promote_spec1(store, dataset_id, row.definition)
    except (IdentityQuarantined, IdentityCollision):
        raise quarantined(dataset_id) from None
    except (SpecRegistryUnavailable, SpecRegistryStoreError, PoolTimeoutError):
        raise _registry_unavailable() from None
    if row.identity_version != 2 or mint_version() != 2:
        return None
    try:
        _, canonical = prepare_definition(
            row.definition, rules=enabled_rules(), supplied_id=dataset_id
        )
    except IdentityError as exc:
        logger.warning("definition row of %s does not promote: %s", dataset_id, exc.category)
        return None
    store_definition(store, dataset_id=dataset_id, canonical=canonical)
    return "2"


def _promote_spec1(store: DatasetStore, dataset_id: str, definition: object) -> str | None:
    try:
        LiveSpecRegistry(store=store).register_definition(
            identity_definition=definition,
            schema_version=SCHEMA_VERSION,
            supplied_spec_id=dataset_id,
        )
    except (SpecIdMismatch, IdentityError) as exc:
        logger.warning("definition row of %s does not promote: %s", dataset_id, exc)
        return None
    return SPEC1


def store_definition(store: DatasetStore, *, dataset_id: str, canonical: bytes) -> V2Stored:
    """Register the canonical identity version 2 definition `canonical` under `dataset_id` and
    write its dataset row, in one transaction (`registry.store_v2_definition`), the store that
    route 8's promotion and route 5 share. A collision is quarantined
    (`LiveSpecRegistry.register_definition`) and answered.

    Raises:
        ProblemError: `409 identity_quarantined` for a quarantined id or one the registry holds
            other bytes at, a retryable `503 service_unavailable` when the registry or the
            store does not answer, and `500 internal_error` when `canonical` does not hash to
            `dataset_id`.
    """
    try:
        with store.transaction() as tx:
            stored = store_v2_definition(
                tx, dataset_id=dataset_id, canonical=canonical, schema_version=SCHEMA_VERSION
            )
        if stored is V2Stored.COLLIDED:
            # Quarantines the collision and raises it.
            LiveSpecRegistry(store=store).register_definition(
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
        retry_after=CAPACITY_RETRY_AFTER_SECONDS,
    )


def quarantined(dataset_id: str) -> ProblemError:
    """The `409 identity_quarantined` problem for `dataset_id`."""
    return ProblemError(
        "identity_quarantined",
        detail=f"Dataset {dataset_id} is quarantined after an identity collision.",
    )


def stored_dataset(store: DatasetStore, dataset_id: str) -> KnownDataset:
    """The registered dataset `dataset_id`, promoting its definition row
    (`promote_definition`) when the registry does not record it.

    Raises:
        ProblemError: `dataset_unknown` when neither the registry nor a promotable definition
            row has the dataset, and a retryable `503 service_unavailable` when the store does
            not answer.
        DatasetMoved: the id map has `dataset_id`.
    """
    try:
        with store.transaction() as tx:
            found = registered_dataset(tx, dataset_id)
    except PoolTimeoutError:
        raise _registry_unavailable() from None
    if found is not None:
        return found
    identity_version = promote_definition(store, dataset_id)
    if identity_version is None:
        raise dataset_unknown(dataset_id)
    return KnownDataset(id=dataset_id, identity_version=identity_version)


def _stored_state(
    runtime: DatasetsRuntime, *, dataset_id: str, rebuild: str | None
) -> Served | Version | None:
    """Step 1 and 2: the served latest version, the version a rebuild names, or `None` when
    the request builds the latest version. The serving release is read before the store
    transaction opens, so no release binding runs while the transaction holds a connection."""
    stored_dataset(runtime.store, dataset_id)
    serving_release_read_at = _serving_release_read_at(runtime)
    with runtime.store.transaction() as tx:
        if rebuild is not None:
            withdrawal = v2_versions.get_withdrawal(tx, rebuild)
            if withdrawal is not None:
                raise withdrawal_problem(tx, withdrawal)
            named = v2_versions.get_version(tx, rebuild)
            if named is None or named.dataset_id != dataset_id:
                raise ProblemError(
                    "dataset_unknown",
                    detail=f"Version {rebuild} of {dataset_id} is no longer stored.",
                    next_requests=[DEFINITION_POST],
                )
            return named
        dataset = v2_versions.get_dataset(tx, dataset_id)
        if dataset is None or dataset.latest_version is None or dataset.stale_at is not None:
            return None
        latest = v2_versions.get_version(tx, dataset.latest_version)
        if latest is None:
            return None
        observation = (
            None
            if dataset.head_release_read_at is None or dataset.head_read_at is None
            else Observation(
                release_read_at=dataset.head_release_read_at, read_at=dataset.head_read_at
            )
        )
        if not head_is_fresh(
            observation,
            v2_versions.version_sources(tx, latest.version_id),
            serving_release_read_at=serving_release_read_at,
            now=v2_versions.database_now(tx),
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


def head_is_fresh(
    observation: Observation | None,
    sources: Sequence[VersionSource],
    *,
    serving_release_read_at: datetime,
    now: datetime,
) -> bool:
    """Whether the dataset's head, established by `observation`, may be served without a
    build. Every source the head version read must be fresh: one known by the release while
    the serving release (`serving_release_read_at`, when it read the graph) read no later
    than the release the head was observed under, and within `DFO_FRESHNESS` of the head's
    read; one known by its refresh date or its age within `BASE_FRESHNESS`. A head with no
    observation is never fresh, and one that recorded no source is fresh for
    `BASE_FRESHNESS`.

    The observation decides, and the version row's recorded revisions do not: a build under
    a later release that finds the same rows keeps the row as it was and moves only the
    observation (`v2_versions.observe_head`)."""
    if observation is None:
        return False
    window = BASE_FRESHNESS if not sources else DFO_FRESHNESS
    for source in sources:
        if source.known_by == "release":
            if observation.release_read_at < serving_release_read_at:
                return False
        else:
            window = BASE_FRESHNESS
    return now < observation.read_at + window


def _serving_release_read_at(runtime: DatasetsRuntime) -> datetime:
    """When the request scope's bound release, the one an inline build of this request
    reads under, read the graph."""
    with runtime.request_scope():
        return release_read_time(current_release())


async def request_version(
    runtime: DatasetsRuntime,
    *,
    dataset_id: str,
    caller: V2Caller,
    priority: Priority,
    rebuild: str | None,
) -> Served | Building:
    """Serve the stored latest version, or the job that builds the requested one."""
    state = await asyncio.to_thread(_stored_state, runtime, dataset_id=dataset_id, rebuild=rebuild)
    if isinstance(state, Served):
        return state
    mode = "latest" if rebuild is None else rebuild_mode(rebuild)
    job = await asyncio.to_thread(
        _admitted_job,
        runtime,
        dataset_id=dataset_id,
        mode=mode,
        caller=caller,
        priority=priority,
    )
    return Building(job=job, requested=state)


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
    "store_definition",
    "stored_dataset",
]
