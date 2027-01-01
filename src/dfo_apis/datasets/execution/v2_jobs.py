"""The worker's entry points for v2 jobs, one per job kind.

The worker route (`doors.worker.app`) claims a `job_` row through `LiveJobStore.claim` and runs
the entry point `JOB_RUNNERS` names for the row's `kind` in a thread, under one bound catalogue
and graph release, with the claimed job, the store, the run's `DefinitionDeps` and the build's
`BuildServices`. An entry point writes the job's progress and its terminal state under the
claim's attempt. An exception it raises leaves the lease to lapse, and the job's recovery
(`operations.dispatch.claim_and_dispatch_job`) settles it.

`run_build_job` first reads whether the dataset, or one it is derived from, is blocked
(`admission.build_refusal`). A blocked one fails the job with `410 version_withdrawn`,
before any graph read, and publication checks it again under the retention lock. A dataset
whose last build was refused for what it read fails with that problem while the refusal stands, and
reads no source (`refused_reads.standing_refusal`), which also spares a calculation that follows it.
It then resolves the job's dataset to its definition and requests
(`resolve_build_requests`), then builds and publishes its version. A version 1 dataset resolves
to its served definition as a retrieval does (`served_definition.resolve_served_definition`). A version 2 dataset
resolves to its registered definition, whose members the build core reads through the
translated query (`builds.engine_query.definition_to_build`) and scopes to its family
(`builds.engine_query.scope_to_family`). It registers no served definition. A `rebuild:cv_...` job
reads under the window end and the `latest` years the named version recorded
(`build.under_recorded_window`, `build.under_recorded_periods`), so unchanged upstream data
return the same `cv_`, a newer year included; a job whose version row is gone fails with
`404 dataset_unknown`. It builds and publishes (`builds.build.build_and_publish`). A build of any
mode that returns the `cv_` of an unexpired row checks that every object the row's `files` record
is in the bucket it is read from (`keeping.lost_files`), and replaces the row's files whole when
one is missing (`publication.publish_version`'s `lost`), so route 11 serves the file again. A build
that returns another `cv_` leaves the row. It writes
progress every `build.PROGRESS_WRITE_SECONDS`. A refusal fails the job with the problem the
synchronous call would answer (`job_problem` of `classify_definition_exception`, with its pointer and wait), a version 2
definition the build core cannot read (`DefinitionNotBuildable`) with its `422`, a
derived build whose data a step refuses (`AnalysisRefused`) with that refusal's `422`
(`step_refused_problem`), and an unclassified failure, or a step the engine calls invalid
(`op_spec_invalid`), with `internal_error`. A build that fails while it repairs a head whose
build could not read the full list of places, or that fails because a source is down
(`source_down`) while newer data are due, completes with that head's version in place of
failing (`publication.keep_after_failure`). An attempt that lost its job stops at its next
chunk and writes nothing more. An inline attempt whose request stopped waiting for it
(`InlineStop`) stops at its next chunk too, and hands its job to the worker in place of
failing it. Past that point an error hands the job off too, unless its problem is one a
retry cannot clear (`_is_refusal`), which fails the job as it would at any time.
A worker attempt that a graph release swap refused its ledger bytes
(`MintBackpressure.for_swap`), as one claimed while a swap outlasts the refresh cap, goes back on
the queue and is dispatched at once (`_defer_refused`), using no attempt: its next delivery waits for the swap
before it claims. A file job goes back the same way. From the `SWAP_DEFERRALS_FLAGGED`th such
deferral of a job each logs a `SWAP_DEFERRED` warning, and a job deferred that often and
still refused `SWAP_WAIT_LIMIT` after its first fails with the retryable `503` of a full ledger. An inline attempt the ledger
refuses, for a swap or for want of room, hands its job to the worker and logs
`LEDGER_HANDED_OFF`. Route 8 gives such an attempt a short wait for its bytes
(`dfo_apis.v2.builds.INLINE_LEDGER_WAIT_SECONDS`). A worker attempt refused for want
of room logs `LEDGER_REFUSED`: a build then fails with a retryable `503`, and a file job goes
back on the queue `NO_ROOM_WAIT_SECONDS` later, under the limit for a swap. Work priced past what the ledger ever admits (`ledger.CapacityOverCeiling`)
fails at once wherever it runs.
A publication that wrote the version row hands its file jobs to `BuildServices.dispatch`,
and one that moved the head of a dataset that live share slots keep a version of hands it
its pass job too.

A derived dataset's build (`analysis.builds.build.build_derived`) first checks its cost: each
attempt recomputes the cost of its whole tree (`tree_estimate`, from the inputs a
`rebuild:cv_...` job's named version recorded) and checks it against the limits that apply to
every caller, starting no input build when it fails them. Over the contract's ceiling
(`ceiling_problem`) fails the job with `422 too_many_rows`. An inline attempt, one route 8
started in its process (`run_build_job`'s `inline`), past the synchronous budget or with a
row of its tree uncounted fails it with a retryable `503 service_unavailable`
(`OVER_SYNC_BUDGET`), so each caller comes back through route 8 and is admitted, or refused,
under its tier. Callers of different tiers share a job, and each is checked against its own
limits at route 8. A worker attempt of a job inserted for an anonymous caller (`jobs.guest_options`)
whose tree has since grown past that caller's limits fails the same way (`OVER_GUEST_CAP`). A job resumed while it waits
on an input's job (`waiting_on`) reads that job first: a failed one fails the job with its
problem, a live one defers the job again, and any other outcome lets the attempt go on. The
build then takes the version of every input (`input_versions`). A fixed input is its version,
rebuilt from its recorded window when it has expired; a withdrawn one fails the job with its
`410` (`admission.job_withdrawal_problem`), and so does one withdrawn while the build reads it
(`InputUnreadable`). A rebuild of an expired one that returns another `cv_` fails the job with
`410 version_expired` for that input, its `next` naming the rebuilt version. An unexpired input whose
version is to be stated again (`_check_due`), since its amounts are to be checked again for a double
count, an input of it states other cautions, or a version under it is to be stated again, is rebuilt
by its id first, from its recorded inputs, which it takes by the same rule. That rebuild is a debt
of the service: its job names no caller, no cost of the tree counts it, and an inline attempt runs
it only within the synchronous budget, and leaves it to the worker past that. However the rebuild
ends, the calculation reads the version as it stands: its facts then state how the check ended
(`amounts_check.record_unmade_check`). Where it failed for a passing cause, or its next try waits,
the version still has its earlier rules, which the new version states, leaving its own check open so
that a later build settles it (`InputVersion.unchecked`).

A build of the next version that is refused because a step, or one of an input, surely counts amounts
twice records that beside the head (`_fail_refused`), and one that finds the refusal standing for
the input versions it took fails with it and computes nothing (`refusals.Refusal`). A refusal over a
version whose amounts are to be checked queues the rebuild that checks it, so that version says why as
well.

A `rebuild:cv_...` job takes each input
version the named version recorded the same way, as a fixed input of its recorded dataset. An input that names a dataset is that
dataset's latest version while no build of it is due (`staleness.judge`) and the
version has not expired, else the version a build of it returns. One that does not answer and has no
`latest` build due fails the job with what a request for it is refused with. Each input build is the
input's `build` job (`LiveJobStore.create_or_join`): a new one runs here, inside the
derived job's slot, under the derived job's `InlineStop`: an input build stopped with the
request hands its own job off, and the derived job, which then finds that job live, hands
itself off in turn. When the input's job is live in another caller's hands, the derived job
goes back on the queue waiting on that job (`LiveJobStore.defer`), using no attempt, and frees
its slot. The input job's finish
dispatches it (`dispatch.dispatch_waiters`), and its next attempt reads the input's outcome. The `recover` task's re-dispatch of a queued job stays the
fallback. A failed input build fails the derived job with the input's problem. The job records the input versions (`LiveJobStore.record_inputs`)
before it computes. A `rebuild:cv_...` job reads the inputs, the latest period and the
`growth` starts the named version recorded. Once it has taken the inputs, one
that has nothing to state of its own version, while one under it could not be stated again, ends with
the version as it is stored and computes nothing (`_ended_as_stored`).

`tree_estimate` is the cost route 8 admits a build by, in rows and source requests: a base
dataset's estimate (`admission.sync_estimate`), or for a derived dataset the sum over its
inputs, through nested derived inputs. A followed input counts its `tree_estimate`. A fixed
input counts the rows its stored facts record (`facts["coverage"]["rows"]`) and no requests,
or, where it has expired, the larger of those rows and its dataset's `tree_estimate`, with
that estimate's requests. A fixed input with no row, or an unexpired one whose facts record no
row count, leaves the tree `uncounted`, which route 8 never runs inline.

`run_file_job` prepares the xlsx or the bundle of a published version (`later_files`) from the
version's recorded files alone, with the same progress writes, so the lease renews while it renders.
A job whose version cannot make its file (`v2_versions.can_make`), such as a bundle of a version
with no codebook, fails with `404 not_found`. An xlsx job whose version has no named Parquet yet
fails with the retryable `503 service_unavailable`, cause `file_pending`. A bundle of a version one
of whose sources is on the licence deny-list (`licences.restricted_sources`) fails with `403
licence_not_redistributable` before anything is read. An xlsx of more than
`later_files.XLSX_MAX_ROWS` rows, counted from the version's facts, or from the canonical Parquet's
footer when they record none, fails with `422 too_many_rows`, its `next` the Parquet file, before
anything is downloaded, and so does one whose charge (`pricing.xlsx_file`, by the recorded
named Parquet and CSV bytes) is past the ledger's class cap. Under one ledger reservation, the xlsx
charge or the build charge (`pricing.build`) for a bundle, it reads the version's files from the
bucket `keeping.file_location` names and writes the file, then records it
(`later_files.record_later_file`). An xlsx the writer refuses fails with its v1 code
(`later_files.xlsx_refused`), a version whose row is gone with `404 version_unknown`, and a
withdrawn version with the `410` a build of it fails with (`admission.job_withdrawal_problem`),
read when the job starts and again before the file is written and when it is recorded. Any
other failure leaves the lease to lapse, and the recovery runs the file again.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Collection, Generator, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, suppress
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from functools import partial
from typing import Any, BinaryIO, Protocol, cast

from dfo_analysis_engine.definition.lines import Lines
from dfo_analysis_engine.refusal import AnalysisRefused, PeriodReversed, RefusalCode
from dfo_apis.contract import largest_build
from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.admission.admission import (
    bounded_materialise_slot,
    sync_estimate,
    within_sync_budget,
)
from dfo_apis.datasets.admission.ledger import CapacityOverCeiling
from dfo_apis.datasets.analysis.builds.build import build_derived, derived_definition, named_row
from dfo_apis.datasets.analysis.builds.input_measures import dataset_measure
from dfo_apis.datasets.analysis.builds.resolved_periods import Recorded
from dfo_apis.datasets.analysis.builds.shared_series import SharedAmountsRefused, of_an_input
from dfo_apis.datasets.analysis.builds.stored_inputs import InputUnreadable, StoredInputs
from dfo_apis.datasets.analysis.builds.tree import InputVersion, step_at
from dfo_apis.datasets.execution.definition import classify_definition_exception
from dfo_apis.datasets.execution.licences import restricted_sources
from dfo_apis.datasets.execution.step_refusals import (
    Labels,
    left_out_pointer,
    levels_mixed_detail,
    none_left,
    ratio_of_totals,
    step_refusal_detail,
)
from dfo_apis.datasets.identities.adapter import identity_composite
from dfo_apis.datasets.runtime.timings import phase
from dfo_apis.datasets.serving.builds import later_files
from dfo_apis.datasets.serving.builds.admission import build_refusal, job_withdrawal_problem
from dfo_apis.datasets.serving.builds.build import (
    BuildServices,
    JobProgress,
    build_and_publish,
    under_recorded_periods,
    under_recorded_window,
)
from dfo_apis.datasets.serving.builds.engine_query import (
    DefinitionNotBuildable,
    definition_to_build,
    scope_to_family,
    sharing_years,
)
from dfo_apis.datasets.serving.builds.facts import read_entity_fields
from dfo_apis.datasets.serving.builds.keeping import file_location, lost_files
from dfo_apis.datasets.serving.builds.later_files import (
    BundleInputs,
    FileRefused,
    record_later_file,
    too_many_bytes,
    too_many_rows,
    write_later_file,
    xlsx_rows,
)
from dfo_apis.datasets.serving.builds.publication import (
    Publication,
    Published,
    Refused,
    Superseded,
    began_reading_at,
    finish_as_stored,
    keep_after_failure,
)
from dfo_apis.datasets.serving.builds.refusals import Refusal
from dfo_apis.datasets.serving.builds.refused_reads import standing_refusal
from dfo_apis.datasets.serving.builds.staleness import (
    ServingRelease,
    VersionReads,
    held_by_one_under,
    judge,
    restating_reason,
)
from dfo_apis.datasets.serving.operations.amounts_check import cautions_read, checked_before
from dfo_apis.datasets.serving.operations.dispatch import dispatch_waiters
from dfo_apis.datasets.serving.operations.jobs import (
    DERIVE_STEPS_MAX,
    GUEST_TIER,
    INTERNAL_ERROR,
    REBUILD_MODE_PREFIX,
    FileKind,
    Job,
    JobKind,
    JobStore,
    fail_job,
    problem_for,
    rebuild_mode,
    started_for_guest,
)
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
from dfo_apis.datasets.serving.reads.other_amounts import refuse_relabelled
from dfo_apis.datasets.serving.reads.served_definition import (
    rehydrate_stored,
    resolve_served_definition,
)
from dfo_apis.datasets.shared_amounts import STORED_FAULTS, certain_cause
from dfo_apis.datasets.versions.manifests.member_names import names_to_read, with_known_names
from dfo_apis.datasets.wire.codes.derive_steps import derive_step_problem
from dfo_apis.datasets.wire.codes.snapshot import SpecNotFound
from dfo_apis.datasets.wire.refusals.mint import MintBackpressure
from dfo_apis.stores.artifacts.named import NamedReads
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.database.stored_facts import build_rules
from dfo_apis.stores.database.v2_versions import FileFormat
from dfo_apis.stores.specs.inputs import resolved_inputs
from dfo_apis.stores.specs.reader import StoredDefinition, read_stored_definitions
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.indexes.binding.release import bound_release_or_none, current_release
from dfo_data_tools.indexes.code_index.views.members import MemberQuery
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.materialise.rates.recipes import RecipeNotDeclaredError
from dfo_data_tools.materialise.run.request import MaterialisationRequest
from dfo_data_tools.materialise.vocabulary.errors import PinnedPeriodGoneError
from dfo_data_tools.materialise.vocabulary.progress import MaterialisationCancelled
from dfo_data_tools.platform.runtime.config import PublicSiteSettings
from dfo_data_tools.platform.runtime.executor import ContextCarryingExecutor
from dfo_data_tools.platform.telemetry import timings
from dfo_data_tools.platform.telemetry.cloud_logging import log_event
from dfo_data_tools.platform.wire.problem import ProblemSpec, log_problem

logger = logging.getLogger(__name__)

JOB_PHASE = "datasets_job_phase"
"""The log event of one phase of a job's attempt (`_logging_phases`)."""

LEDGER_REFUSED = "datasets_job_ledger_refused"
"""The log event of a worker attempt refused its ledger bytes for want of room."""

LEDGER_HANDED_OFF = "datasets_job_ledger_handed_off"
"""The log event of an inline attempt the ledger refused, whose job goes to the worker."""

SWAP_DEFERRED = "datasets_job_swap_deferred"
"""The warning of a job that release swaps keep refusing. `ended` says the job failed for it."""

SWAP_DEFERRALS_FLAGGED = 3
"""The deferral for a swap from which each logs `SWAP_DEFERRED`. A delivery waits for a running
swap before it claims, so one or two are ordinary and a third is a swap that does not end."""

SWAP_WAIT_LIMIT = timedelta(hours=1)
"""How long after its first deferral for a swap a job is deferred again, and past it until it has
`SWAP_DEFERRALS_FLAGGED` of them, since two swaps far apart refuse a job that ran well between."""

NO_ROOM_WAIT_SECONDS = 60
"""How far ahead a file job that found no room in the ledger is dispatched again."""


# The problem a rebuild job of a version whose row is gone fails with.
VERSION_GONE: Mapping[str, object] = {
    "status": 404,
    "code": "version_unknown",
    "action": "fix",
    "detail": "The version to rebuild is no longer stored.",
}


# The problem a file job of a version whose row or definition is gone fails with.
FILE_VERSION_GONE: Mapping[str, object] = {
    "status": 404,
    "code": "version_unknown",
    "action": "fix",
    "detail": "The version is no longer stored.",
}


# The contract's build limits: every build, then an anonymous caller's.
CEILING_ROWS, CEILING_REQUESTS = largest_build("first-party")
ANONYMOUS_ROWS, ANONYMOUS_REQUESTS = largest_build("anonymous")

LEFT_DISPATCHES = 3
"""The jobs a publication left that one build dispatches at once (`_dispatch_left`)."""

ANONYMOUS_TIER = GUEST_TIER
"""The tier (`V2Caller.tier`) of an anonymous caller, whom `limit_problem` holds to
`ANONYMOUS_ROWS` and `ANONYMOUS_REQUESTS`."""

# The problem a derived build started for an anonymous caller fails with once its inputs cost
# more than that caller may build. Any caller may have joined the job, so each one asks route 8
# again, which refuses an anonymous caller by the new cost and builds for any other.
OVER_GUEST_CAP: Mapping[str, object] = {
    "status": 503,
    "code": "service_unavailable",
    "action": "retry",
    "detail": "The build grew past what an anonymous caller may build. Ask again to have it "
    "priced again.",
    "retry_after": 1,
}

# The problem an inline derived attempt past the synchronous budget fails with: each caller
# retries through route 8, which sends the build to the worker or refuses it.
OVER_SYNC_BUDGET: Mapping[str, object] = {
    "status": 503,
    "code": "service_unavailable",
    "action": "retry",
    "detail": "The build grew past what runs while you wait. Ask again to queue it.",
    "retry_after": 1,
}


class HandOff(Protocol):
    def __call__(self, job: Job, *, waiting_on: str | None = None) -> object: ...


@dataclass(frozen=True)
class InlineStop:
    """How an inline attempt ends once its request stops waiting for it: `stopped` answers
    whether that has happened, and `hand_off` hands the job it is given to the worker
    (`dfo_apis.v2.builds`), once the job `waiting_on` has finished when it names one. The attempt itself calls `hand_off`, so the hand-off happens
    however late the request's route runs, and before the attempt can fail the job. A derived
    attempt passes the same stop to the input builds it runs, which hand off their own jobs."""

    stopped: Callable[[], bool]
    hand_off: HandOff


@dataclass(frozen=True)
class TreeEstimate:
    """The cost of a build's whole tree (`tree_estimate`). `uncounted` says a fixed input's
    rows are unknown, so the build must not run inline."""

    estimate: Estimate
    uncounted: bool = False


def ceiling_problem(estimate: Estimate) -> Mapping[str, object] | None:
    """The `422 too_many_rows` a build of `estimate` over `CEILING_ROWS` or `CEILING_REQUESTS`
    is refused with for every caller, or `None` within them. Route 8 (`limit_problem`) and the
    worker's recheck both refuse by it."""
    if estimate.rows > CEILING_ROWS or estimate.requests > CEILING_REQUESTS:
        return {
            "status": 422,
            "code": "too_many_rows",
            "action": "fix",
            "detail": (
                f"The build needs about {estimate.rows} rows and {estimate.requests} source "
                f"requests, over the {CEILING_ROWS:,} rows or {CEILING_REQUESTS} requests any "
                "build may read. Ask for fewer places, years or members."
            ),
        }
    return None


def limit_problem(estimate: Estimate, *, tier: str) -> Mapping[str, object] | None:
    """The problem route 8 refuses a build of `estimate` with under the caller's `tier`, or
    `None` within its limits: `ceiling_problem` for every tier, then for `ANONYMOUS_TIER`,
    over `ANONYMOUS_ROWS` or `ANONYMOUS_REQUESTS`, `401 unauthenticated` with cause
    `build_over_anonymous_cap` and a `next` template for `POST /v2/datasets`, where a caller
    stores a narrower definition. Its detail and params name each limit the build is over:
    `rows_estimated` and `cap` for the rows, `requests_estimated` and `requests_cap` for the
    source requests."""
    if (refused := ceiling_problem(estimate)) is not None:
        return refused
    if tier != ANONYMOUS_TIER:
        return None
    over: list[str] = []
    params: dict[str, int] = {}
    if estimate.rows > ANONYMOUS_ROWS:
        over.append(f"{estimate.rows:,} rows, over the {ANONYMOUS_ROWS:,}")
        params |= {"rows_estimated": estimate.rows, "cap": ANONYMOUS_ROWS}
    if estimate.requests > ANONYMOUS_REQUESTS:
        over.append(f"{estimate.requests:,} source requests, over the {ANONYMOUS_REQUESTS:,}")
        params |= {"requests_estimated": estimate.requests, "requests_cap": ANONYMOUS_REQUESTS}
    if over:
        return {
            "status": 401,
            "code": "unauthenticated",
            "action": "fix",
            "detail": (
                f"The build needs about {', and '.join(over)} that a caller who is not signed "
                "in may build. Sign in, or post a narrower definition."
            ),
            "cause": "build_over_anonymous_cap",
            "params": params,
            "next": [
                {"method": "POST", "href": "/v2/datasets", "body_schema": "DatasetCreateRequest"}
            ],
        }
    return None


class JobRunner(Protocol):
    def __call__(
        self, *, job: Job, job_store: JobStore, deps: DefinitionDeps, services: BuildServices
    ) -> None: ...


def job_problem(spec: ProblemSpec) -> Mapping[str, object]:
    """The problem body a job stores for a classified refusal: its status, code and detail,
    with action `retry` for a retryable refusal and `fix` otherwise, and the cause code, the
    pointer and the `Retry-After` seconds where the refusal has them. The `/v2` routes render
    it (`dfo_apis.v2.codes.stored_problem`) as they render the synchronous refusal."""
    problem: dict[str, object] = {
        "status": spec.status,
        "code": spec.code,
        "action": "retry" if spec.retryable else "fix",
        "detail": spec.detail if spec.detail is not None else "The build was refused.",
    }
    if spec.cause is not None:
        problem["cause"] = spec.cause.code
    if spec.pointer is not None:
        problem["pointer"] = spec.pointer
    retry_after = _retry_after(spec.headers)
    if retry_after is not None:
        problem["retry_after"] = retry_after
    return problem


PERIOD_GONE_CAUSE = "upstream_version_changed"
"""The `cause` of a problem a rebuild stores when upstream no longer reproduces the recorded
version (`period_gone_problem`)."""


def period_gone_problem(
    problem: Mapping[str, object], *, dataset_id: str, carried_over: bool = True
) -> Mapping[str, object]:
    """The problem a rebuild of `dataset_id` stores when upstream fails to reproduce its
    recorded version (`PinnedPeriodGoneError`): `410 version_replaced`, which the `/v2` code
    registry renders with action `fix` and without `Retry-After`, caused by
    `upstream_version_changed`, with a `next` naming the dataset's plain version request,
    which reads current data. A dataset that was not `carried_over` takes no version request, so
    its problem has no `next`. `problem`'s detail stays and its retry wait goes."""
    kept = {key: value for key, value in problem.items() if key != "retry_after"}
    gone = {
        **kept,
        "status": 410,
        "code": "version_replaced",
        "action": "fix",
        "cause": PERIOD_GONE_CAUSE,
    }
    if not carried_over:
        return gone
    request = {"method": "POST", "href": f"/v2/datasets/{dataset_id}/versions", "body": {}}
    return {**gone, "next": [request]}


def derived_period_gone_problem(
    problem: Mapping[str, object], *, input_name: str | None
) -> Mapping[str, object]:
    """The problem a derived job stores when an input's recorded period is gone: the input's
    `410 version_replaced` with no `next`, since a plain build of the derived dataset reads
    the same input version or a followed input that fixes it, and its detail names the input
    by its name in the definition."""
    named = f"input {input_name!r}" if input_name is not None else "an input"
    return {
        **{key: value for key, value in problem.items() if key != "next"},
        "detail": (
            f"The recorded period of {named} of this dataset's definition is no longer "
            "held upstream, so the version cannot be rebuilt."
        ),
    }


def _input_named_for(
    definition: Mapping[str, Any], waited: Job, recorded: v2_versions.Version | None
) -> str | None:
    """The name of the input whose build `waited` is. A rebuild of `recorded` binds each
    input name to the version `recorded` names, and a `rebuild:cv_...` job is the input
    bound to that `cv_`. Otherwise the derived `definition` binds them: a `rebuild:cv_...`
    job is the fixed input on its dataset and that version, else the input that follows its dataset, as
    any other job is. The version match separates two inputs that fix versions of one
    dataset. None when no input matches."""
    version = (
        waited.mode.removeprefix(REBUILD_MODE_PREFIX)
        if waited.mode.startswith(REBUILD_MODE_PREFIX)
        else None
    )
    if recorded is not None:
        bound = {name: cv for name, cv in recorded.inputs.items() if cv == version}
        return min(bound, default=None)
    inputs = sorted(definition.get("inputs", {}).items())
    follows = [name for name, value in inputs if value == waited.dataset]
    fixed = [
        name for name, value in inputs if value == {"dataset": waited.dataset, "version": version}
    ]
    return next(iter(fixed + follows), None)


def is_period_gone(problem: Mapping[str, object]) -> bool:
    """Whether `problem` is one `period_gone_problem` made."""
    return problem.get("code") == "version_replaced" and problem.get("cause") == PERIOD_GONE_CAUSE


def resolve_build_requests(
    *, dataset_id: str, deps: DefinitionDeps, store: DatasetStore
) -> tuple[StoredDefinition, Sequence[MaterialisationRequest]]:
    """The definition a build of `dataset_id` records and the requests its members build, as
    the module docstring describes. Route 8's estimate reads the same. A unit that would only rename
    the figures is refused to a dataset with no version in `store`. One that has a version is built
    again, and its version warns of the unit (`other_amounts.other_amounts_caution`).

    Raises:
        SpecNotFound: `dataset_id` is not registered.
        DefinitionNotBuildable: as `definition_to_build` and `scope_to_family`.
        RecipeNotDeclaredError: as `refuse_relabelled`.
    """
    with phase("resolve"):
        stored = deps.spec_reader.read_definition(dataset_id)
        if stored is None:
            raise SpecNotFound(id=dataset_id)
        if stored.identity_version != "2":
            served = resolve_served_definition(
                stored, code_index=deps.code_index, registry=deps.registry
            )
            requests = rehydrate_stored(served, deps=deps)
            _refuse_relabelled(served, requests, store=store)
            return served, requests
        requests = rehydrate_stored(definition_to_build(stored), deps=deps)
    _refuse_relabelled(stored, requests, store=store)
    return stored, sharing_years(stored, scope_to_family(stored, requests))


def _refuse_relabelled(
    definition: StoredDefinition,
    requests: Sequence[MaterialisationRequest],
    *,
    store: DatasetStore,
) -> None:
    """`refuse_relabelled` for a dataset with no version but withdrawn ones."""
    try:
        refuse_relabelled(definition, requests)
    except RecipeNotDeclaredError:
        with store.transaction() as tx:
            if v2_versions.has_version(tx, definition.spec_id):
                return
        raise


def _retry_after(headers: Mapping[str, str] | None) -> int | None:
    """The whole seconds of a `Retry-After` header, or `None` without one."""
    for name, value in (headers or {}).items():
        if name.lower() == "retry-after" and value.strip().isdigit():
            return int(value.strip())
    return None


@contextmanager
def _logging_phases(job: Job, *, inline: bool) -> Generator[None]:
    """Time the phases of `job`'s attempt (`timings.phase`) and log one `JOB_PHASE` line for each
    as it ends: `queued` on a first attempt, the wait from the submission to the claim, then each
    named phase, then `total`. Phases can overlap or nest, so only `total` is the attempt's time:
    `build` spans the build and its publication, whose own phases are inside it.
    An input built in a derived job's slot logs lines under the input's job, and is part of the
    derived job's `inputs`. The `total` line also has the attempt's counts, such as
    `sdmx_requests`. An `inline` attempt adds its phases and counts to its request's timings too."""
    request_timings = timings.current.get() if inline else None
    phases = timings.PhaseTimings()
    if job.attempt_count == 1 and job.claimed_at is not None:
        phases.record("queued", (job.claimed_at - job.submitted_at).total_seconds() * 1000)
    started = time.perf_counter()
    try:
        with timings.collecting(phases):
            yield
    finally:
        phases.record("total", (time.perf_counter() - started) * 1000)
        counts: dict[str, Any] = {**phases.count_snapshot()}
        if request_timings is not None:
            for name, n in counts.items():
                request_timings.count(name, n)
        for name, milliseconds in phases.snapshot().items():
            if request_timings is not None and name not in ("queued", "total"):
                request_timings.record(name, milliseconds)
            fields: dict[str, Any] = {
                "job_id": job.id,
                "job_kind": job.kind,
                "dataset": job.dataset,
                "attempt": job.attempt_count,
                "inline": inline,
                "phase": name,
                "duration_ms": round(milliseconds, 1),
            }
            log_event(
                logger, logging.INFO, JOB_PHASE, **(counts if name == "total" else {}), **fields
            )


def run_build_job(
    *,
    job: Job,
    job_store: JobStore,
    deps: DefinitionDeps,
    services: BuildServices,
    inline: bool = False,
    stop: InlineStop | None = None,
) -> None:
    """Builds and publishes the version a claimed `build` job asks for, as the module
    docstring describes, then hands the jobs that wait on it to `BuildServices.dispatch` once
    it has finished (`_dispatch_waiters`). `inline` says route 8 runs the attempt in its
    process, where a derived build past the synchronous budget does not run. An attempt a
    release swap refused its bytes returns its job to the queue. With `stop`, an attempt the
    ledger refuses its bytes calls `stop.hand_off`, and once
    `stop.stopped()` answers true the build stops at its next chunk (`JobProgress`), and an
    attempt that then stops, or raises an error other than a problem a retry cannot clear
    (`_is_refusal`), calls `stop.hand_off` in place of failing the job."""
    try:
        with _logging_phases(job, inline=inline):
            _run_build(
                job=job, job_store=job_store, deps=deps, services=services, inline=inline, stop=stop
            )
    finally:
        _dispatch_waiters(job.id, job_store=job_store, services=services)


def _fail_refused(
    job: Job,
    problem: Mapping[str, object],
    *,
    inputs: Mapping[str, str | None],
    read: Iterable[v2_versions.Version] = (),
    input_read_at: datetime | None = None,
    job_store: JobStore,
    services: BuildServices,
) -> None:
    """Fail `job` with the `problem` that a build over the `inputs` was refused with. Where that is a
    certain fault and `job` builds the `latest` version, the same transaction records the refusal
    beside the head, as of when `job` began to read, or the build of the input that it fails for,
    `input_read_at`, where that was earlier. `read` are the rows of the inputs as the build read
    them. An attempt that has lost the job records nothing. The rebuild that states the head's
    version again is queued where one is due (`staleness.restating_reason`), and a failure to queue
    it is logged, since the next request or daily run queues it."""
    if certain_cause(problem) is None or job.mode != "latest":
        job_store.fail(job.id, attempt=job.attempt_count, problem=problem)
        return
    began = began_reading_at(services.store, job)
    refusal = Refusal(
        problem=problem,
        inputs=inputs,
        activation=current_release().activation,
        read_at=began if input_read_at is None else min(began, input_read_at),
        build_rules=build_rules(inputs),
        input_cautions=cautions_read(read),
    )
    with services.store.transaction() as tx:
        if fail_job(tx, job_id=job.id, attempt=job.attempt_count, problem=problem) is None:
            return
        versions = VersionReads(tx)
        named = versions.many({each for each in inputs.values() if each is not None})
        refusal = replace(refusal, declared=versions.declared_under(named))
        v2_versions.refuse_head(tx, dataset_id=job.dataset, refusal=refusal.document)
        head = versions.head(job.dataset)
        latest = None if head is None else head.dataset.latest_version
        version = versions.get(latest)
        now = v2_versions.database_now(tx)
        if version is None or restating_reason(version, versions=versions, now=now) is None:
            return
    try:
        check, inserted = job_store.create_or_join(
            kind="build",
            dataset=job.dataset,
            mode=rebuild_mode(version.version_id),
            build_rule=job.build_rule,
            estimate=Estimate(rows=0, requests=0),
            inline=False,
            priority="background",
        )
        if inserted:
            _dispatch(check, services=services)
    except Exception:
        logger.exception("Datasets job %r: queueing the check of %s raised", job.id, latest)


def _refused_before(
    job: Job, *, inputs: Mapping[str, str], services: BuildServices
) -> Mapping[str, object] | None:
    """The problem that the build of `job` over `inputs` fails with as an earlier one did, and `None`
    where no refusal stands for them."""
    with services.store.transaction() as tx:
        dataset = v2_versions.get_dataset(tx, job.dataset)
        refusal = None if dataset is None else Refusal.of(dataset)
        if dataset is None or refusal is None or refusal.inputs != inputs:
            return None
        versions = VersionReads(tx)
        read = versions.many({*inputs.values()})
        declared = versions.declared_under(read)
    activation = current_release().activation
    stands = refusal.stands(dataset, activation=activation, declared=declared, read=read)
    return refusal.problem if stands else None


def _run_build(
    *,
    job: Job,
    job_store: JobStore,
    deps: DefinitionDeps,
    services: BuildServices,
    inline: bool,
    stop: InlineStop | None,
) -> None:
    with phase("check_block"), services.store.transaction() as tx:
        if job.mode == "latest":
            # Waits for a mark that is not committed yet, whose time can be before this claim.
            v2_versions.lock_dataset(tx, job.dataset)
        refusal = build_refusal(tx, job.dataset, read_at=job.claimed_at)
        problem = (
            standing_refusal(
                tx,
                job.dataset,
                mode=job.mode,
                build_rule=job.build_rule,
                serving=ServingRelease.of(current_release()),
            )
            if refusal is None
            else refusal.problem
        )
    if problem is not None:
        job_store.fail(job.id, attempt=job.attempt_count, problem=problem)
        return
    recorded: v2_versions.Version | None = None
    if job.mode.startswith(REBUILD_MODE_PREFIX):
        with services.store.transaction() as tx:
            recorded = v2_versions.get_version(tx, job.mode.removeprefix(REBUILD_MODE_PREFIX))
        if recorded is None or recorded.dataset_id != job.dataset:
            job_store.fail(job.id, attempt=job.attempt_count, problem=VERSION_GONE)
            return
    progress = JobProgress(
        job=job, job_store=job_store, stopped=None if stop is None else stop.stopped
    )
    try:
        with progress.writing():
            with phase("read_definition"):
                derived = _build_definition(job.dataset, deps=deps, store=services.store)
            if derived is not None:
                outcome = _derived_outcome(
                    job,
                    derived,
                    recorded=recorded,
                    job_store=job_store,
                    deps=deps,
                    services=services,
                    progress=progress,
                    inline=inline,
                    stop=stop,
                )
                if outcome is None:
                    return
            else:
                outcome = _base_outcome(
                    job,
                    recorded=recorded,
                    deps=deps,
                    services=services,
                    progress=progress,
                )
    except MaterialisationCancelled:
        if stop is not None and stop.stopped():
            logger.info(
                "Datasets job %r: inline attempt %d stopped with its request's wait; handing "
                "it to the worker",
                job.id,
                job.attempt_count,
            )
            stop.hand_off(job)
            return
        logger.warning(
            "Datasets job %r: attempt %d lost the job to another attempt; it stops here",
            job.id,
            job.attempt_count,
        )
        return
    except Exception as exc:
        if stop is not None and stop.stopped() and not _is_refusal(exc):
            # Past its request's wait the attempt's deadline is the likeliest cause: the job
            # goes to the worker, whose run has a deadline of its own.
            logger.warning(
                "Datasets job %r: inline attempt %d raised after its request's wait; handing "
                "it to the worker",
                job.id,
                job.attempt_count,
                exc_info=True,
            )
            stop.hand_off(job)
            return
        if isinstance(exc, MintBackpressure):
            if stop is not None:
                log_event(
                    logger,
                    logging.INFO,
                    LEDGER_HANDED_OFF,
                    job_id=job.id,
                    job_kind=job.kind,
                    ask_bytes=exc.ask_bytes,
                )
                stop.hand_off(job)
                return
            if not exc.for_swap:
                _log_ledger_refused(job, exc)
            elif _defer_refused(job, exc, job_store=job_store, services=services):
                return
        if _kept_after(job, services=services, exc=exc):
            return
        _fail(job, job_store=job_store, store=services.store, exc=exc)
        return
    if isinstance(outcome, Superseded):
        if outcome.version_id is None:
            logger.warning(
                "Datasets job %r: attempt %d was refused before it computed anything, after another "
                "attempt took the job",
                job.id,
                job.attempt_count,
            )
        else:
            logger.warning(
                "Datasets job %r: attempt %d built %s after another attempt took the job; its "
                "files are orphans",
                job.id,
                job.attempt_count,
                outcome.version_id,
            )
    elif isinstance(outcome, Refused):
        logger.info(
            "Datasets job %r: the publication check refused %s (%s)",
            job.id,
            outcome.version_id or "the calculation before it was computed",
            outcome.problem["code"],
        )
    elif outcome.kept:
        _log_kept(job, outcome)
    else:
        logger.info(
            "Datasets job %r: attempt %d published %s",
            job.id,
            job.attempt_count,
            outcome.version_id,
        )
        with phase("dispatch"):
            _dispatch_left(outcome, services=services)


def source_down(exc: Exception) -> bool:
    """Whether `exc` says that a source a build reads failed or did not answer in time."""
    spec = classify_definition_exception(exc)
    return spec is not None and spec.code in ("upstream_error", "deadline_exceeded")


def _kept_after(job: Job, *, services: BuildServices, exc: Exception) -> bool:
    """Whether the job completed with the dataset's stored version after its build raised
    `exc`, as one that repairs a head's place scope does, and one whose source is down
    (`publication.keep_after_failure`). A
    failure to record that is logged, and the job then fails with `exc`'s problem."""
    release = bound_release_or_none()
    try:
        kept = keep_after_failure(
            services.store,
            job=job,
            serving=None if release is None else ServingRelease.of(release),
            source_down=source_down(exc),
        )
    except Exception:
        logger.exception("Datasets job %r: keeping the head after a failed build raised", job.id)
        return False
    if kept is None:
        return False
    _log_kept(job, kept, exc)
    return True


def _log_kept(job: Job, kept: Published, exc: Exception | None = None) -> None:
    logger.warning(
        "Datasets job %r: attempt %d %s; the head %s stays (%s old)",
        job.id,
        job.attempt_count,
        kept.kept_because,
        kept.version_id,
        kept.head_age,
        exc_info=exc,
    )


def _base_outcome(
    job: Job,
    *,
    recorded: v2_versions.Version | None,
    deps: DefinitionDeps,
    services: BuildServices,
    progress: JobProgress,
) -> Publication:
    """Build and publish a base dataset's version, a rebuild under the window end and periods
    `recorded` states."""
    with phase("requests"):
        stored, requests = resolve_build_requests(
            dataset_id=job.dataset, deps=deps, store=services.store
        )
    if recorded is not None and recorded.window_end is not None:
        requests = under_recorded_window(requests, recorded.window_end)
    if recorded is not None and recorded.resolved_periods is not None:
        requests = under_recorded_periods(requests, recorded.resolved_periods)
    with phase("build"):
        return build_and_publish(
            job=job,
            stored=stored,
            requests=requests,
            deps=deps,
            services=services,
            progress=progress,
        )


class InputBuildFailed(Exception):
    """An input's build ended without a version the derived build can read. `problem` is the
    problem the derived job fails with. `dataset_id` is the dataset refused with it, `None` where none
    was. `read_at` is when the refused build of it began to read, `None` where no build ran, so the
    refusal dates from the derived job."""

    def __init__(
        self,
        problem: Mapping[str, object],
        *,
        input_name: str | None = None,
        dataset_id: str | None = None,
        read_at: datetime | None = None,
    ) -> None:
        super().__init__(problem.get("detail"))
        self.problem = problem
        self.input_name = input_name
        self.dataset_id = dataset_id
        self.read_at = read_at


class InputBuilding(Exception):
    """An input's build is live in another caller's hands. The derived job goes back on the
    queue (`LiveJobStore.defer`) and frees its slot."""

    def __init__(self, input_job: str) -> None:
        super().__init__(input_job)
        self.input_job = input_job


def _derived_outcome(
    job: Job,
    definition: Mapping[str, Any],
    *,
    recorded: v2_versions.Version | None,
    job_store: JobStore,
    deps: DefinitionDeps,
    services: BuildServices,
    progress: JobProgress,
    inline: bool,
    stop: InlineStop | None,
) -> Publication | None:
    """Check the tree's cost and the job it waited on, take the input versions, record them
    on the job and build the derived version, as the module docstring describes. The input builds
    run under `stop`, and an attempt that finds an input job live hands `job` off to wait on it
    (`_defer`), stopped or not.
    `None` when the job failed or went back on the queue."""
    if job.waiting_on is not None and not _waited_job_settled(
        job,
        definition=definition,
        recorded=recorded,
        job_store=job_store,
        deps=deps,
        services=services,
        stop=stop,
    ):
        return None
    cost = _inputs_estimate(
        _estimated_inputs(definition, recorded), deps=deps, store=services.store
    )
    # The caller that queues a repair or a refresh does not estimate it.
    progress.estimate(cost.estimate.rows)
    progress.write()
    refused = ceiling_problem(cost.estimate)
    if refused is None and inline and not _within_sync_budget(cost, deps=deps):
        refused = OVER_SYNC_BUDGET
    elif refused is None and not inline and _past_guest_cap(job, cost):
        refused = OVER_GUEST_CAP
    if refused is not None:
        job_store.fail(job.id, attempt=job.attempt_count, problem=refused)
        return None
    try:
        with phase("inputs"):
            if recorded is not None:
                versions = _recorded_versions(
                    definition,
                    recorded,
                    job=job,
                    job_store=job_store,
                    deps=deps,
                    services=services,
                    stop=stop,
                )
            else:
                versions = input_versions(
                    definition,
                    job=job,
                    job_store=job_store,
                    deps=deps,
                    services=services,
                    stop=stop,
                )
    except InputBuildFailed as failed:
        problem = failed.problem
        if is_period_gone(problem):
            problem = derived_period_gone_problem(problem, input_name=failed.input_name)
        if failed.dataset_id is not None:
            problem = _of_the_input(
                problem,
                input_name=failed.input_name,
                dataset_id=failed.dataset_id,
                deps=deps,
                services=services,
            )
        if failed.input_name is None:
            job_store.fail(job.id, attempt=job.attempt_count, problem=problem)
            return None
        _fail_refused(
            job,
            problem,
            inputs={failed.input_name: None},
            input_read_at=failed.read_at,
            job_store=job_store,
            services=services,
        )
        return None
    except InputBuilding as building:
        if stop is None:
            progress.raise_if_cancelled()
        _defer(job, building.input_job, job_store=job_store, services=services, stop=stop)
        return None
    inputs_recorded = {name: version.version_id for name, version in versions.items()}
    if job_store.record_inputs(job.id, attempt=job.attempt_count, inputs=inputs_recorded) is None:
        return None
    if recorded is None:
        problem = _refused_before(job, inputs=inputs_recorded, services=services)
        if problem is not None:
            job_store.fail(job.id, attempt=job.attempt_count, problem=problem)
            return None

    stored_inputs = StoredInputs(
        store=services.store, code_index=deps.code_index, definitions={job.dataset: definition}
    )

    def build(stored_fault: AnalysisRefused | None = None) -> Publication:
        with phase("build"):
            return build_derived(
                job=job,
                definition=definition,
                versions=versions,
                recorded=Recorded.of(recorded),
                stored_inputs=stored_inputs,
                deps=deps,
                services=services,
                progress=progress,
                stored_fault=stored_fault,
            )

    try:
        if recorded is not None:
            ended = _ended_as_stored(
                job,
                recorded,
                versions=versions,
                stored_inputs=stored_inputs,
                deps=deps,
                services=services,
                progress=progress,
            )
            if ended is not None:
                return ended
        try:
            return build()
        except AnalysisRefused as refused:
            if recorded is None or refused.code.value not in STORED_FAULTS:
                raise
            # A version that exists is given again, with a warning of what is wrong with it.
            return build(refused)
    except SharedAmountsRefused as refused:
        logger.warning(
            "Datasets job %r of %s: a step counts amounts twice: %s", job.id, job.dataset, refused
        )
        _fail_refused(
            job,
            refused.problem,
            inputs=inputs_recorded,
            read=map(stored_inputs.version, inputs_recorded.values()),
            job_store=job_store,
            services=services,
        )
        return None
    except AnalysisRefused as refused:
        if refused.code is RefusalCode.OP_SPEC_INVALID and not (
            isinstance(refused, PeriodReversed) or none_left(refused)
        ):
            # The definition's steps passed `check_steps` when it was stored, so the call the
            # build made of them is at fault.
            raise
        lines = stored_inputs.lines(versions)
        held = stored_inputs.held_at_one_date(versions)
        if refused.code is RefusalCode.PLACE_LEVELS_MIXED and refused.verb == "rank":
            raise DefinitionNotBuildable(
                levels_mixed_detail(
                    refused.refusal, verb=refused.verb, lines=lines, labels=_labels(deps)
                )
            ) from refused
        logger.warning(
            "Datasets job %r of %s: a step refuses its data: %s", job.id, job.dataset, refused
        )
        _fail_refused(
            job,
            step_refused_problem(
                refused,
                definition=definition,
                lines=lines,
                labels=_labels(deps),
                at_one_date=held,
            ),
            inputs=inputs_recorded,
            read=map(stored_inputs.version, inputs_recorded.values()),
            job_store=job_store,
            services=services,
        )
        return None
    except InputUnreadable:
        withdrawn = _withdrawn_input(versions, job=job, store=services.store)
        if withdrawn is None:
            raise
        job_store.fail(job.id, attempt=job.attempt_count, problem=withdrawn)
        return None


def _ended_as_stored(
    job: Job,
    recorded: v2_versions.Version,
    *,
    versions: Mapping[str, InputVersion],
    stored_inputs: StoredInputs,
    deps: DefinitionDeps,
    services: BuildServices,
    progress: JobProgress,
) -> Publication | None:
    """The end of `job`, a rebuild of `recorded` whose input `versions` were taken, with the version
    as it is stored (`publication.finish_as_stored`), where one under it could not be stated again
    and it has nothing to state itself. `None` where the version is to be computed, as one is that
    lost a file or that a row an operator named refuses.

    Raises:
        InputUnreadable: A version under `recorded` has no row.
    """
    with services.store.transaction() as tx:
        if not held_by_one_under(recorded, versions=VersionReads(tx, (recorded,))):
            return None
    if lost_files(services.store, services.reads, recorded.version_id) is not None:
        return None
    read_at = began_reading_at(services.store, job)
    named, checked = named_row(
        versions, read_at=read_at, stored_inputs=stored_inputs, deps=deps, services=services
    )
    if named is not None:
        return None
    # A write after the job has ended would find that another attempt took it.
    progress.stop()
    ended = finish_as_stored(
        services.store,
        job=job,
        version_id=recorded.version_id,
        rows_checked=checked,
        read_at=read_at,
    )
    if ended is None:
        progress.start()
    return ended


def _past_guest_cap(job: Job, cost: TreeEstimate) -> bool:
    """Whether `job` was started for an anonymous caller (`jobs.guest_options`) and its inputs now cost
    more than that caller may build, or an amount not known: an input that went stale or
    expired after route 8 read the price is built again here."""
    return started_for_guest(job.options) and (
        cost.uncounted or limit_problem(cost.estimate, tier=ANONYMOUS_TIER) is not None
    )


def _within_sync_budget(cost: TreeEstimate, *, deps: DefinitionDeps) -> bool:
    """Whether a tree of `cost` runs inline: every row counted and within the synchronous
    budget of the settings the run reads."""
    return not cost.uncounted and within_sync_budget(
        cost.estimate,
        sync_budget_rows=deps.settings.sync_budget_rows,
        sync_budget_requests=deps.settings.sync_budget_requests,
    )


def _estimated_inputs(
    definition: Mapping[str, Any], recorded: v2_versions.Version | None
) -> Mapping[str, Any]:
    """The inputs a derived build's cost is counted over: the definition's, or for a
    `rebuild:cv_...` job each input version `recorded` names, as a fixed input."""
    if recorded is None:
        return definition["inputs"]
    return {name: {"version": cv} for name, cv in recorded.inputs.items()}


def _of_the_input(
    problem: Mapping[str, object],
    *,
    input_name: str | None,
    dataset_id: str,
    deps: DefinitionDeps,
    services: BuildServices,
) -> Mapping[str, object]:
    """`problem` of the job that built `dataset_id`, the input `input_name`, for the job that reads
    it. One that points into the input's definition points at the input here, or nowhere where it has
    no one name. One about a step of the input names the dataset of that step, in `params` by its id
    and in the detail by what it measures, and each reader above passes that on as it is."""
    pointer = str(problem.get("pointer") or "")
    if not pointer.startswith("/derive/"):
        return problem
    at = {} if input_name is None else {"pointer": f"/derive/inputs/{input_name}"}
    told = {key: value for key, value in problem.items() if key != "pointer"} | at
    params = dict(cast("Mapping[str, Any]", problem.get("params") or {}))
    if others := params.get("others"):
        params["others"] = [
            {key: value for key, value in each.items() if key != "pointer"} | at for each in others
        ]
    if pointer.startswith("/derive/steps/"):
        params["dataset"] = dataset_id
        measure = _measure_name(dataset_id, deps=deps, services=services)
        told["detail"] = of_an_input(str(problem["detail"]), measure)
    return {**told, "params": params} if params else told


def _measure_name(dataset_id: str, *, deps: DefinitionDeps, services: BuildServices) -> str | None:
    """What the dataset measures by its definition, `None` where that cannot be read."""

    def definition_of(each: str) -> Mapping[str, Any]:
        with services.store.transaction() as tx:
            _, stored = read_stored_definitions(tx, [each])
        return json.loads(stored[each].identity_bytes)

    try:
        return dataset_measure(dataset_id, definition_of=definition_of, index=deps.code_index)
    except Exception:
        logger.warning("Datasets: no name for what %s measures", dataset_id, exc_info=True)
        return None


def _waited_job_settled(
    job: Job,
    *,
    definition: Mapping[str, Any],
    recorded: v2_versions.Version | None,
    job_store: JobStore,
    deps: DefinitionDeps,
    services: BuildServices,
    stop: InlineStop | None,
) -> bool:
    """Whether the attempt of `job`, resumed while it waits on `job.waiting_on`, goes on. A
    failed waited job fails `job` with its problem, naming the input it built
    (`_input_named_for`), and a live one defers `job` again, and both answer `False`. A
    succeeded or absent one answers `True`, and so does one that failed to check the amounts of
    an unexpired version again, which `job` reads as it stands."""
    assert job.waiting_on is not None
    waited = job_store.get(job.waiting_on)
    if waited is None or waited.status == "succeeded":
        return True
    if waited.status == "failed":
        problem = problem_for(waited, job.caller) or INTERNAL_ERROR
        if waited.mode.startswith(REBUILD_MODE_PREFIX):
            with services.store.transaction() as tx:
                row = v2_versions.get_version(tx, waited.mode.removeprefix(REBUILD_MODE_PREFIX))
                if row is not None and not _expired(row, now=v2_versions.database_now(tx)):
                    return True
        if is_period_gone(problem):
            problem = derived_period_gone_problem(
                problem, input_name=_input_named_for(definition, waited, recorded)
            )
        name = _input_named_for(definition, waited, recorded)
        problem = _of_the_input(
            problem, input_name=name, dataset_id=waited.dataset, deps=deps, services=services
        )
        if name is None:
            job_store.fail(job.id, attempt=job.attempt_count, problem=problem)
            return False
        _fail_refused(
            job,
            problem,
            inputs={name: None},
            input_read_at=waited.claimed_at,
            job_store=job_store,
            services=services,
        )
        return False
    _defer(job, waited.id, job_store=job_store, services=services, stop=stop)
    return False


def _defer(
    job: Job,
    input_job: str,
    *,
    job_store: JobStore,
    services: BuildServices,
    stop: InlineStop | None,
) -> None:
    """Put `job` back on the queue waiting on `input_job`: an inline attempt through
    `stop.hand_off`, which gives the job its caller's queue and holds it to the caps of a
    worker insert, and a worker's through `LiveJobStore.defer`, which dispatches it at once when
    `input_job` finished before the deferral committed, since that finish did not find a
    waiter."""
    logger.info(
        "Datasets job %r: input job %r is building; the job goes back on the queue",
        job.id,
        input_job,
    )
    if stop is not None:
        stop.hand_off(job, waiting_on=input_job)
        return
    deferred = job_store.defer(job.id, attempt=job.attempt_count, waiting_on=input_job)
    if deferred is not None and wait_over(input_job, job_store=job_store):
        _dispatch(deferred, services=services)


def wait_over(input_job: str, *, job_store: JobStore) -> bool:
    """Whether the job `input_job` that another waits on has finished or has no row. A caller
    asks after the wait has committed, so a finish that found no waiter is seen here."""
    waited = job_store.get(input_job)
    return waited is None or waited.status in ("succeeded", "failed")


def _log_ledger_refused(job: Job, exc: MintBackpressure) -> None:
    """Log one `LEDGER_REFUSED` line for a worker attempt the ledger had no room for, with the
    job's id and kind and the bytes it asked."""
    log_event(
        logger,
        logging.WARNING,
        LEDGER_REFUSED,
        job_id=job.id,
        job_kind=job.kind,
        ask_bytes=exc.ask_bytes,
    )


def _defer_refused(
    job: Job, exc: MintBackpressure, *, job_store: JobStore, services: BuildServices
) -> bool:
    """Put `job`, whose worker attempt was refused its ledger bytes, back on the
    queue with no attempt used, waiting on no job (`LiveJobStore.defer`), and dispatch it, at
    once after a swap and `NO_ROOM_WAIT_SECONDS` ahead for want of room. The worker's
    delivery waits for a running swap before it claims, so a job that a swap refused meets the
    release the swap serves. `False`, with the job left running for its caller to fail, once
    the job has `SWAP_DEFERRALS_FLAGGED` such deferrals and `SWAP_WAIT_LIMIT` has passed since
    the first: each deferral starts the
    operation deadline again, so nothing else ends a job that is refused each time. Only a
    refusal for a swap logs `SWAP_DEFERRED`."""
    since = job.swap_deferred_since
    ended = (
        since is not None
        and job.swap_deferrals >= SWAP_DEFERRALS_FLAGGED
        and job.read_at - since >= SWAP_WAIT_LIMIT
    )
    deferrals = job.swap_deferrals if ended else job.swap_deferrals + 1
    if exc.for_swap:
        log_event(
            logger,
            logging.WARNING if ended or deferrals >= SWAP_DEFERRALS_FLAGGED else logging.INFO,
            SWAP_DEFERRED,
            job_id=job.id,
            job_kind=job.kind,
            deferrals=deferrals,
            ended=ended,
        )
    if ended:
        return False
    deferred = job_store.defer(job.id, attempt=job.attempt_count, waiting_on=None, for_swap=True)
    if deferred is not None:
        _dispatch(
            deferred,
            services=services,
            delay_seconds=0 if exc.for_swap else NO_ROOM_WAIT_SECONDS,
        )
    return True


def _withdrawn_input(
    versions: Mapping[str, InputVersion], *, job: Job, store: DatasetStore
) -> Mapping[str, object] | None:
    """The problem of the first input version, by name, that is withdrawn (`_input_refusal`), or
    `None`."""
    with store.transaction() as tx:
        for _, version in sorted(versions.items()):
            if (problem := _input_refusal(tx, version.version_id, job=job)) is not None:
                return problem
    return None


def _input_refusal(tx: Transaction, version_id: str, *, job: Job) -> Mapping[str, object] | None:
    """The `410` that `job` fails with for its input `version_id`, or `None` where that is not
    withdrawn. The block its takedown put on the dataset of `job` answers in its place
    (`admission.build_refusal`)."""
    if v2_versions.get_withdrawal(tx, version_id) is None:
        return None
    refusal = build_refusal(tx, job.dataset, version_id=version_id, read_at=job.claimed_at)
    return None if refusal is None else refusal.problem


def _recorded_versions(
    definition: Mapping[str, Any],
    recorded: v2_versions.Version,
    *,
    job: Job,
    job_store: JobStore,
    deps: DefinitionDeps,
    services: BuildServices,
    stop: InlineStop | None,
) -> dict[str, InputVersion]:
    """The input versions that `recorded`, a version of the derived `definition`, names, each taken as
    a fixed input of the dataset its row records (`_fixed_version`), so an expired one is rebuilt
    under `stop`.

    Raises:
        InputBuildFailed: An input's row is gone, its rebuild failed or returned another
            `cv_`.
        InputBuilding: As `_input_build`.
    """
    with services.store.transaction() as tx:
        rows = {name: v2_versions.get_version(tx, cv) for name, cv in recorded.inputs.items()}
    inputs = _estimated_inputs(definition, recorded)
    versions: dict[str, InputVersion] = {}
    for name, row in sorted(rows.items()):
        if row is None:
            raise InputBuildFailed(VERSION_GONE)
        try:
            versions[name] = _fixed_version(
                name,
                {**inputs[name], "dataset": row.dataset_id},
                job=job,
                job_store=job_store,
                deps=deps,
                services=services,
                stop=stop,
            )
        except InputBuildFailed as failed:
            failed.input_name = name
            raise
    return versions


def input_versions(
    definition: Mapping[str, Any],
    *,
    job: Job,
    job_store: JobStore,
    deps: DefinitionDeps,
    services: BuildServices,
    stop: InlineStop | None,
) -> dict[str, InputVersion]:
    """The version of every input of the canonical derived `definition` a build of `job` reads,
    each input built first where the module docstring says, under `stop`.

    Raises:
        InputBuildFailed: An input's build failed, or a fixed input rebuilt to another `cv_`.
    """
    versions: dict[str, InputVersion] = {}
    for name, value in sorted(definition["inputs"].items()):
        try:
            if isinstance(value, str):
                versions[name] = _followed_version(
                    value, job=job, job_store=job_store, deps=deps, services=services, stop=stop
                )
            else:
                versions[name] = _fixed_version(
                    name,
                    value,
                    job=job,
                    job_store=job_store,
                    deps=deps,
                    services=services,
                    stop=stop,
                )
        except InputBuildFailed as failed:
            failed.input_name = name
            raise
    return versions


def _expired(row: v2_versions.Version, *, now: datetime) -> bool:
    return row.expires_at is not None and row.expires_at <= now


def _check_due(version_id: str, *, store: DatasetStore) -> bool:
    """Whether the version `version_id`, which an input is fixed to, is stated again before a
    calculation reads it (`staleness.restating_reason`). Each input is asked at its turn, since the
    rebuild of the one before can state again a version that both have under them."""
    with store.transaction() as tx:
        versions, now = VersionReads(tx, statements=True), v2_versions.database_now(tx)
        return any(
            restating_reason(row, versions=versions, now=now) is not None
            for row in versions.many({version_id})
        )


def _latest_to_read(
    dataset_id: str, *, store: DatasetStore
) -> tuple[v2_versions.Version | None, str | None, InputBuildFailed | None]:
    """The latest version of `dataset_id`, the mode of the build that a calculation following the
    dataset runs first, and why the calculation fails in its place. The mode is `None` where no build
    runs, and `latest` when it asks for a new version. The calculation fails where the version does
    not answer and no `latest` build is due, so a request for the dataset is refused too."""
    serving = ServingRelease.of(current_release())
    with store.transaction() as tx:
        head = v2_versions.get_head(tx, dataset_id)
        if head is None or head.dataset.latest_version is None:
            return None, "latest", None
        judged = judge(tx, head, serving=serving, now=v2_versions.database_now(tx))
    if not judged.answers:
        if judged.due == "latest" or judged.problem is None:
            return judged.version, "latest", None
        # The problem holds now, whenever the build that met it read. The calculation's refusal
        # dates from its own job, so a mark on the calculation alone is spent by one job.
        return judged.version, None, InputBuildFailed(judged.problem, dataset_id=dataset_id)
    # A first check that is queued makes no build due, and a calculation waits for it.
    waits = rebuild_mode(judged.version.version_id) if judged.version and judged.check else None
    return judged.version, judged.due or waits, None


def _followed_version(
    dataset_id: str,
    *,
    job: Job,
    job_store: JobStore,
    deps: DefinitionDeps,
    services: BuildServices,
    stop: InlineStop | None,
) -> InputVersion:
    latest, mode, failed = _latest_to_read(dataset_id, store=services.store)
    if failed is not None:
        raise failed
    build = partial(
        _input_build,
        dataset_id,
        job=job,
        job_store=job_store,
        deps=deps,
        services=services,
        stop=stop,
    )
    if latest is not None and mode != "latest":
        return _as_it_stands(latest, check=mode is not None, build=build, store=services.store)
    return InputVersion(dataset_id=dataset_id, version_id=build(mode="latest"))


def _as_it_stands(
    row: v2_versions.Version, *, check: bool, build: Callable[..., str], store: DatasetStore
) -> InputVersion:
    """The unexpired `row` as an input, after the rebuild that states it again where `check` asks
    for one. `build` is `_input_build` for its dataset. The rebuild records how it ended on the
    version itself, so nothing else of its end matters here.

    Raises:
        InputBuilding: As `_input_build`.
    """
    if check:
        with suppress(InputBuildFailed):
            build(mode=rebuild_mode(row.version_id), recorded=row, uncharged=True)
        with store.transaction() as tx:
            row = v2_versions.get_version(tx, row.version_id) or row
    return InputVersion(
        dataset_id=row.dataset_id, version_id=row.version_id, unchecked=checked_before(row)
    )


def _fixed_version(
    name: str,
    value: Mapping[str, Any],
    *,
    job: Job,
    job_store: JobStore,
    deps: DefinitionDeps,
    services: BuildServices,
    stop: InlineStop | None,
) -> InputVersion:
    """The version that the input `name` is fixed to by `value`, rebuilt first where it has expired
    or is to be stated again (`_check_due`)."""
    dataset_id, version_id = value["dataset"], value["version"]
    with services.store.transaction() as tx:
        if (problem := _input_refusal(tx, version_id, job=job)) is not None:
            raise InputBuildFailed(problem)
        row = v2_versions.get_version(tx, version_id)
        if row is None or row.dataset_id != dataset_id:
            raise InputBuildFailed(VERSION_GONE)
        expired = _expired(row, now=v2_versions.database_now(tx))
    build = partial(
        _input_build,
        dataset_id,
        job=job,
        job_store=job_store,
        deps=deps,
        services=services,
        stop=stop,
    )
    if not expired:
        check = _check_due(version_id, store=services.store)
        return _as_it_stands(row, check=check, build=build, store=services.store)
    rebuilt = build(mode=rebuild_mode(version_id), recorded=row)
    if rebuilt != version_id:
        raise InputBuildFailed(
            {
                "status": 410,
                "code": "version_expired",
                "action": "fix",
                "detail": (
                    f"Input {name}'s version {version_id} expired, and its rebuild returned "
                    f"{rebuilt}. Fix the input to that version, or let it follow its dataset."
                ),
                "next": [
                    {
                        "method": "GET",
                        "href": f"/v2/datasets/{dataset_id}/versions/{rebuilt}",
                    }
                ],
            }
        )
    return InputVersion(dataset_id=dataset_id, version_id=version_id)


def _input_build(
    dataset_id: str,
    *,
    mode: str,
    job: Job,
    job_store: JobStore,
    deps: DefinitionDeps,
    services: BuildServices,
    stop: InlineStop | None,
    recorded: v2_versions.Version | None = None,
    uncharged: bool = False,
) -> str:
    """The `cv_` the build of `dataset_id` in `mode` returns. A job this call inserts runs here,
    in the derived job's slot, under the derived attempt's `stop`, so it hands its own job off
    when that stops it. An `uncharged` one names no caller, and since no cost the attempt was admitted
    by counts it, an inline attempt hands it off at once past the synchronous budget.

    Raises:
        InputBuildFailed: The build failed.
        InputBuilding: Another caller's build of the input is live, or the input's build
            waits on one.
    """
    cost = tree_estimate(dataset_id, deps=deps, store=services.store, recorded=recorded)
    input_job, inserted = job_store.create_or_join(
        kind="build",
        dataset=dataset_id,
        mode=mode,
        build_rule=job.build_rule,
        estimate=cost.estimate,
        inline=True,
        priority=job.priority,
        caller=None if uncharged else job.caller,
        options={} if uncharged else job.options,
    )
    if inserted and input_job.state == "running":
        if uncharged and stop is not None and not _within_sync_budget(cost, deps=deps):
            stop.hand_off(input_job)
            raise InputBuilding(input_job.id)
        run_build_job(job=input_job, job_store=job_store, deps=deps, services=services, stop=stop)
        current = job_store.get(input_job.id)
        assert current is not None
    else:
        current = input_job
    if current.status == "succeeded" and current.result_version is not None:
        return current.result_version
    if current.status == "failed":
        raise InputBuildFailed(
            problem_for(current, job.caller) or INTERNAL_ERROR,
            dataset_id=current.dataset,
            read_at=current.claimed_at,
        )
    if inserted and input_job.state == "pending" and services.dispatch is not None:
        # A foreground join that raised a queued background build dispatches it.
        services.dispatch(current)
    raise InputBuilding(current.id)


def _build_definition(
    dataset_id: str, *, deps: DefinitionDeps, store: DatasetStore
) -> dict[str, Any] | None:
    """The derived definition with the same input targets for admission and execution."""
    derived = derived_definition(deps.spec_reader.read_definition(dataset_id))
    if derived is None:
        return None
    with store.transaction() as tx:
        return {**derived, "inputs": resolved_inputs(tx, derived["inputs"])}


def tree_estimate(
    dataset_id: str,
    *,
    deps: DefinitionDeps,
    store: DatasetStore,
    recorded: v2_versions.Version | None = None,
) -> TreeEstimate:
    """The cost route 8 admits a build of `dataset_id` by, as the module docstring describes.
    For a rebuild of `recorded`, a derived dataset's cost is counted over the input versions
    `recorded` names, as the worker's recheck counts it. Runs under the request scope or the
    worker's bound release.

    Raises:
        As `resolve_build_requests`.
    """
    derived = _build_definition(dataset_id, deps=deps, store=store)
    if derived is None:
        stored, requests = resolve_build_requests(dataset_id=dataset_id, deps=deps, store=store)
        query = definition_to_build(stored)
        return TreeEstimate(
            sync_estimate(
                requests,
                index=deps.coverage.snapshot().index,
                member_concurrency=deps.member_concurrency,
                composite=identity_composite(
                    MemberQuery(query.identity), code_index=deps.code_index
                ),
            )
        )
    return _inputs_estimate(_estimated_inputs(derived, recorded), deps=deps, store=store)


def input_builds(
    dataset_id: str, *, mode: str, deps: DefinitionDeps, store: DatasetStore
) -> set[tuple[str, str]]:
    """The dataset and mode of each build that the job of `dataset_id` in `mode` may wait on,
    through nested derived inputs: that of a followed input (`_latest_to_read`), and the rebuild of a
    fixed input that has expired or is to be stated again (`staleness.restating_reason`). An input
    read as it stands adds nothing. Empty for a base dataset, and for
    the rebuild of a version with no row."""
    recorded: v2_versions.Version | None = None
    if mode.startswith(REBUILD_MODE_PREFIX):
        with store.transaction() as tx:
            recorded = v2_versions.get_version(tx, mode.removeprefix(REBUILD_MODE_PREFIX))
        if recorded is None:
            return set()
    found: set[tuple[str, str]] = set()
    followed: set[str] = set()

    def walk(dataset_id: str, recorded: v2_versions.Version | None) -> None:
        derived = _build_definition(dataset_id, deps=deps, store=store)
        if derived is None:
            return
        inputs = _estimated_inputs(derived, recorded).values()
        builds: list[tuple[str, str, v2_versions.Version | None]] = []
        for value in {each for each in inputs if isinstance(each, str)} - followed:
            followed.add(value)
            latest, mode, _ = _latest_to_read(value, store=store)
            if mode is not None:
                builds.append((value, mode, None if mode == "latest" else latest))
        if fixed := {each["version"] for each in inputs if not isinstance(each, str)}:
            with store.transaction() as tx:
                versions, now = VersionReads(tx, statements=True), v2_versions.database_now(tx)
                builds += [
                    (row.dataset_id, rebuild_mode(row.version_id), row)
                    for row in versions.many(fixed)
                    if _expired(row, now=now)
                    or restating_reason(row, versions=versions, now=now) is not None
                ]
        for input_id, mode, row in builds:
            if (input_id, mode) not in found:
                found.add((input_id, mode))
                walk(input_id, row)

    walk(dataset_id, recorded)
    return found


def _inputs_estimate(
    inputs: Mapping[str, Any], *, deps: DefinitionDeps, store: DatasetStore
) -> TreeEstimate:
    """The summed cost of a derived build's `inputs`: each a followed dataset id, or a fixed
    input naming its `version` and, from a definition, its `dataset`."""
    rows = requests = 0
    uncounted = False
    fixed: list[tuple[str, str | None]] = []
    # Aliases can resolve to the same dataset. Price its tree once and charge each use.
    followed: dict[str, TreeEstimate] = {}
    for value in inputs.values():
        if isinstance(value, str):
            if value not in followed:
                followed[value] = tree_estimate(value, deps=deps, store=store)
            inner = followed[value]
            rows += inner.estimate.rows
            requests += inner.estimate.requests
            uncounted |= inner.uncounted
        else:
            fixed.append((value["version"], value.get("dataset")))
    if fixed:
        with store.transaction() as tx:
            now = v2_versions.database_now(tx)
            found = {version_id: v2_versions.get_version(tx, version_id) for version_id, _ in fixed}
    # Every input counts, two naming one version included: the build reads each.
    for version_id, dataset_id in sorted(fixed, key=lambda pair: pair[0]):
        row = found[version_id]
        if row is None or (dataset_id is not None and row.dataset_id != dataset_id):
            uncounted = True
            continue
        stored_rows = _stored_rows(row)
        if not _expired(row, now=now):
            # Another check of its amounts is not the caller's to pay for (`_input_build`).
            if stored_rows is None:
                uncounted = True
            else:
                rows += stored_rows
            continue
        rebuild = tree_estimate(row.dataset_id, deps=deps, store=store, recorded=row)
        rows += max(stored_rows or 0, rebuild.estimate.rows)
        requests += rebuild.estimate.requests
        uncounted |= rebuild.uncounted
    return TreeEstimate(Estimate(rows=rows, requests=requests), uncounted=uncounted)


def _stored_rows(version: v2_versions.Version) -> int | None:
    """The rows `version`'s facts record (`facts["coverage"]["rows"]`), `None` when they
    record none."""
    coverage = version.facts.get("coverage")
    rows = coverage.get("rows") if isinstance(coverage, Mapping) else None
    return rows if type(rows) is int else None


def _dispatch_waiters(job_id: str, *, job_store: JobStore, services: BuildServices) -> None:
    """Hand each job that waits on the job `job_id` to `BuildServices.dispatch`
    (`dispatch.dispatch_waiters`) once that job has succeeded or failed. A job still live, such
    as one that deferred itself or lost its attempt, leaves its waiters as they are. A failed
    read is logged and leaves the waiters to the `recover` task."""
    if services.dispatch is None:
        return
    try:
        finished = job_store.get(job_id)
    except Exception:
        logger.warning(
            "Datasets job %r: reading it failed; the recover task dispatches its waiters",
            job_id,
            exc_info=True,
        )
        return
    if finished is None or finished.status not in ("succeeded", "failed"):
        return
    dispatch_waiters(job_id, job_store=job_store, dispatch=services.dispatch)


def _dispatch(job: Job, *, services: BuildServices, delay_seconds: int = 0) -> None:
    """Hand `job` to `BuildServices.dispatch`, to run `delay_seconds` ahead. A failure is
    logged and leaves the job to the `recover` task."""
    if services.dispatch is None:
        return
    try:
        services.dispatch(job, delay_seconds=delay_seconds)
    except Exception:
        logger.warning(
            "Datasets job %r: dispatching the deferred job failed; the recover task dispatches it",
            job.id,
            exc_info=True,
        )


def _dispatch_left(published: Published, *, services: BuildServices) -> None:
    """Create the task of each file job and of the pass jobs the publication left, at most
    `LEFT_DISPATCHES` side by side, and return once every create has ended, since an inline attempt
    has CPU only while its request is open. Each create borrows a store connection to record its
    dispatch, so the cap keeps builds that end together from taking the whole pool, 10 connections
    by default. A failure is logged and leaves the job to the `recover` task."""
    dispatch = services.dispatch
    left = [
        job
        for job in (*published.file_jobs, published.pass_job, published.component_pass_job)
        if job is not None
    ]
    if dispatch is None or not left:
        return

    def create(left_job: Job) -> None:
        try:
            dispatch(left_job)
        except Exception:
            logger.warning(
                "Datasets job %r: dispatching %s job %r failed; the recover task dispatches it",
                published.job.id,
                left_job.kind,
                left_job.id,
                exc_info=True,
            )

    with ContextCarryingExecutor(
        max_workers=min(len(left), LEFT_DISPATCHES), thread_name_prefix="dispatch-left"
    ) as creates:
        for left_job in left:
            try:
                creates.submit(create, left_job)
            except RuntimeError:  # No thread can start, so this one creates it.
                create(left_job)


def licence_problem(sources: list[tuple[str, str]]) -> Mapping[str, object]:
    """The problem of a bundle refused for the deny-listed `sources`, each with its reason."""
    named = ", ".join(f"{ref} ({reason})" for ref, reason in sources)
    return {
        "status": 403,
        "code": "licence_not_redistributable",
        "action": "stop",
        "detail": f"The licence of {named} does not allow redistribution, so this version has "
        "no bundle.",
    }


def restricted_version_sources(store: DatasetStore, version_id: str) -> list[tuple[str, str]]:
    """The sources of `version_id` on the licence deny-list, each with its reason."""
    with store.transaction() as tx:
        sources = v2_versions.version_sources(tx, version_id)
    restricted = restricted_sources()
    return [(s.source, restricted[s.source]) for s in sources if s.source in restricted]


def run_file_job(
    *, job: Job, job_store: JobStore, deps: DefinitionDeps, services: BuildServices
) -> None:
    """Prepares and records the file a claimed `xlsx` or `bundle` job asks for, as the
    module docstring describes. A job a release swap refused its bytes goes back on the queue,
    or fails once swaps have refused it for `SWAP_WAIT_LIMIT`. So does one that found no room in
    the ledger within its wait, which leaves the worker to other jobs for `NO_ROOM_WAIT_SECONDS`."""
    try:
        with _logging_phases(job, inline=False):
            _run_file(job=job, job_store=job_store, deps=deps, services=services)
    except MintBackpressure as exc:
        if not exc.for_swap:
            _log_ledger_refused(job, exc)
        if not _defer_refused(job, exc, job_store=job_store, services=services):
            _fail(job, job_store=job_store, store=services.store, exc=exc)


def _run_file(
    *, job: Job, job_store: JobStore, deps: DefinitionDeps, services: BuildServices
) -> None:
    kind: FileKind = "xlsx" if job.kind == "xlsx" else "bundle"
    version_id = job.file_version
    version: v2_versions.AnsweredVersion | None = None
    withdrawn: Mapping[str, object] | None = None
    if version_id is not None:
        with services.store.transaction() as tx:
            if (withdrawal := v2_versions.get_withdrawal(tx, version_id)) is not None:
                withdrawn = job_withdrawal_problem(tx, withdrawal, subject=version_id)
            version = v2_versions.get_answered_version(tx, version_id)
    if withdrawn is not None:
        job_store.fail(job.id, attempt=job.attempt_count, problem=withdrawn)
        return
    if version is None or version.dataset_id != job.dataset:
        job_store.fail(job.id, attempt=job.attempt_count, problem=FILE_VERSION_GONE)
        return
    if not v2_versions.can_make(version.files, kind):
        job_store.fail(job.id, attempt=job.attempt_count, problem=_cannot_make(version, kind))
        return
    if set(_KIND_INPUTS[kind]) - set(version.files):
        job_store.fail(job.id, attempt=job.attempt_count, problem=_inputs_pending(version, kind))
        return
    if kind == "bundle" and (
        listed := restricted_version_sources(services.store, version.version_id)
    ):
        job_store.fail(job.id, attempt=job.attempt_count, problem=licence_problem(listed))
        return
    files = _StoredFiles(services, version)
    charge = pricing.build(deps.settings.materialise_build_charge_bytes)
    if kind == "xlsx":
        rows = xlsx_rows(version, files)
        try:
            if rows > later_files.XLSX_MAX_ROWS:
                raise FileRefused(too_many_rows(version, rows=rows))
            try:
                charge = pricing.xlsx_file(
                    deps.settings.materialise_build_charge_bytes,
                    parquet_bytes=version.files["data"].bytes,
                    csv_bytes=version.files["csv"].bytes,
                    ledger=deps.materialise_ledger,
                )
            except CapacityOverCeiling as over:
                raise FileRefused(too_many_bytes(version)) from over
        except FileRefused as refused:
            job_store.fail(job.id, attempt=job.attempt_count, problem=refused.problem)
            return
    progress = JobProgress(job=job, job_store=job_store)
    with (
        progress.writing(),
        bounded_materialise_slot(
            deps.materialise_ledger,
            charge=charge,
            wait_seconds=deps.settings.materialise_wait_seconds,
            deadline=deps.deadline,
        ),
    ):
        inputs = None
        if kind == "bundle":
            definition = deps.spec_reader.read_definition(version.dataset_id)
            if definition is None:
                job_store.fail(job.id, attempt=job.attempt_count, problem=FILE_VERSION_GONE)
                return
            with services.store.transaction() as tx:
                data_built_at = v2_versions.data_built_at(tx, version)
                recorded_sources = v2_versions.recorded_sources(tx, version.version_id)
            inputs = BundleInputs(
                definition=definition,
                site_url=services.site_url or PublicSiteSettings().public_site_url,
                data_built_at=data_built_at,
                set_aside=version.set_aside,
                recorded_sources=recorded_sources,
            )
        try:
            with phase("write_files"):
                recorded = write_later_file(
                    kind,
                    version,
                    store=services.store,
                    job=job,
                    files=files,
                    objects=services.objects,
                    inputs=inputs,
                )
        except FileRefused as refused:
            job_store.fail(job.id, attempt=job.attempt_count, problem=refused.problem)
            return
    if progress.cancelled:
        logger.warning(
            "Datasets job %r: attempt %d lost the job to another attempt; its %s is an orphan",
            job.id,
            job.attempt_count,
            kind,
        )
        return
    if record_later_file(
        services.store,
        services.copies,
        job=job,
        kind=kind,
        file=recorded,
        token=version.build_token,
    ):
        logger.info("Datasets job %r: recorded the %s of %s", job.id, kind, version_id)


def _cannot_make(version: v2_versions.Version, kind: FileKind) -> Mapping[str, object]:
    """The problem of a file job whose version cannot make its `kind`, such as a bundle of a
    version kept from a pinned frame, which records no codebook until `admin write-names`
    writes one."""
    return {
        "status": 404,
        "code": "not_found",
        "action": "fix",
        "detail": f"Version {version.version_id} has no {kind}: it records no "
        f"{' or '.join(sorted(set(_KIND_INPUTS[kind]) - set(version.files)))}.",
    }


def _inputs_pending(version: v2_versions.Version, kind: FileKind) -> Mapping[str, object]:
    """The problem of a file job whose version can make its `kind` once a file it reads is
    written, such as the xlsx of a version with no named Parquet yet."""
    return {
        "status": 503,
        "code": "service_unavailable",
        "action": "retry",
        "cause": "file_pending",
        "detail": f"The files the {kind} of version {version.version_id} is written from are not "
        "written yet.",
    }


_KIND_INPUTS: Mapping[FileKind, tuple[FileFormat, ...]] = {
    "xlsx": ("data",),
    "bundle": ("csv", "codes"),
}


class _StoredFiles:
    """`later_files.StoredFiles` of `version`, each file read from the bucket
    `keeping.file_location` names."""

    def __init__(self, services: BuildServices, version: v2_versions.Version) -> None:
        self._services = services
        self._version = version

    def read(self, file_format: FileFormat) -> bytes:
        return _read(self._services, self._version, file_format)

    def open(self, file_format: FileFormat) -> AbstractContextManager[BinaryIO]:
        return _open(self._services, self._version, file_format)


def _reads(services: BuildServices, tier: Tier) -> NamedReads:
    reads = services.reads.get(tier)
    if reads is None:
        raise RuntimeError(f"the worker has no reads of the {tier} bucket")
    return reads


def _read(services: BuildServices, version: v2_versions.Version, file_format: FileFormat) -> bytes:
    tier, object_name = file_location(version, file_format)
    return _reads(services, tier).read(object_name)


def _open(
    services: BuildServices, version: v2_versions.Version, file_format: FileFormat
) -> AbstractContextManager[BinaryIO]:
    tier, object_name = file_location(version, file_format)
    return _reads(services, tier).open_reader(object_name)


def not_buildable_problem(exc: DefinitionNotBuildable) -> dict[str, object]:
    """The `/v2` problem for a version 2 definition the build core cannot read: the body its
    failed job stores and route 8 answers synchronously (`v2.builds.refusal_problem`)."""
    return {
        "status": 422,
        "code": "requested_option_unavailable",
        "action": "fix",
        "detail": exc.detail,
    }


def _labels(deps: DefinitionDeps) -> Labels:
    """The name of each place or party a refusal names (`with_known_names`), without the graph's
    when its read fails."""

    def read(refs: Collection[str]) -> Mapping[str, str]:
        try:
            fields = read_entity_fields(
                deps.enrichment, names_to_read(refs), deadline=deps.deadline
            )
        except GraphReadError:
            logger.warning("Datasets: no names for the refs of a refusal", exc_info=True)
            fields = {}
        fields = with_known_names(fields, refs, index=deps.code_index)
        return {ref: label for ref in refs if (label := fields.get(ref, {}).get("label"))}

    return read


def step_refused_problem(
    refused: AnalysisRefused,
    *,
    definition: Mapping[str, Any],
    lines: Mapping[str, Lines],
    labels: Labels,
    at_one_date: Collection[str] = (),
) -> dict[str, object]:
    """The `/v2` problem for a derived build whose data one of its steps refuses. The engine's
    code is the cause of a `derive_step_invalid`, or gives the code of a size ceiling
    (`derive_step_problem`). Its detail is in the words of `definition`, the `lines` of its
    inputs and the `labels` of what it names (`step_refusals.step_refusal_detail`), with the
    inputs whose amounts are `at_one_date`. Where the definition says how to divide the totals
    of a ratio whose years a step adds, `next` stores the definition that does
    (`step_refusals.ratio_of_totals`). A step whose period ends before it starts
    (`PeriodReversed`) has a cause of its own and the step and its years as `params`. A sum that
    leaves out every member (`none_left`) has the cause of a step that reads no rows. A build
    meets no other invalid argument. A refusal of what a step leaves out points at the member
    (`step_refusals.left_out_pointer`)."""
    ceiling = refused.code is RefusalCode.FRAME_TOO_LARGE
    settled = ratio_of_totals(
        refused,
        definition,
        at_one_date=at_one_date,
        most_steps=DERIVE_STEPS_MAX,
    )
    detail = (
        "A step's result is too large to store. Narrow its inputs, or add a filter step."
        if ceiling
        else step_refusal_detail(
            refused, definition, lines=lines, labels=labels, at_one_date=at_one_date
        )
    )
    return {
        "status": 422,
        **(
            _period_reversed(refused, definition)
            if isinstance(refused, PeriodReversed)
            else derive_step_problem(
                (RefusalCode.STAT_VAR_UNRESOLVED if none_left(refused) else refused.code).value
            )
        ),
        "action": "fix",
        **(
            {}
            if (pointer := left_out_pointer(refused, definition)) is None
            else {"pointer": pointer}
        ),
        "detail": detail if settled is None else f"{detail} The request in next divides the sums.",
        **(
            {}
            if settled is None
            else {"next": [{"method": "POST", "href": "/v2/datasets", "body": {"derive": settled}}]}
        ),
    }


def _period_reversed(refused: PeriodReversed, definition: Mapping[str, Any]) -> dict[str, object]:
    step = None if refused.path is None else step_at(definition, refused.path)
    return {
        "code": "derive_step_invalid",
        "cause": "period_ends_before_it_starts",
        "params": {
            **({} if step is None else {"step": step["as"]}),
            "from": refused.start,
            "to": refused.end,
        },
    }


def _is_refusal(exc: Exception) -> bool:
    """Whether `_fail` records `exc` as a problem a retry cannot clear: the build core cannot
    read the definition (`DefinitionNotBuildable`), or the classifier gives it a problem
    (`classify_definition_exception`) that is not retryable. An unclassified error, a
    retryable problem and a classifier that raises answer `False`."""
    if isinstance(exc, DefinitionNotBuildable):
        return True
    try:
        spec = classify_definition_exception(exc)
    except Exception:
        logger.exception("Datasets: classifying the failure %r raised", exc)
        return False
    return spec is not None and not spec.retryable


def _fail(job: Job, *, job_store: JobStore, store: DatasetStore, exc: Exception) -> None:
    """Fail the job with the problem a synchronous retrieval of its dataset would answer."""
    if isinstance(exc, DefinitionNotBuildable):
        logger.warning(
            "Datasets job %r of %s: the build core cannot read the definition: %s",
            job.id,
            job.dataset,
            exc.detail,
        )
        job_store.fail(
            job.id,
            attempt=job.attempt_count,
            problem=not_buildable_problem(exc),
        )
        return
    try:
        spec = classify_definition_exception(exc)
    except Exception:
        logger.exception("Datasets job %r: classifying its failure %r raised", job.id, exc)
        spec = None
    if spec is None:
        logger.error("Datasets job %r: the build failed", job.id, exc_info=exc)
        problem = INTERNAL_ERROR
    else:
        log_problem(spec, exc, logger=logger, context="datasets")
        problem = job_problem(spec)
        if isinstance(exc, PinnedPeriodGoneError):
            with store.transaction() as tx:
                carried_over = v2_versions.get_held_id(tx, job.dataset) is None
            problem = period_gone_problem(
                problem, dataset_id=job.dataset, carried_over=carried_over
            )
    job_store.fail(job.id, attempt=job.attempt_count, problem=problem)


JOB_RUNNERS: Mapping[JobKind, JobRunner] = {
    "build": run_build_job,
    "xlsx": run_file_job,
    "bundle": run_file_job,
}

__all__ = [
    "ANONYMOUS_REQUESTS",
    "ANONYMOUS_ROWS",
    "ANONYMOUS_TIER",
    "CEILING_REQUESTS",
    "CEILING_ROWS",
    "FILE_VERSION_GONE",
    "JOB_RUNNERS",
    "OVER_GUEST_CAP",
    "OVER_SYNC_BUDGET",
    "REBUILD_MODE_PREFIX",
    "VERSION_GONE",
    "HandOff",
    "InlineStop",
    "JobRunner",
    "TreeEstimate",
    "ceiling_problem",
    "input_builds",
    "job_problem",
    "licence_problem",
    "limit_problem",
    "not_buildable_problem",
    "resolve_build_requests",
    "run_build_job",
    "run_file_job",
    "source_down",
    "tree_estimate",
    "wait_over",
]
