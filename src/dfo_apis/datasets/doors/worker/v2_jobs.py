"""The worker's entry points for v2 jobs, one per job kind.

The worker route (`doors.worker.app`) claims a `job_` row through `LiveJobStore.claim` and runs
the entry point `JOB_RUNNERS` names for the row's `kind` in a thread, under one bound catalogue
and graph release, with the claimed job, the store, the run's `DefinitionDeps` and the build's
`BuildServices`. An entry point writes the job's progress and its terminal state under the
claim's attempt. An exception it raises leaves the lease to lapse, and the job's recovery
(`operations.dispatch.claim_and_dispatch_job`) settles it.

`run_build_job` resolves the job's dataset to its definition and requests
(`resolve_build_requests`), then builds and publishes its version. A version 1 dataset resolves
to its served definition as a retrieval does (`heads.served_spec`). A version 2 dataset
resolves to its registered definition, whose members the build core reads through the
translated query (`builds.engine_query.legacy_build_definition`) and checks against its family
(`builds.engine_query.check_family`). It registers no served definition. A `rebuild:cv_...` job
reads under the window end and the `latest` years the named version recorded
(`build.under_recorded_window`, `build.under_recorded_periods`), so unchanged upstream data
return the same `cv_`, a newer year included; a job whose version row is gone fails with
`404 dataset_unknown`. It builds and publishes (`builds.build.build_and_publish`), writing
progress every `build.PROGRESS_WRITE_SECONDS`. A refusal fails the job with the problem the
synchronous call would answer (`job_problem` of `classify_definition_exception`, with its pointer and wait), a version 2
definition the build core cannot read (`DefinitionNotBuildable`) with its `422`, an
unclassified failure with `internal_error`. An attempt that lost its job stops at its next
chunk and writes nothing more.
A publication that wrote the version row hands its file jobs to `BuildServices.dispatch`,
and one that moved the head of a dataset that live share slots keep a version of hands it
its pass job too.

`run_file_job` prepares the xlsx or the bundle of a published version (`later_files`), with
the same progress writes, so the lease renews while it renders. Under one ledger reservation
of the build charge (`pricing.build`), the one a build of the version held, it reads the
version's stored Parquet and CSV from the bucket `keeping.file_location` names and writes the
file, then records it (`later_files.record_later_file`). A bundle of a version one of whose sources is on the
licence deny-list (`export_files.restricted_sources`) fails with `403
licence_not_redistributable` before anything is read, an xlsx of too many rows with `422
too_many_rows`, an xlsx the writer refuses with its v1 code (`later_files.xlsx_refused`), a
version whose row is gone with `404 dataset_unknown`, and a withdrawn version with the `410` a
build of it fails with (`publication.job_withdrawal_problem`), read when the job starts and
again before the file is written and when it is recorded. Any other failure
leaves the lease to lapse, and the recovery runs the file again.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Protocol

from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.admission.admission import bounded_materialise_slot
from dfo_apis.datasets.doors.computed.export_files import restricted_sources
from dfo_apis.datasets.doors.minting.definition import classify_definition_exception
from dfo_apis.datasets.runtime.timings import phase
from dfo_apis.datasets.serving.builds.build import (
    BuildServices,
    JobProgress,
    build_and_publish,
    under_recorded_periods,
    under_recorded_window,
)
from dfo_apis.datasets.serving.builds.engine_query import (
    DefinitionNotBuildable,
    check_family,
    legacy_build_definition,
)
from dfo_apis.datasets.serving.builds.facts import read_entity_fields
from dfo_apis.datasets.serving.builds.keeping import file_location
from dfo_apis.datasets.serving.builds.later_files import (
    BundleInputs,
    FileRefused,
    record_later_file,
    write_later_file,
)
from dfo_apis.datasets.serving.builds.publication import (
    Published,
    Refused,
    Superseded,
    job_withdrawal_problem,
)
from dfo_apis.datasets.serving.heads.heads import SpecNotFound, rehydrate_stored
from dfo_apis.datasets.serving.heads.kinds.spec_id import resolve_served_definition
from dfo_apis.datasets.serving.operations.jobs import (
    INTERNAL_ERROR,
    FileKind,
    Job,
    JobKind,
    JobStore,
)
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.stores.database.v2_versions import FileFormat
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_data_tools.materialise.run.request import MaterialisationRequest
from dfo_data_tools.materialise.vocabulary.progress import MaterialisationCancelled
from dfo_data_tools.platform.runtime.config import PublicSiteSettings
from dfo_data_tools.platform.wire.codes import bound_registry_endpoint
from dfo_data_tools.platform.wire.problem import ProblemSpec, log_problem

logger = logging.getLogger(__name__)

REBUILD_MODE_PREFIX = "rebuild:"

# The problem a rebuild job of a version whose row is gone fails with.
VERSION_GONE: Mapping[str, object] = {
    "status": 404,
    "code": "dataset_unknown",
    "action": "fix",
    "detail": "The version to rebuild is no longer stored.",
}


# The problem a file job of a version whose row or definition is gone fails with.
FILE_VERSION_GONE: Mapping[str, object] = {
    "status": 404,
    "code": "dataset_unknown",
    "action": "fix",
    "detail": "The version is no longer stored.",
}


class JobRunner(Protocol):
    def __call__(
        self, *, job: Job, job_store: JobStore, deps: DefinitionDeps, services: BuildServices
    ) -> None: ...


def job_problem(spec: ProblemSpec) -> Mapping[str, object]:
    """The problem body a job stores for a classified refusal: its v1 status, code and detail,
    with action `retry` for a retryable refusal and `fix` otherwise, and the cause code, the
    pointer and the `Retry-After` seconds where the refusal has them. The `/v2` routes render
    it under its v2 code (`dfo_apis.v2.codes.stored_problem`), as they render the synchronous
    refusal."""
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


def resolve_build_requests(
    *, dataset_id: str, deps: DefinitionDeps
) -> tuple[StoredDefinition, Sequence[MaterialisationRequest]]:
    """The definition a build of `dataset_id` records and the requests its members build, as
    the module docstring describes. Route 8's estimate reads the same.

    Raises:
        SpecNotFound: `dataset_id` is not registered.
        DefinitionNotBuildable: as `legacy_build_definition` and `check_family`.
    """
    with phase("resolve"):
        stored = deps.spec_reader.read_definition(dataset_id)
        if stored is None:
            raise SpecNotFound(id=dataset_id)
        if stored.identity_version != "2":
            served = resolve_served_definition(
                stored, code_index=deps.code_index, registry=deps.registry
            )
            return served, rehydrate_stored(served, deps=deps)
        requests = rehydrate_stored(legacy_build_definition(stored), deps=deps)
    check_family(stored, requests)
    return stored, requests


def _retry_after(headers: Mapping[str, str] | None) -> int | None:
    """The whole seconds of a `Retry-After` header, or `None` without one."""
    for name, value in (headers or {}).items():
        if name.lower() == "retry-after" and value.strip().isdigit():
            return int(value.strip())
    return None


def run_build_job(
    *, job: Job, job_store: JobStore, deps: DefinitionDeps, services: BuildServices
) -> None:
    """Builds and publishes the version a claimed `build` job asks for, as the module
    docstring describes."""
    window_end: Mapping[str, object] | None = None
    resolved_periods: Mapping[str, object] | None = None
    if job.mode.startswith(REBUILD_MODE_PREFIX):
        with services.store.transaction() as tx:
            recorded = v2_versions.get_version(tx, job.mode.removeprefix(REBUILD_MODE_PREFIX))
        if recorded is None or recorded.dataset_id != job.dataset:
            job_store.fail(job.id, attempt=job.attempt_count, problem=VERSION_GONE)
            return
        window_end = recorded.window_end
        resolved_periods = recorded.resolved_periods
    progress = JobProgress(job=job, job_store=job_store)
    try:
        with progress.writing():
            stored, requests = resolve_build_requests(dataset_id=job.dataset, deps=deps)
            if window_end is not None:
                requests = under_recorded_window(requests, window_end)
            if resolved_periods is not None:
                requests = under_recorded_periods(requests, resolved_periods)
            outcome = build_and_publish(
                job=job,
                stored=stored,
                requests=requests,
                deps=deps,
                services=services,
                progress=progress,
            )
    except MaterialisationCancelled:
        logger.warning(
            "Datasets job %r: attempt %d lost the job to another attempt; it stops here",
            job.id,
            job.attempt_count,
        )
        return
    except Exception as exc:
        _fail(job, job_store=job_store, exc=exc)
        return
    if isinstance(outcome, Superseded):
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
            outcome.version_id,
            outcome.problem["code"],
        )
    else:
        logger.info(
            "Datasets job %r: attempt %d published %s",
            job.id,
            job.attempt_count,
            outcome.version_id,
        )
        _dispatch_left(outcome, services=services)


def _dispatch_left(published: Published, *, services: BuildServices) -> None:
    """Create the task of each file job and of the pass job the publication left. A failure is
    logged and leaves the job to the `recover` task."""
    if services.dispatch is None:
        return
    left = (
        published.file_jobs
        if published.pass_job is None
        else (
            *published.file_jobs,
            published.pass_job,
        )
    )
    for left_job in left:
        try:
            services.dispatch(left_job)
        except Exception:
            logger.warning(
                "Datasets job %r: dispatching %s job %r failed; the recover task dispatches it",
                published.job.id,
                left_job.kind,
                left_job.id,
                exc_info=True,
            )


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
    module docstring describes."""
    kind: FileKind = "xlsx" if job.kind == "xlsx" else "bundle"
    version_id = job.file_version
    version: v2_versions.Version | None = None
    withdrawn: Mapping[str, object] | None = None
    if version_id is not None:
        with services.store.transaction() as tx:
            if (withdrawal := v2_versions.get_withdrawal(tx, version_id)) is not None:
                withdrawn = job_withdrawal_problem(tx, withdrawal, subject=version_id)
            version = v2_versions.get_version(tx, version_id)
    if withdrawn is not None:
        job_store.fail(job.id, attempt=job.attempt_count, problem=withdrawn)
        return
    if version is None or version.dataset_id != job.dataset:
        job_store.fail(job.id, attempt=job.attempt_count, problem=FILE_VERSION_GONE)
        return
    if kind == "bundle" and (
        listed := restricted_version_sources(services.store, version.version_id)
    ):
        job_store.fail(job.id, attempt=job.attempt_count, problem=licence_problem(listed))
        return
    progress = JobProgress(job=job, job_store=job_store)
    with (
        progress.writing(),
        bounded_materialise_slot(
            deps.materialise_ledger,
            charge=pricing.build(deps.settings.materialise_build_charge_bytes),
            wait_seconds=deps.settings.materialise_wait_seconds,
            deadline=deps.deadline,
        ),
    ):
        parquet = _read(services, version, "parquet")
        csv_bytes = _read(services, version, "csv")
        inputs = None
        if kind == "bundle":
            definition = deps.spec_reader.read_definition(version.dataset_id)
            if definition is None:
                job_store.fail(job.id, attempt=job.attempt_count, problem=FILE_VERSION_GONE)
                return
            inputs = BundleInputs(
                definition=definition,
                site_url=services.site_url or PublicSiteSettings().public_site_url,
                lookup=lambda refs: read_entity_fields(
                    deps.enrichment, refs, deadline=deps.deadline
                ),
            )
        try:
            recorded = write_later_file(
                kind,
                version,
                store=services.store,
                job=job,
                parquet=parquet,
                csv_bytes=csv_bytes,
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
    if record_later_file(services.store, services.copies, job=job, kind=kind, file=recorded):
        logger.info("Datasets job %r: recorded the %s of %s", job.id, kind, version_id)


def _read(services: BuildServices, version: v2_versions.Version, file_format: FileFormat) -> bytes:
    tier, object_name = file_location(version, file_format)
    reads = services.reads.get(tier)
    if reads is None:
        raise RuntimeError(f"the worker has no reads of the {tier} bucket")
    return reads.read(object_name)


def not_buildable_problem(exc: DefinitionNotBuildable) -> dict[str, object]:
    """The `/v2` problem for a version 2 definition the build core cannot read: the body its
    failed job stores and route 8 answers synchronously (`v2.builds.refusal_problem`)."""
    return {
        "status": 422,
        "code": "requested_option_unavailable",
        "action": "fix",
        "detail": exc.detail,
    }


def _fail(job: Job, *, job_store: JobStore, exc: Exception) -> None:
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
        with bound_registry_endpoint("datasets.mint"):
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
    job_store.fail(job.id, attempt=job.attempt_count, problem=problem)


JOB_RUNNERS: Mapping[JobKind, JobRunner] = {
    "build": run_build_job,
    "xlsx": run_file_job,
    "bundle": run_file_job,
}

__all__ = [
    "FILE_VERSION_GONE",
    "JOB_RUNNERS",
    "REBUILD_MODE_PREFIX",
    "VERSION_GONE",
    "JobRunner",
    "job_problem",
    "licence_problem",
    "not_buildable_problem",
    "resolve_build_requests",
    "run_build_job",
    "run_file_job",
]
