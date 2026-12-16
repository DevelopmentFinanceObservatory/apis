"""The worker's entry points for v2 jobs, one per job kind.

The worker route (`doors.worker.app`) claims a `job_` row through `LiveJobStore.claim` and runs
the entry point `JOB_RUNNERS` names for the row's `kind` in a thread, with the claimed job and
the store. An entry point writes the job's progress and its terminal state under the claim's
attempt. An exception it raises leaves the lease to lapse, and the job's recovery
(`operations.dispatch.claim_and_dispatch_job`) settles it.

No v2 build runs yet: `run_build_job` fails the job with `internal_error`.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Protocol

from dfo_apis.datasets.serving.operations.jobs import INTERNAL_ERROR, Job, JobKind, JobStore

logger = logging.getLogger(__name__)


class JobRunner(Protocol):
    def __call__(self, *, job: Job, job_store: JobStore) -> None: ...


def run_build_job(*, job: Job, job_store: JobStore) -> None:
    """Builds the version a `build` job asks for. No v2 build exists yet, so the job fails
    with `internal_error` under its attempt."""
    logger.error("Datasets job %r: no v2 build is available; failing the job", job.id)
    job_store.fail(job.id, attempt=job.attempt_count, problem=INTERNAL_ERROR)


JOB_RUNNERS: Mapping[JobKind, JobRunner] = {"build": run_build_job}

__all__ = ["JOB_RUNNERS", "JobRunner", "run_build_job"]
