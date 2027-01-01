"""A task client that runs each enqueued v2 job in the API's own process.

On Cloud Run an enqueue becomes a Cloud Tasks delivery to the worker, which claims the job and
runs its kind's entry point (`dfo_apis.datasets.doors.worker.app`). The local stack has no queue
and no worker, so `InProcessTaskClient` starts a timer thread per enqueue that does the same
through `JOB_RUNNERS` and, for a `pass` job, `LiveSlotPass`. The thread waits `DELAY_SECONDS`
first, so the request that enqueued the job commits its row before the job claims it and a
client sees a file as `file_pending` before its job finishes.
"""

from __future__ import annotations

import logging
import threading
from functools import partial

from dfo_apis.datasets.execution.definition import definition_deps
from dfo_apis.datasets.execution.deps import DepsCell
from dfo_apis.datasets.execution.v2_jobs import JOB_RUNNERS
from dfo_apis.datasets.serving.builds.build import BuildServices
from dfo_apis.datasets.serving.operations.dispatch import dispatch_job_if_due
from dfo_apis.datasets.serving.operations.jobs import LiveJobStore
from dfo_apis.datasets.serving.operations.task_client import ENQUEUE_TIMEOUT_SECONDS, TaskQueue
from dfo_apis.presentation.shares.slot_pass import LiveSlotPass
from dfo_apis.stores.artifacts.store import LiveArtifactStore, Tier
from dfo_apis.stores.database.provider import shared_pool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.binding.release import bound_served_release
from dfo_data_tools.indexes.origin_catalogue.serving.service import get_catalogue_service
from dfo_data_tools.release.serving.service import get_release_service

logger = logging.getLogger(__name__)

DELAY_SECONDS = 2.0


class InProcessTaskClient:
    """Runs each enqueued job on a timer thread, as the worker would on delivery."""

    def __init__(self, cell: DepsCell) -> None:
        self._cell = cell
        self._slot_pass = LiveSlotPass()
        self._lock = threading.Lock()
        self._waiting: set[tuple[str, int]] = set()

    def enqueue(
        self,
        *,
        operation_id: str,
        submission_count: int,
        timeout: float = ENQUEUE_TIMEOUT_SECONDS,
        queue: TaskQueue = "default",
        delay_seconds: int = 0,
    ) -> None:
        with self._lock:
            self._waiting.add((operation_id, submission_count))
        timer = threading.Timer(
            max(DELAY_SECONDS, delay_seconds), self._run, (operation_id, submission_count)
        )
        timer.daemon = True
        timer.start()

    def exists(
        self,
        *,
        operation_id: str,
        submission_count: int,
        queue: TaskQueue = "default",
        timeout: float = ENQUEUE_TIMEOUT_SECONDS,
    ) -> bool:
        with self._lock:
            return (operation_id, submission_count) in self._waiting

    def _run(self, job_id: str, submission_count: int) -> None:
        """Claim `job_id` and run its kind's entry point, as the worker's `_run_job` does."""
        try:
            self._run_claimed(job_id, submission_count)
        except Exception:
            logger.exception("in-process job %s crashed", job_id)
        finally:
            with self._lock:
                self._waiting.discard((job_id, submission_count))

    def _run_claimed(self, job_id: str, submission_count: int) -> None:
        deps = self._cell.bundle()
        store = LiveDatasetStore(connections=shared_pool())
        job_store = LiveJobStore(store=store, settings=deps.settings)
        artifacts = deps.artifact_store
        assert isinstance(artifacts, LiveArtifactStore)
        runners = {**JOB_RUNNERS, "pass": self._slot_pass}
        job = job_store.claim(job_id, submission_count=submission_count, kinds=list(runners))
        if job is None:
            logger.warning("in-process job %s not claimed", job_id)
            return
        services = BuildServices(
            store=store,
            objects=artifacts.named_objects(Tier.working),
            reads={
                Tier.working: artifacts.named_objects(Tier.working),
                Tier.pinned: artifacts.named_objects(Tier.pinned),
            },
            copies=artifacts.named_copies(source=Tier.working, target=Tier.pinned),
            dispatch=partial(
                dispatch_job_if_due, job_store=job_store, task_client=deps.task_client
            ),
        )
        catalogue = get_catalogue_service()
        with bound_catalogue(catalogue.snapshot()), bound_served_release(get_release_service()):
            run_deps = definition_deps(self._cell.get(), deadline=None)
            runners[job.kind](job=job, job_store=job_store, deps=run_deps, services=services)
