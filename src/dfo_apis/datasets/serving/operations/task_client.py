"""Enqueues dataset operations through Cloud Tasks.

Tasks call the worker route with an OIDC token for `worker_url`. Their deterministic name and
body include `operation_id` and `submission_count`. Enqueue recovery creates a task again under
the same name, so `AlreadyExists` means an earlier create succeeded and counts as success. A
retryable resubmit increments `submission_count` and gets a new name. The default 10-second
enqueue timeout is a third of `dfo_apis.datasets.serving.operations.dispatch.ENQUEUE_RECOVERY_SECONDS`. A
caller on a read path passes a shorter one (`dfo_apis.datasets.serving.operations.head_check`).

The worker re-enqueues an operation whose run failed transiently (`RetryTaskClient`), scheduled
the delay the worker route picks ahead (`dfo_apis.datasets.doors.worker.app`), under the name `{operation_id}-{submission_count}`
plus `-retry{generation}`, where the generation is the failed claim's place in the submission
(`Operation.submission_attempts`). Each generation names a new task, so a retry never collides
with the submission's task or an earlier retry, and a repeated create of the same retry is
an `AlreadyExists` no-op.

A live client has two queues: the default queue, and the background queue
(`DFO_TASKS_BACKGROUND_QUEUE`), which dispatches one task at a time. `enqueue` takes the
logical queue the caller picked (`TaskQueue`, `dispatch.job_queue`), and a client with no
background queue sends `background` tasks to the default queue. Task names are per queue, so
one submission may have a task on each, and the worker's claim admits one of them.

`exists` asks the queue whether a submission's first-delivery task is still there: queued,
or delivered and awaiting a retry. Cloud Tasks deletes a task once a delivery answers 2xx, so
a task found gone never comes back. The `recover` task re-dispatches a job left unclaimed only
once its task is gone (`dispatch.recover_jobs`). The lookup needs `cloudtasks.tasks.get` on the
queue, and a lookup the queue refuses for want of it raises `TaskLookupDenied`.

A task includes the `traceparent` of the request that creates it, so the worker's log lines for
its run share that request's Cloud Trace ID.

The live client makes one attempt per call: it passes `retry=None` to `get_task` and
`create_task`, so a call never outlasts the `timeout` its caller gave it, and the caller's next
run is the retry. A call that runs past its timeout raises `TaskCallTimedOut`, which
`dispatch.recover_jobs` reads as a slow queue to skip for the rest of a recovery class.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import Field, ValidationError
from pydantic_settings import BaseSettings

from dfo_apis.datasets.runtime.config import DatasetsConfigError
from dfo_data_tools.platform.runtime.config import env_validation_error_message
from dfo_data_tools.platform.telemetry.trace import outbound_trace_headers

logger = logging.getLogger(__name__)

_RUN_ROUTE_TEMPLATE = "{worker_url}/internal/datasets/operations/{operation_id}/run"

# Cloud Tasks retries after its 1,800-second dispatch deadline, even if the worker may finish.
# The worker claim's lease, `dfo_apis.datasets.doors.worker.runner.LEASE_SECONDS`, sits under it.
DISPATCH_DEADLINE_SECONDS = 1_800

# Enqueue timeouts have an unknown outcome. Enqueue recovery may create the same task name again.
ENQUEUE_TIMEOUT_SECONDS = 10

# The queue a task goes to: `default`, or `background`, which dispatches one task at a time.
type TaskQueue = Literal["default", "background"]


class TaskClientSettings(BaseSettings):
    """No-safe-default env the mint and definition doors' own `lifespan`
    reads to build a live `TaskClient`. See `dfo_apis.datasets.runtime.config
    .DatasetsSettings`'s own docstring for why this stays a separate
    settings object rather than three more fields on it.
    """

    worker_url: str = Field(min_length=1, validation_alias="DFO_WORKER_URL")
    worker_invoker_service_account: str = Field(
        min_length=1, validation_alias="DFO_WORKER_INVOKER_SERVICE_ACCOUNT"
    )
    tasks_queue: str = Field(min_length=1, validation_alias="DFO_TASKS_QUEUE")
    # Optional: unset, background builds go to `DFO_TASKS_QUEUE` with everything else.
    tasks_background_queue: str | None = Field(
        default=None, min_length=1, validation_alias="DFO_TASKS_BACKGROUND_QUEUE"
    )

    @classmethod
    def from_env(cls) -> TaskClientSettings:
        try:
            return cls()
        except ValidationError as exc:
            raise DatasetsConfigError(
                env_validation_error_message(exc, env_prefix="", settings=cls)
            ) from None


class TaskLookupDenied(Exception):
    """Raised by `TaskClient.exists` when the queue refuses the lookup to the caller's
    identity, as when it lacks `cloudtasks.tasks.get` on that queue. `queue` names the queue."""

    def __init__(self, *, queue: str) -> None:
        super().__init__(f"the task lookup on queue {queue!r} was denied")
        self.queue = queue


class TaskCallTimedOut(Exception):
    """Raised by `TaskClient.enqueue`, `TaskClient.exists` and `enqueue_retry` when the call ran
    past its timeout, so its outcome is unknown. `queue` names the queue."""

    def __init__(self, *, queue: str) -> None:
        super().__init__(f"the Cloud Tasks call on queue {queue!r} timed out")
        self.queue = queue


@runtime_checkable
class TaskClient(Protocol):
    def enqueue(
        self,
        *,
        operation_id: str,
        submission_count: int,
        timeout: float = ENQUEUE_TIMEOUT_SECONDS,
        queue: TaskQueue = "default",
        delay_seconds: int = 0,
    ) -> None:
        """Enqueues a task for this operation submission on `queue`, to run `delay_seconds`
        ahead, waiting at most `timeout` seconds for the create.

        The worker reads request data from the store.

        Raises:
            TaskCallTimedOut: the create ran past `timeout`.
            Whatever else the create raises.
        """
        ...

    def exists(
        self,
        *,
        operation_id: str,
        submission_count: int,
        queue: TaskQueue = "default",
        timeout: float = ENQUEUE_TIMEOUT_SECONDS,
    ) -> bool:
        """Whether the task `enqueue` names for this submission is still on `queue`.

        Raises:
            TaskLookupDenied: the queue refused the lookup to the caller's identity.
            TaskCallTimedOut: the lookup ran past `timeout`.
            Whatever else the lookup raises when the queue cannot answer.
        """
        ...


class RetryTaskClient(Protocol):
    def enqueue_retry(
        self,
        *,
        operation_id: str,
        submission_count: int,
        generation: int,
        delay_seconds: int,
        timeout: float = ENQUEUE_TIMEOUT_SECONDS,
    ) -> None:
        """Enqueues the `generation`th retry of this operation submission, scheduled
        `delay_seconds` ahead, waiting at most `timeout` seconds for the create."""
        ...


class NullTaskClient:
    """Raises on enqueue so missing live-client configuration surfaces immediately."""

    def enqueue(
        self,
        *,
        operation_id: str,
        submission_count: int,
        timeout: float = ENQUEUE_TIMEOUT_SECONDS,
        queue: TaskQueue = "default",
        delay_seconds: int = 0,
    ) -> None:
        raise NotImplementedError(f"NullTaskClient cannot enqueue operation {operation_id!r}")

    def exists(
        self,
        *,
        operation_id: str,
        submission_count: int,
        queue: TaskQueue = "default",
        timeout: float = ENQUEUE_TIMEOUT_SECONDS,
    ) -> bool:
        raise NotImplementedError(f"NullTaskClient cannot look up operation {operation_id!r}")


class FakeTaskClient:
    """Records enqueues, the timeout, queue and delay each was given, and can synchronously forward
    each task to a test worker. A task it enqueued exists (`exists`) until a test removes it
    from `queued` or a forward delivers it."""

    def __init__(self, *, on_enqueue: Callable[[str, int], None] | None = None) -> None:
        self.enqueued: list[tuple[str, int]] = []
        self.retries: list[tuple[str, int, int, int]] = []
        self.timeouts: list[float] = []
        self.queues: list[TaskQueue] = []
        self.delays: list[int] = []
        self.queued: set[tuple[str, int, TaskQueue]] = set()
        self.lookups: list[tuple[str, int, TaskQueue]] = []
        self._on_enqueue = on_enqueue

    def enqueue(
        self,
        *,
        operation_id: str,
        submission_count: int,
        timeout: float = ENQUEUE_TIMEOUT_SECONDS,
        queue: TaskQueue = "default",
        delay_seconds: int = 0,
    ) -> None:
        self.timeouts.append(timeout)
        self.queues.append(queue)
        self.delays.append(delay_seconds)
        self.enqueued.append((operation_id, submission_count))
        if self._on_enqueue is not None:
            self._on_enqueue(operation_id, submission_count)
        else:
            self.queued.add((operation_id, submission_count, queue))

    def exists(
        self,
        *,
        operation_id: str,
        submission_count: int,
        queue: TaskQueue = "default",
        timeout: float = ENQUEUE_TIMEOUT_SECONDS,
    ) -> bool:
        """Records the lookup and answers whether the task is in `queued`."""
        key = (operation_id, submission_count, queue)
        self.lookups.append(key)
        return key in self.queued

    def enqueue_retry(
        self,
        *,
        operation_id: str,
        submission_count: int,
        generation: int,
        delay_seconds: int,
        timeout: float = ENQUEUE_TIMEOUT_SECONDS,
    ) -> None:
        """Records `(operation_id, submission_count, generation, delay_seconds)`."""
        self.timeouts.append(timeout)
        self.retries.append((operation_id, submission_count, generation, delay_seconds))


class LiveTaskClient:
    """Uses fully qualified Cloud Tasks queues: `queue` by default, and `background_queue`
    for `background` tasks, or `queue` again when it is `None`. `worker_url` is the token
    audience and `worker_invoker_service_account` mints the token. Retries go to `queue`."""

    def __init__(
        self,
        *,
        # Kept as `Any` so importing the fake client does not require Google Cloud Tasks.
        client: Any,
        queue: str,
        worker_url: str,
        worker_invoker_service_account: str,
        background_queue: str | None = None,
    ) -> None:
        self._client = client
        self._queues: dict[TaskQueue, str] = {
            "default": queue,
            "background": background_queue if background_queue is not None else queue,
        }
        self._worker_url = worker_url.rstrip("/")
        self._invoker = worker_invoker_service_account

    def enqueue(
        self,
        *,
        operation_id: str,
        submission_count: int,
        timeout: float = ENQUEUE_TIMEOUT_SECONDS,
        queue: TaskQueue = "default",
        delay_seconds: int = 0,
    ) -> None:
        self._create(
            queue=self._queues[queue],
            task_id=f"{operation_id}-{submission_count}",
            operation_id=operation_id,
            submission_count=submission_count,
            schedule_at=time.time() + delay_seconds if delay_seconds else None,
            timeout=timeout,
        )

    def exists(
        self,
        *,
        operation_id: str,
        submission_count: int,
        queue: TaskQueue = "default",
        timeout: float = ENQUEUE_TIMEOUT_SECONDS,
    ) -> bool:
        from google.api_core.exceptions import (
            DeadlineExceeded,
            NotFound,
            PermissionDenied,
            Unauthenticated,
        )

        name = f"{self._queues[queue]}/tasks/{operation_id}-{submission_count}"
        try:
            self._client.get_task(request={"name": name}, timeout=timeout, retry=None)
        except NotFound:
            return False
        except (PermissionDenied, Unauthenticated) as exc:
            raise TaskLookupDenied(queue=self._queues[queue]) from exc
        except DeadlineExceeded as exc:
            raise TaskCallTimedOut(queue=self._queues[queue]) from exc
        return True

    def enqueue_retry(
        self,
        *,
        operation_id: str,
        submission_count: int,
        generation: int,
        delay_seconds: int,
        timeout: float = ENQUEUE_TIMEOUT_SECONDS,
    ) -> None:
        self._create(
            queue=self._queues["default"],
            task_id=f"{operation_id}-{submission_count}-retry{generation}",
            operation_id=operation_id,
            submission_count=submission_count,
            schedule_at=time.time() + delay_seconds,
            timeout=timeout,
        )

    def _create(
        self,
        *,
        queue: str,
        task_id: str,
        operation_id: str,
        submission_count: int,
        schedule_at: float | None,
        timeout: float,
    ) -> None:
        """Creates one task on `queue`, scheduled at the epoch second `schedule_at` or else
        at once."""
        from google.api_core.exceptions import AlreadyExists, DeadlineExceeded

        task_name = f"{queue}/tasks/{task_id}"
        task: dict[str, object] = {
            "name": task_name,
            "http_request": {
                "http_method": "POST",
                "url": _RUN_ROUTE_TEMPLATE.format(
                    worker_url=self._worker_url, operation_id=operation_id
                ),
                "headers": {"Content-Type": "application/json", **outbound_trace_headers()},
                "body": json.dumps(
                    {"operation_id": operation_id, "submission_count": submission_count}
                ).encode("utf-8"),
                "oidc_token": {
                    "service_account_email": self._invoker,
                    "audience": self._worker_url,
                },
            },
            "dispatch_deadline": {"seconds": DISPATCH_DEADLINE_SECONDS},
        }
        if schedule_at is not None:
            task["schedule_time"] = {"seconds": int(schedule_at)}
        try:
            self._client.create_task(
                request={"parent": queue, "task": task}, timeout=timeout, retry=None
            )
        except DeadlineExceeded as exc:
            raise TaskCallTimedOut(queue=queue) from exc
        except AlreadyExists:
            # An existing or recently completed task means the earlier create succeeded.
            logger.info(
                "Datasets operations: task %r already exists on queue %r; treating this "
                "enqueue as a no-op",
                task_name,
                queue,
            )

    def close(self) -> None:
        """Closes the client's gRPC channel through its transport, matching `__exit__`."""
        self._client.transport.close()


def build_live_task_client(
    *,
    queue: str,
    worker_url: str,
    worker_invoker_service_account: str,
    background_queue: str | None = None,
):
    """Builds a live client, importing Google Cloud Tasks only when needed."""
    from google.cloud import tasks_v2

    return LiveTaskClient(
        client=tasks_v2.CloudTasksClient(),
        queue=queue,
        worker_url=worker_url,
        worker_invoker_service_account=worker_invoker_service_account,
        background_queue=background_queue,
    )


__all__ = [
    "DISPATCH_DEADLINE_SECONDS",
    "ENQUEUE_TIMEOUT_SECONDS",
    "FakeTaskClient",
    "LiveTaskClient",
    "NullTaskClient",
    "RetryTaskClient",
    "TaskCallTimedOut",
    "TaskClient",
    "TaskClientSettings",
    "TaskLookupDenied",
    "TaskQueue",
    "build_live_task_client",
]
