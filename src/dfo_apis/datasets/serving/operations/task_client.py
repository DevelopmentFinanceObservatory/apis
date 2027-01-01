"""Enqueues v2 jobs through Cloud Tasks.

Task names are fixed by job and submission, so `AlreadyExists` means an earlier create succeeded.
Each call makes one attempt (`retry=None`), so it never outlasts the timeout and the caller's next
run is the retry. A task found gone never comes back.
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

# Cloud Tasks retries after this even if the worker may finish. The claim's lease sits under it.
DISPATCH_DEADLINE_SECONDS = 1_800

# A timed-out create has an unknown outcome.
ENQUEUE_TIMEOUT_SECONDS = 10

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
    """The queue refused the lookup, as when the identity lacks `cloudtasks.tasks.get`."""

    def __init__(self, *, queue: str) -> None:
        super().__init__(f"the task lookup on queue {queue!r} was denied")
        self.queue = queue


class TaskCallTimedOut(Exception):
    """The call ran past `ENQUEUE_TIMEOUT_SECONDS`, so its outcome is unknown."""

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
        queue: TaskQueue = "default",
        delay_seconds: int = 0,
    ) -> None:
        """Enqueue a task for this submission, to run `delay_seconds` ahead.

        Raises:
            TaskCallTimedOut: the outcome is unknown.
        """
        ...

    def exists(
        self,
        *,
        operation_id: str,
        submission_count: int,
        queue: TaskQueue = "default",
    ) -> bool:
        """Whether this submission's task is still queued or awaiting a retry.

        Raises:
            TaskLookupDenied, TaskCallTimedOut, and whatever else the lookup raises.
        """
        ...


class NullTaskClient:
    """Raises on enqueue so missing live-client configuration surfaces immediately."""

    def enqueue(
        self,
        *,
        operation_id: str,
        submission_count: int,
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
    ) -> bool:
        raise NotImplementedError(f"NullTaskClient cannot look up operation {operation_id!r}")


class FakeTaskClient:
    """Records enqueues and can forward each to a test worker. A task exists until a test removes it
    from `queued` or a forward delivers it.
    """

    def __init__(self, *, on_enqueue: Callable[[str, int], None] | None = None) -> None:
        self.enqueued: list[tuple[str, int]] = []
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
        queue: TaskQueue = "default",
        delay_seconds: int = 0,
    ) -> None:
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
    ) -> bool:
        key = (operation_id, submission_count, queue)
        self.lookups.append(key)
        return key in self.queued


class LiveTaskClient:
    """`background_queue` `None` sends `background` tasks to `queue`."""

    def __init__(
        self,
        *,
        # `Any`, so importing the fake client does not require Google Cloud Tasks.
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
        queue: TaskQueue = "default",
        delay_seconds: int = 0,
    ) -> None:
        self._create(
            queue=self._queues[queue],
            task_id=f"{operation_id}-{submission_count}",
            operation_id=operation_id,
            submission_count=submission_count,
            schedule_at=time.time() + delay_seconds if delay_seconds else None,
        )

    def exists(
        self,
        *,
        operation_id: str,
        submission_count: int,
        queue: TaskQueue = "default",
    ) -> bool:
        from google.api_core.exceptions import (
            DeadlineExceeded,
            NotFound,
            PermissionDenied,
            Unauthenticated,
        )

        name = f"{self._queues[queue]}/tasks/{operation_id}-{submission_count}"
        try:
            self._client.get_task(
                request={"name": name}, timeout=ENQUEUE_TIMEOUT_SECONDS, retry=None
            )
        except NotFound:
            return False
        except (PermissionDenied, Unauthenticated) as exc:
            raise TaskLookupDenied(queue=self._queues[queue]) from exc
        except DeadlineExceeded as exc:
            raise TaskCallTimedOut(queue=self._queues[queue]) from exc
        return True

    def _create(
        self,
        *,
        queue: str,
        task_id: str,
        operation_id: str,
        submission_count: int,
        schedule_at: float | None,
    ) -> None:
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
                request={"parent": queue, "task": task}, timeout=ENQUEUE_TIMEOUT_SECONDS, retry=None
            )
        except DeadlineExceeded as exc:
            raise TaskCallTimedOut(queue=queue) from exc
        except AlreadyExists:
            logger.info(
                "Datasets operations: task %r already exists on queue %r; treating this "
                "enqueue as a no-op",
                task_name,
                queue,
            )

    def close(self) -> None:
        self._client.transport.close()


def build_live_task_client(
    *,
    queue: str,
    worker_url: str,
    worker_invoker_service_account: str,
    background_queue: str | None = None,
):
    """Imports Google Cloud Tasks only when needed."""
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
    "TaskCallTimedOut",
    "TaskClient",
    "TaskClientSettings",
    "TaskLookupDenied",
    "TaskQueue",
    "build_live_task_client",
]
