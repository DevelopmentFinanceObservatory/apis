"""Tests task naming, deduplication, queue choice and call timeouts with a Cloud Tasks stub."""

from __future__ import annotations

import json
import time

import grpc
import pytest
from google.api_core.exceptions import AlreadyExists, DeadlineExceeded, ServiceUnavailable
from google.cloud import tasks_v2
from google.cloud.tasks_v2.services.cloud_tasks.transports import CloudTasksGrpcTransport

from dfo_apis.datasets.serving.operations.task_client import (
    ENQUEUE_TIMEOUT_SECONDS,
    LiveTaskClient,
    TaskCallTimedOut,
)

_QUEUE = "projects/p/locations/l/queues/q"


class _DedupingCloudTasks:
    def __init__(self) -> None:
        self.tasks: dict[str, dict] = {}
        self.timeouts: list[float] = []

    def create_task(self, *, request: dict, timeout: float, retry: object = None) -> None:
        self.timeouts.append(timeout)
        task = request["task"]
        if task["name"] in self.tasks:
            raise AlreadyExists(f"task {task['name']} already exists")
        self.tasks[task["name"]] = task


def _client(cloud_tasks: _DedupingCloudTasks) -> LiveTaskClient:
    return LiveTaskClient(
        client=cloud_tasks,
        queue=_QUEUE,
        worker_url="https://worker.example.org/",
        worker_invoker_service_account="invoker@example.iam.gserviceaccount.com",
    )


def test_a_task_is_named_per_submission_and_carries_its_submission_count() -> None:
    cloud_tasks = _DedupingCloudTasks()

    _client(cloud_tasks).enqueue(operation_id="op_abc", submission_count=2)

    task = cloud_tasks.tasks[f"{_QUEUE}/tasks/op_abc-2"]
    body = json.loads(task["http_request"]["body"])
    assert body == {"operation_id": "op_abc", "submission_count": 2}
    assert task["http_request"]["url"] == (
        "https://worker.example.org/internal/datasets/operations/op_abc/run"
    )
    assert cloud_tasks.timeouts == [ENQUEUE_TIMEOUT_SECONDS]


def test_a_recovered_create_whose_first_create_landed_dedups_to_one_task() -> None:
    """A second create after a landed timeout gets `AlreadyExists` and leaves one task."""
    cloud_tasks = _DedupingCloudTasks()
    client = _client(cloud_tasks)
    client.enqueue(operation_id="op_abc", submission_count=0)

    client.enqueue(operation_id="op_abc", submission_count=0)

    assert list(cloud_tasks.tasks) == [f"{_QUEUE}/tasks/op_abc-0"]


def test_a_new_submission_gets_a_new_task() -> None:
    cloud_tasks = _DedupingCloudTasks()
    client = _client(cloud_tasks)

    client.enqueue(operation_id="op_abc", submission_count=0)
    before = time.time()
    client.enqueue(operation_id="op_abc", submission_count=1, delay_seconds=60)

    assert list(cloud_tasks.tasks) == [f"{_QUEUE}/tasks/op_abc-0", f"{_QUEUE}/tasks/op_abc-1"]
    at_once, later = cloud_tasks.tasks.values()
    assert "schedule_time" not in at_once
    assert before + 59 <= later["schedule_time"]["seconds"] <= time.time() + 60


@pytest.mark.parametrize(
    ("background_queue", "expected"),
    [
        pytest.param(f"{_QUEUE}-background", f"{_QUEUE}-background", id="set"),
        pytest.param(None, _QUEUE, id="unset"),
    ],
)
def test_a_background_task_takes_the_background_queue_and_another_the_default(
    background_queue: str | None, expected: str
) -> None:
    cloud_tasks = _DedupingCloudTasks()
    client = LiveTaskClient(
        client=cloud_tasks,
        queue=_QUEUE,
        background_queue=background_queue,
        worker_url="https://worker.example.org/",
        worker_invoker_service_account="invoker@example.iam.gserviceaccount.com",
    )

    client.enqueue(operation_id="job_a", submission_count=0, queue="background")
    client.enqueue(operation_id="job_b", submission_count=0)

    assert list(cloud_tasks.tasks) == [
        f"{expected}/tasks/job_a-0",
        f"{_QUEUE}/tasks/job_b-0",
    ]


class _FirstAttemptFails:
    """A gRPC method whose first attempt raises `failure` and whose later attempts answer, and
    which records each attempt's method path and timeout in `attempts`."""

    def __init__(self, path: str, *, failure: type[Exception], attempts: list) -> None:
        self._path = path
        self._failure = failure
        self._attempts = attempts

    def __call__(self, request, timeout=None, metadata=None, **options):
        return self.with_call(request, timeout=timeout, metadata=metadata)[0]

    def with_call(self, request, timeout=None, metadata=None, **options):
        self._attempts.append((self._path, timeout))
        if len(self._attempts) == 1:
            raise self._failure("the first attempt failed")
        return tasks_v2.Task(), None


class _StubChannel(grpc.Channel):
    """A channel whose unary methods are `_FirstAttemptFails`, so the installed GAPIC client
    and its retry wrapper run unchanged above it."""

    def __init__(self, *, failure: type[Exception]) -> None:
        self.attempts: list[tuple[str, float | None]] = []
        self._failure = failure

    def unary_unary(self, method, *args, **kwargs):
        return _FirstAttemptFails(method, failure=self._failure, attempts=self.attempts)

    def unary_stream(self, *args, **kwargs):
        raise NotImplementedError

    def stream_unary(self, *args, **kwargs):
        raise NotImplementedError

    def stream_stream(self, *args, **kwargs):
        raise NotImplementedError

    def subscribe(self, *args, **kwargs) -> None:
        pass

    def unsubscribe(self, *args, **kwargs) -> None:
        pass

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        pass


@pytest.mark.parametrize(
    ("method", "call"),
    [
        pytest.param(
            "GetTask",
            lambda client: client.exists(operation_id="op_a", submission_count=0),
            id="lookup",
        ),
        pytest.param(
            "CreateTask",
            lambda client: client.enqueue(operation_id="op_a", submission_count=0),
            id="create",
        ),
    ],
)
@pytest.mark.parametrize(
    ("failure", "raised"),
    [(ServiceUnavailable, ServiceUnavailable), (DeadlineExceeded, TaskCallTimedOut)],
    ids=["unavailable", "deadline"],
)
def test_task_calls_make_one_attempt_inside_their_timeout(method, call, failure, raised) -> None:
    """Through the installed Cloud Tasks client, whose default retry repeats `get_task` on
    both failures, a first attempt that fails retryably is the only attempt, under
    `ENQUEUE_TIMEOUT_SECONDS`, and a deadline surfaces as `TaskCallTimedOut`."""
    channel = _StubChannel(failure=failure)
    client = LiveTaskClient(
        client=tasks_v2.CloudTasksClient(transport=CloudTasksGrpcTransport(channel=channel)),
        queue=_QUEUE,
        worker_url="https://worker.example.org/",
        worker_invoker_service_account="invoker@example.iam.gserviceaccount.com",
    )

    with pytest.raises(raised):
        call(client)

    assert channel.attempts == [
        (f"/google.cloud.tasks.v2.CloudTasks/{method}", ENQUEUE_TIMEOUT_SECONDS)
    ]
