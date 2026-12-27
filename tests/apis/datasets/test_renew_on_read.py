"""Renewal on read (`dfo_apis.datasets.serving.operations.renewal`): a read of a working-tier file whose
retention ends within the renewal margin queues one renewal for the worker and answers as
before; the worker uploads the bytes again under a renewal name, which restarts the location's
`stored_at` and the object's age. A file further from the end of retention, a pinned one, and a
second read queue nothing, and a failing operation store never fails the read."""

from __future__ import annotations

import functools
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.operations.renewal import renew_if_expiring
from dfo_apis.stores.dataset_records.snapshot import WORKING_TIER_RETENTION, StoredArtifactLocation
from tests.apis.datasets._operation_store import CutInOperationStore, cut_in_task_client, cutting_in

_INSIDE_THE_MARGIN = WORKING_TIER_RETENTION - timedelta(days=5)


@pytest.mark.parametrize("row", ["lost_create", "done"])
def test_a_read_queueing_before_anothers_create_leaves_one_create(row: str) -> None:
    """Read A queues the renewal after read B started and before B's create, and A's create
    is lost or its operation is done by then: B joins the row A wrote, a done one included,
    and creates no second task."""
    now = datetime(2026, 11, 20, 9, tzinfo=UTC)
    operation_store = CutInOperationStore()
    tasks = cut_in_task_client(row)
    deps = SimpleNamespace(
        settings=DatasetsBuildSettings(),
        operation_store=operation_store,
        task_client=tasks,
        now=lambda: now,
    )
    aged = now - _INSIDE_THE_MARGIN
    location = StoredArtifactLocation(
        artifact_digest="sha256:" + "0" * 64,
        rendering_key="rk",
        rendering={},
        media_type="text/csv",
        size_bytes=1,
        created_at=aged,
        stored_at=aged,
        tier="working",
        bucket="bucket",
        object_name="sha256:" + "0" * 64,
    )
    renew = functools.partial(
        renew_if_expiring, deps, location, subject_id="spec_a", content_version="cv_a"
    )
    operation_store.cut_in = cutting_in(operation_store, tasks, renew, row=row)

    renew()

    assert len(tasks.enqueued) == 1
    ((operation_id, _submission),) = tasks.enqueued
    stored = operation_store.get(operation_id)
    assert stored is not None
    assert (stored.state, stored.submission_count) == (
        ("done", 0) if row == "done" else ("pending", 0)
    )
