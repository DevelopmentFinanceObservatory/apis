"""Render ahead (`dfo_apis.datasets.serving.heads.render_ahead`): a new head of a dataset renders the groupby sums and
party-totals cuts analysis roots read from an earlier head, latest read first and capped, so
the first reader of the new head renders nothing; renderings nobody read in the window are not
rendered, and a second run renders nothing."""

from __future__ import annotations

import functools

import pytest

from dfo_apis.datasets.serving.heads.render_ahead import heads_read_since
from dfo_apis.datasets.serving.operations.render_ahead_queue import (
    queue_render_ahead,
)
from dfo_apis.stores.database import clock
from tests.apis.datasets._operation_store import CutInOperationStore, cut_in_task_client, cutting_in
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore

# Another 2020 value of the first member: a new dataset version with another sum.


def test_heads_read_since_lists_no_dataset_nobody_read() -> None:
    assert heads_read_since(FakeVersionRecordDatasetStore(), read_since=clock.utc_now()) == []


@pytest.mark.parametrize("row", ["lost_create", "done"])
def test_a_store_queueing_before_anothers_create_leaves_one_create(row: str) -> None:
    """Store A queues the render ahead after store B started and before B's create, and A's
    create is lost or its operation is done by then: B joins the row A wrote, a done one
    included, and creates no second task."""
    operation_store = CutInOperationStore()
    tasks = cut_in_task_client(row)
    queue = functools.partial(
        queue_render_ahead,
        subject_id="spec_a",
        head_content_version="cv_a",
        coverage_stamp="cov_a",
        operation_store=operation_store,
        task_client=tasks,
        backlog_max=20,
    )
    operation_store.cut_in = cutting_in(operation_store, tasks, queue, row=row)

    queue()

    assert len(tasks.enqueued) == 1
    ((operation_id, _submission),) = tasks.enqueued
    stored = operation_store.get(operation_id)
    assert stored is not None
    assert (stored.state, stored.submission_count) == (
        ("done", 0) if row == "done" else ("pending", 0)
    )
