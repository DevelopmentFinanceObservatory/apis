"""The refill of unread move facts (`dfo_apis.datasets.serving.reads.move_facts_refill`): a render left
too little time stores no row for its file's facts and queues one refill; the worker reads the
facts from the stored frame and the file, with no render, and inserts their row under the
serving key, so a later analysis states them. A refill that ends unread goes back to Cloud
Tasks, one that no delivery reads completes with nothing stored, and a completed refill is
tried once more under the next catalogue build."""

from __future__ import annotations

import functools
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, cast

import pytest

from dfo_apis.datasets.models.manifest import FactsKey
from dfo_apis.datasets.models.options import MintOptions
from dfo_apis.datasets.render.renditions import (
    artifact_rendering,
)
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.reads import move_facts_refill
from dfo_apis.datasets.serving.reads.move_facts_refill import (
    RefillQueueDeps,
    ensure_refill,
)
from dfo_apis.datasets.versions.storage.version_store import (
    enriched_rendering_key,
)
from dfo_apis.datasets.wire.records.versions import NO_PARTY_ROLE
from dfo_apis.maintenance.recipes import replay as recipe_replay
from dfo_apis.stores.dataset_records.snapshot import (
    StoredArtifactLocation,
)
from tests.apis.datasets._operation_store import CutInOperationStore, cut_in_task_client, cutting_in

_PARTY_KIND_FILE = artifact_rendering(
    MintOptions.model_validate(
        {"format": "parquet", "layout": "frame", "bundle": False, "columns": ["donor_party_kind"]}
    ),
    site=recipe_replay.NO_SITE,
)
_SERVING_DIGEST = "d" * 64
_FILE_DIGEST = "sha256:" + "f" * 64


def _party_kind_link(salt: str) -> StoredArtifactLocation:
    """A link of a bare frame-layout file whose columns name a party kind, keyed under `salt`:
    the serving digest for a frame with a party role, `NO_PARTY_ROLE` for one without."""
    now = datetime(2026, 1, 1, tzinfo=UTC)
    return StoredArtifactLocation(
        artifact_digest=_FILE_DIGEST,
        rendering_key=enriched_rendering_key(_PARTY_KIND_FILE, salt),
        rendering=_PARTY_KIND_FILE,
        media_type="application/vnd.apache.parquet",
        size_bytes=10,
        created_at=now,
        stored_at=now,
        tier="working",
        bucket="bucket",
        object_name="object",
    )


@pytest.mark.parametrize("salt", [_SERVING_DIGEST, NO_PARTY_ROLE])
def test_a_party_kind_file_is_refilled_under_either_current_key(
    monkeypatch: pytest.MonkeyPatch, salt: str
) -> None:
    """A file whose columns name a party kind is linked under the serving digest's key, or under
    `NO_PARTY_ROLE`'s when its frame holds no party role (`current_rendering_keys`). The serve
    queues the refill of a link under either key, and the worker reads the link it names."""
    link = _party_kind_link(salt)
    queued: list[str] = []
    monkeypatch.setattr(
        move_facts_refill,
        "ensure_refill",
        lambda _deps, *, rendering_key, **_: queued.append(rendering_key),
    )
    reader = SimpleNamespace(read_artifact_locations=lambda *_: [link])
    deps = SimpleNamespace(
        settings=SimpleNamespace(site=recipe_replay.NO_SITE),
        operation_store=object(),
        snapshot_reader=reader,
    )
    listed = SimpleNamespace(
        artifact_digest=_FILE_DIGEST,
        rendering=_PARTY_KIND_FILE,
        move_facts_stamp=None,
        move_facts_judged="judged",
    )

    move_facts_refill.queue_served_refills(
        cast(Any, deps),
        subject_id="spec_" + "a" * 32,
        content_version="cv_" + "1" * 32,
        artifacts=[cast(Any, listed)],
        stamp="stamp",
        enrichment_digest=_SERVING_DIGEST,
    )
    target = move_facts_refill.RefillTarget(
        rendering_key=link.rendering_key, artifact_digest=_FILE_DIGEST, stamp="stamp"
    )
    worker = SimpleNamespace(code_index=SimpleNamespace(enrichment_digest=_SERVING_DIGEST))

    assert queued == [link.rendering_key]
    assert move_facts_refill.refill_link(cast(Any, worker), [link], target=target) is link


@pytest.mark.parametrize("row", ["lost_create", "done"])
def test_a_queue_before_anothers_create_leaves_one_create(row: str) -> None:
    """Queue A records the refill after queue B started and before B's create, and A's create
    is lost or its operation is done by then: B joins the row A wrote, a done one included,
    and creates no second task."""
    operation_store = CutInOperationStore()
    tasks = cut_in_task_client(row)
    deps = SimpleNamespace(
        settings=DatasetsBuildSettings(), operation_store=operation_store, task_client=tasks
    )
    queue = functools.partial(
        ensure_refill,
        cast("RefillQueueDeps", deps),
        subject_id="spec_a",
        content_version="cv_a",
        rendering_key="rk",
        artifact_digest="sha256:" + "0" * 64,
        key=FactsKey(stamp="stamp_a", judged="judged_a"),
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


def test_the_read_marks_a_process_remembers_are_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    """Past `_READ_MARKS_MAX` the least recently marked file is forgotten, so the memory stays
    bounded however few of its marks are an hour old."""
    move_facts_refill.forget_read_marks()
    monkeypatch.setattr(move_facts_refill, "READ_MARKS_MAX", 3)
    deps = cast("Any", SimpleNamespace(version_lister=object()))

    def mark(subject_id: str) -> list[str]:
        return move_facts_refill.reads_to_mark(
            deps, subject_id=subject_id, content_version="cv_1", digests=["sha256:a"]
        )

    first = [mark(f"spec_{index}") for index in range(5)]
    remembered = len(move_facts_refill.read_marks)

    assert first == [["sha256:a"]] * 5
    assert remembered == 3
    assert (mark("spec_4"), mark("spec_0")) == ([], ["sha256:a"])
