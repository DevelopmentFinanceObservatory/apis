"""What a publish that fails between its store and its record leaves, and that a retry of the
same body settles it.

The publish door stores its frame under its reservation (`doors.publish.store_published_frame`)
and records it once the reservation has ended (`doors.publish.record_published_frame`), so a
failure in the record leaves stored bytes behind. Each row fails one step once, checks what is
stored and recorded after it, and checks the retry publishes the version with its description.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pytest

from dfo_apis.datasets.analysis import published
from dfo_apis.datasets.doors.computed import publish as publish_door
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from dfo_apis.datasets.wire.refusals.store_errors import DatasetsStoreUnavailable
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.dataset_records.snapshot import LiveSnapshotReader
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from tests.apis.datasets._description_doubles import (
    OCV,
    OPS_ID,
    datasets_client,
    publish,
    publish_body,
    read_record,
    version_rows,
)
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.datasets.doors.minting.test_definition_door_currency import _RenderableArtifactStore
from tests.apis.datasets.versions.manifests.test_description_record_writers import _summing_steps


def _inventoried(store: FakeVersionRecordDatasetStore) -> int:
    with store.transaction() as tx:
        return len(tx.fetch_all("SELECT artifact_digest FROM datasets.artifact_inventory", ()))


@dataclass(frozen=True)
class _Failure:
    """A step that fails once: `owner.name` raises the first time it is called."""

    owner: object
    name: str
    raises: Callable[[], BaseException]
    status: int
    # What the failed publish leaves: whether any inventory row, the version row and its
    # description are stored.
    inventoried: bool
    versioned: bool
    described: bool


def _unavailable() -> BaseException:
    return DatasetsStoreUnavailable("the store failed once")


_FAILURES = {
    # The frame file's store fails after the canonical frame's bytes were stored: the bytes
    # stay, owed an inventory row no one writes.
    "store-phase": _Failure(
        published, "render_and_store_frame_file", _unavailable, 503, False, False, False
    ),
    "inventory-write": _Failure(
        LiveVersionRecordWriter, "write_inventory", _unavailable, 503, False, False, False
    ),
    "process-dies-before-the-record": _Failure(
        publish_door, "record_published_frame", _unavailable, 503, False, False, False
    ),
    "lineage-read": _Failure(
        LiveSnapshotReader, "read_versions_of", _unavailable, 503, True, False, False
    ),
    "check-read": _Failure(
        LiveSnapshotReader, "read_version", _unavailable, 503, True, False, False
    ),
    # A defect in the label read leaves the version recorded without its description, which the
    # next publish writes (`version_descriptions._guarded`).
    "label-read": _Failure(
        EnrichmentLookup,
        "lookup",
        lambda: RuntimeError("a label read defect"),
        200,
        True,
        True,
        False,
    ),
    # The version row and its description are one transaction, so neither is stored.
    "record-version": _Failure(
        LiveVersionRecordWriter, "record_version", _unavailable, 503, True, False, False
    ),
    # The version and its description are durable, and the retry takes the recorded pair's path.
    "verify-read": _Failure(
        LiveSnapshotReader, "read_version_state", _unavailable, 503, True, True, True
    ),
}


@pytest.mark.parametrize("failure", list(_FAILURES.values()), ids=list(_FAILURES))
def test_a_publish_failing_after_its_store_leaves_what_a_retry_settles(
    failure: _Failure, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A publish whose store, inventory write, lineage or check read, label read, version write
    or verifying read fails once leaves its stored bytes and what it recorded before the
    failure, and the same body published again stores no new bytes and records the version
    with its description."""
    store = FakeVersionRecordDatasetStore()
    artifacts = _RenderableArtifactStore(inventory=LiveArtifactInventory(store=store))
    client = datasets_client(store, artifact_store=artifacts)
    body = publish_body(steps=_summing_steps())
    real = getattr(failure.owner, failure.name)
    calls = [0]

    def failing_once(*args: object, **kwargs: object) -> object:
        calls[0] += 1
        if calls[0] == 1:
            raise failure.raises()
        return real(*args, **kwargs)

    monkeypatch.setattr(failure.owner, failure.name, failing_once)

    failed = publish(client, body)

    assert failed.status_code == failure.status, failed.text
    assert calls[0] >= 1
    stored = set(artifacts._objects)
    assert stored, "the publish stored its bytes before the failure"
    assert (_inventoried(store) > 0) is failure.inventoried
    assert (version_rows(store, OPS_ID) == {OCV}) is failure.versioned
    described = read_record(store, subject_id=OPS_ID, content_version=OCV) is not None
    assert described is failure.described

    retried = publish(client, body)

    assert retried.status_code == 200, retried.text
    assert retried.json()["published"]["created"] is not failure.versioned
    assert version_rows(store, OPS_ID) == {OCV}
    assert read_record(store, subject_id=OPS_ID, content_version=OCV) is not None
    # The canonical frame and the frame file, each stored once whatever the retry stored.
    assert stored <= set(artifacts._objects)
    assert len(artifacts._objects) == 2
    assert _inventoried(store) == 2
