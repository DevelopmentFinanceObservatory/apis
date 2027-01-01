"""Reading a version's stored frame from its links, and naming it where its record has no frame
hash (`renditions.linked_stored_frame`, `renditions.stored_frame_sha256`)."""

from __future__ import annotations

import io
import logging
from datetime import UTC, datetime, timedelta

import pytest
from dfo_frame_grammar import frame_sha256

from dfo_apis.datasets.render.renditions import (
    CANONICAL_FRAME_RENDERING,
    STORED_FRAME_COPY_PASSED_OVER,
    linked_stored_frame,
    stored_frame_sha256,
)
from dfo_apis.datasets.store_errors import StoredFrameUnreadable
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.artifacts.store import LiveArtifactStore, Tier
from dfo_apis.stores.dataset_records.snapshot import StoredArtifactLocation
from dfo_data_tools.materialise.frames.frame_build import build_frame
from dfo_data_tools.materialise.output.formats import (
    CANONICAL_FRAME_MEDIA_TYPE,
    FRAME1_MEDIA_TYPE,
    write_frame1,
)
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from tests.apis.datasets._frame_doubles import partial_frame1_document
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.stores.artifacts.conftest import FakeGCSClient

_NOW = datetime(2026, 7, 14, 12, 0, tzinfo=UTC)
_FRAME = build_frame(
    role_keys=("recipient",),
    rows=[
        {
            "stat_var": "dcid:Exemplar",
            "time_period": "2020",
            "value": 1.0,
            "recipient": "country/KEN",
        }
    ],
)


def _frame1_document() -> bytes:
    sink = io.BytesIO()
    write_frame1((_FRAME,), sink=sink)
    return sink.getvalue()


def _artifact_store() -> LiveArtifactStore:
    return LiveArtifactStore(
        buckets={Tier.working: "working-bucket", Tier.pinned: "pinned-bucket"},
        inventory=LiveArtifactInventory(store=FakeVersionRecordDatasetStore()),
        client=FakeGCSClient(),
    )


def _link(
    digest: str, media_type: str, *, tier: Tier = Tier.working, stored_at: datetime = _NOW
) -> StoredArtifactLocation:
    canonical = media_type == CANONICAL_FRAME_MEDIA_TYPE
    return StoredArtifactLocation(
        artifact_digest=digest,
        rendering_key="canonical" if canonical else "frame1",
        rendering=dict(CANONICAL_FRAME_RENDERING) if canonical else {"format": "frame1"},
        media_type=media_type,
        size_bytes=1,
        created_at=stored_at,
        stored_at=stored_at,
        tier=tier,
        bucket=f"{tier}-bucket",
        object_name=digest,
    )


def _hash_read(store: LiveArtifactStore, links: list[StoredArtifactLocation]) -> str | None:
    return stored_frame_sha256(
        lambda: linked_stored_frame(links, artifact_store=store, now=_NOW),
        recorded=None,
        locations=links,
    )


def _passed_over(caplog: pytest.LogCaptureFixture) -> list[dict[str, object]]:
    fields = [getattr(record, JSON_FIELDS_ATTR, {}) for record in caplog.records]
    return [field for field in fields if field.get("event") == STORED_FRAME_COPY_PASSED_OVER]


def test_a_frame_past_retention_is_named_by_the_hash_of_its_held_copy() -> None:
    """A partial frame1 document's digest is not its frame's hash, so the document is read while
    its object is held, whatever its age."""
    store = _artifact_store()
    data = partial_frame1_document(_frame1_document())
    digest = store.put(data, tier=Tier.working).digest

    named = _hash_read(
        store, [_link(digest, FRAME1_MEDIA_TYPE, stored_at=_NOW - timedelta(days=366))]
    )

    assert named == frame_sha256(_FRAME)
    assert named != digest.removeprefix("sha256:")


@pytest.mark.parametrize("unreadable", ["corrupt-pinned-object", "undecodable-canonical-frame"])
def test_an_unreadable_copy_is_passed_over_for_one_that_reads(
    unreadable: str, caplog: pytest.LogCaptureFixture
) -> None:
    """The frame is read from the first linked copy that reads: past a pinned object that does
    not hash to its digest, or a canonical frame that does not decode, each logged as a WARNING
    that names it."""
    store = _artifact_store()
    digest = store.put(partial_frame1_document(_frame1_document()), tier=Tier.working).digest
    links = [_link(digest, FRAME1_MEDIA_TYPE)]
    if unreadable == "corrupt-pinned-object":
        store.copy(digest, from_tier=Tier.working, to_tier=Tier.pinned)
        pinned = store._client.buckets["pinned-bucket"].objects
        for name in pinned:
            pinned[name] = b"{not a frame1 document"
        links.append(_link(digest, FRAME1_MEDIA_TYPE, tier=Tier.pinned))
    else:
        undecodable = store.put(b"not a parquet file", tier=Tier.working).digest
        links.append(_link(undecodable, CANONICAL_FRAME_MEDIA_TYPE))

    with caplog.at_level(logging.WARNING, logger="dfo_apis.datasets.render.renditions"):
        assert _hash_read(store, links) == frame_sha256(_FRAME)

    (passed_over,) = _passed_over(caplog)
    if unreadable == "corrupt-pinned-object":
        assert passed_over["artifact_digest"] == digest
        assert (passed_over["tier"], passed_over["reason"]) == ("pinned", "integrity")
        assert passed_over["computed_digest"] not in (None, digest)
    else:
        assert passed_over == {
            "event": STORED_FRAME_COPY_PASSED_OVER,
            "artifact_digest": undecodable,
            "tier": "working",
            "reason": "undecodable",
            "computed_digest": None,
        }


def test_a_frame_whose_only_copy_does_not_decode_is_unreadable(
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = _artifact_store()
    digest = store.put(b"not a parquet file", tier=Tier.working).digest

    with (
        caplog.at_level(logging.WARNING, logger="dfo_apis.datasets.render.renditions"),
        pytest.raises(StoredFrameUnreadable),
    ):
        _hash_read(store, [_link(digest, CANONICAL_FRAME_MEDIA_TYPE)])

    assert [held["reason"] for held in _passed_over(caplog)] == ["undecodable"]


def test_a_frame_whose_object_is_gone_is_named_by_its_frame1_digest() -> None:
    """With no bytes left to read, a whole frame1 document's digest is the hash of the rows it
    held, and a pair with no frame1 document has no hash."""
    gone = "sha256:" + frame_sha256(_FRAME)
    store = _artifact_store()

    assert _hash_read(store, [_link(gone, FRAME1_MEDIA_TYPE)]) == frame_sha256(_FRAME)
    assert _hash_read(store, [_link(gone, CANONICAL_FRAME_MEDIA_TYPE)]) is None
