"""Reads and rewrites the files a stored version 1 version links."""

from __future__ import annotations

import io
import json
from collections.abc import Mapping, Sequence

import pytest
from dfo_frame_grammar import STATUS_COLUMN

from dfo_apis.datasets.render.renditions import CANONICAL_FRAME_RENDERING
from dfo_apis.datasets.runtime.config import DEFAULT_FRAME1_DECODE_MAX_BYTES
from dfo_apis.datasets.versions.storage.version_store import rendering_key
from dfo_apis.datasets.wire.records.versions import ArtifactRecord
from dfo_apis.stores.artifacts.store import ArtifactStore, Tier
from dfo_data_tools.materialise.output.formats import (
    FRAME1_MEDIA_TYPE,
    read_canonical_frame,
    write_frame1,
)
from tests.apis.datasets._v1_rows import link_file
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore


def _version_artifact_rows(
    version_store: FakeVersionRecordDatasetStore, *, subject_id: str, content_version: str
) -> list[Mapping[str, object]]:
    with version_store.transaction() as tx:
        return tx.fetch_all(
            "SELECT artifact_digest, rendering, media_type FROM datasets.version_artifact "
            "WHERE subject_id = %s AND content_version = %s",
            (subject_id, content_version),
        )


def _canonical_frame_row(rows: Sequence[Mapping[str, object]]) -> Mapping[str, object]:
    matches = [row for row in rows if row["rendering"] == {"format": "frame"}]
    assert len(matches) == 1
    return matches[0]


def canonical_frame_digest(
    version_store: FakeVersionRecordDatasetStore, *, subject_id: str, content_version: str
) -> str:
    """The digest of the canonical frame the version links, its only stored frame."""
    rows = _version_artifact_rows(
        version_store, subject_id=subject_id, content_version=content_version
    )
    assert all(row["media_type"] != FRAME1_MEDIA_TYPE for row in rows)
    return str(_canonical_frame_row(rows)["artifact_digest"])


def partial_frame1_document(data: bytes) -> bytes:
    """The frame1 document `data` without its `status` column, as one written before frames
    held it: it reads as the same frame, and its digest is not that frame's hash."""
    whole = json.loads(data)
    kept = [index for index, name in enumerate(whole["columns"]) if name != STATUS_COLUMN]
    assert len(kept) < len(whole["columns"])
    return json.dumps(
        {
            **whole,
            "columns": [whole["columns"][index] for index in kept],
            "rows": [[row[index] for index in kept] for row in whole["rows"]],
        }
    ).encode()


def link_frame1_only(
    version_store: FakeVersionRecordDatasetStore,
    artifact_store: ArtifactStore,
    *,
    subject_id: str,
    content_version: str,
    partial: bool = False,
) -> str:
    """Replaces the version's canonical frame link with a link to the frame1 document of the
    same rows, as a version minted before canonical frames records it. Returns the document's
    digest. A `partial` document is `partial_frame1_document`'s."""
    canonical = canonical_frame_digest(
        version_store, subject_id=subject_id, content_version=content_version
    )
    frame = read_canonical_frame(artifact_store.get(artifact_digest=canonical, tier=Tier.working))
    document = io.BytesIO()
    write_frame1((frame,), sink=document)
    data = document.getvalue()
    if partial:
        data = partial_frame1_document(data)
    stored = artifact_store.put(data, tier=Tier.working)
    link_file(
        version_store,
        subject_id=subject_id,
        content_version=content_version,
        artifact=ArtifactRecord(
            artifact_digest=stored.digest,
            rendering={"format": "frame1"},
            media_type=FRAME1_MEDIA_TYPE,
        ),
    )
    with version_store.transaction() as tx:
        tx.execute(
            "DELETE FROM datasets.version_artifact "
            "WHERE subject_id = %s AND content_version = %s AND rendering_key = %s",
            (subject_id, content_version, rendering_key(CANONICAL_FRAME_RENDERING)),
        )
    return stored.digest


FRAME1_PAST_DECODE_CAP = DEFAULT_FRAME1_DECODE_MAX_BYTES + 1
"""A frame1 document's recorded size one byte past the default serving decode cap."""


def record_frame1_size(
    version_store: FakeVersionRecordDatasetStore, *, digest: str, size_bytes: int
) -> None:
    """Records `size_bytes` as the size of the stored object `digest`."""
    with version_store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.artifact_inventory SET size_bytes = %s WHERE artifact_digest = %s",
            (size_bytes, digest),
        )


def spy_on_requests(
    monkeypatch: pytest.MonkeyPatch, artifact_store: ArtifactStore, *, digest: str
) -> list[Tier]:
    """The tiers `artifact_store.get` is asked to read `digest` from, one per request, taken
    as the request is made, before any byte is read."""
    requested: list[Tier] = []
    get = artifact_store.get

    def spy(*, artifact_digest: str, tier: Tier) -> bytes:
        if artifact_digest == digest:
            requested.append(tier)
        return get(artifact_digest=artifact_digest, tier=tier)

    monkeypatch.setattr(artifact_store, "get", spy)
    return requested
