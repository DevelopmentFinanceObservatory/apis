"""A tombstone reads as no object where a v2 version's files are read: the Presentation frame
fetch answers `expired`, as for a deleted object."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from dfo_apis.presentation.frames import locate
from dfo_apis.presentation.frames.locate import NamedFileLocation
from dfo_apis.stores.artifacts.store import Tier
from dfo_data_tools.assembler.core.ports import FrameUnavailable
from tests.apis.datasets.serving.builds._support import DirectoryObjects, grant_for

_NAME = "cv_" + "a" * 32 + "/job_1.1/frame.parquet"
_BYTES = b"parquet bytes"
_DIGEST = f"sha256:{hashlib.sha256(_BYTES).hexdigest()}"
_FIELDS = {
    "artifact_digest": _DIGEST,
    "rendering_key": "frame",
    "rendering": {"format": "frame"},
    "media_type": "application/vnd.apache.parquet",
    "size_bytes": len(_BYTES),
    "created_at": datetime(2026, 1, 1, tzinfo=UTC),
    "stored_at": datetime(2026, 1, 1, tzinfo=UTC),
    "tier": Tier.working.value,
    "bucket": "working",
    "object_name": _NAME,
}


@pytest.fixture
def objects(tmp_path: Path) -> DirectoryObjects:
    bucket = DirectoryObjects(tmp_path / "working")
    with bucket.create(_NAME, grant=grant_for(bucket, _NAME), content_type="") as sink:
        sink.write(_BYTES)
    return bucket


def _fetch(objects: DirectoryObjects) -> bytes:
    deps = SimpleNamespace(keeping=SimpleNamespace(objects={Tier.working: objects}))
    return locate.fetch_bytes(deps, NamedFileLocation(**_FIELDS))


def test_the_frame_fetch_of_a_tombstoned_parquet_answers_expired(objects):
    assert _fetch(objects) == _BYTES
    objects.tombstone(_NAME)

    with pytest.raises(FrameUnavailable) as raised:
        _fetch(objects)

    assert raised.value.reason == "expired"
