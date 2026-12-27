"""Every mint stores the version's canonical frame (Parquet, rendering `{"format": "frame"}`) on its
record, off mint responses and signatures, and the head names a version only once that frame is
durable (I4). Tests read rows from the SQLite-shaped `datasets.version_artifact` store.
"""

from __future__ import annotations

import hashlib
import io
from collections.abc import Buffer
from contextlib import contextmanager

import pytest
from dfo_frame_grammar import Frame

from dfo_apis.datasets.render.render_and_store import (
    render_and_store_canonical_frame,
)
from dfo_apis.datasets.render.renditions import (
    CANONICAL_FRAME_RENDERING,
)
from dfo_apis.stores.artifacts.store import (
    Tier,
)
from dfo_data_tools.materialise.frames.frame_build import build_frame
from dfo_data_tools.materialise.output.formats import (
    CANONICAL_FRAME_MEDIA_TYPE,
    write_canonical_frame,
)
from tests.apis.datasets._artifact_doubles import FakeArtifactStore, _BufferedSink
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore


@pytest.fixture
def version_store():
    store = FakeVersionRecordDatasetStore()
    try:
        yield store
    finally:
        store.close()


class _WriteSizeRecordingSink(_BufferedSink):
    def __init__(self, write_sizes: list[int]) -> None:
        super().__init__()
        self._write_sizes = write_sizes

    def write(self, data: Buffer, /) -> int:
        self._write_sizes.append(memoryview(data).nbytes)
        return super().write(data)


class _StreamOnlyArtifactStore(FakeArtifactStore):
    """Records each `open_put` write size and refuses whole-object `put` calls."""

    def __init__(self) -> None:
        super().__init__()
        self.write_sizes: list[int] = []

    def put(self, data: bytes, *, tier: Tier):
        raise AssertionError("the canonical frame must stream through open_put")

    @contextmanager
    def open_put(self, *, tier: Tier):
        sink = _WriteSizeRecordingSink(self.write_sizes)
        yield sink
        sink._set_result(FakeArtifactStore.put(self, sink.getvalue(), tier=tier))


def test_render_and_store_canonical_frame_streams_every_chunk_through_open_put():
    frame = build_frame(
        role_keys=("recipient",),
        rows=[
            {
                "stat_var": "dcid:MalariaGrantDisbursements",
                "recipient": f"country/R{index:04d}",
                "time_period": "2020",
                "value": float(index),
            }
            for index in range(120)
        ],
    )
    chunks = [
        Frame(columns=frame.columns, table=frame.table.slice(start, 25))
        for start in range(0, 120, 25)
    ]
    whole = io.BytesIO()
    write_canonical_frame((frame,), sink=whole)
    artifact_store = _StreamOnlyArtifactStore()

    record = render_and_store_canonical_frame(
        frame_chunks=chunks,
        subject_id="spec_streamed",
        content_version="cv_streamed",
        artifact_store=artifact_store,
    )

    assert record.artifact_digest == "sha256:" + hashlib.sha256(whole.getvalue()).hexdigest()
    assert record.media_type == CANONICAL_FRAME_MEDIA_TYPE
    assert record.rendering == CANONICAL_FRAME_RENDERING == {"format": "frame"}
    assert sum(artifact_store.write_sizes) == len(whole.getvalue())
