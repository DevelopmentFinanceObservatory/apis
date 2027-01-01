from __future__ import annotations

from dataclasses import dataclass

import pyarrow as pa
import pyarrow.parquet as pq

from dfo_apis.datasets.admission.pricing import MAX_OUTPUT_ROWS
from dfo_apis.datasets.runtime.config import DEFAULT_FRAME1_DECODE_MAX_BYTES
from dfo_apis.stores.database.version_facts import ManifestFacts
from dfo_apis.stores.dataset_records.snapshot import StoredArtifactLocation, StoredVersion
from dfo_data_tools.assembler.core.ports import FrameUnavailable
from dfo_data_tools.materialise.output.formats import FRAME1_MEDIA_TYPE

__all__ = [
    "BytesPastBound",
    "FrameRefusal",
    "RowsPastBound",
    "frame_refusal",
    "recorded_frame_rows",
]


def io_failure(
    *, action: str, digest: str, exc: Exception, retry_after_s: float | None = None
) -> FrameUnavailable:
    """Includes only the exception class."""
    return FrameUnavailable(
        reason="io",
        detail=f"{action} artifact_digest {digest!r} raised {type(exc).__name__}",
        retry_after_s=retry_after_s,
    )


@dataclass(frozen=True)
class RowsPastBound:
    rows: int
    max_rows: int


@dataclass(frozen=True)
class BytesPastBound:
    """`size_bytes` is the recorded size of a frame1 document."""

    size_bytes: int
    max_bytes: int


type FrameRefusal = RowsPastBound | BytesPastBound


def frame_refusal(
    media_type: str,
    *,
    size_bytes: int | None = None,
    rows: int | None = None,
    data: bytes | None = None,
    max_rows: int = MAX_OUTPUT_ROWS,
    frame1_max_bytes: int = DEFAULT_FRAME1_DECODE_MAX_BYTES,
) -> FrameRefusal | None:
    """Why `LiveFrameStore.load` refuses a stored frame, or `None` when it reads it. The reference
    gate shares this check, and the defaults are the production bounds.

    A frame1 document is bounded by size and not rows, a canonical frame by rows and not size.

    Raises:
        ValueError: A frame1 document is given no `size_bytes`.
        pa.ArrowException, OSError: `data`'s footer does not read as Parquet.
    """
    if media_type == FRAME1_MEDIA_TYPE:
        if size_bytes is None:
            raise ValueError("a frame1 document's admission needs its recorded size")
        if size_bytes > frame1_max_bytes:
            return BytesPastBound(size_bytes=size_bytes, max_bytes=frame1_max_bytes)
        return None
    if rows is None and data is not None:
        rows = pq.ParquetFile(pa.BufferReader(data)).metadata.num_rows
    if rows is not None and rows > max_rows:
        return RowsPastBound(rows=rows, max_rows=max_rows)
    return None


def refused(location: StoredArtifactLocation, refusal: FrameRefusal) -> FrameUnavailable:
    match refusal:
        case RowsPastBound(rows=rows, max_rows=max_rows):
            detail = (
                f"artifact_digest {location.artifact_digest!r} holds {rows} rows, over the "
                f"{max_rows} rows Presentation loads"
            )
        case BytesPastBound(size_bytes=size_bytes, max_bytes=max_bytes):
            detail = (
                f"artifact_digest {location.artifact_digest!r} is a frame1 document of "
                f"{size_bytes} bytes, over the {max_bytes} bytes Presentation decodes"
            )
    return FrameUnavailable(reason="missing_rendering", detail=detail)


def recorded_frame_rows(stored: StoredVersion) -> int | None:
    """`None` for a published frame's lineage, which records no count."""
    if not isinstance(stored.facts, ManifestFacts):
        return None
    rows = stored.facts.coverage.get("rows")
    return rows if isinstance(rows, int) else None
