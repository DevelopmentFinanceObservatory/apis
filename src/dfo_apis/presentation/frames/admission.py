from __future__ import annotations

from dataclasses import dataclass

import pyarrow as pa
import pyarrow.parquet as pq

from dfo_apis.datasets.analysis.published import PUBLISH_MAX_ROWS
from dfo_apis.datasets.runtime.config import DEFAULT_FRAME1_DECODE_MAX_BYTES
from dfo_apis.stores.dataset_records.snapshot import StoredArtifactLocation, StoredVersion
from dfo_apis.stores.dataset_records.version_facts import ManifestFacts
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
    """Build a retryable I/O refusal that includes only the exception class."""
    return FrameUnavailable(
        reason="io",
        detail=f"{action} artifact_digest {digest!r} raised {type(exc).__name__}",
        retry_after_s=retry_after_s,
    )


@dataclass(frozen=True)
class RowsPastBound:
    """A canonical frame of `rows` rows, more than the `max_rows` the card load reads."""

    rows: int
    max_rows: int


@dataclass(frozen=True)
class BytesPastBound:
    """A frame1 document recorded at `size_bytes`, more than the `max_bytes` the card load
    decodes."""

    size_bytes: int
    max_bytes: int


type FrameRefusal = RowsPastBound | BytesPastBound
"""Why the card load refuses a stored frame (`frame_refusal`)."""


def frame_refusal(
    media_type: str,
    *,
    size_bytes: int | None = None,
    rows: int | None = None,
    data: bytes | None = None,
    max_rows: int = PUBLISH_MAX_ROWS,
    frame1_max_bytes: int = DEFAULT_FRAME1_DECODE_MAX_BYTES,
) -> FrameRefusal | None:
    """Why `LiveFrameStore.load` refuses a stored frame of `media_type`, or `None` when it reads
    it: the one admission check the load, `dfo_apis.maintenance.cli`'s `backfill-frame1` and its
    reference gate share. The defaults are the bounds the load runs with in production.

    A frame1 document is refused when `size_bytes`, its recorded size, passes
    `frame1_max_bytes`, and has no row bound. A canonical frame is refused when it has more
    than `max_rows` rows: by `rows`, a count its version records or the caller has, or else by
    the count the Parquet footer of `data`, its bytes, states, read before any row is decoded.
    Its size does not bound it.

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
    """The `missing_rendering` the load answers for the stored frame at `location` that
    `frame_refusal` refuses."""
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
    """The row count a dataset version's facts record as `coverage.rows`, or `None` for a
    published frame's lineage, which records none."""
    if not isinstance(stored.facts, ManifestFacts):
        return None
    rows = stored.facts.coverage.get("rows")
    return rows if isinstance(rows, int) else None
