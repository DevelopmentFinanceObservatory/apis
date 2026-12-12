"""A version's stored frame decoded into the document the assembler reads, for
`dfo_apis.presentation.frames.frame_store.LiveFrameStore.load`.

`load()` reads a version's stored frame (`dfo_apis.datasets.render.renditions.servable_frame_location`): its
canonical frame, Parquet, built into the parsed frame1 document the assembler reads
(`dfo_data_tools.materialise.output.formats.canonical_frame_document`), or for a version with only a frame1
document, that document. Distinct cells of the built document are shared objects, so a
250,000-row frame costs far less resident memory than a parsed frame1 document. A canonical
frame of more rows than `dfo_apis.datasets.analysis.published.PUBLISH_MAX_ROWS` (250,000) refuses `missing_rendering`. A dataset
version, whose facts record `coverage.rows`, refuses on that count before its object is
fetched, which bounds the bytes and documents in one load. A published `ops_` frame,
whose lineage records no count, is fetched whole and refuses on its Parquet footer's count
before its rows are decoded, which bounds the document; the publish door bounds its rows at
the write.
"""

from __future__ import annotations

import logging
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from typing import cast

from dfo_apis.presentation.frames.admission import _io_failure, _refused, frame_refusal
from dfo_apis.stores.dataset_records.snapshot import StoredArtifactLocation
from dfo_data_tools.assembler.core.errors import BindingInvalid
from dfo_data_tools.assembler.core.frame_view import compute_structural_view
from dfo_data_tools.assembler.core.ports import Continuation, FrameUnavailable, StructuralView
from dfo_data_tools.materialise.output.formats import (
    FRAME1_MEDIA_TYPE,
    STORED_FRAME_DECODE_ERRORS,
    canonical_frame_document,
    read_canonical_frame_table,
    read_frame1,
)

logger = logging.getLogger(__name__)


# The errors Datasets refuses the same bytes by (`dfo_data_tools.materialise.output.formats.STORED_FRAME_DECODE_ERRORS`).
_MALFORMED_CONTENT = STORED_FRAME_DECODE_ERRORS


# How long a client waits before it retries a frame this instance had no memory to decode.
_DECODE_RETRY_AFTER_S = 30


@contextmanager
def _decoding(location: StoredArtifactLocation) -> Generator[None]:
    """Refuse what the block raises while it reads the content `location` names.

    The bytes are in memory and passed their digest check, so no failure to read them is a failed
    read. Malformed content refuses `missing_rendering`, logged with the traceback: the parsers'
    errors for bytes they cannot parse, and `FrameError` for content outside the grammar's
    forms. Any other exception is a defect, which reaches `internal_error` with a note naming the
    digest. `MemoryError`, which `pa.ArrowMemoryError` subclasses, says nothing about the bytes,
    so it refuses the retryable `io` and names a wait (`_DECODE_RETRY_AFTER_S`), since the next
    try needs memory this instance may not have."""
    try:
        yield
    except MemoryError as exc:
        raise _io_failure(
            action="decoding",
            digest=location.artifact_digest,
            exc=exc,
            retry_after_s=_DECODE_RETRY_AFTER_S,
        ) from exc
    except _MALFORMED_CONTENT as exc:
        logger.error(
            "artifact_digest %r did not decode as a frame: %s: %s",
            location.artifact_digest,
            type(exc).__name__,
            exc,
            exc_info=exc,
        )
        raise FrameUnavailable(
            reason="missing_rendering",
            detail=(
                f"artifact_digest {location.artifact_digest!r} did not decode as a frame: "
                f"{type(exc).__name__}"
            ),
        ) from exc
    except (FrameUnavailable, BindingInvalid):
        raise
    except Exception as exc:
        exc.add_note(f"while reading artifact_digest {location.artifact_digest!r}")
        raise


def _structural_view(
    frame: Mapping[str, object],
    *,
    continuation: Continuation | None,
    location: StoredArtifactLocation,
) -> StructuralView:
    """`compute_structural_view` of the frame `location` stores, a function of its stored cells."""
    with _decoding(location):
        return compute_structural_view(frame=frame, continuation=continuation)


def _decode_frame(
    data: bytes, *, location: StoredArtifactLocation, max_rows: int
) -> tuple[Mapping[str, object], int]:
    """The frame1 document `data` has and the bytes the cache counts for it, `_document_bytes`
    of its rows and columns. Both stored forms read into a canonical frame table and build the
    document from it through `canonical_frame_document`, so their cells are shared alike: a
    canonical frame refused past `max_rows` on its Parquet footer (`frame_refusal`) before any
    row is decoded, then read by `read_canonical_frame_table`, the check Datasets reads one by,
    and a frame1 document through `dfo_data_tools.materialise.output.formats.read_frame1`, the one reader Datasets
    reads it by, which checks every cell. A frame1 document is not row-bounded: it predates
    canonical frames, and `dfo_apis.maintenance.frame1_backfill.run_backfill_frame1` gives such a version a
    canonical frame when this load reads that frame. `_decoding` refuses what does not
    decode."""
    with _decoding(location):
        if location.media_type == FRAME1_MEDIA_TYPE:
            table = read_frame1(data).table
        else:
            refusal = frame_refusal(location.media_type, data=data, max_rows=max_rows)
            if refusal is not None:
                raise _refused(location, refusal)
            table = read_canonical_frame_table(data)
        doc = canonical_frame_document(table)
    rows = cast("Sequence[Sequence[object]]", doc["rows"])
    return doc, _document_bytes(rows=len(rows), columns=len(cast("Sequence[str]", doc["columns"])))


_ROW_LIST_BYTES = 56
"""CPython's size of an empty list, the per-row container of a built document."""


_VALUE_CELL_BYTES = 32
"""The float or int a row's value cell holds, with its allocator overhead."""


def _document_bytes(*, rows: int, columns: int) -> int:
    """The estimated resident size of a built canonical frame document: per row, its list,
    one pointer per column and its value cell. Strings and units are shared across rows, so
    they add little at scale."""
    return rows * (_ROW_LIST_BYTES + 8 * columns + _VALUE_CELL_BYTES)
